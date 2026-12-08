"""Evaluate the selected nine datasets with the trained native Main Small backbone."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

sys.dont_write_bytecode = True
from eval_common import HERE, VENDOR, load_checkpoint, select_groups
from moment_base.common import _no_links, fingerprint, publish_json, write_new_json
from moment_base.downstream.run_parallel import Lease, check_disk, worker_environment

DEFAULT_HORIZONS = (96, 192, 336, 720)


def build_plan(cache, settings, selected, horizons=DEFAULT_HORIZONS):
    from moment_base.downstream.catalog import _estimate, _job
    from moment_base.downstream.classification import excluded
    from moment_base.downstream.forecast import settings as forecast_settings

    horizons = tuple(horizons)
    if (not horizons or len(set(horizons)) != len(horizons) or
            any(type(horizon) is not int or horizon < 1 for horizon in horizons)):
        raise ValueError("Provide distinct positive forecast horizons")
    selected = list(selected)
    group_ids = [group["group_id"] for group in selected]
    if not selected or len(set(group_ids)) != len(selected):
        raise ValueError("Selected groups must be nonempty and distinct")
    dimensions = settings["d_model"]
    config = json.loads((VENDOR / "moment_base/configs/downstream.json").read_text(encoding="utf-8"))
    views = {"long_forecast": "forecast", "classification": "classification", "anomaly": "reconstruction"}
    groups = []
    for group in selected:
        group_id, dataset, kind = (group[key] for key in ("group_id", "dataset_id", "kind"))
        if kind not in views:
            raise ValueError(f"Unsupported selected task {kind!r}")
        view = views[kind]
        exclusions = group["plan"].get("excluded", ())
        if (view not in group["views"] or group["plan"].get("missing") or
                any(view in item.get("views", ()) for item in exclusions) or
                (kind == "classification" and excluded(dataset))):
            raise ValueError(f"Selected group {group_id!r} has no eligible {view} protocol")
        if kind == "long_forecast":
            jobs = [_job(group, kind, horizon=horizon, epochs=forecast_settings(kind, dataset, horizon)["epochs"])
                    for horizon in horizons]
        elif kind == "classification":
            jobs = [_job(group, kind, mode="svm")]
        else:
            jobs = [_job(group, kind, mode=mode) for mode in ("zero-shot", "linear-probe")]
        groups.append(dict(group_id=group_id, dataset_id=dataset, jobs=jobs, depends_on=[],
                           estimated_bytes=_estimate(cache, group, jobs, dimensions)))
    plan = dict(
        schema="moment-downstream-plan-v1", cache_identity=cache.identity,
        groups=groups, jobs=[job for group in groups for job in group["jobs"]],
        excluded=[], missing=[], extension=[],
        resource_policy=dict(workers=1, nested_workers=0, loader_workers=0,
                             cpu_threads=1, gpu_chunk=64, prefetch=0),
        disclosures=[config["protocol_extension"], "Evaluation covers the explicitly selected datasets."],
    )
    plan["plan_identity"] = fingerprint(plan)
    return plan


def _emit(event, **fields):
    print(json.dumps(dict(event=event, **fields), ensure_ascii=False, allow_nan=False), flush=True)


def _run_jobs(cache, payload, plan, context, output):
    import torch
    from moment_base.downstream.collect import collect
    from moment_base.downstream.worker import prepare_execution, run_group, verify_group_result
    from moment_base.scripts.run import pool_signals

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs_root = Path(context["jobs_root"])
    check_disk(jobs_root, sum(group["estimated_bytes"] for group in plan["groups"]))
    execution = prepare_execution(plan, context)
    invocation = uuid4().hex
    folder = _no_links(output / "downstream-state" / invocation)
    folder.mkdir(parents=True)
    write_new_json(folder / "plan.json", plan)
    write_new_json(folder / "execution.json", execution)
    live = dict(context, cache=cache)
    with pool_signals():
        for group in plan["groups"]:
            group_id = group["group_id"]
            case = fingerprint({"group_id": group_id})
            result_path = folder / f"{case}.result.json"
            request = dict(schema="moment-downstream-request-v1", invocation=invocation, stage="all",
                           result=str(result_path), group=group, context=context, execution_mode="serial")
            write_new_json(folder / f"{case}.request.json", request)
            check_disk(jobs_root, group["estimated_bytes"])
            _emit("downstream_group_start", dataset=group["dataset_id"], jobs=len(group["jobs"]))
            result = run_group(group, live)
            result["execution_profile"]["outer_workers"] = 1
            verify_group_result(group, result, jobs_root, execution["expected_bindings"])
            result["request_identity"] = fingerprint(request)
            write_new_json(result_path, result)
            _emit("downstream_group_complete", dataset=group["dataset_id"], status=result["status"],
                  counts=result["counts"], failures=[j for j in result["jobs"] if j["status"]!="complete"])
            partial=collect(output,plan,context)
            _emit("downstream_metrics_saved", counts=partial["counts"], results=str(output/"results"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("plan", "all", "collect"))
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--horizons", nargs="+", type=int, default=DEFAULT_HORIZONS)
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be in 0..2**32-1")
    os.environ.update(worker_environment())
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")

    import torch
    import sklearn
    import random
    import numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    from checkpoint_adapter import prepare_context, model_config_for
    from moment_base.data.cache import open_cache
    from moment_base.downstream.collect import collect

    checkpoint = _no_links(args.checkpoint)
    output = _no_links(args.output)
    with open_cache(_no_links(args.cache)) as cache:
        payload = load_checkpoint(cache, checkpoint)
        config = model_config_for(payload["binding"])
        plan = build_plan(cache, config, select_groups(cache), args.horizons)
        context = prepare_context(payload, checkpoint, cache, output, args.device)
        context["evaluation_seed"] = args.seed
        if args.device.startswith("cuda") and not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in the selected training environment")
        with Lease(output / "operation.lock"):
            owner = _no_links(output / "source-binding.json")
            from moment_base.common import source_manifest
            binding = dict(schema="moment-main-small-selected-output-v1", context=context,
                           plan_identity=plan["plan_identity"],evaluation_source=source_manifest(HERE))
            if owner.exists():
                if json.loads(owner.read_text(encoding="utf-8")) != binding:
                    raise ValueError("This output belongs to a different checkpoint or downstream plan")
            else:
                write_new_json(owner, binding)
            publish_json(output / "plan.json", plan)
            publish_json(output / "context.json", context)
            _emit("downstream_plan", operation=args.operation, output=str(output),
                  jobs=len(plan["jobs"]), groups=len(plan["groups"]),checkpoint=str(checkpoint),
                  selected_epoch=payload["epoch"],checkpoint_sha256=payload["checkpoint_sha256"],seed=args.seed)
            if args.operation == "plan":
                from model_adapter import build_native
                from moment_base.model import strict_load
                model=build_native(Path(context["repo"]),config,"reconstruction")
                strict_load(model,payload["model"])
                _emit("preflight_passed",parameters=sum(p.numel() for p in model.parameters()),
                      sklearn=sklearn.__version__,device=args.device)
                return 0
            if args.operation == "all":
                _run_jobs(cache, payload, plan, context, output)
            result = collect(output, plan, context)
            _emit("downstream_collected", counts=result["counts"], results=str(output / "results"))
    if args.operation == "all" and any(
            row.get("job_id") and row.get("status") != "complete" for row in result["coverage"]):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

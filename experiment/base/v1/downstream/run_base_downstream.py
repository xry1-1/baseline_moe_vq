"""Plan, run and collect the shared downstream protocol for Base VQ/MoE."""
from __future__ import annotations

import argparse
from collections import Counter
from graphlib import TopologicalSorter
import json
import os
from pathlib import Path
import re
import sys
import uuid

HERE = Path(__file__).resolve().parent
V1 = HERE.parent
sys.path.insert(0, str(V1))
from base_experiment import CONFIG, DEFAULT_RUN, SMALL_ROOT

SMALL_DOWNSTREAM = SMALL_ROOT / "downstream"
VENDOR = SMALL_DOWNSTREAM / "vendor"
IMPORT_ROOTS = tuple(map(str, (HERE, V1, SMALL_DOWNSTREAM, VENDOR)))
sys.path[:0] = IMPORT_ROOTS

from checkpoint_adapter import prepare_context
from moment_base.common import _no_links, fingerprint, publish_json, write_new_json
from moment_base.downstream.run_parallel import Lease, check_disk, worker_environment

# The Small runner adds its own adapter path. Keep our adapter first both
# before and after importing its shared dataset exclusion policy.
from run_downstream import exclude_user_datasets
sys.path[:] = [*IMPORT_ROOTS, *(item for item in sys.path if item not in IMPORT_ROOTS)]


def _run_serial(plan, context, state_root, stage):
    """Use the same verified task adapters with one resident dataset at a time."""
    import torch
    from moment_base.data.cache import open_cache
    from moment_base.downstream.worker import prepare_execution, run_group, verify_group_result

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    jobs_root = Path(context["jobs_root"])
    groups = {group["group_id"]: group for group in plan["groups"]}
    order = TopologicalSorter({key: group.get("depends_on", []) for key, group in groups.items()})
    with Lease(state_root / "controller.lock"):
        disk = check_disk(jobs_root, sum(group["estimated_bytes"] for group in groups.values()))
        execution = prepare_execution(plan, context)
        invocation = uuid.uuid4().hex
        folder = state_root / invocation
        folder.mkdir()
        write_new_json(folder / "plan.json", plan)
        write_new_json(folder / "execution.json", execution)
        write_new_json(folder / "resources.json", dict(
            disk, outer_workers=1, threads=1, loader_workers=0, gpu_chunk=64, prefetch=0,
            platform=sys.platform,
        ))
        completed = {}
        peak_workers = 0
        with open_cache(Path(context["cache_root"])) as cache:
            if cache.identity != execution["cache_identity"]:
                raise ValueError("Shared cache changed before downstream execution")
            live_context = dict(context, cache=cache)
            for key in order.static_order():
                if key not in groups:
                    continue
                group = groups[key]
                case = fingerprint({"group_id": key})
                result_path = folder / f"{case}.result.json"
                request = dict(
                    schema="moment-downstream-request-v1", invocation=invocation, stage=stage,
                    result=str(result_path), group=group, context=context, execution_mode="serial",
                )
                write_new_json(folder / f"{case}.request.json", request)
                failed = [dep for dep in group.get("depends_on", []) if completed.get(dep) != "complete"]
                if failed:
                    result = dict(
                        schema="moment-downstream-worker-v1", group_id=key, status="blocked",
                        jobs=[dict(job_id=job["job_id"], status="blocked", prerequisites=failed)
                              for job in group["jobs"]],
                    )
                else:
                    check_disk(jobs_root, group["estimated_bytes"])
                    result = run_group(group, live_context, stage)
                    result["execution_profile"]["outer_workers"] = 1
                    peak_workers = 1
                verify_group_result(group, result, jobs_root, execution["expected_bindings"])
                result["request_identity"] = fingerprint(request)
                write_new_json(result_path, result)
                completed[key] = result["status"]
        summary = folder / "summary.json"
        write_new_json(summary, dict(
            schema="moment-downstream-pool-v1", workers=1, peak_workers=peak_workers,
            invocation=invocation, plan_identity=plan["plan_identity"], stage=stage,
            counts=dict(Counter(completed.values())),
            groups=[dict(group_id=key, status=completed[key]) for key in groups],
        ))
        publish_json(state_root / "latest.json", dict(invocation=invocation, summary=str(summary)))


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("operation", choices=("plan", "all", "test-only", "collect"), nargs="?", default="all")
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--checkpoint", type=Path, default=DEFAULT_RUN / "checkpoint_final.pt")
    cli.add_argument("--model-config", type=Path, default=CONFIG)
    cli.add_argument("--output-name", default="downstream-01")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--workers", type=int, choices=(1, 5), default=os.environ.get("WORKERS", "1"),
                     help="dataset workers (default from WORKERS or 1, five requires POSIX)")
    return cli


def main(argv=None):
    cli = parser()
    args = cli.parse_args(argv)
    if args.workers not in (1, 5):
        cli.error("WORKERS must be 1 or 5")
    if args.workers == 5 and args.operation in {"all", "test-only"} and os.name != "posix":
        cli.error("Five downstream workers require POSIX")
    if (not re.fullmatch(r"downstream-[A-Za-z0-9_-]{1,80}", args.output_name) or
            args.output_name.endswith("-")):
        cli.error("output-name must be downstream- followed by letters, digits, underscores or hyphens")
    os.environ.update(worker_environment())
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    inherited = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    os.environ["PYTHONPATH"] = os.pathsep.join(dict.fromkeys((*IMPORT_ROOTS, *filter(None, inherited))))

    from moment_base.data.cache import open_cache
    from moment_base.downstream.catalog import plan_jobs

    checkpoint = _no_links(args.checkpoint)
    output = _no_links(checkpoint.parent / args.output_name)
    with open_cache(_no_links(args.cache)) as cache:
        context = prepare_context(checkpoint, cache, output, args.device, args.model_config)
        config = json.loads((VENDOR / "moment_base/configs/downstream.json").read_text(encoding="utf-8"))
        config["model_d_model"] = context["model_config"]["d_model"]
        plan = plan_jobs(cache, config)
        plan["resource_policy"]["workers"] = args.workers
        plan = exclude_user_datasets(plan, cache.manifest["groups"])

    with Lease(output / "operation.lock"):
        owner = _no_links(output / "source-binding.json")
        ownership = dict(
            schema="base-v1-downstream-output-v1", checkpoint_sha256=context["vq_checkpoint_sha256"],
            plan_identity=plan["plan_identity"], context=context,
        )
        if owner.exists():
            if json.loads(owner.read_text(encoding="utf-8")) != ownership:
                raise ValueError("Downstream output belongs to another checkpoint, config or plan")
        else:
            write_new_json(owner, ownership)
        publish_json(output / "plan.json", plan)
        publish_json(output / "context.json", context)
        print(json.dumps(dict(
            event="downstream_plan", operation=args.operation, checkpoint=str(checkpoint), output=str(output),
            workers=args.workers, jobs=len(plan["jobs"]), groups=len(plan["groups"]),
            excluded=plan["excluded"], missing_count=len(plan["missing"]),
        ), ensure_ascii=False), flush=True)
        if args.operation == "plan":
            return 0
        if not plan["jobs"]:
            raise ValueError("No downstream jobs were found in this shared cache")
        if args.operation in {"all", "test-only"}:
            from moment_base.scripts.run import pool_signals

            state_root = output / "downstream-state"
            with pool_signals():
                if args.workers == 1:
                    _run_serial(plan, context, state_root, args.operation)
                else:
                    from moment_base.downstream.run_parallel import coordinate

                    coordinate(plan, context, state_root, stage=args.operation)
        from moment_base.downstream.collect import collect

        result = collect(output, plan, context)
        print(json.dumps(dict(event="downstream_collected", counts=result["counts"],
                              results=str(output / "results")), ensure_ascii=False), flush=True)
        if args.operation != "collect" and any(
                row.get("job_id") and row.get("status") != "complete" for row in result["coverage"]):
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

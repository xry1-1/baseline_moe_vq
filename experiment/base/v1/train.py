"""Train the Base VQ/MoE model with the fixed shared TRAIN and VAL views."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import csv
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
import time

import numpy as np
import torch

from base_experiment import (
    CACHE_READER, CONFIG, DEFAULT_RUN, FORMAT, HERE, INITIAL_LR, MINIMUM_LR,
    SMALL_ROOT, SOURCE, code_identity, learning_rate, model_settings, sha,
)

sys.path[:0] = [str(SMALL_ROOT), str(HERE.parents[1])]
from small.v1.train import CSV_FIELDS, atomic_save, capture_rng, reconcile_loss_csv, restore_rng, run_lock
from engine import evaluate_rows, perform_update, should_log
from shared import connect_shared, get_views, make_loader


def emit(kind, **fields):
    print(json.dumps(dict(event=kind, **fields), ensure_ascii=False, allow_nan=False), flush=True)


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def runtime_identity():
    import transformers

    return dict(torch=str(torch.__version__), numpy=np.__version__, transformers=transformers.__version__)


def build_model(settings):
    device = torch.device(settings["device"])
    torch.set_num_threads(4 if device.type == "cuda" else 1)
    seed = settings["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    from moment.models.moment import MOMENT

    source = Path(sys.modules[MOMENT.__module__].__file__).resolve()
    if not source.is_relative_to(SOURCE):
        raise RuntimeError(f"Imported MOMENT from {source}; expected {SOURCE}")
    return MOMENT(dict(settings["model"], device=str(device))).to(device)


def make_optimizer(model, settings):
    # avoid CUDA foreach optimizers' extra tensor-list allocations
    return torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                             weight_decay=settings["weight_decay"], foreach=False)


def apply_update(model, optimizer, rows, settings):
    return perform_update(model, optimizer, rows, micro_batch=settings["micro_batch"],
                          precision=settings["precision"], clip=settings["max_grad_norm"],
                          mask_ratio=settings["model"]["mask_ratio"])


@contextmanager
def stop_signals():
    previous = {}
    pending = [False]

    def request_stop(*_):
        pending[0] = True

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, request_stop)
        yield lambda: pending[0]
    finally:
        for sig, previous_handler in previous.items():
            signal.signal(sig, previous_handler)


def validate(model, val, settings, stopped):
    totals = {}
    model.eval()
    for rows in make_loader(val, range(len(val)), settings["micro_batch"], 0, settings["seed"]):
        if stopped():
            return None
        result = evaluate_rows(model, rows, precision=settings["precision"],
                               mask_ratio=settings["model"]["mask_ratio"], seed=settings["seed"])
        for key, value in result.items():
            totals[key] = totals.get(key, 0) + value
    if not totals.get("hidden_count") or totals["consumed_samples"] != len(val):
        raise RuntimeError("Validation must consume the complete VAL view with hidden targets")
    reconstruction = totals["squared_sum"] / totals["hidden_count"]
    vq = totals["vq_loss_sum"] / max(totals["visible_patch_count"], 1)
    moe = totals["moe_aux_loss_sum"] / max(totals["valid_patch_count"], 1)
    config = settings["model"]
    return dict(loss=reconstruction + config["vq_loss_coef"] * vq + config["moe_aux_loss_coef"] * moe,
                reconstruction_loss=reconstruction, vq_loss=vq, moe_aux_loss=moe,
                hidden_count=totals["hidden_count"], consumed_samples=totals["consumed_samples"])


def build_bank(model, train, settings, path, stopped):
    model.eval()
    model.vq_vae.begin_memory_collection()
    count = 0
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if settings["precision"] == "bfloat16" else nullcontext())
    try:
        with torch.no_grad(), autocast:
            for rows in make_loader(train, range(len(train)), settings["micro_batch"], 0, settings["seed"]):
                if stopped():
                    return None
                x = torch.from_numpy(np.stack([row["x"] for row in rows])).float().to(settings["device"])
                valid = torch.from_numpy(np.stack([row["x_valid"][0] for row in rows])).long().to(settings["device"])
                model.reconstruct(x_enc=x, input_mask=valid)
                count += len(rows)
    finally:
        model.vq_vae.end_memory_collection()
    if count != len(train):
        raise RuntimeError("Memory bank must consume the complete TRAIN view")
    temporary = path.with_suffix(".tmp")
    model.vq_vae.export_memory(temporary)
    os.replace(temporary, path)
    return count


def train_epoch(cache, train, model, optimizer, settings, state, run, writer, log, save, stopped):
    from moment_base.data.sampler import EpochOrder

    groups = math.ceil(len(train) / settings["effective_batch"])
    with EpochOrder(cache, "pretrain", state["epoch"], run / "orders", settings["seed"]) as order:
        if state["order_identity"] is not None and state["order_identity"] != order.identity:
            raise ValueError("Resume sample order identity differs")
        state["order_identity"] = order.identity
        loader = make_loader(train, order.iter_from(state["consumed_samples_in_epoch"]),
                             settings["effective_batch"], settings["workers"], settings["seed"])
        for rows in loader:
            if stopped():
                save()
                return
            rate = learning_rate(state["step"], groups * settings["epochs"])
            for group in optimizer.param_groups:
                group["lr"] = rate
            before = time.perf_counter()
            measured = apply_update(model, optimizer, rows, settings)
            if torch.device(settings["device"]).type == "cuda":
                torch.cuda.synchronize(settings["device"])
            state["consumed_samples_in_epoch"] += len(rows)
            state["consumed_samples"] += len(rows)
            updated = measured["optimizer_updated"]
            if updated:
                state["step"] += 1
                fields = dict(measured, step=state["step"], consumed_samples=state["consumed_samples"],
                              learning_rate=rate, seconds=time.perf_counter() - before)
                writer.writerow(fields)
                log("update", console=should_log(state["step"]), **fields)
            else:
                log("skip_no_hidden_targets", console=False, consumed_samples=state["consumed_samples"])
            if state["consumed_samples_in_epoch"] == len(train):
                state["phase"] = "validating"
            if stopped() or state["phase"] == "validating" or (
                    updated and state["step"] % settings["checkpoint_every"] == 0):
                save()
            if stopped():
                return
    if state["phase"] != "validating":
        raise RuntimeError("Loader ended before consuming the complete TRAIN view")


def train_locked(args, cache, train, val, run, settings):
    binding = dict(cache=cache.identity, train_view=train.identity, val_view=val.identity,
                   train_samples=len(train), val_samples=len(val), code_sha256=code_identity(),
                   model_config_sha256=sha(args.model_config), runtime=runtime_identity())
    latest = run / "checkpoint_latest.pt"
    saved = torch.load(latest, map_location="cpu", weights_only=False, mmap=True) if args.resume else None
    if saved is not None and (saved.get("format") != FORMAT or saved.get("binding") != binding
                              or saved.get("settings") != settings):
        raise ValueError("Resume source, runtime, training settings or shared cache differ")
    if saved is not None and saved["state"]["phase"] == "finished":
        for name in ("checkpoint_final.pt", "validation.json", "codebook_memory.pt"):
            if not (run / name).is_file():
                raise FileNotFoundError(f"Finished run is missing {name}")
        emit("already_finished", step=saved["state"]["step"], completed_epochs=settings["epochs"])
        return 0
    with stop_signals() as interrupted:
        model = build_model(settings)
        optimizer = make_optimizer(model, settings)
        state = dict(step=0, epoch=0, completed_epochs=0, consumed_samples=0,
                     consumed_samples_in_epoch=0, phase="training", order_identity=None)
        if saved is not None:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            state = saved["state"]
            restore_rng(saved["rng"])
            del saved
            reconcile_loss_csv(run / "loss.csv", state["step"])
        save_json(run / "config.resolved.json", dict(settings=settings, binding=binding,
                                                    cache_root=str(cache.root.resolve())))
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log_file, \
                (run / "loss.csv").open("a", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if csv_file.tell() == 0:
                writer.writeheader()

            def log(kind, console=True, **fields):
                steps = dict(epoch=state["epoch"] + 1, **fields)
                log_file.write(json.dumps(dict(event=kind, **steps), allow_nan=False) + "\n")
                log_file.flush()
                if console:
                    emit(kind, **steps)

            def save(final=False):
                csv_file.flush()
                os.fsync(csv_file.fileno())
                payload = dict(format=FORMAT, binding=binding, settings=settings, state=state,
                               model=model.state_dict(), optimizer=optimizer.state_dict(), rng=capture_rng())
                if final:
                    atomic_save(payload, run / "checkpoint_final.pt")
                atomic_save(payload, latest)

            def stopped():
                return interrupted() or (args.stop_after_updates is not None
                                         and state["step"] >= args.stop_after_updates)

            log("resume" if args.resume else "start", step=state["step"], phase=state["phase"],
                train_samples=len(train), val_samples=len(val), epochs=settings["epochs"],
                parameters=sum(param.numel() for param in model.parameters()),
                model_source=str(SOURCE / "moment" / "models" / "moment.py"),
                d_model=settings["model"]["d_model"])
            if not args.resume:
                save()

            while state["completed_epochs"] < settings["epochs"] and not stopped():
                if state["phase"] == "training":
                    train_epoch(cache, train, model, optimizer, settings, state, run, writer, log, save, stopped)
                if stopped():
                    break
                if state["step"] == 0:
                    raise ValueError("TRAIN produced no supervised optimizer updates")
                log("validation_start", step=state["step"])
                validation = validate(model, val, settings, stopped)
                if validation is None:
                    break
                save_json(run / f"validation_epoch{state['epoch'] + 1}.json", validation)
                log("validation_complete", **validation)
                state["completed_epochs"] += 1
                if state["completed_epochs"] == settings["epochs"]:
                    save_json(run / "validation.json", validation)
                    state["phase"] = "memory_bank"
                else:
                    state.update(epoch=state["epoch"] + 1, phase="training",
                                 consumed_samples_in_epoch=0, order_identity=None)
                save()

            if state["phase"] == "memory_bank" and not stopped():
                log("memory_bank_start", train_samples=len(train))
                memory_samples = build_bank(model, train, settings, run / "codebook_memory.pt", stopped)
                if memory_samples is not None:
                    state["phase"] = "finished"
                    save(final=True)
                    log("complete", completed_epochs=state["completed_epochs"], step=state["step"],
                        memory_samples=memory_samples, active_codes=int(model.vq_vae.memory_indices.numel()))
                    return 0
            log("paused", phase=state["phase"], step=state["step"],
                consumed_samples=state["consumed_samples"], checkpoint=str(latest))
    return 0


def preflight(settings):
    model = build_model(settings)
    device = torch.device(settings["device"])
    optimizer = make_optimizer(model, settings)
    generator = np.random.default_rng(settings["seed"])
    rows = [dict(x=generator.standard_normal((1, 512), dtype=np.float32),
                 x_valid=np.ones((1, 512), dtype=np.bool_)) for _ in range(settings["micro_batch"])]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    measured = apply_update(model, optimizer, rows, settings)
    if not measured["optimizer_updated"]:
        raise RuntimeError("Synthetic preflight did not produce an optimizer update")
    emit("BASE_PREFLIGHT_OK", runtime=runtime_identity(), device=settings["device"],
         precision=settings["precision"], micro_batch=settings["micro_batch"],
         parameters=sum(param.numel() for param in model.parameters()),
         peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
         **{key: measured[key] for key in ("loss", "reconstruction_loss", "vq_loss", "moe_aux_loss")})
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--model-config", type=Path, default=CONFIG)
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--epochs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--effective-batch", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--precision", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--stop-after-updates", type=int)
    operation = parser.add_mutually_exclusive_group()
    operation.add_argument("--inspect", action="store_true")
    operation.add_argument("--resume", action="store_true")
    operation.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    if (min(args.effective_batch, args.micro_batch, args.checkpoint_every) < 1
            or args.workers < 0 or not 0 <= args.seed < 2**32):
        parser.error("Batch/checkpoint sizes must be positive; workers/seed must be nonnegative")
    if args.effective_batch % args.micro_batch:
        parser.error("effective-batch must be divisible by micro-batch")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("stop-after-updates must be positive")
    if args.cache is None and not args.preflight:
        parser.error("--cache is required")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    config = model_settings(args.model_config)
    device = torch.device(args.device)
    if not args.inspect and device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable in this Python runtime")
        torch.cuda.set_device(device)
    if not args.inspect and args.precision == "bfloat16" and (
            device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("BF16 requires a supported CUDA GPU; CPU fixtures use --precision float32")
    settings = dict(model=config, epochs=args.epochs, effective_batch=args.effective_batch,
                    micro_batch=args.micro_batch, workers=args.workers, seed=args.seed,
                    precision=args.precision, checkpoint_every=args.checkpoint_every, device=str(device),
                    optimizer="AdamW", learning_rate=INITIAL_LR, minimum_learning_rate=MINIMUM_LR,
                    weight_decay=.05, max_grad_norm=5.,
                    lr_schedule="cosine indexed by successful updates over the planned logical groups",
                    aux_accumulation="micro-local MoE balance; full-patch-count-weighted auxiliary means")
    if args.preflight:
        return preflight(settings)
    run = args.run.resolve()
    runs_root = HERE / "runs"
    if not run.is_relative_to(runs_root) or run == runs_root:
        parser.error("Run must be inside experiment/base/v1/runs/<run-name>")
    with connect_shared(CACHE_READER, args.cache) as cache:
        train, val = get_views(cache)
        if args.inspect:
            emit("CACHE_INSPECT_OK", cache=str(cache.root), cache_identity=cache.identity,
                 train_samples=len(train), val_samples=len(val), effective_batch=args.effective_batch,
                 logical_groups=math.ceil(len(train) / args.effective_batch) * args.epochs,
                 num_layers=config["transformer_config"]["num_layers"], d_model=config["d_model"],
                 use_vq=config["use_vq"], use_moe=config["use_moe"], epochs=args.epochs)
            return 0
        cache_root = cache.root.resolve()
        if run.is_relative_to(cache_root) or cache_root.is_relative_to(run):
            parser.error("Run directory must be separate from the shared cache")
        if args.resume and not (run / "checkpoint_latest.pt").is_file():
            parser.error("--resume requires checkpoint_latest.pt")
        if not args.resume:
            run.mkdir(parents=True)
        with run_lock(run):
            return train_locked(args, cache, train, val, run, settings)


if __name__ == "__main__":
    raise SystemExit(main())

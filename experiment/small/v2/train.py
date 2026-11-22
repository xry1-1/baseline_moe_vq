"""Train Small v2 with train-only periodic updates to independent codebooks."""
from __future__ import annotations

import argparse
from contextlib import contextmanager, nullcontext
import csv
from hashlib import sha256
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

HERE = Path(__file__).resolve().parent
V1 = HERE.parent / "v1"
SOURCE = V1 / "source"
CACHE_READER = V1 / "cache_reader"
FORMAT = "moment-small-v2-recast-v1"
INITIAL_RATE, MINIMUM_RATE = 1e-4, 1e-5
sys.path[:0] = [str(HERE), str(V1), str(SOURCE), str(HERE.parents[1])]

from small.v1.shared import connect_shared, make_loader
from small.v1.train import (
    CSV_FIELDS, atomic_save, capture_rng, model_settings, reconcile_loss_csv, restore_rng, run_lock,
)
from data import build_tasks
from task_vq import TaskVQ
from training_engine import evaluate_rows, perform_update, set_routes, summarize


def file_digest(path):
    return sha256(path.read_bytes()).hexdigest()


def code_identity():
    paths = list(HERE.glob("*.py"))
    paths += [V1 / name for name in ("engine.py", "shared.py", "train.py")]
    paths += list((SOURCE / "moment").rglob("*.py"))
    paths += list((CACHE_READER / "moment_base").rglob("*.py"))
    paths += list((CACHE_READER / "moment_base" / "configs").glob("*.json"))
    manifest = {path.relative_to(HERE.parent).as_posix(): file_digest(path) for path in paths}
    return sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def emit(kind, **fields):
    print(json.dumps(dict(event=kind, **fields), allow_nan=False), flush=True)


def save_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def build_model(settings):
    seed, device = settings["seed"], torch.device(settings["device"])
    torch.set_num_threads(4 if device.type == "cuda" else 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    from moment.models.moment import MOMENT

    model_source = Path(sys.modules[MOMENT.__module__].__file__).resolve()
    if not model_source.is_relative_to(SOURCE):
        raise ImportError(f"MOMENT source must be under {SOURCE}; got {model_source}")
    model = MOMENT(dict(settings["model"], device=str(device)))
    model.vq_vae = TaskVQ(model.vq_vae, settings["codebooks"], gamma=settings["gamma"],
                          reservoir_size=settings["reservoir_size"])
    return model.to(device)


@contextmanager
def stop_signals():
    previous = {}
    pending = [False]

    def stop(*_):
        pending[0] = True

    try:
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous[sig] = signal.signal(sig, stop)
        yield lambda: pending[0]
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def learning_rate(epoch, step_in_epoch, groups):
    if epoch > 0:
        return MINIMUM_RATE
    if groups == 1:
        return INITIAL_RATE
    return MINIMUM_RATE + (INITIAL_RATE - MINIMUM_RATE) * (
        1 + math.cos(math.pi * step_in_epoch / (groups - 1))) / 2


def validate(model, val, settings, stopped):
    model.eval()
    totals = {}
    config = settings["model"]
    for rows in make_loader(val, range(len(val)), settings["micro_batch"], 0, settings["seed"]):
        if stopped():
            return None
        result = evaluate_rows(model, rows, precision=settings["precision"], seed=settings["seed"],
                               mask_ratio=config["mask_ratio"])
        for key, value in result.items():
            totals[key] = totals.get(key, 0) + value
    if not totals.get("hidden_count") or totals["consumed_samples"] != len(val):
        raise RuntimeError("Validation must cover the fixed VAL view with observed hidden targets")
    return summarize(totals, config["vq_loss_coef"], config["moe_aux_loss_coef"])


def build_memory(model, train, settings, path, stopped):
    model.eval()
    quantizer = model.vq_vae
    quantizer.begin_memory_collection()
    count = 0
    autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                if settings["precision"] == "bfloat16" else nullcontext())
    reader = getattr(train, "without_targets", None)
    memory_view = reader() if reader is not None else train
    try:
        with torch.no_grad(), autocast:
            for rows in make_loader(memory_view, range(len(train)), settings["micro_batch"], 0, settings["seed"]):
                if stopped():
                    return None
                x = torch.from_numpy(np.stack([row["x"] for row in rows])).float().to(settings["device"])
                valid = torch.from_numpy(np.stack([row["x_valid"][0] for row in rows])).long().to(settings["device"])
                set_routes(model, rows, training=False)
                # The memory counts are emitted before T5, matching reconstruct's
                # no-random-mask path without running an unused encoder/head.
                normalized = model.normalizer(x=x, mask=valid, mode="norm")
                patches = model.tokenizer(x=torch.nan_to_num(normalized, nan=0, posinf=0, neginf=0))
                model._embed_patches(patches, mask=torch.ones_like(valid), input_mask=valid)
                count += len(rows)
    finally:
        quantizer.end_memory_collection()
    if count != len(train):
        raise RuntimeError("Codebook memory must cover the fixed TRAIN view")
    temporary = path.with_suffix(".tmp")
    quantizer.export_memory(temporary)
    os.replace(temporary, path)
    return count


def train_epoch(cache, train, model, optimizer, settings, state, run, writer, log, save, stopped):
    from moment_base.data.sampler import EpochOrder

    effective = settings["effective_batch"]
    groups = math.ceil(len(train) / effective)
    total_rows = len(train) * settings["epochs"]
    config = settings["model"]
    with EpochOrder(cache, "pretrain", state["epoch"], run / "orders", settings["seed"]) as order:
        expected = state["order_identity"]
        if expected is not None and expected != order.identity:
            raise ValueError("Saved epoch sample order differs")
        state["order_identity"] = order.identity
        loader = make_loader(train, order.iter_from(state["consumed_samples_in_epoch"]),
                             effective, settings["workers"], settings["seed"])
        for rows in loader:
            if stopped():
                save()
                return
            rate = learning_rate(state["epoch"], state["consumed_samples_in_epoch"] // effective, groups)
            for group in optimizer.param_groups:
                group["lr"] = rate
            started = time.perf_counter()
            measured = perform_update(model, optimizer, rows, micro_batch=settings["micro_batch"],
                precision=settings["precision"], clip=settings["max_grad_norm"], mask_ratio=config["mask_ratio"])
            if torch.device(settings["device"]).type == "cuda":
                torch.cuda.synchronize(settings["device"])
            seconds = time.perf_counter() - started
            state["consumed_samples_in_epoch"] += len(rows)
            state["consumed_samples"] += len(rows)
            at_epoch_end = state["consumed_samples_in_epoch"] == len(train)
            if at_epoch_end:
                state["phase"] = "validating"
            updated = measured["optimizer_updated"]
            refreshed = None
            if updated:
                state["step"] += 1
                step = state["step"]
                fields = dict(measured, step=step, consumed_samples=state["consumed_samples"],
                              learning_rate=rate, seconds=seconds)
                writer.writerow(fields)
                log("update", console=step % settings["print_every"] == 0 or at_epoch_end,
                    epoch_percent=100. * state["consumed_samples_in_epoch"] / len(train),
                    total_percent=100. * state["consumed_samples"] / total_rows, **fields)
                if step % settings["refresh_every"] == 0:
                    before_refresh = time.perf_counter()
                    summary = model.vq_vae.refresh()
                    refreshed = dict(step=step, epoch=state["epoch"] + 1, banks=summary,
                                     seconds=time.perf_counter() - before_refresh)
                    state["last_refresh_step"] = step
                    state["refresh_history"].append(refreshed)
            else:
                log("skip_no_hidden_targets", console=False, consumed_samples=state["consumed_samples"])
            due = updated and state["step"] % settings["checkpoint_every"] == 0
            if refreshed is not None or due or at_epoch_end or stopped():
                save()
            if refreshed is not None:
                save_json(run / "codebook_updates.json", state["refresh_history"])
                active = [bank for bank in refreshed["banks"].values() if bank["updated_codes"]]
                log("codebook_refresh", step=refreshed["step"], seconds=refreshed["seconds"],
                    updated_banks=len(active), updated_codes=sum(bank["updated_codes"] for bank in active))
            if stopped():
                return
    if state["phase"] != "validating":
        raise RuntimeError("Loader ended before the epoch consumed full TRAIN")


def train_locked(args, cache, train, val, settings, run):
    import transformers

    model_config = args.model_config
    binding = dict(cache=cache.identity, train_view=train.identity, val_view=val.identity,
        train_samples=len(train), val_samples=len(val), code_sha256=code_identity(),
        model_config_sha256=file_digest(model_config),
        runtime=dict(torch=str(torch.__version__), numpy=np.__version__, transformers=transformers.__version__))
    latest = run / "checkpoint_latest.pt"
    saved = torch.load(latest, map_location="cpu", weights_only=False, mmap=True) if args.resume else None
    if saved is not None and (saved.get("format") != FORMAT or saved.get("binding") != binding
                              or saved.get("settings") != settings):
        raise ValueError("Saved v2 source, cache, trainer, model settings or runtime differ")
    state = dict(step=0, epoch=0, consumed_samples=0, consumed_samples_in_epoch=0,
                 completed_epochs=0, phase="training", order_identity=None,
                 last_refresh_step=0, refresh_history=[])
    if saved is not None:
        state = saved["state"]
        expected_step = state["step"] // settings["refresh_every"] * settings["refresh_every"]
        if state["last_refresh_step"] != expected_step:
            raise ValueError("Saved codebook refresh and optimizer step disagree")
        save_json(run / "codebook_updates.json", state["refresh_history"])
        if state["phase"] == "finished":
            for name in ("checkpoint_final.pt", "validation.json", "codebook_memory.pt"):
                if not (run / name).is_file():
                    raise FileNotFoundError(f"Finished run is missing {name}")
            emit("already_finished", step=state["step"], completed_epochs=state["completed_epochs"])
            return 0
    with stop_signals() as interrupted:
        model = build_model(settings)
        optimizer = torch.optim.AdamW(model.parameters(), lr=INITIAL_RATE, weight_decay=.05)
        if saved is not None:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            restore_rng(saved["rng"])
            del saved
            reconcile_loss_csv(run / "loss.csv", state["step"])
        save_json(run / "config.resolved.json", dict(settings=settings, binding=binding,
                  cache_root=str(cache.root.resolve())))
        save_json(run / "codebook_registry.json", settings["codebooks"])
        save_json(run / "codebook_updates.json", state["refresh_history"])
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log_file, \
                (run / "loss.csv").open("a", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if csv_file.tell() == 0:
                writer.writeheader()

            def log(kind, console=True, **fields):
                fields = dict(epoch=state["epoch"] + 1, **fields)
                log_file.write(json.dumps(dict(event=kind, **fields), allow_nan=False) + "\n")
                log_file.flush()
                if console:
                    emit(kind, **fields)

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
                completed_epochs=state["completed_epochs"], train_samples=len(train), val_samples=len(val),
                epochs=settings["epochs"], refresh_every=settings["refresh_every"],
                codebooks=len(settings["codebooks"]), parameters=sum(p.numel() for p in model.parameters()))
            if not args.resume:
                save()
            while state["completed_epochs"] < settings["epochs"] and not stopped():
                if state["phase"] == "training":
                    train_epoch(cache, train, model, optimizer, settings, state, run, writer, log, save, stopped)
                if stopped():
                    break
                if not state["step"]:
                    raise ValueError("TRAIN produced no optimizer updates")
                log("validation_start", step=state["step"])
                validation = validate(model, val, settings, stopped)
                if validation is None:
                    break
                validation.update(epoch=state["epoch"] + 1, step=state["step"])
                save_json(run / f"validation_epoch{state['epoch'] + 1}.json", validation)
                log("validation_complete", **{key: value for key, value in validation.items() if key != "epoch"})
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
                memory_samples = build_memory(model, train, settings, run / "codebook_memory.pt", stopped)
                if memory_samples is not None:
                    state["phase"] = "finished"
                    save(final=True)
                    log("complete", step=state["step"], completed_epochs=state["completed_epochs"],
                        last_refresh_step=state["last_refresh_step"], memory_samples=memory_samples,
                        checkpoint=str(run / "checkpoint_final.pt"))
                    return 0
            log("paused", step=state["step"], phase=state["phase"], checkpoint=str(latest))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--expected-cache")
    parser.add_argument("--run", type=Path, default=HERE / "runs" / "vq-small-v2-01")
    parser.add_argument("--model-config", type=Path, default=V1 / "configs" / "model_small.json")
    parser.add_argument("--epochs", type=int, choices=(1, 2), default=2)
    parser.add_argument("--effective-batch", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--refresh-every", type=int, default=5000)
    parser.add_argument("--print-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--reservoir-size", type=int, default=2048)
    parser.add_argument("--gamma", type=float, default=.1)
    parser.add_argument("--stop-after-updates", type=int)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--inspect", action="store_true")
    actions.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if min(args.micro_batch, args.effective_batch, args.refresh_every, args.print_every,
           args.checkpoint_every, args.reservoir_size) < 1 or args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Batch sizes and intervals must be positive; workers and seed must be nonnegative")
    if args.effective_batch % args.micro_batch:
        parser.error("effective-batch must be divisible by micro-batch")
    if not math.isfinite(args.gamma) or not 0 < args.gamma <= 1:
        parser.error("--gamma must be finite and in (0, 1]")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("--stop-after-updates must be positive")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    model = model_settings(args.model_config)
    device = torch.device(args.device)
    if not args.inspect and device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        torch.cuda.set_device(device)
    if not args.inspect and args.precision == "bfloat16" and (
            device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("BF16 requires supported CUDA; CPU tests use --precision float32")
    run = args.run.resolve()
    if not run.is_relative_to(HERE / "runs") or run == HERE / "runs":
        parser.error("Run must be inside experiment/small/v2/runs/<run-name>")
    if run.is_relative_to(args.cache.resolve()) or args.cache.resolve().is_relative_to(run):
        parser.error("Run must be separate from the shared cache")
    with connect_shared(CACHE_READER, args.cache) as cache:
        if args.expected_cache is not None and args.expected_cache != cache.identity:
            parser.error(f"Expected cache {args.expected_cache}; found {cache.identity}")
        specs, train, val = build_tasks(cache)
        if args.inspect:
            emit("SMALL_V2_INSPECT_OK", cache_identity=cache.identity, train_samples=len(train), val_samples=len(val),
                epochs=args.epochs, d_model=model["d_model"], refresh_every=args.refresh_every,
                effective_batch=args.effective_batch, micro_batch=args.micro_batch, codebooks=specs,
                codebook_count=len(specs), allocated_codewords=sum(spec["size"] for spec in specs.values()),
                max_codebook_size=max(spec["size"] for spec in specs.values()))
            return 0
        settings = dict(model=model, codebooks=specs, epochs=args.epochs, effective_batch=args.effective_batch,
            micro_batch=args.micro_batch, workers=args.workers, precision=args.precision, device=str(device),
            seed=args.seed, refresh_every=args.refresh_every, print_every=args.print_every,
            checkpoint_every=args.checkpoint_every, gamma=args.gamma, reservoir_size=args.reservoir_size,
            optimizer="AdamW", max_grad_norm=5.)
        if args.resume and not (run / "checkpoint_latest.pt").is_file():
            parser.error("--resume requires checkpoint_latest.pt")
        if not args.resume:
            run.mkdir(parents=True)
        with run_lock(run):
            return train_locked(args, cache, train, val, settings, run)


if __name__ == "__main__":
    raise SystemExit(main())

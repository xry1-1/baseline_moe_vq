"""Train a Small v2 variant through a resumable epoch boundary."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SMALL = HERE.parent
sys.path.insert(0, str(SMALL.parent))
from small.v2 import train as v2


FORMAT = "moment-small-v2-variant-v1"
EPOCHS = 2


def code_identity(variant):
    sources = [Path(__file__)]
    if variant == "ema":
        sources += sorted(HERE.glob("ema_*.py"))
    manifest = {source.name: v2.file_digest(source) for source in sources}
    manifest["v2"] = v2.code_identity()
    return sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def build_model(settings):
    if settings["variant"] == "hf":
        return v2.build_model(settings)
    from ema_task_vq import EMATaskVQ
    from moment.models.moment import MOMENT

    seed = settings["seed"]
    device = torch.device(settings["device"])
    torch.set_num_threads(4 if device.type == "cuda" else 1)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    model_source = Path(sys.modules[MOMENT.__module__].__file__).resolve()
    if not model_source.is_relative_to(v2.SOURCE):
        raise ImportError(f"MOMENT source must be under {v2.SOURCE}; got {model_source}")
    model = MOMENT(dict(settings["model"], device=str(device)))
    model.vq_vae = EMATaskVQ(model.vq_vae, settings["codebooks"], decay=settings["ema_decay"])
    return model.to(device)


def console_progress(variant, epoch, fields):
    progress = fields["epoch_percent"]
    filled = int(progress * 20 / 100)
    bar = "#" * filled + "-" * (20 - filled)
    print(f"v2-{variant} Epoch {epoch} [{bar}] {progress:6.2f}%  "
          f"step={fields['step']}  loss={fields['loss']:.6f}  "
          f"recon={fields['reconstruction_loss']:.6f}  vq={fields['vq_loss']:.6f}  "
          f"moe={fields['moe_aux_loss']:.6f}  step_time={fields['seconds']:.3f}s  "
          f"time={fields['timestamp_utc']}", flush=True)


def train_epoch(cache, train, model, optimizer, settings, state, run, writer, log, save, stopped):
    from moment_base.data.sampler import EpochOrder

    effective = settings["effective_batch"]
    groups = math.ceil(len(train) / effective)
    model_config = settings["model"]
    variant = settings["variant"]
    on_hit = settings["ema_update_on_hit"]
    with EpochOrder(cache, "pretrain", state["epoch"], run / "orders", settings["seed"]) as order:
        if state["order_identity"] not in (None, order.identity):
            raise ValueError("Saved epoch sample order differs")
        state["order_identity"] = order.identity
        loader = v2.make_loader(train, order.iter_from(state["consumed_samples_in_epoch"]),
                                effective, settings["workers"], settings["seed"])
        for rows in loader:
            if stopped():
                save()
                return
            rate = v2.learning_rate(state["epoch"], state["consumed_samples_in_epoch"] // effective, groups)
            for group in optimizer.param_groups:
                group["lr"] = rate
            started = time.perf_counter()
            measured = v2.perform_update(model, optimizer, rows, micro_batch=settings["micro_batch"],
                                         precision=settings["precision"], clip=settings["max_grad_norm"],
                                         mask_ratio=model_config["mask_ratio"])
            state["consumed_samples_in_epoch"] += len(rows)
            state["consumed_samples"] += len(rows)
            at_epoch_end = state["consumed_samples_in_epoch"] == len(train)
            if at_epoch_end:
                state["phase"] = "validating"
            updated = measured["optimizer_updated"]
            refresh_record = None
            if updated:
                state["step"] += 1
                step = state["step"]
                print_progress = step == 1 or step % settings["print_every"] == 0 or at_epoch_end
                if step % settings["refresh_every"] == 0:
                    bank_stats = model.vq_vae.refresh()
                    state["last_refresh_step"] = step
                    if not on_hit or print_progress:
                        active = {key: stat for key, stat in bank_stats.items() if stat["updated_codes"]}
                        refresh_record = dict(step=step, epoch=state["epoch"] + 1,
                                              updated_banks=len(active),
                                              updated_codes=sum(stat["updated_codes"] for stat in active.values()))
                        if not on_hit:
                            refresh_record["banks"] = active
                        state["refresh_history"].append(refresh_record)
                if torch.device(settings["device"]).type == "cuda":
                    torch.cuda.synchronize(settings["device"])
                fields = dict(measured, step=step, consumed_samples=state["consumed_samples"], learning_rate=rate,
                              seconds=time.perf_counter() - started)
                writer.writerow(fields)
                fields.update(epoch_percent=100. * state["consumed_samples_in_epoch"] / len(train),
                              timestamp_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"))
                log("update", console=False, **fields)
                if print_progress:
                    console_progress(variant, state["epoch"] + 1, fields)
            else:
                log("skip_no_hidden_targets", console=False, consumed_samples=state["consumed_samples"])
            due = updated and state["step"] % settings["checkpoint_every"] == 0
            if due or at_epoch_end or stopped() or (refresh_record and not on_hit):
                save()
            if refresh_record:
                if not on_hit or due or at_epoch_end:
                    v2.save_json(run / "codebook_updates.json", state["refresh_history"])
                log("codebook_refresh", console=False, **{k: v for k, v in refresh_record.items() if k != "epoch"})
            if stopped():
                return
    if state["phase"] != "validating":
        raise RuntimeError("Loader ended before the epoch consumed full TRAIN")


def train_run(args, settings, cache, train, val, run):
    import transformers

    binding = dict(cache=cache.identity, train_view=train.identity, val_view=val.identity,
                   train_samples=len(train), val_samples=len(val), code_sha256=code_identity(args.variant),
                   model_config_sha256=v2.file_digest(args.model_config),
                   runtime=dict(torch=str(torch.__version__), numpy=np.__version__,
                                transformers=transformers.__version__))
    latest = run / "checkpoint_latest.pt"
    epoch1 = run / "checkpoint_epoch1.pt"
    saved = torch.load(latest, map_location="cpu", weights_only=False, mmap=True) if args.resume else None
    if saved is not None and (saved.get("format") != FORMAT or saved.get("binding") != binding
                              or saved.get("settings") != settings):
        raise ValueError("Saved variant, cache, training settings, source or runtime differ")
    state = dict(step=0, epoch=0, consumed_samples=0, consumed_samples_in_epoch=0,
                 completed_epochs=0, phase="training", order_identity=None,
                 last_refresh_step=0, refresh_history=[])
    if saved is not None:
        state = saved["state"]
        interval = settings["refresh_every"]
        if state["last_refresh_step"] != state["step"] // interval * interval:
            raise ValueError("Saved codebook update and optimizer step disagree")
        if state["completed_epochs"] >= 1 and not (epoch1.is_file() and (run / "validation_epoch1.json").is_file()):
            raise FileNotFoundError("The run has no complete Epoch 1 checkpoint and validation")
        if args.through_epoch == 2 and state["completed_epochs"] == 0:
            raise ValueError("Epoch 2 requires a completed Epoch 1. Resume Epoch 1 first.")
        if args.through_epoch == 1 and state["completed_epochs"] >= 1:
            v2.emit("epoch1_already_complete", variant=args.variant, checkpoint=str(epoch1))
            return 0
        if state["phase"] == "finished":
            for name in ("checkpoint_final.pt", "validation_epoch2.json", "codebook_memory.pt"):
                if not (run / name).is_file():
                    raise FileNotFoundError(f"Finished run is missing {name}")
            v2.emit("already_finished", variant=args.variant, step=state["step"], completed_epochs=EPOCHS)
            return 0

    with v2.stop_signals() as interrupted:
        model = build_model(settings)
        optimizer = torch.optim.AdamW(model.parameters(), lr=v2.INITIAL_RATE, weight_decay=.05)
        if saved is not None:
            model.load_state_dict(saved["model"])
            optimizer.load_state_dict(saved["optimizer"])
            v2.restore_rng(saved["rng"])
            del saved
            v2.reconcile_loss_csv(run / "loss.csv", state["step"])
        v2.save_json(run / "config.resolved.json", dict(settings=settings, binding=binding,
                     cache_root=str(cache.root.resolve())))
        v2.save_json(run / "codebook_registry.json", settings["codebooks"])
        v2.save_json(run / "codebook_updates.json", state["refresh_history"])
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log_file, \
                (run / "loss.csv").open("a", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=v2.CSV_FIELDS, extrasaction="ignore")
            if csv_file.tell() == 0:
                writer.writeheader()

            def log(kind, console=True, **fields):
                fields = dict(epoch=state["epoch"] + 1, variant=args.variant, **fields)
                log_file.write(json.dumps(dict(event=kind, **fields), allow_nan=False) + "\n")
                log_file.flush()
                if console:
                    v2.emit(kind, **fields)

            def save(snapshot=None):
                csv_file.flush()
                os.fsync(csv_file.fileno())
                payload = dict(format=FORMAT, binding=binding, settings=settings, state=state,
                               model=model.state_dict(), optimizer=optimizer.state_dict(), rng=v2.capture_rng())
                if snapshot is not None:
                    v2.atomic_save(payload, snapshot)
                v2.atomic_save(payload, latest)

            def stopped():
                return interrupted() or (args.stop_after_updates is not None
                                         and state["step"] >= args.stop_after_updates)

            if state["phase"] == "epoch1_complete":
                state.update(epoch=1, phase="training", consumed_samples_in_epoch=0, order_identity=None)
            log("resume" if args.resume else "start", step=state["step"], phase=state["phase"],
                through_epoch=args.through_epoch, completed_epochs=state["completed_epochs"],
                train_samples=len(train), val_samples=len(val), refresh_every=settings["refresh_every"],
                ema_update_on_hit=settings["ema_update_on_hit"], ema_decay=settings["ema_decay"])
            if not args.resume:
                save()
            if state["phase"] == "training" and not stopped():
                train_epoch(cache, train, model, optimizer, settings, state, run, writer, log, save, stopped)
            if state["phase"] == "validating" and not stopped():
                if not state["step"]:
                    raise ValueError("TRAIN produced no optimizer updates")
                log("validation_start", step=state["step"])
                validation = v2.validate(model, val, settings, stopped)
                if validation is not None:
                    epoch = state["epoch"] + 1
                    validation.update(epoch=epoch, step=state["step"])
                    v2.save_json(run / f"validation_epoch{epoch}.json", validation)
                    log("validation_complete", **{key: value for key, value in validation.items() if key != "epoch"})
                    state["completed_epochs"] = epoch
                    v2.save_json(run / "codebook_updates.json", state["refresh_history"])
                    if epoch == 1:
                        state["phase"] = "epoch1_complete"
                        save(epoch1)
                        log("epoch1_complete", step=state["step"], completed_epochs=1, checkpoint=str(epoch1))
                        return 0
                    v2.save_json(run / "validation.json", validation)
                    state["phase"] = "memory_bank"
                    save()
            if state["phase"] == "memory_bank" and not stopped():
                log("memory_bank_start", train_samples=len(train))
                memory_samples = v2.build_memory(model, train, settings, run / "codebook_memory.pt", stopped)
                if memory_samples is not None:
                    state["phase"] = "finished"
                    final = run / "checkpoint_final.pt"
                    save(final)
                    log("complete", step=state["step"], completed_epochs=EPOCHS,
                        memory_samples=memory_samples, checkpoint=str(final))
                    return 0
            log("paused", step=state["step"], phase=state["phase"], checkpoint=str(latest))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--variant", choices=("hf", "ema"), required=True)
    parser.add_argument("--through-epoch", type=int, choices=(1, 2), default=1)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--expected-cache")
    parser.add_argument("--run", type=Path)
    parser.add_argument("--model-config", type=Path, default=v2.V1 / "configs/model_small.json")
    parser.add_argument("--effective-batch", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--print-every", type=int, default=1000)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--reservoir-size", type=int, default=2048)
    parser.add_argument("--gamma", type=float, default=.1)
    parser.add_argument("--ema-update-on-hit", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--ema-decay", type=float)
    parser.add_argument("--stop-after-updates", type=int)
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument("--inspect", action="store_true")
    actions.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.through_epoch == 2 and not (args.resume or args.inspect):
        parser.error("Epoch 2 requires --resume with the completed Epoch 1 run")
    if min(args.micro_batch, args.effective_batch, args.print_every,
           args.checkpoint_every, args.reservoir_size) < 1 or args.workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Batch sizes and intervals must be positive; workers and seed must be nonnegative")
    if args.effective_batch % args.micro_batch:
        parser.error("effective-batch must be divisible by micro-batch")
    if not math.isfinite(args.gamma) or not 0 < args.gamma <= 1:
        parser.error("--gamma must be finite and in (0, 1]")
    if args.stop_after_updates is not None and args.stop_after_updates < 1:
        parser.error("--stop-after-updates must be positive")
    if args.variant == "hf" and (args.ema_update_on_hit is not None or args.ema_decay is not None):
        parser.error("EMA flags require --variant ema")
    ema = args.variant == "ema"
    on_hit = ema and args.ema_update_on_hit is not False
    decay = (0.99 if args.ema_decay is None else args.ema_decay) if ema else None
    if ema and not (math.isfinite(decay) and 0 < decay < 1):
        parser.error("--ema-decay must be finite and in (0, 1)")
    refresh_every = (1 if on_hit else 5000) if ema else 100
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    model = v2.model_settings(args.model_config)
    device = torch.device(args.device)
    if not args.inspect and device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA is unavailable")
        torch.cuda.set_device(device)
    if not args.inspect and args.precision == "bfloat16" and (
            device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        parser.error("BF16 requires supported CUDA; CPU tests use --precision float32")
    root = SMALL / f"v2-{args.variant}" / "runs"
    run = (args.run or (root / f"vq-small-v2-{args.variant}-01")).resolve()
    if not run.is_relative_to(root) or run == root:
        parser.error(f"Run must be beneath {root}")
    cache_path = args.cache.resolve()
    if run.is_relative_to(cache_path) or cache_path.is_relative_to(run):
        parser.error("Run must be separate from the shared cache")
    with v2.connect_shared(v2.CACHE_READER, args.cache) as cache:
        if args.expected_cache is not None and args.expected_cache != cache.identity:
            parser.error(f"Expected cache {args.expected_cache}; found {cache.identity}")
        specs, train, val = v2.build_tasks(cache)
        settings = dict(variant=args.variant, model=model, codebooks=specs, epochs=EPOCHS,
                        effective_batch=args.effective_batch, micro_batch=args.micro_batch,
                        workers=args.workers, precision=args.precision, device=str(device), seed=args.seed,
                        refresh_every=refresh_every, print_every=args.print_every,
                        checkpoint_every=args.checkpoint_every, ema_update_on_hit=on_hit, ema_decay=decay,
                        gamma=args.gamma, reservoir_size=args.reservoir_size, optimizer="AdamW", max_grad_norm=5.)
        if args.inspect:
            v2.emit("SMALL_V2_VARIANT_INSPECT_OK", variant=args.variant, through_epoch=args.through_epoch,
                    epochs=EPOCHS, train_samples=len(train), val_samples=len(val), cache_identity=cache.identity,
                    refresh_every=refresh_every, ema_update_on_hit=on_hit, ema_decay=decay, codebook_count=len(specs))
            return 0
        if args.resume and not (run / "checkpoint_latest.pt").is_file():
            parser.error("--resume requires checkpoint_latest.pt")
        if not args.resume:
            run.mkdir(parents=True)
        with v2.run_lock(run):
            training_view = train.without_targets() if ema else train
            return train_run(args, settings, cache, training_view, val, run)


if __name__ == "__main__":
    raise SystemExit(main())

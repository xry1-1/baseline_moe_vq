"""Two-epoch Main Small with the original V2 task-VQ, MoE and online EMA."""
from argparse import ArgumentParser
import csv
from datetime import datetime, timedelta, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import time

import numpy as np
import torch

from engine import LOSSES, SUM_FIELDS, cosine_lr, run_batch, refresh_codebooks, summarize
from model import build_model, file_sha256, weights_digest


EXP = Path(__file__).resolve().parent
CONFIG = EXP / "configs/pretrain.json"
CSV_FIELDS = (
    "step", "batch", "epoch", "epoch_batch", "time_utc", "consumed_samples",
    "batch_rows", "active_rows", "no_context_rows", "no_target_rows", "hidden_count",
    *LOSSES, "gradient_norm", "learning_rate", "step_seconds", "valid_patch_count",
    "visible_patch_count", "optimizer_step_applied", "ema_updated_codes", "ema_updated_banks",
    "ema_hit_count", "last_refresh_step",
)
TB_FIELDS = (*LOSSES, "learning_rate", "step_seconds", "gradient_norm",
             "active_rows", "hidden_count", "consumed_samples", "ema_updated_codes", "ema_hit_count")


def seed_everything(seed, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        with torch.cuda.device(device):
            torch.cuda.manual_seed(seed)


def random_state(device):
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_random(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state(state["cuda"], device)


def _atomic_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _atomic_save(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    with temporary.open("r+b") as stream:
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _copy_checkpoint(source, destination):
    temporary = destination.with_suffix(".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def _versions():
    return {name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "transformers", "tensorboard")}


def _validate_runtime(args):
    device = torch.device(args.device)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Use a CUDA or CPU device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in the selected Python environment")
    if args.precision == "bfloat16":
        if device.type != "cuda":
            raise ValueError("Paper BF16 training requires a BF16-capable CUDA GPU")
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported():
                raise ValueError("Paper BF16 training requires a BF16-capable CUDA GPU")
    return device


def _add_train_scalars(writer, row):
    if row and row["optimizer_step_applied"]:
        for key in TB_FIELDS:
            writer.add_scalar("train/" + key, row[key], row["step"])


def _add_val_scalars(writer, result):
    for name in LOSSES:
        writer.add_scalar("validation/"+name, result[name], result["step"])
        writer.add_scalar("epoch/train_"+name, result["train_"+name], result["step"])
    writer.add_scalar("validation/active_rows", result["active_rows"], result["step"])


def validate(model, dataset, args, device):
    """Full fixed-order VAL with fixed masks, isolated from all training RNG."""
    from data import make_val_loader

    saved = random_state(device)
    was_training = model.training
    counts = dict(seen_rows=0, active_rows=0, no_context_rows=0, no_target_rows=0)
    sums = dict.fromkeys(SUM_FIELDS, 0.)
    try:
        seed_everything(args.seed, device)
        model.eval()
        loader = make_val_loader(dataset, args.val_batch, args.workers)
        with torch.no_grad():
            for batch, rows in enumerate(loader, 1):
                result = run_batch(model, rows, micro_batch=args.micro_batch,
                                   device=device, precision=args.precision, seed=args.seed)
                counts["seen_rows"] += len(rows)
                for key in ("active_rows", "no_context_rows", "no_target_rows"):
                    counts[key] += result[key]
                for key in SUM_FIELDS:
                    sums[key] += result["sums"][key]
                if batch == 1 or batch % args.print_every == 0:
                    print(f"VAL {counts['seen_rows']:,}/{len(dataset):,} rows", flush=True)
        if counts["seen_rows"] != len(dataset) or not sums["hidden_count"]:
            raise ValueError("Full VAL must contain usable masked targets and cover every row")
        return dict(counts, **summarize(sums), visible_patch_count=sums["visible_patch_count"],
                    valid_patch_count=sums["valid_patch_count"], squared_error_sum=sums["squared_sum"])
    finally:
        model.train(was_training)
        restore_random(saved, device)


def fit(model, source, train_data, val_data, data_identity, args):
    """Finite training with atomic checkpoints and rollback of uncommitted logs."""
    from data import SAMPLING_POLICY, make_train_loader
    from moment_base.data.storage import exclusive_lock
    from torch.utils.tensorboard import SummaryWriter

    device = _validate_runtime(args)
    if min(args.effective_batch, args.micro_batch, args.epochs, args.val_batch,
           args.print_every, args.save_every) < 1 or args.workers < 0:
        raise ValueError("Invalid batch, epoch or record interval")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.run_name):
        raise ValueError("RUN_NAME must be a single directory name")
    root = Path(args.experiment_root)
    records = root / "records" / args.run_name
    checkpoints = root / "checkpoints" / args.run_name
    tb_dir = root / "tensorboard" / args.run_name
    for path in (records, checkpoints):
        path.mkdir(parents=True, exist_ok=True)
    latest = checkpoints / "checkpoint_latest.pt"
    paths = (records / "loss.csv", records / "metrics.jsonl", records / "validation.jsonl",
             records / "codebook_updates.jsonl")
    rows = len(train_data)
    batches_per_epoch = math.ceil(rows / args.effective_batch)
    total_batches = args.epochs * batches_per_epoch
    code_paths = (list(EXP.glob("*.py")) + list((EXP / "vendor/cache").rglob("*.py"))
                  + list((EXP / "compat").glob("*.py")))
    binding = dict(
        schema="small-v2-ema-main-v1", model_source=source, data=data_identity,
        paper_configuration=json.loads(CONFIG.read_text(encoding="utf-8")),
        versions=_versions(), seed=args.seed, epochs=args.epochs, train_rows=rows,
        val_rows=len(val_data), batches_per_epoch=batches_per_epoch,
        total_batches=total_batches, effective_batch=args.effective_batch,
        micro_batch=args.micro_batch, val_batch=args.val_batch, precision=args.precision,
        ema_update_on_hit=args.ema_update_on_hit, ema_decay=args.ema_decay,
        refresh_every=1 if args.ema_update_on_hit else 5000,
        device_type=device.type, sampling_policy=SAMPLING_POLICY,
        initial_weights_sha256=weights_digest(model),
        paper_config_sha256=file_sha256(CONFIG),
        experiment_source_files={p.relative_to(EXP).as_posix(): file_sha256(p) for p in sorted(code_paths)},
    )
    binding = json.loads(json.dumps(binding))
    model = model.to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(.9, .999), eps=1e-8, weight_decay=.05)
    state = dict(step=0, batch=0, consumed_samples=0, validated_epochs=0,
                 best_validation_loss=None, validation_history=[], last_optimizer_row=None,
                 epoch_sums=dict.fromkeys(SUM_FIELDS, 0.), last_refresh_step=0,
                 epoch_active_rows=0, epoch_no_context_rows=0, epoch_no_target_rows=0)
    binding_path = records / "training_binding.json"
    recovery = None
    with exclusive_lock(records / ".run.lock"):
        if args.resume:
            recovery = torch.load(latest, map_location="cpu", weights_only=False)
            if recovery["binding"] != binding:
                raise ValueError("Model, source, data, software or training settings changed; refusing incompatible resume")
            if json.loads(binding_path.read_text(encoding="utf-8")) != binding:
                raise ValueError("The training binding record differs from the checkpoint")
            state.update(recovery["state"])
            if state["last_refresh_step"] != state["step"] // binding["refresh_every"] * binding["refresh_every"]:
                raise ValueError("Saved EMA refresh and optimizer step disagree")
            if not (0 <= state["validated_epochs"] <= args.epochs
                    and state["validated_epochs"] * rows <= state["consumed_samples"] <= args.epochs * rows):
                raise ValueError("Checkpoint has an invalid finite-epoch cursor")
            model.load_state_dict(recovery["model"], strict=True)
            optimizer.load_state_dict(recovery["optimizer"])
            offsets = recovery["log_offsets"]
            for path, offset in zip(paths, offsets):
                if not path.is_file() or path.stat().st_size < offset:
                    raise ValueError(f"Training record is shorter than its committed checkpoint: {path}")
            for path, offset in zip(paths, offsets):
                with path.open("r+b") as stream:
                    stream.truncate(offset)
        elif binding_path.exists() or latest.exists() or any(p.exists() for p in paths):
            raise FileExistsError(f"Run already exists at {records}; use resume or a new RUN_NAME")
        else:
            _atomic_json(binding_path, binding)
        _atomic_json(records / "codebook_registry.json", data_identity["codebooks"])
        # Re-emit the last committed step after purge: a crash may have emitted
        # uncommitted validation at that same step immediately after a checkpoint.
        purge = state["step"] if recovery is not None else None
        with paths[0].open("a", newline="", encoding="utf-8") as csv_file, \
                paths[1].open("a", encoding="utf-8") as json_file, \
                paths[2].open("a", encoding="utf-8") as val_file, \
                paths[3].open("a", encoding="utf-8") as ema_file, \
                SummaryWriter(str(tb_dir), purge_step=purge, flush_secs=15) as tb:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            if recovery is None:
                writer.writeheader()
            else:
                _add_train_scalars(tb, state["last_optimizer_row"])
                for result in state["validation_history"]:
                    if result["step"] >= purge:
                        _add_val_scalars(tb, result)
                restore_random(recovery["rng"], device)
                del recovery
            def checkpoint(epoch_path=None, best_payload=None):
                offsets = []
                for stream in (csv_file, json_file, val_file, ema_file):
                    stream.flush()
                    os.fsync(stream.fileno())
                    offsets.append(os.fstat(stream.fileno()).st_size)
                tb.flush()
                payload = dict(binding=binding, state=state.copy(), rng=random_state(device),
                               model=model.state_dict(), optimizer=optimizer.state_dict(), log_offsets=offsets)
                # Commit latest last. On failure, resume the prior safe point
                # and recompute VAL, rather than lose an epoch/best artifact.
                if epoch_path is not None:
                    _atomic_save(epoch_path, payload)
                if best_payload is not None:
                    _atomic_save(checkpoints / "checkpoint_best.pt", best_payload)
                _atomic_save(latest, payload)
                return payload
            payload = checkpoint()
            print(json.dumps(dict(event="start", source=source, run_name=args.run_name,
                                  step=state["step"], consumed_samples=state["consumed_samples"],
                                  train_rows=rows, val_rows=len(val_data), total_batches=total_batches,
                                  initial_lr=1e-4, final_lr=1e-5)), flush=True)
            session_time, session_batch = time.perf_counter(), state["batch"]
            while state["validated_epochs"] < args.epochs:
                epoch = state["validated_epochs"] + 1
                end = epoch * rows
                if state["consumed_samples"] < end:
                    loader = make_train_loader(
                        train_data, args.effective_batch, args.seed, state["consumed_samples"],
                        epoch, args.workers, records / "orders")
                    since = time.perf_counter()
                    for rows_in_batch in loader:
                        batch = state["batch"] + 1
                        lr = cosine_lr(batch, total_batches)
                        for group in optimizer.param_groups:
                            group["lr"] = lr
                        result = run_batch(model, rows_in_batch, micro_batch=args.micro_batch,
                                           device=device, precision=args.precision, optimizer=optimizer)
                        state["batch"] = batch
                        state["step"] += int(result["optimizer_step_applied"])
                        state["consumed_samples"] += len(rows_in_batch)
                        for key in SUM_FIELDS:
                            state["epoch_sums"][key] += result["sums"][key]
                        for key in ("active_rows", "no_context_rows", "no_target_rows"):
                            state["epoch_" + key] += result[key]
                        refresh = (refresh_codebooks(model, state["step"], args.ema_update_on_hit)
                                   if result["optimizer_step_applied"] else None)
                        if refresh is not None:
                            state["last_refresh_step"] = state["step"]
                            ema_file.write(json.dumps(dict(epoch=epoch, **refresh), allow_nan=False)+"\n")
                            ema_file.flush()
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        seconds = time.perf_counter() - since
                        timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
                        row = dict(step=state["step"], batch=batch, epoch=epoch,
                                   epoch_batch=batch - (epoch - 1) * batches_per_epoch,
                                   time_utc=timestamp, consumed_samples=state["consumed_samples"],
                                   batch_rows=len(rows_in_batch), learning_rate=lr, step_seconds=seconds,
                                   ema_updated_codes=refresh["updated_codes"] if refresh else 0,
                                   ema_updated_banks=refresh["updated_banks"] if refresh else 0,
                                   ema_hit_count=refresh["sample_count"] if refresh else 0,
                                   last_refresh_step=state["last_refresh_step"],
                                   **{k: result[k] for k in (*LOSSES, "gradient_norm", "active_rows",
                                       "no_context_rows", "no_target_rows", "hidden_count", "valid_patch_count",
                                       "visible_patch_count", "optimizer_step_applied")})
                        writer.writerow(row)
                        json_file.write(json.dumps(dict(event="train_step", **row), allow_nan=False) + "\n")
                        csv_file.flush()
                        json_file.flush()
                        if result["optimizer_step_applied"]:
                            state["last_optimizer_row"] = row
                            _add_train_scalars(tb, row)
                        if (batch == 1 or (result["optimizer_step_applied"] and state["step"] % args.print_every == 0)
                                or state["consumed_samples"] == end):
                            elapsed = time.perf_counter() - session_time
                            mean = elapsed / (batch - session_batch)
                            eta = timedelta(seconds=round((total_batches - batch) * mean))
                            loss_text = f"{result['loss']:.7g}" if result["loss"] is not None else "no-target"
                            print(f"[{timestamp}] epoch {epoch}/{args.epochs} "
                                  f"step={state['step']:,} batch={batch:,}/{total_batches:,} "
                                  f"progress={state['consumed_samples']/(args.epochs*rows):.2%} "
                                  f"loss={loss_text} recon={result['reconstruction_loss']:.7g} "
                                  f"vq={result['vq_loss']:.7g} codebook={result['vq_codebook_loss']:.7g} "
                                  f"commit={result['vq_commitment_loss']:.7g} moe={result['moe_aux_loss']:.7g} "
                                  f"lr={lr:.6g} time={seconds:.3f}s/step "
                                  f"active={result['active_rows']}/{len(rows_in_batch)} ETA={eta}", flush=True)
                        if (state["consumed_samples"] == end
                                or (result["optimizer_step_applied"] and state["step"] % args.save_every == 0)):
                            payload = checkpoint()
                        since = time.perf_counter()
                    del loader
                if state["consumed_samples"] != end or not state["epoch_sums"]["hidden_count"]:
                    raise ValueError("Epoch did not cover exactly TRAIN, or contained no usable targets")
                print(f"epoch {epoch} training complete; validating the full VAL split", flush=True)
                epoch_train = summarize(state["epoch_sums"])
                result = dict(validate(model, val_data, args, device), epoch=epoch, step=state["step"],
                              **{ "train_"+key: epoch_train[key] for key in LOSSES})
                result["consumed_samples"] = state["consumed_samples"]
                state["validation_history"].append(result)
                state["validated_epochs"] = epoch
                improved = state["best_validation_loss"] is None or result["reconstruction_loss"] < state["best_validation_loss"]
                if improved:
                    state["best_validation_loss"] = result["reconstruction_loss"]
                val_file.write(json.dumps(result, allow_nan=False) + "\n")
                json_file.write(json.dumps(dict(event="epoch_complete", **result), allow_nan=False) + "\n")
                _add_val_scalars(tb, result)
                for key in ("active_rows", "no_context_rows", "no_target_rows"):
                    state["epoch_" + key] = 0.
                state["epoch_sums"] = dict.fromkeys(SUM_FIELDS, 0.)
                best_payload = (dict(binding=binding, model=model.state_dict(), epoch=epoch, step=state["step"],
                                     consumed_samples=state["consumed_samples"], validation=result)
                                if improved else None)
                payload = checkpoint(checkpoints / f"checkpoint_epoch{epoch}.pt", best_payload)
                print(f"epoch {epoch} VAL MSE={result['reconstruction_loss']:.8g} train MSE={result['train_reconstruction_loss']:.8g}; "
                      f"best VAL={state['best_validation_loss']:.8g}", flush=True)
            # These can be recreated on resume after a crash at the final boundary.
            _copy_checkpoint(latest, checkpoints / "checkpoint_final.pt")
            _atomic_json(records / "completion.json", dict(
                completed_epochs=state["validated_epochs"], consumed_samples=state["consumed_samples"],
                optimizer_steps=state["step"], logical_batches=state["batch"],
                best_validation_loss=state["best_validation_loss"], final_checkpoint=str(checkpoints / "checkpoint_final.pt")))
            print(f"Completed {args.epochs} epochs, {state['step']:,} optimizer steps. Results: {records}", flush=True)
            return dict(state, model=payload["model"], optimizer=payload["optimizer"], rng=payload["rng"])


def _cache_path(value):
    if value:
        return Path(value).expanduser()
    pointer = Path("/hy-tmp/awei_moment_small_20261012/base_a800_cache_path.txt")
    if pointer.is_file():
        return Path(pointer.read_text(encoding="utf-8").strip())
    raise ValueError(f"Supply --cache or MOMENT_CACHE; shared cache pointer not found: {pointer}")


def main():
    from data import EXPECTED_CACHE, open_splits

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train", "resume"))
    parser.add_argument("--cache", default=os.environ.get("MOMENT_CACHE"))
    parser.add_argument("--expected-cache-identity", default=EXPECTED_CACHE)
    parser.add_argument("--run-name", default="small-v2-ema-main-seed13")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--precision", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--micro-batch", type=int, default=256)
    parser.add_argument("--effective-batch", type=int, default=2048)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--val-batch", type=int, default=256)
    parser.add_argument("--print-every", type=int, default=1000)
    parser.add_argument("--save-every", type=int, default=1000)
    from argparse import BooleanOptionalAction
    parser.add_argument("--ema-update-on-hit", action=BooleanOptionalAction, default=True)
    parser.add_argument("--ema-decay", type=float, default=.99)
    args = parser.parse_args()
    if args.effective_batch != 2048:
        parser.error("The paper's effective batch is 2048; keep --effective-batch 2048")
    if args.micro_batch < 1 or args.val_batch < 1 or args.workers < 0:
        parser.error("Invalid microbatch, validation batch or worker count")
    if not math.isfinite(args.ema_decay) or not 0 < args.ema_decay < 1:
        parser.error("EMA decay must be finite and in (0, 1)")
    args.seed, args.epochs, args.experiment_root = 13, 2, EXP
    args.resume = args.action == "resume"
    device = _validate_runtime(args)
    seed_everything(args.seed, device)
    train_data, val_data, identity = open_splits(_cache_path(args.cache), args.expected_cache_identity)
    try:
        model, source = build_model(EXP / "configs/t5-small.json", train_data.specs, args.ema_decay)
        if args.action == "check":
            from torch.utils.tensorboard import SummaryWriter  # Fail before training if events cannot be written.
            summary = dict(event="check_passed", model_file=source["model_file"],
                           model_sha256=source["model_sha256"], architecture=source["architecture"],
                           total_parameters=source["total_parameters"], trainable_parameters=source["trainable_parameters"],
                           gradient_checkpointing=model.encoder.is_gradient_checkpointing,
                           codebook_count=len(train_data.specs), quantizer=source["quantizer_info"],
                           ema_update_on_hit=args.ema_update_on_hit,
                           refresh_every=1 if args.ema_update_on_hit else 5000,
                           cache_identity=identity["cache_identity"], train_rows=len(train_data), val_rows=len(val_data),
                           epochs=2, effective_batch=2048, micro_batch=args.micro_batch,
                           total_batches=2*math.ceil(len(train_data)/2048), precision=args.precision,
                           versions=_versions())
            print(json.dumps(summary, indent=2), flush=True)
        else:
            fit(model, source, train_data, val_data, identity, args)
    finally:
        train_data.close()
        val_data.close()


if __name__ == "__main__":
    main()

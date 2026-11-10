"""One epoch on a prepared moment-shared-data-v1 cache; no split/refit/download."""
from __future__ import annotations

import argparse
from collections import deque
from contextlib import contextmanager, nullcontext
import csv
import hashlib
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
ROOT = HERE / "source"
sys.path.insert(0, str(ROOT))
from engine import evaluate_rows, perform_update, should_log
from shared import connect_shared, get_views, make_loader, open_order


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_identity(base_parent):
    paths = list((ROOT / "moment").rglob("*.py")) + list(HERE.glob("*.py"))
    base_root = Path(base_parent) / "moment_base"
    paths += [base_root / "common.py"] + list((base_root / "data").glob("*.py"))
    hashes = {}
    for path in sorted(paths):
        if path.is_relative_to(ROOT):
            label = "model/" + path.relative_to(ROOT).as_posix()
        elif path.is_relative_to(base_root):
            label = "cache-reader/" + path.relative_to(base_root).as_posix()
        else:
            label = "runner/" + path.relative_to(HERE).as_posix()
        hashes[label] = sha(path)
    return hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()


def model_settings(path, disable_moe=False):
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("d_model", "d_ff", "d_kv", "num_layers", "num_heads", "feed_forward_proj")
    if any(key not in source for key in required):
        raise ValueError("Small config is missing T5 architecture fields")
    t5 = {key: source[key] for key in required}
    for key in ("vocab_size", "dropout_rate", "layer_norm_epsilon", "initializer_factor",
                "relative_attention_num_buckets", "relative_attention_max_distance"):
        if key in source:
            t5[key] = source[key]
    return dict(task_name="pre-training", seq_len=512, patch_len=8, patch_stride_len=8,
                transformer_backbone="google/flan-t5-small", transformer_type="encoder_only",
                randomly_initialize_backbone=True, transformer_config=t5, d_model=t5["d_model"],
                dropout=source.get("patch_dropout", .1), head_dropout=source.get("head_dropout", .1),
                add_positional_embedding=source.get("add_positional_embedding", True),
                value_embedding_bias=source.get("value_embedding_bias", False),
                revin_affine=False, orth_gain=source.get("orth_gain", 1.41), mask_ratio=.3,
                enable_gradient_checkpointing=bool(disable_moe), debug=False,
                use_moe=not disable_moe, moe_num_experts=8, moe_top_k=2, moe_aux_loss_coef=.01,
                use_vq=True, vq_latent_dim=64, vq_codebook_size=256,
                vq_commitment_cost=.25, vq_loss_coef=1.)


def capture_rng():
    return dict(python=random.getstate(), numpy=np.random.get_state(), cpu=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["cpu"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


@contextmanager
def run_lock(run):
    """OS-owned lock is released after a crash; no stale lock deletion required."""
    if os.name == "posix":
        import fcntl
        with (run / "run.lock").open("a+b") as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another process owns this VQ run") from error
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    else:
        import msvcrt
        with (run / "run.lock").open("a+b") as handle:
            handle.seek(0)
            handle.write(b"0")
            handle.flush()
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise RuntimeError("Another process owns this VQ run") from error
            try:
                yield
            finally:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)


def atomic_save(payload, path):
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as handle:
        torch.save(payload, handle)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def reconcile_loss_csv(path, committed_step):
    """Keep CSV canonical when a crash wrote logs newer than its checkpoint."""
    if not path.exists():
        return
    temporary = path.with_suffix(".reconciled.tmp")
    with path.open(encoding="utf-8", newline="") as original, \
            temporary.open("w", encoding="utf-8", newline="") as clean:
        reader = csv.DictReader(original)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError("Existing loss.csv schema differs from this launcher")
        writer = csv.DictWriter(clean, fieldnames=CSV_FIELDS)
        writer.writeheader()
        last = 0
        for row in reader:
            step = int(row["step"])
            if step <= committed_step:
                if step <= last:
                    raise ValueError("Existing committed CSV steps are not strictly increasing")
                writer.writerow(row)
                last = step
        clean.flush()
        os.fsync(clean.fileno())
    os.replace(temporary, path)


CSV_FIELDS = ("step", "consumed_samples", "loss", "reconstruction_loss", "vq_loss",
              "moe_aux_loss", "hidden_count", "learning_rate", "seconds")


def execute(args, cache, train, val):
    run = args.run.resolve()
    # HERE is already resolved. Keep the boundary literal so a linked runs root
    # cannot relocate this version's results outside the version directory.
    runs_root = HERE / "runs"
    if not run.is_relative_to(runs_root) or run == runs_root:
        raise ValueError("All experiment runs must be inside experiment/small/v1/runs/<run-name>")
    data_root = HERE / "data"
    if data_root.resolve() != data_root:
        raise ValueError("data must be a real directory inside this experiment version")
    reference = dict(schema="moment-shared-data-reference-v1", mode="read-only",
                     cache_root=str(cache.root.resolve()), cache_identity=cache.identity,
                     train_view_identity=train.identity, val_view_identity=val.identity,
                     train_samples=len(train), val_samples=len(val), split_or_scaler_refit=False)
    data_root.mkdir(exist_ok=True)
    (data_root / "active_cache.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
    if args.inspect:
        settings = model_settings(args.small_config, args.disable_moe)
        print(json.dumps(dict(event="CACHE_INSPECT_OK", cache=str(cache.root),
              cache_identity=cache.identity, train_samples=len(train), val_samples=len(val),
              effective_batch=args.effective_batch, logical_groups=math.ceil(len(train)/args.effective_batch),
              small_layers=settings["transformer_config"]["num_layers"], d_model=settings["d_model"],
              use_moe=settings["use_moe"], use_vq=True, epochs=1), ensure_ascii=False), flush=True)
        return 0
    if run.is_relative_to(cache.root.resolve()) or cache.root.resolve().is_relative_to(run):
        raise ValueError("Run directory must be separate from the shared cache")
    if not args.resume and run.exists():
        raise FileExistsError("Run already exists; use --resume or a new run name")
    if args.resume and not (run / "checkpoint_latest.pt").is_file():
        raise FileNotFoundError("--resume requires checkpoint_latest.pt in this run")
    if not args.resume:
        run.mkdir(parents=True)
    with run_lock(run):
        return train_locked(args, cache, train, val, run)


def train_locked(args, cache, train, val, run):
    import transformers
    device = torch.device(args.device)
    if args.precision == "bfloat16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("BF16 requires a supported CUDA GPU; CPU software tests use --precision float32")
    runtime = dict(torch=str(torch.__version__), numpy=np.__version__, transformers=transformers.__version__)
    binding = dict(cache=cache.identity, train_view=train.identity, val_view=val.identity,
                   train_samples=len(train), val_samples=len(val),
                   code_sha256=code_identity(args.base_parent), small_config_sha256=sha(args.small_config),
                   runtime=runtime)
    checkpoint_path = run / "checkpoint_latest.pt"
    resumed = torch.load(checkpoint_path, map_location="cpu", weights_only=False) if args.resume else None
    if resumed and resumed["binding"] != binding:
        raise ValueError("Resume source/config/cache/runtime identity differs from saved run")
    if resumed:
        settings = resumed["settings"]
        if args.precision != settings["precision"]:
            raise ValueError("Resume must use the same precision as this run")
        if str(device) != settings["device"]:
            raise ValueError("Resume must use the same device for this run")
    else:
        settings = dict(model=model_settings(args.small_config, args.disable_moe), epochs=1,
                        effective_batch=args.effective_batch, micro_batch=args.micro_batch,
                        workers=args.workers, seed=args.seed, precision=args.precision,
                        checkpoint_every=args.checkpoint_every, device=str(device),
                        optimizer="AdamW", learning_rate=1e-4, minimum_learning_rate=1e-5,
                        weight_decay=.05, max_grad_norm=5., mask_ratio=.3,
                        aux_accumulation="micro-local MoE balance; full-patch-count-weighted auxiliary means")
    torch.set_num_threads(4 if device.type == "cuda" else 1)
    random.seed(settings["seed"])
    np.random.seed(settings["seed"])
    torch.manual_seed(settings["seed"])
    if device.type == "cuda":
        torch.cuda.manual_seed_all(settings["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    from moment.models.moment import MOMENT
    source = Path(sys.modules[MOMENT.__module__].__file__).resolve()
    if not source.is_relative_to(ROOT):
        raise RuntimeError("Imported another MOMENT package instead of this upload bundle")
    config = dict(settings["model"], device=str(device))
    model = MOMENT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=.05)
    state = dict(step=0, consumed_samples=0, phase="training", completed_epochs=0,
                 window_loss_sum=0., window_updates=0, recent_seconds=[])
    if resumed:
        model.load_state_dict(resumed["model"])
        optimizer.load_state_dict(resumed["optimizer"])
        state = resumed["state"]
        restore_rng(resumed["rng"])
        reconcile_loss_csv(run / "loss.csv", state["step"])
    with open_order(cache, run, settings["seed"]) as order:
        if resumed and resumed["order_identity"] != order.identity:
            raise ValueError("Resume sample order identity differs")
        (run / "config.resolved.json").write_text(json.dumps(dict(settings=settings, binding=binding),
                                                           indent=2), encoding="utf-8")
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log, \
                (run / "loss.csv").open("a", encoding="utf-8", newline="") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS, extrasaction="ignore")
            if csv_file.tell() == 0:
                writer.writeheader()

            def event(kind, console=True, **fields):
                record = dict(event=kind, **fields)
                line = json.dumps(record, ensure_ascii=False, allow_nan=False)
                log.write(line + "\n")
                log.flush()
                if console:
                    print(line, flush=True)

            def save(final=False):
                payload = dict(format="shared-vq-small-one-epoch-v1", binding=binding,
                               settings=settings, state=state, model=model.state_dict(),
                               optimizer=optimizer.state_dict(), rng=capture_rng(), order_identity=order.identity)
                if final:
                    atomic_save(payload, run / "checkpoint_final.pt")
                # Commit the finished latest state only after its final artifact exists.
                atomic_save(payload, checkpoint_path)

            event("resume" if resumed else "start", step=state["step"], consumed_samples=state["consumed_samples"],
                  phase=state["phase"], completed_epochs=state["completed_epochs"], train_samples=len(train),
                  logical_groups=math.ceil(len(train)/settings["effective_batch"]),
                  parameters=sum(parameter.numel() for parameter in model.parameters()),
                  model_source=str(source), precision=settings["precision"], use_moe=config["use_moe"],
                  small_layers=config["transformer_config"]["num_layers"], d_model=config["d_model"])
            if state["phase"] == "finished":
                if not (run / "checkpoint_final.pt").is_file():
                    save(final=True)
                if not (run / "codebook_memory.pt").is_file():
                    model.vq_vae.export_memory(run / "codebook_memory.pt")
                event("already_finished", step=state["step"], completed_epochs=1)
                return 0
            requested_stop = [False]
            previous_handlers = {}
            for sig in (signal.SIGINT, signal.SIGTERM):
                previous_handlers[sig] = signal.getsignal(sig)
                signal.signal(sig, lambda *_: requested_stop.__setitem__(0, True))
            try:
                model.train()
                if state["phase"] == "training":
                    loader = make_loader(train, order.iter_from(state["consumed_samples"]),
                                         settings["effective_batch"], settings["workers"], settings["seed"])
                    for rows in loader:
                        group_index = state["consumed_samples"] // settings["effective_batch"]
                        total = math.ceil(len(train)/settings["effective_batch"])
                        lr = 1e-4 if total == 1 else 1e-5 + (1e-4-1e-5)*(1+math.cos(math.pi*group_index/(total-1)))/2
                        for group in optimizer.param_groups:
                            group["lr"] = lr
                        before = time.perf_counter()
                        measured = perform_update(model, optimizer, rows,
                            micro_batch=settings["micro_batch"], precision=settings["precision"],
                            clip=settings["max_grad_norm"], mask_ratio=settings["mask_ratio"])
                        if device.type == "cuda":
                            torch.cuda.synchronize(device)
                        seconds = time.perf_counter() - before
                        state["consumed_samples"] += len(rows)
                        if measured["optimizer_updated"]:
                            state["step"] += 1
                            state["window_loss_sum"] += measured["loss"]
                            state["window_updates"] += 1
                            state["recent_seconds"] = (state["recent_seconds"] + [seconds])[-1000:]
                            fields = dict(measured, step=state["step"], consumed_samples=state["consumed_samples"],
                                          learning_rate=lr, seconds=seconds)
                            writer.writerow(fields)
                            csv_file.flush()
                            event("update", console=False, **fields)
                            if should_log(state["step"]):
                                event("loss", **fields,
                                      interval_mean_loss=state["window_loss_sum"]/state["window_updates"],
                                      recent_mean_step_seconds=sum(state["recent_seconds"])/len(state["recent_seconds"]))
                                state["window_loss_sum"], state["window_updates"] = 0., 0
                        else:
                            event("skip_no_hidden_targets", console=False, consumed_samples=state["consumed_samples"])
                        if state["consumed_samples"] == len(train):
                            state["phase"] = "trained"
                            state["completed_epochs"] = 1
                        due = measured["optimizer_updated"] and state["step"] % settings["checkpoint_every"] == 0
                        pause = requested_stop[0] or (args.stop_after_updates is not None and state["step"] >= args.stop_after_updates)
                        if due or pause or state["phase"] == "trained":
                            save()
                        if pause:
                            event("paused", step=state["step"], consumed_samples=state["consumed_samples"],
                                  checkpoint=str(checkpoint_path))
                            return 0
                    if state["consumed_samples"] != len(train):
                        raise RuntimeError("Loader ended before consuming all training samples")
                if state["step"] == 0:
                    raise ValueError("No supervised updates: training view had no hidden valid targets")
                event("epoch_train_complete", step=state["step"], consumed_samples=state["consumed_samples"], epochs=1)
                save()
                model.eval()
                event("validation_start")
                aggregate = {}
                for rows in make_loader(val, range(len(val)), settings["micro_batch"], 0, settings["seed"]):
                    result = evaluate_rows(model, rows, precision=settings["precision"],
                                           mask_ratio=settings["mask_ratio"], seed=settings["seed"])
                    for key, value in result.items():
                        aggregate[key] = aggregate.get(key, 0) + value
                if aggregate.get("hidden_count", 0) == 0:
                    raise ValueError("Validation view has no hidden valid targets")
                validation = dict(reconstruction_loss=aggregate["squared_sum"]/aggregate["hidden_count"],
                                  hidden_count=aggregate["hidden_count"], consumed_samples=aggregate["consumed_samples"])
                validation["vq_loss"] = aggregate["vq_loss_sum"]/max(aggregate["visible_patch_count"], 1)
                validation["moe_aux_loss"] = aggregate["moe_aux_loss_sum"]/max(aggregate["valid_patch_count"], 1)
                validation["loss"] = (validation["reconstruction_loss"] +
                    config["vq_loss_coef"]*validation["vq_loss"] + config["moe_aux_loss_coef"]*validation["moe_aux_loss"])
                (run / "validation.json").write_text(json.dumps(validation, indent=2), encoding="utf-8")
                event("validation_complete", **validation)
                event("memory_bank_start", train_samples=len(train))
                model.vq_vae.begin_memory_collection()
                count = 0
                try:
                    with torch.no_grad(), (torch.autocast("cuda", dtype=torch.bfloat16)
                        if settings["precision"] == "bfloat16" else nullcontext()):
                        for rows in make_loader(train, range(len(train)), settings["micro_batch"], 0, settings["seed"]):
                            x = torch.from_numpy(np.stack([row["x"] for row in rows])).float().to(device)
                            valid = torch.from_numpy(np.stack([row["x_valid"][0] for row in rows])).long().to(device)
                            model.reconstruct(x_enc=x, input_mask=valid)
                            count += len(rows)
                finally:
                    model.vq_vae.end_memory_collection()
                if count != len(train):
                    raise RuntimeError("Final bank pass did not consume the full train view")
                model.vq_vae.export_memory(run / "codebook_memory.pt")
                state["phase"] = "finished"
                save(final=True)
                event("complete", completed_epochs=1, step=state["step"], memory_samples=count,
                      active_codes=int(model.vq_vae.memory_indices.numel()),
                      checkpoint=str(run / "checkpoint_final.pt"))
                return 0
            finally:
                for sig, handler in previous_handlers.items():
                    signal.signal(sig, handler)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-parent", type=Path, default=HERE / "cache_reader", help="Version-local frozen shared-cache reader")
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--small-config", type=Path, default=HERE / "configs/model_small.json")
    parser.add_argument("--run", type=Path, default=HERE / "runs/vq-vae-small-v1-epoch1-01")
    parser.add_argument("--epochs", type=int, choices=[1], default=1)
    parser.add_argument("--effective-batch", type=int, default=2048)
    parser.add_argument("--micro-batch", type=int, default=256)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--precision", choices=["float32", "bfloat16"], default="bfloat16")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--disable-moe", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--inspect", action="store_true")
    parser.add_argument("--full-verify", action="store_true", help="Read/hash all cache artifacts; can be slow")
    parser.add_argument("--stop-after-updates", type=int, help="Optional planned pause, not epoch completion")
    args = parser.parse_args(argv)
    if min(args.effective_batch, args.micro_batch, args.checkpoint_every) < 1 or args.workers < 0:
        parser.error("Batch/checkpoint sizes must be positive; workers must be nonnegative")
    if args.effective_batch % args.micro_batch:
        parser.error("effective-batch must be divisible by micro-batch")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    with connect_shared(args.base_parent, args.cache, full_verify=args.full_verify) as cache:
        train, val = get_views(cache)
        return execute(args, cache, train, val)


if __name__ == "__main__":
    raise SystemExit(main())

"""Runtime support; the actual batch computation remains in Pretraining.

The entry point runs benchmark_task in a fresh interpreter before constructing
the formal task. No trained probe weights or optimizer states are reused.
"""
import math
import time
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from moment.common import PATHS
from moment.utils.paper_support import paper_model_signature
from moment.utils.training_time import build_time_report, print_time_report


def dataset_signature(data_root):
    """Metadata guard, not a full-content hash of the possibly multi-GB PILE.

    Scan supported input files in the data root, including companion TRAIN/TEST
    files. This detects ordinary replacement/update/addition during loading or
    between the isolated probe and the formal run, without rereading all bytes.
    """
    root = Path(data_root).resolve()
    entries = []
    extensions = {".csv", ".ts", ".tsf", ".npy", ".out"}
    for path in root.rglob("*"):
        if path.suffix.lower() not in extensions or not path.is_file():
            continue
        stat = path.stat()
        entries.append((path.relative_to(root).as_posix(), str(path.resolve()),
                        stat.st_size, stat.st_mtime_ns))
    entries.sort()
    return {"file_count": len(entries), "metadata_sha256": hashlib.sha256(
        json.dumps(entries, ensure_ascii=True).encode("utf-8")).hexdigest()}


def limit_debug_samples(task):
    for split in ("train", "val", "test"):
        limit = getattr(task.args, f"debug_max_{split}_samples", 0)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError(f"debug_max_{split}_samples must be a non-negative integer")
        if not limit:
            continue
        loader = getattr(task, f"{split}_dataloader")
        size = min(limit, len(loader.dataset))
        if size <= 0:
            raise ValueError(f"Empty {split} dataset")
        limited = DataLoader(
            Subset(loader.dataset, range(size)),
            batch_size=loader.batch_size,
            shuffle=task.args.shuffle,
            num_workers=loader.num_workers,
            pin_memory=loader.pin_memory,
            collate_fn=loader.collate_fn,
            drop_last=loader.drop_last,
        )
        setattr(task, f"{split}_dataloader", limited)
        task._dataloader[split] = limited
        print(f"PIPELINE DEBUG: {split} uses {size} samples/windows", flush=True)


def benchmark_task(task, warmup_steps=5, measured_steps=20):
    if task.device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("GPU timing requires CUDA; refusing a misleading CPU ETA")
    for name, value, minimum in (("warmup_steps", warmup_steps, 0),
                                 ("measured_steps", measured_steps, 1)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    loader = task.train_dataloader
    if len(loader) <= 0:
        raise ValueError("No training batches to measure")
    task.optimizer = task._select_optimizer()
    task.criterion = task._select_criterion()
    task.scaler = torch.cuda.amp.GradScaler(enabled=task.args.use_amp)
    task._init_lr_scheduler()
    task.model.to(task.device)
    task.model.train()

    iterator = iter(loader)
    epoch = 0
    step = 0
    batch_sizes = []
    channel_counts = []

    def one_step(record=False):
        nonlocal iterator, epoch, step
        try:
            batch = next(iterator)
        except StopIteration:
            epoch += 1
            iterator = iter(loader)
            batch = next(iterator)
            task.model.train()
        _, loss_value = task._training_step(batch, step, log_step=False)
        if not math.isfinite(loss_value):
            raise RuntimeError("Non-finite probe loss; fix the pipeline before training")
        step += 1
        task.lr_scheduler.step(cur_epoch=epoch, cur_step=step)
        if record:
            batch_sizes.append(int(batch.timeseries.shape[0]))
            channel_counts.append(int(batch.timeseries.shape[1]))

    print(f"TIMING PROBE: warm-up={warmup_steps}, measure={measured_steps}, "
          f"batch={loader.batch_size}; no W&B/validation/checkpoint", flush=True)
    for _ in range(warmup_steps):
        one_step()
    # Block-level synchronization does not add a synchronization to every step.
    torch.cuda.synchronize(task.device)
    start = time.perf_counter()
    for _ in range(measured_steps):
        one_step(record=True)
    torch.cuda.synchronize(task.device)
    duration = time.perf_counter() - start
    report = build_time_report(
        dataset_size=len(loader.dataset), batch_size=loader.batch_size,
        steps_per_epoch=len(loader), max_epoch=task.args.max_epoch,
        max_opt_steps=task.args.max_opt_steps, elapsed_seconds=duration,
        measured_steps=measured_steps,
    )
    report.update(
        warmup_steps=warmup_steps,
        gpu_name=torch.cuda.get_device_name(task.device),
        torch_version=torch.__version__, torch_dtype=task.args.torch_dtype,
        transformer_backbone=task.args.transformer_backbone,
        batch_size_min=min(batch_sizes), batch_size_max=max(batch_sizes),
        channels_min=min(channel_counts), channels_max=max(channel_counts),
        data_root=str(PATHS.DATA_DIR),
        data_signature=dataset_signature(PATHS.DATA_DIR),
    )
    if getattr(task.args, "paper_training", False):
        report["paper_model_signature"] = paper_model_signature(task)
        signature = report["paper_model_signature"]
        if signature["loaded_config_sha256"] != signature["current_config_sha256"]:
            raise RuntimeError("Local backbone JSON changed during construction")
        print("PAPER_MODEL " + json.dumps(signature, sort_keys=True), flush=True)
    return report


def print_and_check_training_report(task):
    report = getattr(task, "time_report", None)
    if report is None:
        print("TIME ESTIMATE SKIPPED: no claim about full runtime is made.", flush=True)
        return
    actual = {
        "dataset_size": len(task.train_dataloader.dataset),
        "batch_size": task.train_dataloader.batch_size,
        "steps_per_epoch": len(task.train_dataloader),
        "max_epoch": task.args.max_epoch,
        "max_opt_steps": task.args.max_opt_steps,
        "data_root": str(PATHS.DATA_DIR),
        "transformer_backbone": task.args.transformer_backbone,
        "torch_dtype": task.args.torch_dtype,
        "data_signature": dataset_signature(PATHS.DATA_DIR),
    }
    if getattr(task.args, "paper_training", False):
        actual["paper_model_signature"] = paper_model_signature(task)
    for key, value in actual.items():
        if report.get(key) != value:
            raise RuntimeError(f"Probe/formal configuration mismatch for {key}; rerun timing")
    print_time_report(report)


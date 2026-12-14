"""Estimate the downloaded research code's unchanged OR/epoch-boundary budget.

This module uses no Torch or GPU APIs, so its arithmetic is testable offline.
It counts batch iterations, just like the original opt_steps counter, not
successful AMP updates when GradScaler skips a non-finite gradient.
"""
import math


def build_time_report(dataset_size, batch_size, steps_per_epoch, max_epoch,
                      max_opt_steps, elapsed_seconds, measured_steps):
    counts = {"dataset_size": dataset_size, "batch_size": batch_size,
              "steps_per_epoch": steps_per_epoch, "max_epoch": max_epoch,
              "max_opt_steps": max_opt_steps, "measured_steps": measured_steps}
    for name, value in counts.items():
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{name} must be an integer, got {value!r}")
        minimum = 0 if name in ("max_epoch", "max_opt_steps") else 1
        if value < minimum:
            raise ValueError(f"{name} must be >= {minimum}, got {value}")
    if not math.isfinite(elapsed_seconds) or elapsed_seconds <= 0:
        raise ValueError("Measured duration must be finite and greater than zero")

    epochs_for_steps = (max_opt_steps + steps_per_epoch - 1) // steps_per_epoch
    epochs_original = max(max_epoch, epochs_for_steps)
    steps_original = steps_per_epoch * epochs_original
    steps_epoch_plan = steps_per_epoch * max_epoch
    step_seconds = elapsed_seconds / measured_steps
    return {
        **counts,
        "stop_rule": "original_or_epoch_boundary",
        "steps_per_epoch_formula": (dataset_size + batch_size - 1) // batch_size,
        "epochs_original": epochs_original,
        "steps_original": steps_original,
        "steps_epoch_plan": steps_epoch_plan,
        "elapsed_seconds": elapsed_seconds,
        "step_seconds": step_seconds,
        "seconds_original": steps_original * step_seconds,
        "seconds_epoch_plan": steps_epoch_plan * step_seconds,
    }


def print_time_report(report):
    print("\n========== PRE-TRAINING TIME ESTIMATE ==========", flush=True)
    print(f"D={report['dataset_size']:,} training samples/windows; "
          f"B_global={report['batch_size']} (single GPU, no accumulation)", flush=True)
    print(f"steps_per_epoch={report['steps_per_epoch']:,}; "
          f"configured E={report['max_epoch']}; "
          f"max_opt_steps={report['max_opt_steps']:,}", flush=True)
    print(f"t_step={report['step_seconds']:.6f} seconds "
          f"(mean of {report['measured_steps']} measured steps, "
          f"{report.get('warmup_steps', '?')} warm-up steps excluded)", flush=True)
    print(f"E-epoch plan: {report['steps_epoch_plan']:,} steps, "
          f"{report['seconds_epoch_plan'] / 3600:.3f} hours", flush=True)
    print(f"ORIGINAL OR STOP: {report['epochs_original']:,} epochs, "
          f"{report['steps_original']:,} steps, "
          f"estimated {report['seconds_original'] / 3600:.3f} hours "
          f"({report['seconds_original'] / 86400:.3f} days)", flush=True)
    if report['steps_original'] != report['steps_epoch_plan']:
        print("WARNING: E epochs is NOT the full run under the original OR rule.", flush=True)
    if report['steps_per_epoch'] != report['steps_per_epoch_formula']:
        print("WARNING: actual loader length differs from ceil(D/B); "
              "the estimate uses the actual loader length.", flush=True)
    print(f"GPU={report.get('gpu_name', 'not recorded')}; "
          f"backbone={report.get('transformer_backbone', 'not recorded')}; "
          f"dtype={report.get('torch_dtype', 'not recorded')}; "
          f"batch range={report.get('batch_size_min', '?')}.."
          f"{report.get('batch_size_max', '?')}", flush=True)
    print("Estimate covers ordinary training iterations only. Excludes model/data "
          "startup, W&B I/O, validation, checkpoints and external evaluation.", flush=True)
    print("The probe runs in a separate process. Its weights are discarded. "
          "A normal training launch reloads data/model after the probe.", flush=True)
    print("================================================\n", flush=True)

"""Step and validation records for plain MOMENT masked reconstruction."""

import csv
import json
import math
import time
from contextlib import ExitStack
from datetime import datetime, timezone


def _timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class NativeRunMetrics:
    train_fields = (
        "step", "epoch", "step_in_epoch", "loss", "reconstruction_loss", "lr",
        "step_seconds", "elapsed_seconds", "timestamp", "optimizer_step_applied",
    )
    validation_fields = ("epoch", "step", "val_loss", "checkpoint", "timestamp")

    def __init__(self, directory, total_steps):
        self.directory = directory
        self.total_steps = total_steps
        self.files = ExitStack()

    def __enter__(self):
        try:
            self.events = self._open("metrics.jsonl")
            self.loss_file = self._open("loss.csv")
            self.validation_file = self._open("validation.csv")
            self.loss_csv = csv.DictWriter(self.loss_file, fieldnames=self.train_fields)
            self.val_csv = csv.DictWriter(self.validation_file, fieldnames=self.validation_fields)
            self.loss_csv.writeheader()
            self.val_csv.writeheader()
            self.started = time.perf_counter()
            return self
        except BaseException:
            self.files.close()
            raise

    def _open(self, name):
        return self.files.enter_context(
            (self.directory / name).open("x", encoding="utf-8", newline="", buffering=1)
        )

    def __exit__(self, *exc):
        self.files.close()

    def _event(self, event, values):
        # Preserve non-finite values in CSV and emit interoperable JSON nulls.
        record = {"event": event}
        for key, value in values.items():
            record[key] = None if isinstance(value, float) and not math.isfinite(value) else value
        self.events.write(json.dumps(record, allow_nan=False) + "\n")

    def train_step(self, epoch, step_in_epoch, step, loss, lr, seconds, applied, display):
        elapsed = time.perf_counter() - self.started
        row = dict(
            step=step, epoch=epoch, step_in_epoch=step_in_epoch, loss=loss,
            reconstruction_loss=loss, lr=lr, step_seconds=seconds,
            elapsed_seconds=elapsed, timestamp=_timestamp(), optimizer_step_applied=applied,
        )
        self.loss_csv.writerow(row)
        self._event("train_step", row)
        if display or not applied:
            completed = 20 * step // self.total_steps
            bar = "#" * completed + "-" * (20 - completed)
            print(
                f"{row['timestamp']} epoch={epoch} step={step}/{self.total_steps} "
                f"[{bar}] {100 * step / self.total_steps:.2f}% loss={loss:.8g} "
                f"reconstruction_loss={loss:.8g} lr={lr:.6g} "
                f"step_s={seconds:.3f} elapsed_s={elapsed:.1f} optimizer_step_applied={applied}",
                flush=True,
            )

    def epoch_end(self, epoch, step, val_loss, checkpoint):
        row = dict(epoch=epoch, step=step, val_loss=val_loss,
                   checkpoint=checkpoint, timestamp=_timestamp())
        self.val_csv.writerow(row)
        self._event("epoch_end", row)
        print(f"PAPER_EPOCH_END epoch={epoch} steps={step} val_loss={val_loss:.8f} "
              f"checkpoint={checkpoint}", flush=True)

    def complete(self, epoch, step):
        self._event("run_complete", dict(epoch=epoch, step=step, timestamp=_timestamp()))

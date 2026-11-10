"""Mirror canonical Small/v1 loss.csv into TensorBoard without changing training.

Run with a Python environment containing tensorboard; torch is not required.
Each invocation creates a fresh session below RUN/tensorboard/. Stop this
sidecar with Ctrl+C independently of the training process.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import sys
import time
import uuid


CSV_FIELDS = ("step", "consumed_samples", "loss", "reconstruction_loss", "vq_loss",
              "moe_aux_loss", "hidden_count", "learning_rate", "seconds")
TAGS = {
    "loss": "train/loss",
    "reconstruction_loss": "train/reconstruction_loss",
    "vq_loss": "train/vq_loss",
    "moe_aux_loss": "train/moe_aux_loss",
    "learning_rate": "train/learning_rate",
    "seconds": "timing/step_seconds",
    "consumed_samples": "progress/consumed_samples",
    "hidden_count": "progress/hidden_count",
}


@dataclass(frozen=True)
class Reset:
    step: int = 0


@dataclass(frozen=True)
class Scalars:
    step: int
    values: dict[str, float]


class CsvFollower:
    """Read appended complete records; reset on canonical CSV replacement.

    The trainer atomically replaces loss.csv when reconciling a resumed run.
    In-place truncation/correction and appended lower steps are also handled.
    A bounded tail anchor detects correction of already-consumed bytes, while
    normal polling reads only newly appended data (plus at most 4 KiB).
    """

    def __init__(self, path: Path, warn=None):
        self.path = Path(path)
        self.warn = warn or (lambda message: print(message, file=sys.stderr, flush=True))
        self.identity = None
        self.offset = 0
        self.pending = b""
        self.header = None
        self.last_step = 0
        self.anchor = b""
        self.mtime = None

    def _reset(self, identity):
        self.identity = identity
        self.offset = 0
        self.pending = b""
        self.header = None
        self.last_step = 0
        self.anchor = b""
        self.mtime = None

    def _record(self, raw):
        try:
            line = raw.decode("utf-8-sig")
            values = next(csv.reader([line], strict=True))
        except (UnicodeError, csv.Error) as error:
            self.warn(f"Skipping malformed complete CSV record: {error}")
            return
        if not values:
            return
        if self.header is None:
            if tuple(values) != CSV_FIELDS:
                raise ValueError(f"Expected Small/v1 loss.csv header {CSV_FIELDS}; got {values}")
            self.header = values
            return
        if len(values) != len(self.header):
            self.warn("Skipping complete CSV record with wrong column count")
            return
        row = dict(zip(self.header, values))
        try:
            step = int(row["step"])
            if step < 1:
                raise ValueError("step must be positive")
        except ValueError:
            self.warn("Skipping CSV record with invalid step")
            return
        metrics = {}
        for field, tag in TAGS.items():
            try:
                number = float(row[field])
            except ValueError:
                continue
            if math.isfinite(number) and abs(number) <= 3.4028234663852886e38:
                metrics[tag] = number
        if step <= self.last_step:
            yield Reset(step)
        self.last_step = step
        if metrics:
            yield Scalars(step, metrics)

    def poll(self):
        try:
            source = self.path.open("rb")
        except FileNotFoundError:
            return
        with source:
            stat = os.fstat(source.fileno())
            identity = (stat.st_dev, stat.st_ino)
            replaced = self.identity != identity or stat.st_size < self.offset
            if not replaced and self.offset:
                source.seek(self.offset - len(self.anchor))
                replaced = source.read(len(self.anchor)) != self.anchor
                # Covers same-size edits in the middle of an already-read file.
                if stat.st_size == self.offset and stat.st_mtime_ns != self.mtime:
                    replaced = True
            if replaced:
                self._reset(identity)
                yield Reset()
            source.seek(self.offset)
            while True:
                chunk = source.read(1024 * 1024)
                if not chunk:
                    break
                self.offset += len(chunk)
                lines = (self.pending + chunk).split(b"\n")
                self.pending = lines.pop()
                if len(self.pending) > 1024 * 1024:
                    raise ValueError("CSV has an unfinished record larger than 1 MiB")
                for raw in lines:
                    yield from self._record(raw.rstrip(b"\r"))
            source.seek(max(0, self.offset - 4096))
            self.anchor = source.read(min(4096, self.offset))
            self.mtime = os.fstat(source.fileno()).st_mtime_ns


class TensorBoardSink:
    def __init__(self, logdir):
        from tensorboard.compat.proto.event_pb2 import Event, SessionLog
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        self.Event, self.SessionLog, self.Summary = Event, SessionLog, Summary
        self.writer = EventFileWriter(str(logdir), max_queue_size=100, flush_secs=3)

    def write(self, record):
        if isinstance(record, Reset):
            # TensorBoard discards previous scalars at/after this rollback step.
            event = self.Event(wall_time=time.time(), step=record.step,
                               session_log=self.SessionLog(status=self.SessionLog.START))
        else:
            summary = self.Summary(value=[self.Summary.Value(tag=tag, simple_value=value)
                                         for tag, value in record.values.items()])
            event = self.Event(wall_time=time.time(), step=record.step, summary=summary)
        self.writer.add_event(event)

    def flush(self):
        self.writer.flush()

    def close(self):
        self.writer.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Existing Small/v1 run directory")
    parser.add_argument("--poll-seconds", type=float, default=2.)
    parser.add_argument("--once", action="store_true", help="Export current complete rows and exit")
    args = parser.parse_args(argv)
    if not math.isfinite(args.poll_seconds) or args.poll_seconds < .1:
        parser.error("--poll-seconds must be finite and >= 0.1")
    run = args.run.expanduser().resolve()
    source = run / "loss.csv"
    if not run.is_dir() or not source.is_file():
        parser.error(f"Existing run and loss.csv required: {source}")
    if source.resolve().parent != run:
        parser.error("loss.csv must belong to the selected run directory")
    base = run / "tensorboard"
    if base.resolve() != base:
        parser.error("tensorboard must be a real directory inside the selected run")
    tag = datetime.now(timezone.utc).strftime("csv-%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    logdir = base / tag
    try:
        sink = TensorBoardSink(logdir)
    except ImportError as error:
        parser.error(f"TensorBoard is required in this helper's environment: {error}")
    print(f"TENSORBOARD_LOGDIR={logdir}", flush=True)
    print(f"SOURCE_CSV={source}", flush=True)
    follower = CsvFollower(source)
    total = 0
    last = None
    try:
        while True:
            changed = False
            for record in follower.poll():
                sink.write(record)
                changed = True
                if isinstance(record, Scalars):
                    total += 1
                    last = record.step
            if changed:
                sink.flush()
                print(f"SCALARS_WRITTEN={total} LAST_STEP={last}", flush=True)
            if args.once:
                break
            time.sleep(args.poll_seconds)
    except KeyboardInterrupt:
        print("TensorBoard CSV sidecar stopped; training remains independent.", flush=True)
    finally:
        sink.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

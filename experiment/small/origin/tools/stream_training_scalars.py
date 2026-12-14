"""Mirror the two raw training-loss tags to a dedicated TensorBoard run directory."""

import argparse
from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import time


TAGS = {"loss": "train/loss", "reconstruction_loss": "train/reconstruction_loss"}


@contextmanager
def single_writer(directory):
    # A process-scoped lock on Linux is released even after SIGKILL.
    import fcntl

    with (directory / ".training-scalars.lock").open("a") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit(f"A scalar writer is already running for {directory}") from exc
        yield


def last_written_step(directory):
    from tensorboard.backend.event_processing.event_file_loader import LegacyEventFileLoader

    latest = 0
    for path in directory.glob("events.out.tfevents.*"):
        for event in LegacyEventFileLoader(str(path)).Load():
            if event.step > latest and event.HasField("summary"):
                tags = {value.tag for value in event.summary.value}
                if tags.issuperset(TAGS.values()):
                    latest = event.step
    return latest


def records(path, follow):
    while not path.is_file():
        if not follow:
            raise FileNotFoundError(path)
        time.sleep(1)
    with path.open("rb") as source:
        while True:
            start = source.tell()
            line = source.readline()
            if line.endswith(b"\n"):
                yield json.loads(line)
            elif follow:
                source.seek(start)
                time.sleep(1)
            else:
                return


def export(path, directory, follow):
    from tensorboard.compat.proto.event_pb2 import Event
    from tensorboard.compat.proto.summary_pb2 import Summary
    from tensorboard.summary.writer.event_file_writer import EventFileWriter

    latest = last_written_step(directory)
    print(f"Watching {path}, TensorBoard last persisted step={latest}", flush=True)
    writer = None
    try:
        for row in records(path, follow):
            if row["event"] == "run_complete":
                break
            if row["event"] != "train_step" or row["step"] <= latest:
                continue
            if writer is None:
                writer = EventFileWriter(str(directory), flush_secs=2)
            latest = row["step"]
            timestamp = datetime.fromisoformat(row["timestamp"].replace("Z", "+00:00"))
            values = [
                Summary.Value(tag=tag, simple_value=float("nan") if row[key] is None else row[key])
                for key, tag in TAGS.items()
            ]
            writer.add_event(Event(
                wall_time=timestamp.timestamp(), step=latest, summary=Summary(value=values)
            ))
    finally:
        if writer is not None:
            writer.close()
    print(f"TensorBoard export complete through step {latest}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, required=True, help="Training metrics.jsonl")
    parser.add_argument("--logdir", type=Path, required=True, help="Dedicated event directory for this run")
    parser.add_argument("--follow", action="store_true", help="Wait for new steps through run_complete")
    args = parser.parse_args()
    args.logdir.mkdir(parents=True, exist_ok=True)
    with single_writer(args.logdir):
        export(args.metrics, args.logdir, args.follow)


if __name__ == "__main__":
    main()

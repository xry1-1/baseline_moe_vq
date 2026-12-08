"""Route fixed v1 pretraining windows to task-specific VQ subbooks."""
from collections import defaultdict
from copy import copy
import hashlib

import numpy as np

SEQ_LEN = 512
PATCH_LEN = 8
FALLBACK_SIZE = 256

# Nominal benchmark intervals. CSV dates are absent from the committed cache.
# Autoformer supplementary section 1 and SAN (NeurIPS 2023), table 2.
_AUTOFORMER_SECONDS = {
    "ETTh1": 3600,
    "ETTh2": 3600,
    "ETTm1": 900,
    "ETTm2": 900,
    "electricity": 3600,
    "exchange_rate": 86400,
    "national_illness": 604800,
    "traffic": 3600,
    "weather": 600,
}
_TSF_SECONDS = {
    "4_seconds": 4,
    "minutely": 60,
    "10_minutes": 600,
    "15_minutes": 900,
    "half_hourly": 1800,
    "hourly": 3600,
    "daily": 86400,
    "weekly": 604800,
}


def hourly_size(cadence_seconds, source_points=SEQ_LEN):
    """Number of source hours covered by a window at a fixed cadence."""
    if type(cadence_seconds) is not int or not 0 < cadence_seconds <= 3600:
        raise ValueError("Hourly sizing needs a fixed sub-hourly or hourly cadence in seconds")
    if type(source_points) is not int or source_points < 1:
        raise ValueError("Source span must contain at least one point")
    return (source_points * cadence_seconds + 3599) // 3600


def _prediction_metadata(group, record):
    dataset_id = group["dataset_id"]
    group_id = group["group_id"]
    if group["kind"] == "long_forecast":
        frequency = None
        cadence = (_AUTOFORMER_SECONDS.get(dataset_id)
                   if group_id == f"forecasting/autoformer/{dataset_id}.csv" else None)
    else:
        frequency = record.get("frequency")
        cadence = _TSF_SECONDS.get(frequency.strip().casefold()) if isinstance(frequency, str) else None
    if cadence is not None and cadence <= 3600:
        reason = "fixed source cadence over the raw span"
    else:
        reason = "cadence coarser than hourly" if cadence is not None else "no verified fixed sub-hourly/hourly cadence"
    return dict(group_id=group_id, dataset_id=dataset_id, size_reason=reason,
                source_frequency=frequency, cadence_seconds=cadence)


def _prediction_size(cadence, source_points):
    if type(source_points) is not int or source_points < 1:
        raise ValueError("Invalid prediction raw span")
    return hourly_size(cadence, source_points) if cadence is not None and cadence <= 3600 else FALLBACK_SIZE


def _covered_points(span):
    source_points = span["stop"] - span["start"]
    if span["mode"] == "windows":
        # The original index either emits full sliding windows or one padded
        # short window. Each row in the span therefore has the same width.
        return min(SEQ_LEN, source_points)
    if span["mode"] == "resize":
        return source_points
    raise ValueError(f"Unexpected prediction span mode {span['mode']!r}")


def _bank_key(task, group_id):
    return f"{task}_{hashlib.sha256(group_id.encode('utf-8')).hexdigest()}"


class TaskView:
    """Add VQ routing to the exact ordered rows of one immutable cache view."""

    def __init__(self, dataset, source_routes):
        self.dataset = dataset
        self.cache = dataset.cache
        self.identity = dataset.identity
        self.view = dataset.view
        self.split = dataset.split
        self.source_routes = source_routes
        self._supervised = self.split == "train"

    def __len__(self):
        return len(self.dataset)

    def without_targets(self):
        """Reuse the same rows and banks for nearest-code memory collection."""
        view = copy(self)
        view._supervised = False
        return view

    def __getitem__(self, index):
        row = self.dataset[index]
        kind, banks, slots, cadence = self.source_routes[row["source_id"]]
        start, stop = row["raw_range"]
        source_points = stop - start
        code_limit = None
        if kind == "long_forecast":
            if source_points > SEQ_LEN:
                raise ValueError("Sliding prediction window exceeds the configured input length")
            bank = banks[start % 2]
            code_limit = _prediction_size(cadence, source_points)
        elif kind == "monash":
            # TSF case order is unrelated to sampling time. Include the start
            # so disjoint resized blocks of a single long case can differ.
            case = f"{row['source_id']}\0{row['case_id']}\0{start}"
            task_index = hashlib.sha256(case.encode("utf-8")).digest()[0] % 2
            bank = banks[task_index]
            code_limit = _prediction_size(cadence, source_points)
        else:
            bank = banks

        targets = np.full(SEQ_LEN // PATCH_LEN, -1, dtype=np.int64)
        if self._supervised and kind in {"classification", "anomaly"}:
            full = row["x_valid"].reshape(-1, PATCH_LEN).all(axis=1)
            if kind == "classification":
                targets[full] = slots.get(row["label"], -1)
            elif full.any():
                ref = dict(source_id=row["source_id"], case_id=row["case_id"])
                raw = self.cache.raw(ref, start, stop)
                labels = raw.get("anomaly_labels")
                if labels is not None:
                    if labels.shape != (stop - start,) or not np.isin(labels, (0, 1)).all():
                        raise ValueError("Expected aligned binary labels on the raw anomaly window")
                    padded = np.pad(labels, (SEQ_LEN - len(labels), 0))
                    targets[full] = padded.reshape(-1, PATCH_LEN).max(axis=1)[full]
        return dict(row, bank=bank, code_limit=code_limit, code_targets=targets)


def build_tasks(cache):
    """Bind banks to fixed pretrain TRAIN/VAL membership without reading TEST."""
    train = cache.dataset("pretrain", "train")
    val = cache.dataset("pretrain", "val")
    source_groups = {}
    groups = {}
    prediction_metadata = {}
    prediction_sizes = defaultdict(set)
    train_labels = defaultdict(set)
    for dataset in (train, val):
        for span in dataset.spans:
            group_id = span["group_id"]
            if group_id not in groups:
                groups[group_id] = cache.group(group_id)
            group = groups[group_id]
            ref = span["ref"]
            source_id = ref["source_id"]
            if source_groups.setdefault(source_id, group_id) != group_id:
                raise ValueError(f"Source {source_id!r} belongs to multiple pretraining groups")
            kind = group["kind"]
            if kind in {"long_forecast", "monash"}:
                if group_id not in prediction_metadata:
                    prediction_metadata[group_id] = _prediction_metadata(group, cache.record(ref))
                cadence = prediction_metadata[group_id]["cadence_seconds"]
                prediction_sizes[group_id].add(_prediction_size(cadence, _covered_points(span)))
            if kind == "classification" and dataset.split == "train":
                label = cache.record(ref).get("label")
                if label is not None:
                    train_labels[group_id].add(label)

    specs = {}
    routes = {}
    for group_id, group in sorted(groups.items()):
        kind = group["kind"]
        dataset_id = group["dataset_id"]
        slots = {}
        cadence = None
        if kind in {"long_forecast", "monash"}:
            metadata = prediction_metadata[group_id]
            cadence = metadata["cadence_seconds"]
            tasks = ("forecast", "imputation")
            banks = tuple(_bank_key(task, group_id) for task in tasks)
            sizes = prediction_sizes[group_id]
            for bank, task in zip(banks, tasks):
                specs[bank] = dict(metadata, task=task, size=max(sizes),
                                   min_window_size=min(sizes), distinct_window_sizes=len(sizes))
        elif kind == "classification":
            labels = sorted(train_labels[group_id])
            if labels:
                bank = _bank_key(kind, group_id)
                specs[bank] = dict(task=kind, group_id=group_id, dataset_id=dataset_id,
                                   size=len(labels), labels=labels)
                # The committed map translates row IDs. Membership in this
                # VQ vocabulary comes only from cases in the TRAIN spans.
                slots = {group["labels"][label]: index for index, label in enumerate(labels)}
            else:
                bank = "classification_unknown"
                specs[bank] = dict(task=kind, size=FALLBACK_SIZE,
                                   size_reason="dataset has no class labels in the fixed TRAIN view")
            banks = bank
        elif kind == "anomaly":
            bank = "anomaly"
            specs[bank] = dict(task=kind, size=2, labels=["normal", "anomalous"])
            banks = bank
        else:
            raise ValueError(f"Unsupported pretraining source kind {kind!r}")
        routes[group_id] = (kind, banks, slots, cadence)
    source_routes = {source: routes[group_id] for source, group_id in source_groups.items()}
    return specs, TaskView(train, source_routes), TaskView(val, source_routes)

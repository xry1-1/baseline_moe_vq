"""Read committed pretraining splits without rebuilding shared cache data.

Epoch permutations belong to this experiment's run directory. TRAIN and VAL
own separate read-only handles, including after DataLoader worker spawning.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler


_VENDOR = Path(__file__).resolve().parent / "vendor/cache"
sys.path.insert(0, str(_VENDOR))
from moment_base.data.cache import open_cache
from moment_base.data.sampler import EpochOrder


EXPECTED_CACHE = "87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2"
SAMPLING_POLICY = "PCG64 epoch permutations; exact consumed-sample cursor; separate epoch tails v1"


class CachedRows(Dataset):
    """One flattened channel per sample, retaining the committed valid mask."""

    def __init__(self, view, specs=None):
        if view.view != "pretrain" or view.split not in {"train", "val"}:
            raise ValueError("Only committed pretrain TRAIN and VAL splits are allowed")
        self.view = view
        self.specs = specs

    def __len__(self):
        return len(self.view)

    def __getitem__(self, index):
        row = self.view[index]
        values, valid = row["x"], row["x_valid"]
        if values.shape != (1, 512) or valid.shape != values.shape or valid.dtype != np.bool_:
            raise ValueError(f"Invalid cached input or observed mask for {row['sample_id']}")
        return row

    def close(self):
        self.view.cache.close()


def _open_split(root, expected_identity, split):
    cache = open_cache(root, full_verify=False)
    try:
        if cache.identity != expected_identity:
            raise ValueError(f"Expected cache identity {expected_identity}, got {cache.identity}")
        # Requiring committed indexes prevents CachedDataset's preparation path.
        index = cache.manifest["dataset_indexes"]["pretrain"][split]
        if not {"spans", "groups", "count", "identity"} <= index.keys() or not index["count"]:
            raise ValueError(f"Missing complete pretrain/{split.upper()} window index")
        view = cache.dataset("pretrain", split)
        if len(view) != index["count"]:
            raise ValueError(f"{split.upper()} view length differs from its committed index")
        groups, rows, ids = Counter(), Counter(), []
        sample_end = 0
        for entry in index["groups"]:
            group_id = entry["group_id"]
            group = cache.group(group_id)
            if split not in group["views"].get("pretrain", {}):
                raise ValueError(f"Index references a group without pretrain/{split} membership")
            if entry["sample_start"] != sample_end or entry["sample_stop"] <= sample_end:
                raise ValueError(f"{split.upper()} group intervals are incomplete or overlapping")
            sample_end = entry["sample_stop"]
            ids.append(group_id)
            groups[group["kind"]] += 1
            rows[group["kind"]] += entry["sample_stop"] - entry["sample_start"]
        if sample_end != len(view) or len(ids) != len(set(ids)):
            raise ValueError(f"{split.upper()} group intervals do not cover the entire index")
        identity = dict(
            split=split, index_identity=index["identity"], view_identity=view.identity,
            rows=len(view), groups_by_kind=dict(groups), rows_by_kind=dict(rows),
            eligible_group_ids=ids,
        )
        return CachedRows(view), identity
    except BaseException:
        cache.close()
        raise


def open_splits(cache_root, expected_identity=EXPECTED_CACHE):
    """Return independent TRAIN/VAL datasets and their committed identities.

    TEST is never opened. ``expected_identity`` can be overridden for a small
    committed QA cache; production defaults to the existing full shared cache.
    """
    if not isinstance(expected_identity, str) or not expected_identity:
        raise ValueError("An expected committed cache identity is required")
    root = Path(cache_root).expanduser().resolve()
    train, train_identity = _open_split(root, expected_identity, "train")
    try:
        val, val_identity = _open_split(root, expected_identity, "val")
    except BaseException:
        train.close()
        raise
    identity = dict(
        reader="moment_base.data.cache.CachedDataset", cache_identity=expected_identity,
        view="pretrain", splits=dict(train=train_identity, val=val_identity),
    )
    try:
        from compat.task_data import TaskView, build_tasks
        specs, task_train, _ = build_tasks(train.view.cache)
        # EMA uses nearest-code hits. The old EMA entry deliberately disables
        # supervised per-patch targets while retaining TRAIN-only class sizes.
        task_train = task_train.without_targets()
        task_val = TaskView(val.view, task_train.source_routes)
        task_val._supervised = False
        identity["codebooks"] = specs
        return CachedRows(task_train, specs), CachedRows(task_val, specs), identity
    except BaseException:
        train.close()
        val.close()
        raise


class _EpochBatches(Sampler):
    def __init__(self, dataset, batch_size, seed, consumed_samples, epochs, order_dir):
        self.dataset, self.batch_size, self.seed = dataset, batch_size, seed
        self.consumed_samples, self.epochs = consumed_samples, epochs
        self.order_dir = Path(order_dir).expanduser().resolve()
        cache_root = dataset.view.cache.root.resolve()
        if self.order_dir.is_relative_to(cache_root) or cache_root.is_relative_to(self.order_dir):
            raise ValueError("Epoch order directory must be separate from the shared cache")

    def __len__(self):
        rows = len(self.dataset)
        epoch, offset = divmod(self.consumed_samples, rows)
        if epoch == self.epochs:
            return 0
        first = (rows - offset + self.batch_size - 1) // self.batch_size
        return first + (self.epochs - epoch - 1) * ((rows + self.batch_size - 1) // self.batch_size)

    def __iter__(self):
        rows = len(self.dataset)
        epoch, offset = divmod(self.consumed_samples, rows)
        while epoch < self.epochs:
            with EpochOrder(self.dataset.view.cache, "pretrain", epoch,
                            self.order_dir, self.seed) as order:
                if len(order.indices) != rows:
                    raise ValueError("Epoch permutation length differs from TRAIN")
                print(f"TRAIN_ORDER epoch={epoch + 1} rows={rows} mode={order.mode} "
                      f"identity={order.identity}", flush=True)
                for start in range(offset, rows, self.batch_size):
                    yield order.indices[start:min(start + self.batch_size, rows)].tolist()
            epoch += 1
            offset = 0


def _loader_options(workers, seed):
    if type(workers) is not int or workers < 0:
        raise ValueError("workers must be a nonnegative integer")
    options = dict(
        num_workers=workers, generator=torch.Generator().manual_seed(seed),
        pin_memory=torch.cuda.is_available(),
    )
    if workers:
        options.update(multiprocessing_context="spawn", prefetch_factor=1)
    return options


def make_train_loader(dataset, batch_size, seed, consumed_samples, epochs, workers, order_dir):
    """Yield exactly the remaining full epochs; each epoch keeps its own tail.

    ``consumed_samples`` counts real samples already used by the optimizer,
    including short final batches. Prefetched samples never advance this cursor.
    EpochOrder takes zero-based epochs and owns its immutable permutations here.
    """
    arguments = (batch_size, seed, consumed_samples, epochs, workers)
    if any(type(value) is not int for value in arguments):
        raise ValueError("Training loader arguments must be integers")
    if (len(dataset) <= 0 or batch_size < 1 or seed < 0 or epochs < 1 or workers < 0
            or not 0 <= consumed_samples <= epochs * len(dataset)):
        raise ValueError("Invalid finite epoch loader arguments")
    if not isinstance(dataset, CachedRows) or dataset.view.split != "train":
        raise ValueError("Training requires the committed pretrain TRAIN dataset")
    return DataLoader(
        dataset, batch_sampler=_EpochBatches(dataset, batch_size, seed, consumed_samples,
                                            epochs, order_dir),
        collate_fn=_collate_rows,
        **_loader_options(workers, seed),
    )


def make_val_loader(dataset, batch_size, workers):
    """Read the complete committed VAL split in fixed order, including its tail."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("Validation batch_size must be a positive integer")
    if not isinstance(dataset, CachedRows) or dataset.view.split != "val":
        raise ValueError("Validation requires the committed pretrain VAL dataset")
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False,
                      collate_fn=_collate_rows,
                      **_loader_options(workers, 0))


def _collate_rows(rows):
    """Keep legacy per-row bank/code-limit/sample identity metadata intact."""
    return rows

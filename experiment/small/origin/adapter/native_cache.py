"""Feed committed pretraining windows and their stored validity masks into MOMENT."""
import math
import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from moment_base.data.cache import open_cache
from moment_base.data.sampler import EpochOrder


EXPECTED_CACHE = "87ace257e9edb4306aa631e78a4dd25239722e4d8ed59e1e488e6f2bcaa319c2"


class NativeBatch(NamedTuple):
    timeseries: torch.Tensor
    input_mask: torch.Tensor


def _collate(rows):
    values = np.stack([row["x"] for row in rows])
    valid = np.stack([row["x_valid"] for row in rows])
    if values.shape != (len(rows), 1, 512) or valid.shape != values.shape:
        raise ValueError("Expected fixed univariate 512-point pretraining windows and masks")
    if valid.dtype != np.bool_ or not np.issubdtype(values.dtype, np.floating):
        raise ValueError("Unexpected cached window or mask dtype")
    if not np.isfinite(values).all():
        raise ValueError("Non-finite values in a prepared pretraining window")
    return NativeBatch(torch.from_numpy(values).float(), torch.from_numpy(valid[:, 0, :]))


class _WindowLoader:
    def __init__(self, dataset, batch_size, workers, seed, order_dir):
        if batch_size < 1 or workers < 0 or seed < 0:
            raise ValueError("Invalid loader batch size, worker count or seed")
        self.dataset = dataset
        self.batch_size = batch_size
        self.num_workers = workers
        self.seed = seed
        self.order_dir = order_dir
        self.next_epoch = 0

    def __len__(self):
        return math.ceil(len(self.dataset) / self.batch_size)

    def _batches(self, indices):
        # Workers collate tensors before IPC. Never send whole per-sample metadata
        # dictionaries back to the trainer. Spawn reopens worker-local SQLite/mmap.
        options = {"multiprocessing_context": "spawn", "prefetch_factor": 1} if self.num_workers else {}
        return DataLoader(
            self.dataset, batch_size=self.batch_size, sampler=indices,
            num_workers=self.num_workers, collate_fn=_collate, pin_memory=True,
            generator=torch.Generator().manual_seed(self.seed), drop_last=False, **options,
        )

    def __iter__(self):
        if self.dataset.split == "val":
            yield from self._batches(range(len(self.dataset)))
            return
        epoch = self.next_epoch
        existing_root = os.environ.get("MOMENT_EXISTING_ORDERS") or None
        with EpochOrder(self.dataset.cache, "pretrain", epoch, self.order_dir,
                        self.seed, existing_root=existing_root) as order:
            print(f"TRAIN_ORDER epoch={epoch+1} mode={order.mode} identity={order.identity} "
                  f"directory={order.directory}", flush=True)
            yield from self._batches(order.iter_from(0))
        self.next_epoch += 1


class SharedPretrain:
    def __init__(self, cache_root, expected_identity=EXPECTED_CACHE):
        self.cache = open_cache(Path(cache_root).resolve(), full_verify=False)
        try:
            if self.cache.identity != expected_identity:
                raise ValueError(f"Unexpected shared cache identity: {self.cache.identity}, expected {expected_identity}")
            indexes = self.cache.manifest.get("dataset_indexes", {}).get("pretrain", {})
            self.views = {}
            for split in ("train", "val"):
                index = indexes.get(split)
                if not index or "spans" not in index or not index.get("identity") or index.get("count", 0) <= 0:
                    raise ValueError(f"Missing committed pretrain/{split} window index in {self.cache.root}")
                self.views[split] = self.cache.dataset("pretrain", split)
        except BaseException:
            self.close()
            raise

    def summary(self):
        info = dict(cache_identity=self.cache.identity, cache_path=str(self.cache.root))
        for split, dataset in self.views.items():
            info[f"{split}_samples"] = len(dataset)
            info[f"{split}_view_identity"] = dataset.identity
        return info

    def loader(self, split, *, batch_size, workers, seed, order_dir):
        if split not in self.views:
            raise ValueError(f"Only TRAIN and VAL are used for pretraining, got {split!r}")
        return _WindowLoader(self.views[split], batch_size, workers, seed, order_dir)

    def close(self):
        self.cache.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

"""Use the committed Base cache without preparing data or changing its splits.

Only bounded sample reads validate the adapter contract at startup. Every later
sample is checked as it is requested; the immutable cache remains authoritative
for source ownership, observations, scaling and sample identities.
"""
from __future__ import annotations

import importlib
import operator
from pathlib import Path
import sys

import numpy as np


def connect_shared(base_parent, cache_root, full_verify=False):
    """Import Base from the explicit parent and open an existing cache read-only.

    ``base_parent`` contains ``moment_base/`` (the version-local cache_reader).
    An already imported installation from another directory is refused instead
    of silently mixing source code with a different cache implementation.
    """
    parent = Path(base_parent).expanduser().resolve()
    expected = parent / "moment_base" / "data" / "cache.py"
    if not expected.is_file():
        raise ValueError(f"Base parent must contain moment_base/data/cache.py: {parent}")
    if str(parent) not in sys.path:
        sys.path.insert(0, str(parent))
    module = importlib.import_module("moment_base.data.cache")
    actual = Path(module.__file__).resolve()
    if actual != expected.resolve():
        raise RuntimeError(f"moment_base cache imported from {actual}; expected {expected}")
    return module.open_cache(Path(cache_root).expanduser().resolve(), full_verify=full_verify)


class _CheckedView:
    """A spawn-picklable, lazy check around the unchanged prepared dataset."""

    def __init__(self, dataset, cache, split):
        self._dataset, self.cache = dataset, cache
        self.identity = dataset.identity
        self.view, self.split = "pretrain", split

    def __len__(self):
        return len(self._dataset)

    def __getitem__(self, index):
        sample = self._dataset[index]
        if not isinstance(sample, dict):
            raise ValueError("Shared pretrain examples must be dictionaries")
        x, valid = sample.get("x"), sample.get("x_valid")
        if (not isinstance(x, np.ndarray) or x.shape != (1, 512)
                or not np.issubdtype(x.dtype, np.floating)):
            raise ValueError("Shared pretrain x must be a floating array with shape [1,512]")
        if not isinstance(valid, np.ndarray) or valid.shape != x.shape or valid.dtype != np.bool_:
            raise ValueError("Shared pretrain x_valid must be boolean with shape [1,512]")
        if not np.isfinite(x).all():
            raise ValueError("Prepared shared pretrain values must be finite")
        if sample.get("view_identity") != self.identity:
            raise ValueError("Shared sample view identity differs from its prepared dataset")
        if sample.get("sample_id") != f"{self.identity}:{int(index)}":
            raise ValueError("Shared sample identity differs from its prepared index")
        if not isinstance(sample.get("scaler_identity"), str) or not sample["scaler_identity"]:
            raise ValueError("Shared sample must retain its prepared scaler identity")
        return sample


def get_views(cache):
    """Return nonempty fixed pretrain TRAIN and VAL without rebuilding anything."""
    if not isinstance(getattr(cache, "identity", None), str) or not cache.identity:
        raise ValueError("Shared cache must have a committed identity")
    views = []
    for split in ("train", "val"):
        dataset = cache.dataset("pretrain", split)
        if not len(dataset):
            raise ValueError(f"Shared pretrain {split} is empty; both views must be nonempty")
        if (getattr(dataset, "view", None) != "pretrain"
                or getattr(dataset, "split", None) != split
                or not isinstance(getattr(dataset, "identity", None), str)
                or not dataset.identity):
            raise ValueError(f"Shared pretrain {split} has an invalid view identity")
        checked = _CheckedView(dataset, cache, split)
        checked[0]  # One example per view: inspection never scans a whole dataset.
        views.append(checked)
    if views[0].identity == views[1].identity:
        raise ValueError("Prepared train and val view identities must differ")
    return tuple(views)


class _CheckedIndices:
    """Stream an existing order or cursor without expanding it into a list."""

    def __init__(self, indices, count):
        self.indices, self.count = indices, count

    def __iter__(self):
        for value in self.indices:
            if isinstance(value, (bool, np.bool_)):
                raise ValueError("Shared dataset indices must be integers")
            try:
                index = operator.index(value)
            except TypeError as exc:
                raise ValueError("Shared dataset indices must be integers") from exc
            if not 0 <= index < self.count:
                raise ValueError(f"Shared dataset index outside fixed view: {index}")
            yield index


def make_loader(dataset, indices, batch_size, workers, seed):
    """Yield lists of original examples, preserving the order and final tail.

    Worker startup uses a private torch generator, leaving model/global RNG
    state untouched. Spawn workers reopen their own read-only cache handles.
    ``indices`` may be ``EpochOrder.iter_from(consumed)`` and stays streaming.
    """
    for name, value, lower in (("batch_size", batch_size, 1), ("workers", workers, 0), ("seed", seed, 0)):
        if type(value) is not int or value < lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    import torch
    from torch.utils.data import DataLoader

    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        sampler=_CheckedIndices(indices, len(dataset)),
        batch_size=batch_size,
        num_workers=workers,
        collate_fn=list,
        drop_last=False,
        generator=generator,
        multiprocessing_context="spawn" if workers else None,
    )


def open_order(cache, run_dir, seed):
    """Open or commit the run-owned, bounded mmap order for pretrain epoch 0."""
    from moment_base.data.sampler import EpochOrder

    root = (Path(run_dir).expanduser() / "orders").resolve()
    shared = Path(cache.root).resolve()
    if root.is_relative_to(shared) or shared.is_relative_to(root):
        raise ValueError("Order directory must be run-owned and separate from shared cache")
    return EpochOrder(cache, "pretrain", 0, root, seed)

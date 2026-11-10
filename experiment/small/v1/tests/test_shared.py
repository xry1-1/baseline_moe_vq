"""Read-only adapter checks using an actually prepared, tiny public-format cache."""
import hashlib
import importlib
from pathlib import Path
import pickle
import shutil
import sqlite3
import sys
import unittest
import uuid

import numpy as np
import torch


EXPERIMENT = Path(__file__).resolve().parents[1]
WORK = EXPERIMENT / "tests" / "_scratch"
BASE_PARENT = EXPERIMENT / "cache_reader"
sys.path.insert(0, str(EXPERIMENT))
sys.path.insert(0, str(BASE_PARENT))


def snapshot(root):
    return {
        path.relative_to(root).as_posix(): (
            path.stat().st_size,
            path.stat().st_mtime_ns,
            hashlib.sha256(path.read_bytes()).hexdigest(),
        )
        for path in root.rglob("*") if path.is_file()
    }


class ContractDataset:
    """Tiny protocol fixture with a huge logical length to catch eager scans."""
    def __init__(self, split, *, malformed=False, empty=False):
        self.split, self.view = split, "pretrain"
        self.identity = "view-" + split
        self.calls = []
        self.malformed, self.empty = malformed, empty

    def __len__(self):
        return 0 if self.empty else 10_000_000

    def __getitem__(self, index):
        self.calls.append(index)
        return dict(
            x=np.zeros((1, 511 if self.malformed else 512), np.float32),
            x_valid=np.ones((1, 512), bool),
            sample_id=f"{self.identity}:{index}",
            view_identity=self.identity,
            scaler_identity="fixed-scaler",
        )


class ContractCache:
    identity = "fixed-cache"

    def __init__(self, **kwargs):
        self.views = {split: ContractDataset(split, **kwargs) for split in ("train", "val")}

    def dataset(self, view, split):
        if view != "pretrain":
            raise AssertionError("Adapter changed the prepared view")
        return self.views[split]


class AdapterAvailabilityTests(unittest.TestCase):
    def test_adapter_can_connect_to_the_existing_shared_cache(self):
        self.assertIsNotNone(importlib.util.find_spec("shared"), "Shared cache adapter is missing")


class SharedAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.shared = importlib.import_module("shared")
        from moment_base.data.prepare import prepare_cache
        cls.root = WORK / ("shared_adapter_fixture_" + uuid.uuid4().hex)
        cls.root.mkdir(parents=True)
        cls.addClassCleanup(cls.cleanup_fixture)
        raw = cls.root / "raw"
        source = raw / "forecasting" / "autoformer" / "weather.csv"
        source.parent.mkdir(parents=True)
        source.write_text("date,A,OT\n" + "".join(
            f"2000-{i},{'' if i in (5, 850) else i},{2*i}\n" for i in range(1200)
        ), encoding="utf-8")
        cls.version = prepare_cache(raw, cls.root / "prepared", {"chunk_size": 37})
        cls.before = snapshot(cls.version)

    @classmethod
    def cleanup_fixture(cls):
        # All mmap handles and SQLite connections are closed by individual tests.
        resolved = cls.root.resolve()
        if not resolved.is_relative_to(WORK.resolve()) or resolved == WORK.resolve():
            raise AssertionError(f"Refusing to clean fixture outside tests/_scratch: {resolved}")
        shutil.rmtree(cls.root)

    def test_connect_reads_prepared_scaler_masks_and_fixed_splits_without_writes(self):
        with self.shared.connect_shared(BASE_PARENT, self.version, full_verify=True) as cache:
            train, val = self.shared.get_views(cache)
            self.assertEqual((len(train), len(val)), (658, 2))
            self.assertNotEqual(train.identity, val.identity)
            a, b = train[0], val[0]
            self.assertEqual(a["raw_range"], [0, 512])
            self.assertEqual(b["raw_range"], [840, 960])
            self.assertEqual(a["scaler_identity"], b["scaler_identity"])
            self.assertEqual(a["x"].shape, (1, 512))
            self.assertEqual(a["x_valid"].dtype, np.dtype(bool))
            self.assertFalse(a["x_valid"][0, 5])
            self.assertEqual(a["x"][0, 5], 0)
            self.assertTrue(np.all(b["x"][0, :392] == 0))
            self.assertFalse(b["x_valid"][0, :392].any())
            self.assertFalse(b["x_valid"][0, 402])
            fit = np.delete(np.arange(840, dtype=np.float64), 5)
            expected = (959 - fit.mean()) / fit.std(ddof=0)
            self.assertAlmostEqual(float(b["x"][0, -1]), expected, places=5)
            self.assertTrue(all(not mmap.flags.writeable for mmap in cache._maps.values()))
            with self.assertRaises(sqlite3.OperationalError):
                cache.tables.connection.execute("CREATE TABLE adapter_must_not_write (x INTEGER)")
        self.assertEqual(snapshot(self.version), self.before)

    def test_connect_rejects_import_from_a_different_base_parent(self):
        with self.assertRaisesRegex(ValueError, "moment_base"):
            self.shared.connect_shared(self.root, self.version)
        other_base = self.root / "other-base"
        cache_file = other_base / "moment_base" / "data" / "cache.py"
        cache_file.parent.mkdir(parents=True)
        cache_file.write_text("# Another checkout; never execute this source.\n", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "imported from"):
            self.shared.connect_shared(other_base, self.version)

    def test_get_views_checks_bounded_samples_and_rejects_empty_or_wrong_shape(self):
        cache = ContractCache()
        train, val = self.shared.get_views(cache)
        self.assertEqual((len(train), len(val)), (10_000_000, 10_000_000))
        self.assertLessEqual(sum(len(v.calls) for v in cache.views.values()), 4)
        self.assertEqual(train[3]["sample_id"], "view-train:3")
        with self.assertRaisesRegex(ValueError, "empty|nonempty"):
            self.shared.get_views(ContractCache(empty=True))
        with self.assertRaisesRegex(ValueError, "512|shape"):
            self.shared.get_views(ContractCache(malformed=True))
        cache.views["train"].malformed = True
        with self.assertRaisesRegex(ValueError, "512|shape"):
            train[5]

    def test_loader_preserves_list_examples_order_tail_and_global_rng(self):
        with self.shared.connect_shared(BASE_PARENT, self.version) as cache:
            train, _ = self.shared.get_views(cache)
            torch.manual_seed(123)
            before_rng = torch.get_rng_state().clone()
            loader = self.shared.make_loader(train, iter([9, 3, 1, 8, 2]), 3, 0, 13)
            batches = list(loader)
            self.assertEqual([len(batch) for batch in batches], [3, 2])
            self.assertTrue(all(isinstance(batch, list) for batch in batches))
            self.assertEqual([row["sample_id"] for batch in batches for row in batch],
                             [f"{train.identity}:{i}" for i in (9, 3, 1, 8, 2)])
            self.assertTrue(torch.equal(before_rng, torch.get_rng_state()))
            for batch in batches:
                self.assertEqual(batch[0]["x"].shape, (1, 512))

    def test_loader_validates_configuration_and_out_of_range_indices(self):
        with self.shared.connect_shared(BASE_PARENT, self.version) as cache:
            train, _ = self.shared.get_views(cache)
            for size, workers, seed in [(0, 0, 13), (3, -1, 13), (3, 0, -1), (True, 0, 13)]:
                with self.subTest(size=size, workers=workers, seed=seed), self.assertRaises(ValueError):
                    self.shared.make_loader(train, range(2), size, workers, seed)
            for index in (-1, len(train)):
                with self.subTest(index=index), self.assertRaises((ValueError, IndexError)):
                    list(self.shared.make_loader(train, [index], 3, 0, 13))

    def test_loader_uses_spawn_and_view_pickles_with_its_own_read_only_handles(self):
        with self.shared.connect_shared(BASE_PARENT, self.version) as cache:
            train, _ = self.shared.get_views(cache)
            loader = self.shared.make_loader(train, [0, 1, 2], 2, 1, 13)
            self.assertEqual(loader.multiprocessing_context.get_start_method(), "spawn")
            # The Windows sandbox denies named-pipe creation. Test the spawn
            # serialization contract here; actual loader iteration uses workers0.
            worker_view = pickle.loads(pickle.dumps(loader.dataset))
            try:
                self.assertIsNot(worker_view.cache, cache)
                self.assertEqual(worker_view[2]["sample_id"], train[2]["sample_id"])
                self.assertTrue(all(not mmap.flags.writeable for mmap in worker_view.cache._maps.values()))
            finally:
                worker_view.cache.close()

    def test_order_is_run_owned_mmap_with_resume_cursor_and_complete_tail(self):
        with self.shared.connect_shared(BASE_PARENT, self.version) as cache:
            train, _ = self.shared.get_views(cache)
            run = self.root / "run"
            with self.shared.open_order(cache, run, 13) as order:
                indices = list(order.iter_from(0))
                self.assertEqual(sorted(indices), list(range(658)))
                self.assertIsInstance(order.indices, np.memmap)
                self.assertEqual(order.indices.dtype, np.dtype("uint32"))
                self.assertFalse(order.indices.flags.writeable)
                self.assertEqual(order.metadata["binding"]["epoch"], 0)
                self.assertEqual(order.metadata["binding"]["view"], "pretrain")
                self.assertTrue(Path(order.indices.filename).is_relative_to(run / "orders"))
                resumed = list(self.shared.make_loader(train, order.iter_from(650), 3, 0, 13))
                self.assertEqual([len(batch) for batch in resumed], [3, 3, 2])
                self.assertEqual([row["sample_id"] for batch in resumed for row in batch],
                                 [f"{train.identity}:{i}" for i in indices[650:]])
                identity = order.identity
            with self.shared.open_order(cache, run, 13) as reopened:
                self.assertEqual(reopened.identity, identity)
                self.assertEqual(list(reopened.iter_from(650)), indices[650:])
            with self.assertRaisesRegex(ValueError, "separate|shared|run-owned"):
                self.shared.open_order(cache, self.version, 13)
        self.assertEqual(snapshot(self.version), self.before)


if __name__ == "__main__":
    unittest.main()

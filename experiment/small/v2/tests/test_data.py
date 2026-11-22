"""Check task routing against a real v1 cache with held-out labels."""
from pathlib import Path
import shutil
import sys
import unittest
from unittest.mock import patch
from uuid import uuid4

import numpy as np

V2 = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(V2), str(V2.parent / "v1" / "cache_reader")]
from moment_base.data.cache import open_cache
from moment_base.data.prepare import prepare_cache


def write_sources(root):
    weather = root / "forecasting/autoformer/weather.csv"
    weather.parent.mkdir(parents=True)
    weather.write_text("date,OT\n" + "".join(f"row-{i},{i}\n" for i in range(800)), encoding="utf-8")
    exchange = weather.with_name("exchange_rate.csv")
    exchange.write_text(weather.read_text(encoding="utf-8"), encoding="utf-8")
    tsf = root / "forecasting/monash"
    tsf.mkdir(parents=True)
    for frequency in ("half_hourly", "monthly"):
        series = "".join(f"sample{case}:" + ",".join(str(i) for i in range(600 + 120 * (case % 2))) + "\n"
                         for case in range(6))
        (tsf / f"{frequency}.tsf").write_text(
            f"@attribute series_name string\n@frequency {frequency}\n@data\n" + series,
            encoding="utf-8",
        )
    anomaly = root / "anomaly_detection/example/labelled.out"
    anomaly.parent.mkdir(parents=True)
    anomaly.write_text("value,label\n" + "".join(
        f"{i},{int(i in (5, 80, 119))}\n" for i in range(120)
    ), encoding="utf-8")
    classes = root / "classification/uea/ArrowHead"
    classes.mkdir(parents=True)
    header = (
        "@problemName ArrowHead\n@timestamps false\n@univariate true\n"
        "@dimensions 1\n@seriesLength 512\n@classLabel true A B C\n@data\n"
    )
    for split, labels in (("TRAIN", "ABABAC"), ("TEST", "C")):
        cases = "".join(",".join(str(i + j) for i in range(512)) + f":{label}\n"
                        for j, label in enumerate(labels))
        (classes / f"ArrowHead_{split}.ts").write_text(header + cases, encoding="utf-8")


class TaskDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent / ("fixture-" + uuid4().hex[:8])
        root.mkdir()
        cls.addClassCleanup(cls.remove_fixture, root)
        write_sources(root / "raw")
        cls.cache_path = prepare_cache(root / "raw", root / "cache", {})

    @staticmethod
    def remove_fixture(root):
        if root.resolve().parent != Path(__file__).resolve().parent or not root.name.startswith("fixture-"):
            raise ValueError("Refusing to remove a non-fixture path")
        shutil.rmtree(root)

    def test_build_tasks_preserves_each_pretrain_view(self):
        import data

        with open_cache(self.cache_path) as cache:
            specs, train, val = data.build_tasks(cache)
            for actual, split in ((train, "train"), (val, "val")):
                original = cache.dataset("pretrain", split)
                self.assertEqual(len(actual), len(original))
                self.assertEqual(actual.identity, original.identity)
                for index, row in enumerate(actual):
                    native = original[index]
                    self.assertEqual(row["sample_id"], native["sample_id"])
                    self.assertEqual(row["raw_range"], native["raw_range"])
                    np.testing.assert_array_equal(row["x"], native["x"])
                    np.testing.assert_array_equal(row["x_valid"], native["x_valid"])
                    np.testing.assert_array_equal(row["raw_positions"], native["raw_positions"])
                    self.assertIn(row["bank"], specs)
                    self.assertEqual(row["code_targets"].dtype, np.dtype("int64"))
                    self.assertEqual(row["code_targets"].shape, (64,))
                    if split == "val":
                        np.testing.assert_array_equal(row["code_targets"], -1)

    def test_forecast_and_imputation_routes_preserve_windows(self):
        import data

        with open_cache(self.cache_path) as cache:
            specs, train, val = data.build_tasks(cache)
            weather = [row for row in train if row["source_id"].endswith("/weather.csv")]
            self.assertEqual(weather[0]["raw_range"], [0, 512])
            self.assertEqual(weather[1]["raw_range"], [1, 513])
            self.assertEqual(specs[weather[0]["bank"]]["task"], "forecast")
            self.assertEqual(specs[weather[1]["bank"]]["task"], "imputation")
            self.assertEqual(specs[weather[0]["bank"]]["size"], 86)
            self.assertEqual(specs[weather[1]["bank"]]["size"], 86)
            self.assertEqual(weather[0]["code_limit"], 86)
            self.assertEqual(weather[1]["code_limit"], 86)
            weather_val = next(row for row in val if row["source_id"].endswith("/weather.csv"))
            self.assertEqual(weather_val["raw_range"], [560, 640])
            self.assertEqual(weather_val["code_limit"], 14)
            self.assertEqual(weather_val["bank"], weather[0]["bank"])
            self.assertEqual(specs[weather_val["bank"]]["min_window_size"], 14)
            self.assertEqual(specs[weather_val["bank"]]["distinct_window_sizes"], 2)
            self.assertNotEqual(weather[0]["bank"], weather[1]["bank"])
            np.testing.assert_array_equal(weather[0]["code_targets"], -1)
            exchange = next(row for row in train if row["source_id"].endswith("/exchange_rate.csv"))
            self.assertNotEqual(exchange["bank"], weather[0]["bank"])
            self.assertEqual(specs[exchange["bank"]]["size"], 256)
            self.assertEqual(exchange["code_limit"], 256)

    def test_tsf_source_cadence_and_monthly_fallback(self):
        import data

        with open_cache(self.cache_path) as cache:
            specs, train, val = data.build_tasks(cache)
            half_hourly = [spec for spec in specs.values() if spec.get("dataset_id") == "half_hourly"]
            monthly = [spec for spec in specs.values() if spec.get("dataset_id") == "monthly"]
            self.assertEqual({spec["task"] for spec in half_hourly}, {"forecast", "imputation"})
            self.assertEqual({spec["task"] for spec in monthly}, {"forecast", "imputation"})
            self.assertEqual(len(half_hourly), 2)
            for spec in half_hourly:
                self.assertEqual(spec["size"], 360)
                self.assertEqual(spec["min_window_size"], 300)
                self.assertEqual(spec["distinct_window_sizes"], 2)
            limits_by_bank = {}
            for view in (train, val):
                for row in view:
                    if row["source_id"].endswith("/half_hourly.tsf"):
                        self.assertEqual(row["x"].shape, (1, 512))
                        self.assertEqual(specs[row["bank"]]["cadence_seconds"], 1800)
                        self.assertEqual(row["code_limit"], row["raw_range"][1] // 2)
                        limits_by_bank.setdefault(row["bank"], set()).add(row["code_limit"])
            self.assertIn({300, 360}, limits_by_bank.values())
            for spec in monthly:
                self.assertIsNone(spec["cadence_seconds"])
                self.assertEqual(spec["size"], 256)
                self.assertTrue(spec["size_reason"])

    def test_class_slots_and_anomaly_labels_use_only_train(self):
        import data

        with open_cache(self.cache_path) as cache:
            specs, train, val = data.build_tasks(cache)
            cls_train = [row for row in train if "ArrowHead" in row["source_id"]]
            cls_val = next(row for row in val if "ArrowHead" in row["source_id"])
            self.assertEqual(len(cls_train), 5)
            self.assertEqual(specs[cls_val["bank"]]["size"], 2)
            self.assertEqual(specs[cls_val["bank"]]["labels"], ["A", "B"])
            self.assertEqual(cls_train[0]["bank"], cls_val["bank"])
            self.assertIsNone(cls_train[0].get("code_limit"))
            np.testing.assert_array_equal(cls_train[0]["code_targets"], 0)
            np.testing.assert_array_equal(cls_train[1]["code_targets"], 1)
            np.testing.assert_array_equal(cls_val["code_targets"], -1)
            anomaly = next(row for row in train if row["source_id"].endswith(".out"))
            anomaly_val = next(row for row in val if row["source_id"].endswith(".out"))
            self.assertEqual(specs[anomaly["bank"]]["size"], 2)
            self.assertIsNone(anomaly.get("code_limit"))
            self.assertEqual(anomaly["raw_range"], [0, 72])
            np.testing.assert_array_equal(anomaly["code_targets"][:55], -1)
            np.testing.assert_array_equal(anomaly["code_targets"][55:], [1] + [0] * 8)
            np.testing.assert_array_equal(anomaly_val["code_targets"], -1)

    def test_memory_view_routes_train_without_reading_raw_labels(self):
        import data

        with open_cache(self.cache_path) as cache:
            _, train, _ = data.build_tasks(cache)
            label_index, labelled = next((i, row) for i, row in enumerate(train)
                                         if row["source_id"].endswith(".out"))
            raw = cache.raw

            def reject_label_read(ref, *args, **kwargs):
                if ref["source_id"].endswith(".out"):
                    self.fail("Final memory reads must not request the raw anomaly labels")
                return raw(ref, *args, **kwargs)

            with patch.object(cache, "raw", side_effect=reject_label_read):
                memory = train.without_targets()
                result = memory[label_index]
            self.assertEqual(len(memory), len(train))
            self.assertEqual(memory.identity, train.identity)
            self.assertEqual(result["bank"], labelled["bank"])
            self.assertEqual(result["sample_id"], labelled["sample_id"])
            np.testing.assert_array_equal(result["code_targets"], -1)
            self.assertTrue((train[label_index]["code_targets"] >= 0).any())


if __name__ == "__main__":
    unittest.main()

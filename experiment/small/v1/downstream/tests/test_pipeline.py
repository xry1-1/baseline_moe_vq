"""Actual tiny cache -> pretrained VQ/MoE -> head fitting -> committed TEST metrics.

These are software fixtures, not measurements on the scientific datasets whose
names are used to exercise the mandatory downstream exclusion boundary.
"""
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import uuid

import torch

DOWNSTREAM = Path(__file__).resolve().parents[1]
V1 = DOWNSTREAM.parent
SCRATCH = DOWNSTREAM / "tests/_scratch"
sys.path.insert(0, str(DOWNSTREAM / "vendor"))
sys.path.insert(0, str(DOWNSTREAM))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remove_fixture(path, allowed):
    path, allowed = path.resolve(), allowed.resolve()
    if path == allowed or not path.is_relative_to(allowed) or not path.is_relative_to(V1):
        raise AssertionError(f"Refusing fixture cleanup outside version directory: {path}")
    if path.exists():
        shutil.rmtree(path)


def write_ts(root, name):
    folder = root / "classification/uea" / name
    folder.mkdir(parents=True)
    header = (f"@problemName {name}\n@timestamps false\n@univariate true\n"
              "@dimensions 1\n@seriesLength 512\n@classLabel true A B\n@data\n")
    for split, count in (("TRAIN", 6), ("TEST", 2)):
        rows = []
        for case in range(count):
            values = ",".join(f"{math.sin(i / 11 + case) + (case % 2):.6f}" for i in range(512))
            rows.append(values + (":A\n" if case % 2 == 0 else ":B\n"))
        (folder / f"{name}_{split}.ts").write_text(header + "".join(rows), encoding="utf-8")


class ActualPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from moment_base.data.prepare import prepare_cache

        torch.set_num_threads(1)
        tag = "pipeline-" + uuid.uuid4().hex
        cls.root = SCRATCH / tag
        cls.pretrain_run = V1 / "runs" / ("test-" + tag)
        cls.root.mkdir(parents=True)
        cls.reference = V1 / "data/active_cache.json"
        cls.original_reference = cls.reference.read_bytes() if cls.reference.exists() else None
        cls.addClassCleanup(cls.cleanup_fixtures)
        weather = cls.root / "raw/forecasting/autoformer/weather.csv"
        weather.parent.mkdir(parents=True)
        weather.write_text("date,A,OT\n" + "".join(
            f"2000-{i},{math.sin(i / 17) + i / 1000},{math.cos(i / 13) + i / 700}\n"
            for i in range(1200)), encoding="utf-8")
        # Both excluded datasets really exist in the prepared cache, rather than
        # merely checking name filters against an absent dataset.
        write_ts(cls.root / "raw", "FaceDetection")
        write_ts(cls.root / "raw", "InsectWingBeat")
        write_ts(cls.root / "raw", "ArrowHead")
        cls.cache_path = prepare_cache(cls.root / "raw", cls.root / "shared", {})
        cls.config = cls.root / "tiny-small.json"
        cls.config.write_text(json.dumps(dict(
            d_model=16, d_ff=32, d_kv=8, num_layers=1, num_heads=2,
            feed_forward_proj="gated-gelu", dropout_rate=0., patch_dropout=0.,
            head_dropout=0., vocab_size=32, orth_gain=None,
            seq_len=512, patch_len=8, patch_stride_len=8)), encoding="utf-8")
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PYTHONIOENCODING"] = "utf-8"
        cls.environment = environment
        command = [sys.executable, "-B", str(V1 / "train.py"),
                   "--cache", str(cls.cache_path), "--small-config", str(cls.config),
                   "--run", str(cls.pretrain_run), "--effective-batch", "384", "--micro-batch", "128",
                   "--workers", "0", "--device", "cpu", "--precision", "float32",
                   "--checkpoint-every", "1"]
        result = subprocess.run(command, cwd=cls.root, env=environment,
                                capture_output=True, text=True, timeout=180)
        (cls.root / "pretraining.log").write_text(result.stdout + result.stderr, encoding="utf-8")
        if result.returncode:
            raise AssertionError("Actual tiny pretraining failed:\n" + result.stdout + result.stderr)
        if '"event": "complete"' not in result.stdout:
            raise AssertionError("Tiny run did not finish its memory bank and final checkpoint")
        cls.checkpoint = cls.pretrain_run / "checkpoint_final.pt"
        cls.original_checkpoint_sha = sha(cls.checkpoint)

    @classmethod
    def cleanup_fixtures(cls):
        # mmap-backed checkpoint tensors must release their file handles before
        # Windows cleanup; no project/model artifacts are removed here.
        adapter = sys.modules.get("checkpoint_adapter")
        if adapter is not None:
            adapter._LOADED.clear()
        gc.collect()
        remove_fixture(cls.pretrain_run, V1 / "runs")
        remove_fixture(cls.root, SCRATCH)
        if cls.original_reference is None:
            cls.reference.unlink(missing_ok=True)
        else:
            cls.reference.write_bytes(cls.original_reference)

    def test_actual_pretrain_forecast_fit_test_and_metrics_collection(self):
        from checkpoint_adapter import prepare_context
        from moment_base.common import fingerprint
        from moment_base.data.cache import open_cache
        from moment_base.downstream.artifacts import verified_fit, verified_test
        from moment_base.downstream.catalog import plan_jobs
        from moment_base.downstream.collect import collect
        from moment_base.downstream.forecast import run_job
        from run_downstream import exclude_user_datasets, is_excluded

        output = self.pretrain_run / "downstream-pipeline-fit"
        with open_cache(self.cache_path) as cache:
            cfg = json.loads((DOWNSTREAM / "vendor/moment_base/configs/downstream.json").read_text(encoding="utf-8"))
            cfg["model_d_model"] = 16
            full = exclude_user_datasets(plan_jobs(cache, cfg), cache.manifest["groups"])
            self.assertFalse(any(is_excluded(job["dataset_id"]) for job in full["jobs"]))
            excluded = {item["dataset_id"].casefold() for item in full["excluded"]}
            self.assertTrue({"facedetection", "insectwingbeat"}.issubset(excluded))
            job = next(job for job in full["jobs"] if job["kind"] == "long_forecast"
                       and job["dataset_id"] == "weather" and job["horizon"] == 96)
            context = prepare_context(V1, self.checkpoint, cache, output, "cpu", small_config=self.config)
            live = dict(context, cache=cache)
            result = run_job(job, live)
            self.assertEqual(result["status"], "complete")
            self.assertFalse(result["reused"])
            root = output / "jobs" / job["job_id"]
            binding = result["test"]["binding"]
            fit = verified_fit(root, binding)
            test = verified_test(root, binding)
            self.assertIsNotNone(fit)
            self.assertIsNotNone(test)
            self.assertGreater(fit["metadata"]["updates"], 0)
            self.assertEqual(len(fit["metadata"]["validation"]), 5)
            metrics = test["metadata"]["metrics"]
            self.assertTrue(math.isfinite(metrics["mse"]) and metrics["mse"] >= 0)
            self.assertTrue(math.isfinite(metrics["mae"]) and metrics["mae"] >= 0)
            target = cache.dataset("forecast", "test", job["group_id"], 96)
            expected_elements = sum(int(target[i]["y_valid"].sum()) for i in range(len(target)))
            self.assertEqual(metrics["count"], expected_elements)
            self.assertEqual(test["metadata"]["actual_coverage"], test["metadata"]["expected_coverage"])
            self.assertEqual(binding["checkpoint_sha256"], self.original_checkpoint_sha)
            reused = run_job(job, live, "test-only")
            self.assertTrue(reused["reused"])
            self.assertEqual(reused["fit"]["commit_sha256"], fit["commit_sha256"])
            self.assertEqual(reused["test"]["commit_sha256"], test["commit_sha256"])
        # A one-job fixture plan preserves the real metadata and exclusion
        # diagnostics, while avoiding a scientific full-corpus workload.
        plan = dict(full)
        group = dict(next(group for group in full["groups"] if group["group_id"] == job["group_id"]))
        group["jobs"] = [job]
        plan.update(groups=[group], jobs=[job], missing=[], extension=[])
        plan.pop("plan_identity")
        plan["plan_identity"] = fingerprint(plan)
        exported = collect(output, plan, context)
        self.assertEqual(exported["counts"].get("complete"), 1)
        self.assertEqual(exported["counts"].get("excluded"), 2)
        self.assertEqual(sha(self.checkpoint), self.original_checkpoint_sha)
        results = output / "results"
        for name in ("metrics.csv", "coverage.csv", "summary.json", "summary.txt"):
            self.assertTrue((results / name).is_file())
        with (results / "metrics.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        by_metric = {row["metric"]: row for row in rows}
        self.assertIn("mse", by_metric)
        self.assertIn("mae", by_metric)
        self.assertAlmostEqual(float(by_metric["mse"]["value"]), metrics["mse"])
        self.assertTrue(all(row["split"] == "test" and row["dataset"] == "weather" for row in rows))

    def test_cli_plan_from_foreign_cwd_records_both_exclusions(self):
        output_name = "downstream-pipeline-cli"
        result = subprocess.run([
            sys.executable, "-B", str(DOWNSTREAM / "run_downstream.py"), "plan",
            "--cache", str(self.cache_path), "--checkpoint", str(self.checkpoint),
            "--small-config", str(self.config), "--output-name", output_name, "--device", "cpu"],
            cwd=self.root, env=self.environment, capture_output=True, text=True, timeout=90)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        output = self.pretrain_run / output_name
        plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
        context = json.loads((output / "context.json").read_text(encoding="utf-8"))
        self.assertEqual(context["vq_checkpoint_sha256"], self.original_checkpoint_sha)
        self.assertEqual(context["model_config"]["d_model"], 16)
        self.assertEqual(plan["user_excluded_datasets"], ["FaceDetection", "InsectWingBeat"])
        self.assertTrue(plan["jobs"])
        self.assertFalse(any(job["dataset_id"].casefold() in {"facedetection", "insectwingbeat"}
                             for job in plan["jobs"]))
        excluded = {item["dataset_id"].casefold() for item in plan["excluded"]}
        self.assertTrue({"facedetection", "insectwingbeat"}.issubset(excluded))
        self.assertFalse((output / "jobs").exists())

    def test_actual_frozen_vq_features_svm_test_and_classification_csv(self):
        from checkpoint_adapter import prepare_context
        from moment_base.common import fingerprint
        from moment_base.data.cache import open_cache
        from moment_base.downstream.catalog import plan_jobs
        from moment_base.downstream.classification import run_job
        from moment_base.downstream.collect import collect
        from run_downstream import exclude_user_datasets

        output = self.pretrain_run / "downstream-pipeline-classification"
        with open_cache(self.cache_path) as cache:
            cfg = json.loads((DOWNSTREAM / "vendor/moment_base/configs/downstream.json").read_text(encoding="utf-8"))
            cfg["model_d_model"] = 16
            full = exclude_user_datasets(plan_jobs(cache, cfg), cache.manifest["groups"])
            job = next(job for job in full["jobs"] if job["dataset_id"] == "ArrowHead"
                       and job["kind"] == "classification")
            context = prepare_context(V1, self.checkpoint, cache, output, "cpu", small_config=self.config)
            result = run_job(job, dict(context, cache=cache))
            self.assertEqual(result["status"], "complete")
            fit, test = result["fit"], result["test"]
            self.assertEqual(fit["metadata"]["cv"]["fit_samples"], 6)
            self.assertEqual(fit["metadata"]["cv"]["folds"], 3)
            self.assertEqual(fit["metadata"]["embeddings"]["train"]["shape"], [6, 16])
            self.assertEqual(fit["metadata"]["embeddings"]["test"]["shape"], [2, 16])
            metrics = test["metadata"]["metrics"]
            self.assertEqual(metrics["count"], 2)
            self.assertTrue(0 <= metrics["accuracy"] <= 1)
            self.assertEqual(test["metadata"]["actual_coverage"], test["metadata"]["expected_coverage"])
        plan = dict(full)
        group = dict(next(group for group in full["groups"] if group["group_id"] == job["group_id"]))
        group["jobs"] = [job]
        plan.update(groups=[group], jobs=[job], missing=[], extension=[])
        plan.pop("plan_identity")
        plan["plan_identity"] = fingerprint(plan)
        collected = collect(output, plan, context)
        self.assertEqual(collected["counts"].get("complete"), 1)
        with (output / "results/metrics.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["dataset"], "ArrowHead")
        self.assertEqual(rows[0]["metric"], "accuracy")
        self.assertAlmostEqual(float(rows[0]["value"]), metrics["accuracy"])
        self.assertEqual(sha(self.checkpoint), self.original_checkpoint_sha)

    def test_direct_excluded_adapter_returns_before_touching_cache_or_checkpoint(self):
        from moment_base.downstream.classification import run_job

        # An empty context cannot load a checkpoint or cache. All variants must
        # return solely from the actual exclusion gate, before looking either up.
        for name in ("FaceDetection", "UEA/FaceDetection", "InsectWingBeat", "uea/insectwingbeat"):
            with self.subTest(name=name):
                result = run_job(dict(dataset_id=name), {})
                self.assertEqual(result["status"], "excluded")


if __name__ == "__main__":
    unittest.main()

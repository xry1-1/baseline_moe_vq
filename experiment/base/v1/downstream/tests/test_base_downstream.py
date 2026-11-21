"""Exercise the Base program through its real checkpoint and cache boundaries."""
import csv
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
VENDOR = V1.parents[1] / "small/v1/downstream/vendor"
sys.path.insert(0, str(VENDOR))
from moment_base.data.prepare import prepare_cache
from moment_base.downstream.run_parallel import Lease


def write_ts(root, name):
    directory = root / "classification/uea" / name
    directory.mkdir(parents=True)
    header = (
        f"@problemName {name}\n@timestamps false\n@univariate true\n"
        "@dimensions 1\n@seriesLength 512\n@classLabel true A B\n@data\n"
    )
    for split, count in (("TRAIN", 6), ("TEST", 2)):
        rows = []
        for case in range(count):
            values = ",".join(f"{math.sin(i / 11 + case) + case % 2:.6f}" for i in range(512))
            rows.append(values + (":A\n" if case % 2 == 0 else ":B\n"))
        (directory / f"{name}_{split}.ts").write_text(header + "".join(rows), encoding="utf-8")


class BaseDownstreamTests(unittest.TestCase):
    def test_termination_releases_the_operation_and_controller_leases(self):
        root = V1 / "runs" / ("ds-" + uuid.uuid4().hex[:8])
        root.mkdir(parents=True)
        self.addCleanup(self.remove_fixture, root)
        operation = root / "operation.lock"
        controller = root / "downstream-state/controller.lock"
        probe = """
import signal
import sys
from pathlib import Path
from moment_base.downstream.run_parallel import Lease
from moment_base.scripts.run import pool_signals
with Lease(Path(sys.argv[1])), pool_signals(), Lease(Path(sys.argv[2])):
    signal.raise_signal(signal.SIGTERM)
"""
        result = subprocess.run(
            [sys.executable, "-B", "-c", probe, str(operation), str(controller)],
            cwd=root, env=dict(os.environ, PYTHONPATH=str(VENDOR)),
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 143, result.stdout + result.stderr)
        with Lease(operation), Lease(controller):
            self.assertTrue(operation.is_file() and controller.is_file())

    def test_completed_base_run_flows_through_frozen_fit_test_and_collect(self):
        root = V1 / "runs" / ("ds-" + uuid.uuid4().hex[:8])
        root.mkdir(parents=True)
        with self.subTest(fixture=root.name):
            self.addCleanup(self.remove_fixture, root)
            run = root / "pretrain"
            checkpoint = run / "checkpoint_final.pt"
            for name in ("ArrowHead", "FaceDetection", "InsectWingBeat"):
                write_ts(root / "raw", name)
            cache = prepare_cache(root / "raw", root / "shared", {})
            config = root / "model_toy.json"
            config.write_text(json.dumps(dict(
                d_model=16, d_ff=32, d_kv=8, num_layers=1, num_heads=2,
                feed_forward_proj="gated-gelu", dropout_rate=0., patch_dropout=0.,
                head_dropout=0., vocab_size=32, orth_gain=None,
            )), encoding="utf-8")
            env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="1",
                       MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            env.pop("PYTHONPATH", None)
            env.pop("WORKERS", None)

            def call(script, *arguments, expected=0):
                result = subprocess.run(
                    [sys.executable, "-B", str(script), *map(str, arguments)],
                    cwd=root, env=env, capture_output=True, encoding="utf-8", timeout=180,
                )
                self.assertEqual(result.returncode, expected, result.stdout + result.stderr)
                return result

            call(DOWNSTREAM / "run_base_downstream.py", "--help")
            call(V1 / "train.py", "--cache", cache, "--model-config", config, "--run", run,
                 "--epochs", "2", "--effective-batch", "16", "--micro-batch", "8",
                 "--workers", "0", "--device", "cpu", "--precision", "float32")
            original = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            arguments = ("--cache", cache, "--model-config", config,
                         "--checkpoint", checkpoint, "--device", "cpu")
            controller = DOWNSTREAM / "run_base_downstream.py"
            output = run / "downstream-01"
            call(controller, "plan", *arguments)
            plan = json.loads((output / "plan.json").read_text(encoding="utf-8"))
            self.assertEqual(plan["resource_policy"]["workers"], 1)
            self.assertEqual([job["dataset_id"] for job in plan["jobs"]], ["ArrowHead"])
            self.assertIn("FaceDetection", plan["user_excluded_datasets"])
            self.assertIn("InsectWingBeat", plan["user_excluded_datasets"])
            self.assertFalse((output / "jobs").exists())

            call(controller, "plan", *arguments, "--workers", "5",
                 "--output-name", "downstream-five")
            parallel_plan = json.loads((run / "downstream-five/plan.json").read_text(encoding="utf-8"))
            self.assertEqual(parallel_plan["resource_policy"]["workers"], 5)
            self.assertEqual(parallel_plan["jobs"], plan["jobs"])
            self.assertNotEqual(parallel_plan["plan_identity"], plan["plan_identity"])

            call(controller, "test-only", *arguments, expected=3)
            call(controller, "all", *arguments)
            latest = json.loads((output / "downstream-state/latest.json").read_text(encoding="utf-8"))
            summary_path = Path(latest["summary"])
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual((summary["workers"], summary["peak_workers"], summary["stage"]), (1, 1, "all"))
            self.assertEqual(summary["counts"], {"complete": 1})
            result_path, = summary_path.parent.glob("*.result.json")
            result = json.loads(result_path.read_text(encoding="utf-8"))
            self.assertEqual(result["execution_profile"]["outer_workers"], 1)
            self.assertEqual(result["resources"]["gpu_peak_allocated_bytes"], None)
            self.assertEqual(result["jobs"][0]["fit"]["metadata"]["cv"]["fit_samples"], 6)
            with (output / "results/metrics.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 1)
            self.assertEqual((rows[0]["dataset"], rows[0]["split"], rows[0]["metric"]),
                             ("ArrowHead", "test", "accuracy"))
            self.assertEqual(rows[0]["checkpoint_sha256"], original)
            self.assertIn(float(rows[0]["value"]), {0.0, 0.5, 1.0})
            complete_metrics = (output / "results/metrics.csv").read_bytes()
            call(controller, "test-only", *arguments)
            call(controller, "collect", *arguments)
            self.assertEqual((output / "results/metrics.csv").read_bytes(), complete_metrics)
            self.assertEqual(hashlib.sha256(checkpoint.read_bytes()).hexdigest(), original)

            malformed = root / "malformed/checkpoint_final.pt"
            malformed.parent.mkdir()
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            payload["state"]["consumed_samples"] -= 1
            torch.save(payload, malformed)
            result = call(controller, "plan", *arguments, "--checkpoint", malformed, expected=1)
            self.assertIn("finished final checkpoint", result.stderr)

    def remove_fixture(self, path):
        self.assertEqual(path.resolve().parent, (V1 / "runs").resolve())
        self.assertTrue(path.name.startswith("ds-"))
        shutil.rmtree(path)

if __name__ == "__main__":
    unittest.main()

"""Exercise the two-epoch v2 training entry point and refresh resume."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from uuid import uuid4

import torch


V2 = Path(__file__).resolve().parents[1]
V1 = V2.parent / "v1"


def equal_state(left, right):
    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(equal_state(value, right[key]) for key, value in left.items())
    if isinstance(left, (list, tuple)):
        return len(left) == len(right) and all(equal_state(a, b) for a, b in zip(left, right))
    return left == right


class SmallV2TrainingTests(unittest.TestCase):
    def test_resume_preserves_refresh_periods_and_final_state(self):
        self.assertTrue((V2 / "train.py").is_file(), "Missing the Small v2 train entry point")
        token = "training-" + uuid4().hex[:12]
        fixture = V2 / "tests" / token
        runs = V2 / "runs" / token
        fixture.mkdir()
        runs.mkdir(parents=True)
        self.addCleanup(self.remove_fixture, fixture, V2 / "tests")
        self.addCleanup(self.remove_fixture, runs, V2 / "runs")
        raw = fixture / "raw"
        source = raw / "forecasting/autoformer/weather.csv"
        source.parent.mkdir(parents=True)
        source.write_text("date,A,OT\n" + "".join(f"2000-{i},{i},{3*i}\n" for i in range(1200)),
                          encoding="utf-8")
        code = """
from pathlib import Path
import sys
sys.path.insert(0, sys.argv[1])
from moment_base.data.prepare import prepare_cache
print(prepare_cache(Path(sys.argv[2]), Path(sys.argv[3]), {}))
"""
        prepared = self.run_python("-c", code, V1 / "cache_reader", raw, fixture / "shared")
        cache = prepared.stdout.splitlines()[-1].strip()
        config = fixture / "toy.json"
        config.write_text(json.dumps(dict(d_model=16, d_ff=32, d_kv=8, num_layers=1, num_heads=2,
            feed_forward_proj="gated-gelu", vocab_size=32, orth_gain=None,
            dropout_rate=0., patch_dropout=0., head_dropout=0.)), encoding="utf-8")

        def run(name, *args):
            return self.run_python(V2 / "train.py", "--cache", cache, "--model-config", config,
                "--run", runs / name, "--effective-batch", "384", "--micro-batch", "128",
                "--workers", "0", "--device", "cpu", "--precision", "float32",
                "--refresh-every", "2", "--reservoir-size", "32", "--print-every", "1", *args)

        default = self.run_python(V2 / "train.py", "--cache", cache, "--inspect")
        row = json.loads(default.stdout.splitlines()[-1])
        self.assertEqual((row["refresh_every"], row["epochs"], row["d_model"]), (5000, 2, 512))
        first = run("resumed", "--stop-after-updates", "3")
        self.assertIn('"event": "paused"', first.stdout)
        resumed, direct = runs / "resumed", runs / "direct"
        saved = torch.load(resumed / "checkpoint_latest.pt", weights_only=False, map_location="cpu")
        self.assertEqual((saved["state"]["step"], saved["state"]["last_refresh_step"]), (3, 2))
        self.assertFalse((resumed / "checkpoint_final.pt").is_file())
        with (resumed / "loss.csv").open("a", newline="", encoding="utf-8") as handle:
            handle.write("999,999,1,1,1,1,1,1,1\n")
        run("resumed", "--resume")
        log = run("direct")
        self.assertIn('"event": "complete"', log.stdout)
        self.assertIn('"epoch_percent"', log.stdout)
        self.assertIn('"seconds"', log.stdout)
        a, b = [torch.load(path / "checkpoint_final.pt", weights_only=False, map_location="cpu")
                for path in (resumed, direct)]
        self.assertTrue(equal_state(a["model"], b["model"]))
        self.assertEqual(a["state"]["completed_epochs"], 2)
        self.assertEqual(a["state"]["last_refresh_step"], 4)
        for path in (resumed, direct):
            rows = [json.loads(line) for line in (path / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["step"] for row in rows if row["event"] == "codebook_refresh"], [2, 4])
            self.assertTrue((path / "codebook_memory.pt").is_file())
            self.assertTrue((path / "validation_epoch1.json").is_file())
            self.assertTrue((path / "validation_epoch2.json").is_file())
            self.assertFalse((path / "downstream-01").exists())
            memory = torch.load(path / "codebook_memory.pt", weights_only=True, map_location="cpu")
            self.assertEqual(sum(int(bank["memory_counts"].sum()) for bank in memory["banks"].values()),
                             a["binding"]["train_samples"] * 64)
            with (path / "loss.csv").open(encoding="utf-8", newline="") as handle:
                self.assertEqual([int(row["step"]) for row in csv.DictReader(handle)], [1, 2, 3, 4])

    def run_python(self, *args):
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        env.pop("PYTHONPATH", None)
        result = subprocess.run([sys.executable, "-B", *(str(arg) for arg in args)],
                                capture_output=True, text=True, encoding="utf-8", env=env, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result

    def remove_fixture(self, path, parent):
        self.assertEqual(path.resolve().parent, parent.resolve())
        self.assertTrue(path.name.startswith("training-"))
        shutil.rmtree(path)

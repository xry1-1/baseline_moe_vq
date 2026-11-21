"""Exercise Base pretraining and recovery against a tiny real shared cache."""
import csv
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from uuid import uuid4

import torch


V1 = Path(__file__).resolve().parents[1]
SMALL_V1 = V1.parents[1] / "small" / "v1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_losses(path):
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row.pop("seconds")
    return rows


def remove_fixture(path, parent):
    resolved = path.resolve()
    if resolved.parent != parent or not resolved.is_relative_to(V1):
        raise AssertionError(f"Unexpected test fixture path {resolved}")
    shutil.rmtree(resolved)


class BaseTrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        name = f"test-{uuid4().hex}"
        tests_root = V1 / "tests"
        cls.scratch = tests_root / name
        cls.scratch.mkdir()
        cls.addClassCleanup(remove_fixture, cls.scratch, tests_root)
        raw = cls.scratch / "raw"
        source = raw / "forecasting/autoformer/weather.csv"
        source.parent.mkdir(parents=True)
        source.write_text("date,A,OT\n" + "".join(
            f"2000-{i},{i},{2 * i}\n" for i in range(1200)), encoding="utf-8")

        # Build the fixture in a subprocess to keep the shared reader's package
        # imports isolated from suites for Small and downstream.
        result = subprocess.run(
            [sys.executable, "-B", "-c", """
import json
from pathlib import Path
import sys

sys.path.insert(0, sys.argv[1])
from moment_base.data.cache import open_cache
from moment_base.data.prepare import prepare_cache

cache_root = prepare_cache(Path(sys.argv[2]), Path(sys.argv[3]), {})
with open_cache(cache_root) as cache:
    train = cache.dataset("pretrain", "train")
    val = cache.dataset("pretrain", "val")
    train_patches = sum(int(row["x_valid"].reshape(-1, 8).all(axis=1).sum()) for row in train)
    print(json.dumps(dict(root=str(cache_root), train=len(train), val=len(val),
                          train_patches=train_patches)))
""", str(SMALL_V1 / "cache_reader"), str(raw), str(cls.scratch / "shared")],
            cwd=cls.scratch, capture_output=True, text=True, timeout=60,
        )
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        cls.cache = json.loads(result.stdout.splitlines()[-1])
        cls.config = cls.scratch / "model_cpu.json"
        cls.config.write_text(json.dumps(dict(
            d_model=16, d_ff=32, d_kv=8, num_layers=1, num_heads=2,
            feed_forward_proj="gated-gelu", dropout_rate=0., patch_dropout=0.,
            head_dropout=0., vocab_size=32, orth_gain=None,
        )), encoding="utf-8")
        runs_root = V1 / "runs"
        runs_root.mkdir(exist_ok=True)
        cls.runs = runs_root / name
        cls.runs.mkdir()
        cls.addClassCleanup(remove_fixture, cls.runs, runs_root)

    def command(self, run_name, *extra, fixture=True):
        command = [sys.executable, "-B", str(V1 / "train.py"),
                   "--cache", self.cache["root"], "--run", str(self.runs / run_name)]
        if fixture:
            command.extend([
                "--model-config", str(self.config), "--effective-batch", "384",
                "--micro-batch", "128", "--workers", "0", "--device", "cpu",
                "--precision", "float32", "--checkpoint-every", "1",
            ])
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        return subprocess.run(command + list(extra), cwd=self.scratch, env=environment,
                              capture_output=True, text=True, timeout=180)

    def run_cli(self, run_name, *extra, fixture=True):
        result = self.command(run_name, *extra, fixture=fixture)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]

    def test_inspect_defaults_to_two_epochs_and_base_geometry(self):
        records = self.run_cli("inspect", "--inspect", fixture=False)
        report = next(row for row in records if row["event"] == "CACHE_INSPECT_OK")
        self.assertEqual((report["d_model"], report["num_layers"], report["epochs"]), (768, 12, 2))
        self.assertTrue(report["use_vq"])
        self.assertTrue(report["use_moe"])
        self.assertFalse((self.runs / "inspect").exists())
        config = read_json(V1 / "configs" / "model_base.json")
        self.assertEqual(config["transformer_backbone"], "google/flan-t5-base")
        self.assertEqual((config["d_ff"], config["d_kv"], config["num_heads"]), (3072, 64, 12))
        self.assertEqual(config["feed_forward_proj"], "gated-gelu")

    def test_resume_midway_through_second_epoch_matches_uninterrupted_run(self):
        partial = self.run_cli("resumed", "--stop-after-updates", "3")
        resumed = self.runs / "resumed"
        direct = self.runs / "direct"
        self.assertTrue(any(row["event"] == "paused" for row in partial))
        self.assertFalse((resumed / "checkpoint_final.pt").exists())
        paused = torch.load(resumed / "checkpoint_latest.pt", map_location="cpu", weights_only=False)
        self.assertEqual(paused["state"]["completed_epochs"], 1)
        self.assertEqual(paused["state"]["step"], 3)
        self.assertEqual(paused["state"]["consumed_samples_in_epoch"], 384)
        self.assertEqual(paused["state"]["consumed_samples"], self.cache["train"] + 384)
        self.assertEqual(read_json(resumed / "validation_epoch1.json")["consumed_samples"],
                         self.cache["val"])
        self.assertFalse((resumed / "validation_epoch2.json").exists())
        self.assertFalse((resumed / "codebook_memory.pt").exists())

        # A crash can leave a loss row newer than the latest checkpoint.
        loss_path = resumed / "loss.csv"
        with loss_path.open(encoding="utf-8", newline="") as handle:
            fieldnames = csv.DictReader(handle).fieldnames
        with loss_path.open("a", encoding="utf-8", newline="") as handle:
            csv.DictWriter(handle, fieldnames=fieldnames).writerow({"step": 999})
        self.run_cli("resumed", "--resume")
        self.run_cli("direct")
        resumed_final = torch.load(resumed / "checkpoint_final.pt", map_location="cpu",
                                   weights_only=False)
        direct_final = torch.load(direct / "checkpoint_final.pt", map_location="cpu",
                                  weights_only=False)
        self.assertEqual(resumed_final["format"], "shared-vq-base-v1")
        state = resumed_final["state"]
        self.assertEqual((state["phase"], state["completed_epochs"], state["step"]), ("finished", 2, 4))
        self.assertEqual(state["consumed_samples"], self.cache["train"] * 2)
        self.assertEqual(state["consumed_samples_in_epoch"], self.cache["train"])
        self.assertEqual(resumed_final["model"].keys(), direct_final["model"].keys())
        for key, value in resumed_final["model"].items():
            with self.subTest(tensor=key):
                self.assertTrue(torch.equal(value, direct_final["model"][key]))

        rows = read_losses(loss_path)
        self.assertEqual(rows, read_losses(direct / "loss.csv"))
        self.assertEqual([int(row["step"]) for row in rows], [1, 2, 3, 4])
        for row, expected_lr in zip(rows, (1e-4, 7.75e-5, 3.25e-5, 1e-5)):
            self.assertAlmostEqual(float(row["learning_rate"]), expected_lr, places=10)
            self.assertTrue(all(math.isfinite(float(row[key])) for key in (
                "loss", "reconstruction_loss", "vq_loss", "moe_aux_loss",
            )))
        orders = [read_json(path) for path in (resumed / "orders").glob("*.json")]
        self.assertEqual(sorted(order["binding"]["epoch"] for order in orders), [0, 1])
        self.assertEqual(len({order["artifact"]["sha256"] for order in orders}), 2)
        for name in ("validation_epoch1.json", "validation_epoch2.json", "validation.json"):
            validation = read_json(resumed / name)
            self.assertEqual(validation, read_json(direct / name))
            self.assertEqual(validation["consumed_samples"], self.cache["val"])
            self.assertTrue(math.isfinite(validation["loss"]))
        self.assertEqual(read_json(resumed / "validation.json"),
                         read_json(resumed / "validation_epoch2.json"))
        bank = torch.load(resumed / "codebook_memory.pt", map_location="cpu", weights_only=True)
        self.assertGreater(self.cache["train_patches"], 0)
        self.assertEqual(bank["memory_counts"].sum().item(), self.cache["train_patches"])
        self.assertTrue(torch.equal(bank["memory_counts"],
                                    resumed_final["model"]["vq_vae.memory_counts"]))


if __name__ == "__main__":
    unittest.main()

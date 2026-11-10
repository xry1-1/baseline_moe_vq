"""Portable layout and real one-epoch checks; all fixtures stay inside v1."""
import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
import uuid

import torch

HERE = Path(__file__).resolve().parents[1]
BASE_PARENT = HERE / "cache_reader"
SCRATCH = HERE / "tests" / "_scratch"
sys.path.insert(0, str(BASE_PARENT))


def remove_fixture(path, parent):
    resolved, allowed = path.resolve(), parent.resolve()
    if resolved == allowed or not resolved.is_relative_to(allowed):
        raise AssertionError(f"Refusing to clean fixture outside {allowed}: {resolved}")
    if not resolved.is_relative_to(HERE.resolve()):
        raise AssertionError(f"Refusing to clean fixture outside v1: {resolved}")
    if path.exists():
        shutil.rmtree(path)


class OneEpochRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from moment_base.data.prepare import prepare_cache

        tag = "test-" + uuid.uuid4().hex
        cls.root = SCRATCH / tag
        cls.runs = HERE / "runs" / tag
        cls.root.mkdir(parents=True)
        cls.active_reference = HERE / "data" / "active_cache.json"
        cls.previous_reference = (cls.active_reference.read_bytes()
                                  if cls.active_reference.exists() else None)
        cls.addClassCleanup(cls.cleanup_fixtures)
        source = cls.root / "raw/forecasting/autoformer/weather.csv"
        source.parent.mkdir(parents=True)
        source.write_text("date,A,OT\n" + "".join(
            f"2000-{i},{i},{2*i}\n" for i in range(1200)), encoding="utf-8")
        cls.cache = prepare_cache(cls.root / "raw", cls.root / "shared", {})
        cls.config = cls.root / "small.json"
        cls.config.write_text(json.dumps(dict(
            d_model=16, d_ff=32, d_kv=8, num_layers=1, num_heads=2,
            feed_forward_proj="gated-gelu", dropout_rate=0., patch_dropout=0.,
            head_dropout=0., vocab_size=32, orth_gain=None)), encoding="utf-8")

    @classmethod
    def cleanup_fixtures(cls):
        remove_fixture(cls.runs, HERE / "runs")
        remove_fixture(cls.root, SCRATCH)
        if cls.previous_reference is None:
            cls.active_reference.unlink(missing_ok=True)
        else:
            cls.active_reference.write_bytes(cls.previous_reference)

    def command(self, name, *extra):
        return [sys.executable, str(HERE / "train.py"),
                "--cache", str(self.cache), "--small-config", str(self.config),
                "--run", str(self.runs / name), "--effective-batch", "384",
                "--micro-batch", "128", "--workers", "0", "--device", "cpu",
                "--precision", "float32", "--checkpoint-every", "1", *extra]

    def run_cli(self, name, *extra):
        result = subprocess.run(self.command(name, *extra), cwd=self.root,
                                capture_output=True, text=True, timeout=180)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return result.stdout

    def test_real_cache_one_epoch_resume_and_loss_csv(self):
        inspected = self.run_cli("inspect", "--inspect")
        self.assertIn("CACHE_INSPECT_OK", inspected)
        self.assertFalse((self.runs / "inspect").exists())
        paused = self.run_cli("resumed", "--stop-after-updates", "1")
        self.assertIn('"event": "paused"', paused)
        resumed = self.runs / "resumed"
        direct = self.runs / "direct"
        self.assertFalse((resumed / "checkpoint_final.pt").exists())
        # A crash may leave loss rows newer than its committed checkpoint.
        with (resumed / "loss.csv").open("a", newline="") as handle:
            handle.write("999,999,1,1,1,1,1,1,1\n")
        resumed_output = self.run_cli("resumed", "--resume")
        direct_output = self.run_cli("direct")
        self.assertIn('"event": "complete"', resumed_output)
        self.assertNotIn('"event": "loss"', direct_output)  # fewer than 100 updates
        a = torch.load(resumed / "checkpoint_final.pt", map_location="cpu", weights_only=False)
        b = torch.load(direct / "checkpoint_final.pt", map_location="cpu", weights_only=False)
        self.assertEqual(a["state"]["consumed_samples"], a["binding"]["train_samples"])
        self.assertEqual(a["state"]["completed_epochs"], 1)
        self.assertEqual(a["state"]["phase"], "finished")
        self.assertEqual(a["state"]["step"], 2)
        self.assertTrue(all(torch.equal(value, b["model"][key])
                            for key, value in a["model"].items()))
        with (resumed / "loss.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["step"]) for row in rows], [1, 2])
        self.assertTrue((resumed / "codebook_memory.pt").is_file())
        self.assertGreater(a["model"]["vq_vae.memory_counts"].sum().item(), 0)
        start = next(json.loads(line) for line in direct_output.splitlines()
                     if line.startswith("{") and json.loads(line).get("event") == "start")
        self.assertEqual(Path(start["model_source"]).resolve(),
                         HERE / "source" / "moment" / "models" / "moment.py")
        (resumed / "checkpoint_final.pt").unlink()
        self.assertIn('"completed_epochs": 1', self.run_cli("resumed", "--resume"))
        self.assertTrue((resumed / "checkpoint_final.pt").is_file())
        for artifact in self.runs.rglob("*"):
            self.assertTrue(artifact.resolve().is_relative_to((HERE / "runs").resolve()))

    def test_rejects_run_outside_version_runs_before_inspection_or_output(self):
        reference_before = (self.active_reference.read_bytes()
                            if self.active_reference.exists() else None)
        denied = [self.root / "forbidden", HERE / "runs-other" / self.root.name,
                  HERE / "runs", self.runs / ".." / ".." / "tests" / "_scratch" / "escaped"]
        for destination in denied:
            for inspect in (False, True):
                with self.subTest(destination=destination, inspect=inspect):
                    command = self.command("unused", "--run", str(destination))
                    if inspect:
                        command.append("--inspect")
                    result = subprocess.run(command, cwd=self.root, capture_output=True,
                                            text=True, timeout=60)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn("inside experiment/small/v1/runs/", result.stderr)
                    self.assertNotIn("CACHE_INSPECT_OK", result.stdout)
                    if destination.resolve() != (HERE / "runs").resolve():
                        self.assertFalse(destination.exists())
        reference_after = (self.active_reference.read_bytes()
                           if self.active_reference.exists() else None)
        self.assertEqual(reference_after, reference_before)

    def test_relocated_bundle_defaults_and_provenance_need_no_original_base(self):
        # Copy just the deployable local code/config, without any former Base tree.
        bundle = self.root / "relocated" / "experiment" / "small" / "v1"
        bundle.mkdir(parents=True)
        for directory in ("source", "cache_reader", "configs"):
            shutil.copytree(HERE / directory, bundle / directory,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for filename in ("train.py", "engine.py", "shared.py"):
            shutil.copy2(HERE / filename, bundle / filename)
        foreign_cwd = self.root / "foreign-cwd"
        foreign_cwd.mkdir()
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment["MOMENT_BASE_PARENT"] = str(self.root / "missing-original-base")
        result = subprocess.run([sys.executable, str(bundle / "train.py"),
                                 "--cache", str(self.cache), "--inspect"],
                                cwd=foreign_cwd, env=environment,
                                capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        inspected = json.loads(result.stdout.strip())
        config = json.loads((bundle / "configs/model_small.json").read_text(encoding="utf-8"))
        self.assertEqual(inspected["event"], "CACHE_INSPECT_OK")
        self.assertEqual(inspected["d_model"], config["d_model"])
        self.assertEqual(inspected["small_layers"], config["num_layers"])
        self.assertTrue(inspected["use_moe"] and inspected["use_vq"])
        self.assertFalse((bundle / "runs").exists())
        self.assertFalse((foreign_cwd / "data").exists())
        reference = json.loads((bundle / "data/active_cache.json").read_text(encoding="utf-8"))
        self.assertEqual(Path(reference["cache_root"]), self.cache.resolve())
        self.assertEqual(reference["mode"], "read-only")
        self.assertFalse(reference["split_or_scaler_refit"])

        probe = "\n".join([
            "import json, pathlib, sys",
            "bundle = pathlib.Path(sys.argv[1]).resolve()",
            "sys.path.insert(0, str(bundle))",
            "import train",
            "sys.path.insert(0, str(bundle / 'cache_reader'))",
            "import moment.models.moment as model, moment_base.data.cache as cache",
            "paths = []",
            "real_sha = train.sha",
            "def observed_sha(path):",
            "    paths.append(str(pathlib.Path(path).resolve()))",
            "    return real_sha(path)",
            "train.sha = observed_sha",
            "identity = train.code_identity(bundle / 'cache_reader')",
            "print(json.dumps(dict(root=str(train.ROOT), model=model.__file__,",
            "    cache=cache.__file__, identity=identity, hashed=paths)))",
        ])
        provenance = subprocess.run([sys.executable, "-c", probe, str(bundle)],
                                    cwd=foreign_cwd, env=environment,
                                    capture_output=True, text=True, timeout=60)
        self.assertEqual(provenance.returncode, 0, provenance.stdout + provenance.stderr)
        evidence = json.loads(provenance.stdout.strip())
        self.assertEqual(Path(evidence["root"]), bundle / "source")
        self.assertEqual(Path(evidence["model"]).resolve(),
                         bundle / "source/moment/models/moment.py")
        self.assertEqual(Path(evidence["cache"]).resolve(),
                         bundle / "cache_reader/moment_base/data/cache.py")
        self.assertRegex(evidence["identity"], r"^[0-9a-f]{64}$")
        hashed = {Path(path) for path in evidence["hashed"]}
        self.assertIn(bundle / "train.py", hashed)
        self.assertIn(bundle / "source/moment/models/moment.py", hashed)
        self.assertIn(bundle / "cache_reader/moment_base/data/cache.py", hashed)
        self.assertTrue(all(path.is_relative_to(bundle) for path in hashed))


if __name__ == "__main__":
    unittest.main()

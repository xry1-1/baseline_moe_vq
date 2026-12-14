import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import torch

from moment.common import PATHS
from moment.tasks.pretrain import Pretraining
from moment.utils.config import Config
from moment.utils.step_time_probe import (
    benchmark_task, dataset_signature, print_and_check_training_report,
)
from moment.utils.training_time import print_time_report
from moment.utils.utils import control_randomness, make_dir_if_not_exists, parse_config


def config_signature(config):
    if config.get("paper_training"):
        config = dict(config)
        config["local_backbone_sha256"] = hashlib.sha256(Path(config["transformer_config_path"]).read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(config, sort_keys=True,
                                    ensure_ascii=True).encode("utf-8")).hexdigest()


def run_timing_subprocess(config_path, gpu_id, worker_script=None,
                          default_config_path="configs/default.yaml"):
    worker_script = worker_script or Path(__file__).resolve()
    with tempfile.TemporaryDirectory(prefix="moment-step-time-",
                                     dir=os.environ.get("TMPDIR")) as directory:
        result_path = Path(directory) / "report.json"
        command = [sys.executable, str(worker_script), "--config", str(config_path),
                   "--default-config", str(default_config_path),
                   "--gpu_id", str(gpu_id), "--timing-worker-result", str(result_path)]
        # A failed probe (including OOM) prevents formal task construction/training.
        subprocess.run(command, check=True)
        return json.loads(result_path.read_text(encoding="utf-8"))


def pretrain(config_path="configs/pretraining/pretrain.yaml",
             default_config_path="configs/default.yaml", gpu_id=0,
             estimate_only=False, skip_estimate=False, timing_worker_result=None):
    config = Config(config_file_path=config_path,
                    default_config_file_path=default_config_path).parse()
    if estimate_only and skip_estimate:
        raise ValueError("--estimate-only and --skip-estimate cannot be combined")
    if not torch.cuda.is_available() or not 0 <= gpu_id < torch.cuda.device_count():
        raise RuntimeError("A valid CUDA GPU is required for this training/timing workflow")
    if config.get("use_amp") and config.get("torch_dtype") == "bfloat16":
        with torch.cuda.device(gpu_id):
            if not torch.cuda.is_bf16_supported():
                raise RuntimeError("This GPU does not support the configured BF16 AMP")
    for name, path in (("MOMENT_DATA_DIR", PATHS.DATA_DIR),
                       ("MOMENT_CHECKPOINTS_DIR", PATHS.CHECKPOINTS_DIR),
                       ("MOMENT_RESULTS_DIR", PATHS.RESULTS_DIR),
                       ("WANDB_DIR", PATHS.WANDB_DIR)):
        if not path:
            raise RuntimeError(f"Set {name} in the repository .env before launching")
    if not Path(PATHS.DATA_DIR).is_dir():
        raise RuntimeError("MOMENT_DATA_DIR must point to an existing dataset root")

    control_randomness(config["random_seed"])
    config["device"] = gpu_id
    config["checkpoint_path"] = PATHS.CHECKPOINTS_DIR
    args = parse_config(config)
    signature = config_signature(config)

    if timing_worker_result is not None:
        # No logger, checkpoint or formal task exists in this worker process.
        started = time.perf_counter()
        signature_before_loading = dataset_signature(PATHS.DATA_DIR)
        probe_task = Pretraining(args=args)
        report = benchmark_task(
            probe_task, warmup_steps=config.get("timing_warmup_steps", 5),
            measured_steps=config.get("timing_measure_steps", 20))
        report["worker_total_seconds"] = time.perf_counter() - started
        if config_signature(config) != signature:
            raise RuntimeError("Config/backbone changed during timing")
        report["config_signature"] = signature
        if report["data_signature"] != signature_before_loading:
            raise RuntimeError("Input data changed during loading/timing; rerun the probe")
        with Path(timing_worker_result).open("x", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2, ensure_ascii=False, allow_nan=False)
        return

    report = None
    if estimate_only or (config.get("enable_time_estimate", True) and not skip_estimate):
        report = run_timing_subprocess(config_path, gpu_id,
                                       default_config_path=default_config_path)
        if report.get("config_signature") != signature:
            raise RuntimeError("Config changed between parent and timing worker")
        print_time_report(report)
    if estimate_only:
        print("ESTIMATE_ONLY_END: probe weights discarded; formal training NOT started.", flush=True)
        return

    if config.get("refuse_existing_run", True) and config.get("run_name"):
        existing = Path(PATHS.CHECKPOINTS_DIR) / config["run_name"]
        if existing.exists():
            raise FileExistsError(f"Checkpoint directory already exists: {existing}. "
                                  "Choose a new run_name to preserve existing weights.")
    # The worker cannot consume the parent's RNG; reset the agreed seed explicitly.
    control_randomness(config["random_seed"])
    make_dir_if_not_exists(config["checkpoint_path"])
    print(f"Running experiments with config:\n{args}\n", flush=True)
    if config_signature(config) != signature:
        raise RuntimeError("Config/backbone changed before formal construction")
    task_obj = Pretraining(args=args)
    task_obj.time_report = report
    # Reject changed data/config before W&B or the run-specific directory exists.
    print_and_check_training_report(task_obj)
    task_obj.setup_logger(notes="Pre-training runs")
    try:
        task_obj.train()
    finally:
        task_obj.end_logger()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/pretraining/pretrain.yaml")
    parser.add_argument("--default-config", default="configs/default.yaml")
    parser.add_argument("--gpu_id", type=int, default=0)
    parser.add_argument("--estimate-only", action="store_true",
                        help="Run isolated timing probe and exit without formal training")
    parser.add_argument("--skip-estimate", action="store_true",
                        help="Explicitly skip timing; no ETA is claimed")
    parser.add_argument("--timing-worker-result", help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    pretrain(config_path=arguments.config, default_config_path=arguments.default_config,
             gpu_id=arguments.gpu_id,
             estimate_only=arguments.estimate_only,
             skip_estimate=arguments.skip_estimate,
             timing_worker_result=arguments.timing_worker_result)

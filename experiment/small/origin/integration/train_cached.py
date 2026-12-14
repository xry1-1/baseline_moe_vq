"""Train the official dense Small model on the existing pretraining cache."""
import argparse
import json
import os
from pathlib import Path
import re

import torch
import yaml

from moment.common import PATHS
from moment.models import moment as native_model
from moment.tasks.pretrain import Pretraining
from moment.utils.config import Config
from moment.utils.paper_support import paper_model_signature
from moment.utils.utils import control_randomness, parse_config
from cached_revin import CachedRevIN
from native_cache import SharedPretrain


class CachedPretraining(Pretraining):
    def __init__(self, args, data, order_dir):
        self.cache_source = data
        self.order_dir = Path(order_dir)
        super().__init__(args)

    def _build_model(self):
        model = super()._build_model()
        old = model.normalizer
        if old.affine:
            raise ValueError("The cached Small configuration requires revin_affine=False.")
        model.normalizer = CachedRevIN(old.num_features, eps=old.eps, affine=False)
        return model

    def _get_dataloader(self, data_split="train"):
        # Official Tasks requests a TEST loader at construction. Pretraining uses
        # only TRAIN and VAL. Avoid opening a TEST view or evaluating test samples.
        if data_split == "test":
            return None
        if data_split not in ("train", "val"):
            raise ValueError(f"Unknown pretraining split: {data_split}")
        if data_split not in self._dataloader:
            size = self.args.train_batch_size if data_split == "train" else self.args.val_batch_size
            self._dataloader[data_split] = self.cache_source.loader(
                data_split, batch_size=size, workers=self.args.num_workers,
                seed=self.args.random_seed, order_dir=self.order_dir,
            )
        return self._dataloader[data_split]


def read_config(run_name, summary):
    config = Config("configs/pretraining/pretrain_small_paper.yaml", "configs/default.yaml").parse()
    required = {
        "paper_training": True, "max_epoch": 2, "train_batch_size": 2048, "val_batch_size": 3072,
        "seq_len": 512, "patch_len": 8, "patch_stride_len": 8, "mask_ratio": 0.3,
        "random_seed": 13, "num_workers": 5, "checkpoint_interval": 5000, "drop_last": False,
        "d_model": 512, "randomly_initialize_backbone": True, "lr_scheduler_type": "paper_step_cosine",
        "init_lr": 0.0001, "min_lr": 0.00001, "use_amp": True, "torch_dtype": "bfloat16",
        "debug": False, "revin_affine": False,
    }
    for key, value in required.items():
        if config.get(key) != value:
            raise ValueError(f"Unexpected setting {key}={config.get(key)!r}, expected {value!r}")
    config.update(run_name=run_name, device=0, log_interval=1000, enable_time_estimate=False,
                  enable_external_evaluation=False, checkpoint_path=PATHS.CHECKPOINTS_DIR,
                  data_protocol="existing shared pretrain TRAIN and VAL views",
                  cache_binding=summary, revin_empty_visible_policy="mean=0,stdev=1")
    return config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "train"))
    parser.add_argument("--cache", required=True, type=Path)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--config-output", type=Path)
    cli = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", cli.run_name):
        parser.error("Use letters, digits, underscores or hyphens in the run name.")
    if cli.action == "train" and cli.config_output is None:
        parser.error("train requires --config-output.")
    research = Path(__file__).resolve().parents[1] / "research"
    if Path(native_model.__file__).resolve() != research / "moment/models/moment.py":
        raise RuntimeError(f"Unexpected MOMENT import: {native_model.__file__}")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This training configuration needs a CUDA GPU with BF16 support.")
    for env, field in (("MOMENT_CHECKPOINTS_DIR", "CHECKPOINTS_DIR"), ("MOMENT_RESULTS_DIR", "RESULTS_DIR"),
                       ("WANDB_DIR", "WANDB_DIR")):
        actual = getattr(PATHS, field)
        if not actual or actual != os.environ.get(env):
            raise RuntimeError(f"Missing or inconsistent launcher setting {env}.")
        if Path(actual).resolve().is_relative_to(cli.cache.resolve()):
            raise ValueError(f"Run outputs must be outside the source cache: {actual}")
    if cli.config_output and cli.config_output.resolve().is_relative_to(cli.cache.resolve()):
        raise ValueError("Store config.yaml outside the source cache.")

    with SharedPretrain(cli.cache) as data:
        summary = data.summary()
        config = read_config(cli.run_name, summary)
        ntrain, nval = summary["train_samples"], summary["val_samples"]
        batches = (ntrain + config["train_batch_size"] - 1) // config["train_batch_size"]
        print("SHARED_PRETRAIN " + json.dumps(summary, sort_keys=True), flush=True)
        print(f"READY source={native_model.__file__} gpu={torch.cuda.get_device_name(0)} "
              f"TRAIN={ntrain} VAL={nval} epochs=2 steps_per_epoch={batches} total_steps={2*batches}", flush=True)
        if cli.action == "check":
            return
        run = Path(PATHS.CHECKPOINTS_DIR) / cli.run_name
        if run.exists():
            raise FileExistsError(f"Existing training run: {run}")
        with cli.config_output.open("x", encoding="utf-8") as out:
            yaml.safe_dump(config, out, sort_keys=False)
        control_randomness(config["random_seed"])
        task = CachedPretraining(parse_config(config), data, cli.config_output.parent / "orders")
        signature = paper_model_signature(task)
        if signature["parameters"] != 41630984 or len(task.train_dataloader) != batches:
            raise ValueError(f"Unexpected Small architecture or training budget: {signature}")
        print("PAPER_MODEL " + json.dumps(signature, sort_keys=True), flush=True)
        task.setup_logger(notes="Native MOMENT-Small with existing shared pretraining splits")
        try:
            task.train()
        finally:
            task.end_logger()


if __name__ == "__main__":
    main()

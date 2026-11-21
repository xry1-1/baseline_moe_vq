"""Configuration and source binding for the isolated Base VQ/MoE experiment."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
SMALL_ROOT = HERE.parents[1] / "small" / "v1"
SOURCE = SMALL_ROOT / "source"
CACHE_READER = SMALL_ROOT / "cache_reader"
CONFIG = HERE / "configs" / "model_base.json"
FORMAT = "shared-vq-base-v1"
DEFAULT_RUN = HERE / "runs" / "vq-moe-base-v1-01"
INITIAL_LR = 1e-4
MINIMUM_LR = 1e-5


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def code_identity():
    paths = [HERE / name for name in ("base_experiment.py", "train.py")]
    paths += [SMALL_ROOT / name for name in ("train.py", "engine.py", "shared.py")]
    paths += list((SOURCE / "moment").rglob("*.py"))
    package = CACHE_READER / "moment_base"
    paths += [package / "common.py"] + list((package / "data").glob("*.py"))
    experiment = HERE.parents[1]
    manifest = {path.relative_to(experiment).as_posix(): sha(path) for path in paths}
    return hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def model_settings(path):
    source = json.loads(Path(path).read_text(encoding="utf-8"))
    required = ("d_model", "d_ff", "d_kv", "num_layers", "num_heads")
    for name in required:
        value = source.get(name)
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if source.get("feed_forward_proj") != "gated-gelu":
        raise ValueError("Base v1 requires gated-gelu FFNs")
    backbone = "google/flan-t5-base"
    if source.get("transformer_backbone", backbone) != backbone:
        raise ValueError(f"Base v1 requires {backbone}")
    geometry = dict(seq_len=512, patch_len=8, patch_stride_len=8)
    if any(source.get(name, value) != value for name, value in geometry.items()):
        raise ValueError("Shared cache requires sequence/patch/stride lengths 512/8/8")
    t5 = {name: source[name] for name in (*required, "feed_forward_proj")}
    for name in ("vocab_size", "dropout_rate", "layer_norm_epsilon", "initializer_factor",
                 "relative_attention_num_buckets", "relative_attention_max_distance"):
        if name in source:
            t5[name] = source[name]
    return dict(
        **geometry, task_name="pre-training", transformer_backbone=backbone,
        transformer_type="encoder_only", randomly_initialize_backbone=True,
        transformer_config=t5, d_model=t5["d_model"], dropout=source.get("patch_dropout", .1),
        head_dropout=source.get("head_dropout", .1),
        add_positional_embedding=source.get("add_positional_embedding", True),
        value_embedding_bias=source.get("value_embedding_bias", False),
        revin_affine=False, orth_gain=source.get("orth_gain", 1.41), mask_ratio=.3,
        enable_gradient_checkpointing=False, debug=False, use_moe=True,
        moe_num_experts=8, moe_top_k=2, moe_aux_loss_coef=.01,
        use_vq=True, vq_latent_dim=64, vq_codebook_size=256,
        vq_commitment_cost=.25, vq_loss_coef=1.0,
    )


def learning_rate(update_index, total_updates):
    if total_updates == 1:
        return INITIAL_LR
    cosine = math.cos(math.pi * update_index / (total_updates - 1))
    return MINIMUM_LR + (INITIAL_LR - MINIMUM_LR) * (1 + cosine) / 2

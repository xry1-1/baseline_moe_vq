"""Verify a finished Base VQ/MoE pretraining checkpoint for the shared evaluator."""
from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path

from moment_base.common import _no_links, fingerprint, sha256_file
from base_experiment import CONFIG, FORMAT, HERE, SOURCE, code_identity, model_settings

CONTEXT_SCHEMA = "base-v1-downstream-context-v1"
_LOADED = {}


def _signature(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _read_checkpoint(path):
    import torch

    signature = _signature(path)
    key = (path, signature)
    if key not in _LOADED:
        digest = sha256_file(path)
        # The in-house training checkpoint includes RNG metadata from NumPy.
        raw = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
        fields = ("binding", "settings", "state", "model")
        if not isinstance(raw, dict) or raw.get("format") != FORMAT:
            raise ValueError("Expected this experiment's Base VQ/MoE checkpoint format")
        if any(not isinstance(raw.get(name), dict) for name in fields):
            raise ValueError("Checkpoint is missing binding, settings, state or model metadata")
        if signature != _signature(path):
            raise ValueError("Final checkpoint changed while being verified")
        _LOADED.clear()
        _LOADED[key] = (digest, {name: raw[name] for name in fields})
    return _LOADED[key]


def _runtime():
    import numpy as np
    import torch
    import transformers

    return dict(torch=str(torch.__version__), numpy=np.__version__,
                transformers=transformers.__version__)


def _validate(checkpoint, cache, config):
    import torch
    from model_adapter import native_provenance

    if not checkpoint.is_relative_to(HERE / "runs") or checkpoint.name != "checkpoint_final.pt":
        raise ValueError("Use checkpoint_final.pt from this Base version's runs directory")
    digest, payload = _read_checkpoint(checkpoint)
    binding = payload["binding"]
    settings = payload["settings"]
    state = payload["state"]
    if binding.get("cache") != cache.identity:
        raise ValueError("Pretraining checkpoint and shared cache identity differ")
    for split in ("train", "val"):
        view = cache.dataset("pretrain", split)
        if (binding.get(split + "_view") != view.identity or
                binding.get(split + "_samples") != len(view)):
            raise ValueError(f"Pretraining and shared-cache {split} view identity or size differ")
    epochs = settings.get("epochs")
    batch = settings.get("effective_batch")
    if type(epochs) is not int or epochs not in (1, 2) or type(batch) is not int or batch < 1:
        raise ValueError("Invalid epochs or effective batch in Base training settings")
    train_samples = binding["train_samples"]
    total_updates = (train_samples + batch - 1) // batch * epochs
    if (state.get("phase") != "finished" or
            type(state.get("completed_epochs")) is not int or state["completed_epochs"] != epochs or
            state.get("epoch") != epochs - 1 or
            state.get("consumed_samples_in_epoch") != train_samples or
            state.get("consumed_samples") != train_samples * epochs or
            type(state.get("step")) is not int or not 0 < state["step"] <= total_updates):
        raise ValueError("Downstream requires a fully finished final checkpoint with all samples and updates")
    if binding.get("code_sha256") != code_identity():
        raise ValueError("Pretraining source identity differs from this Base version")
    if binding.get("runtime") != _runtime():
        raise ValueError("Use the same torch, numpy and transformers runtime as pretraining")
    config_signature = _signature(config)
    if binding.get("model_config_sha256") != sha256_file(config):
        raise ValueError("Base model config differs from the pretraining checkpoint")
    model_config = json.loads(config.read_text(encoding="utf-8"))
    trained = settings.get("model")
    expected = model_settings(config)
    if config_signature != _signature(config):
        raise ValueError("Base model config changed while being verified")
    if (not isinstance(trained, dict) or trained.get("use_vq") is not True or
            trained.get("use_moe") is not True or trained != expected):
        raise ValueError("The trained Base VQ/MoE settings must match its bound model config")
    if not payload["model"] or any(not isinstance(value, torch.Tensor) for value in payload["model"].values()):
        raise ValueError("Checkpoint model state must contain tensors")
    for field in ("seq_len", "patch_len", "patch_stride_len"):
        model_config.setdefault(field, expected[field])
    model_config["vq_pretrain_settings"] = deepcopy(trained)
    provenance = native_provenance(SOURCE, model_config)
    run_identity = fingerprint(dict(
        schema="base-v1-downstream-source-v1", checkpoint_sha256=digest,
        cache_identity=cache.identity, model_config_sha256=provenance["model_config_sha256"],
    ))
    adapted = dict(
        run_identity=run_identity, settings=dict(model=provenance, vq_pretrain_settings=deepcopy(trained)),
        cache_identity=cache.identity, model_state_dict=payload["model"],
        _recovery=dict(checkpoint_sha256=digest),
    )
    return adapted, model_config


def _expected(payload):
    return {field: payload[field] for field in ("run_identity", "settings", "cache_identity")}


def prepare_context(checkpoint_path, cache, output_root, device, config_path=CONFIG):
    checkpoint = _no_links(Path(checkpoint_path))
    output = _no_links(Path(output_root))
    config = _no_links(Path(config_path))
    if output.parent != checkpoint.parent or not output.name.startswith("downstream-"):
        raise ValueError("Downstream output must be a downstream-* child of this pretraining run")
    payload, model_config = _validate(checkpoint, cache, config)
    return dict(
        schema=CONTEXT_SCHEMA, vq_checkpoint=str(checkpoint),
        vq_checkpoint_sha256=payload["_recovery"]["checkpoint_sha256"],
        vq_model_config=str(config), checkpoint_expected=_expected(payload), model_config=model_config,
        cache_root=str(_no_links(Path(cache.root))), repo=str(SOURCE), research_repo=str(SOURCE),
        pretrain_run=str(output), source_pretrain_run=str(checkpoint.parent),
        jobs_root=str(output / "jobs"), device=str(device),
    )


def load_final(context, *, loader=None):
    """Return the verified VQ/MoE fields in the evaluator's checkpoint envelope."""
    checkpoint = _no_links(Path(context["vq_checkpoint"]))
    config = _no_links(Path(context["vq_model_config"]))
    if (context.get("schema") != CONTEXT_SCHEMA or context.get("repo") != str(SOURCE) or
            context.get("research_repo") != str(SOURCE) or
            context.get("source_pretrain_run") != str(checkpoint.parent)):
        raise ValueError("Downstream context must bind this Base version and the shared MOMENT source")
    payload, model_config = _validate(checkpoint, context["cache"], config)
    if payload["_recovery"]["checkpoint_sha256"] != context["vq_checkpoint_sha256"]:
        raise ValueError("Final checkpoint changed since downstream planning")
    if context.get("checkpoint_expected") != _expected(payload) or context.get("model_config") != model_config:
        raise ValueError("Downstream context differs from the verified Base checkpoint")
    return payload

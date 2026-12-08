"""Use the actual containing MOMENT-Main model for all downstream tasks.

The existing downstream helpers own state transfer, head-only optimization and
scoring. This adapter only selects native task heads and verifies provenance;
it does not copy or override native reconstruction/embedding/forecast methods.
"""
from argparse import Namespace
from copy import deepcopy

from moment_base.common import fingerprint


def native_provenance(repo, model_config):
    """Shared identity for checkpoint mapping and each native task factory."""
    from moment_base.model import _verified_native

    _, provenance = _verified_native(repo)
    return dict(provenance, model_config_sha256=fingerprint(model_config))


def build_native(repo, model_config, mode, horizon=None):
    """Construct native Small with the pretraining factory's initialization.

    ``embedding`` matches Main's actual ``TASKS.EMBED`` string. The callable
    method is named ``embed``; these names must not be confused.
    ``randomly_initialize_backbone=True`` deliberately matches this experiment's
    training factory (T5Model(config).get_encoder()). Checkpoint tensors are
    subsequently loaded strictly; no Hub weights or alternate model are used.
    """
    from moment_base.model import (_T5_FIELDS, _verified_native,
                                   analytic_parameter_count, configure_trainable)

    if mode not in {"pretrain", "reconstruction", "forecast", "embedding"}:
        raise ValueError(f"Unsupported model mode: {mode}")
    if mode == "forecast" and (type(horizon) is not int or horizon < 1):
        raise ValueError("Forecast horizon must be a positive integer")
    c = deepcopy(model_config)
    if any(c.get(key) != value for key, value in
           dict(seq_len=512, patch_len=8, patch_stride_len=8).items()):
        raise ValueError("Main-Small time geometry requires seq512, patch8, stride8")
    if any(c.get(key) != value for key, value in
           dict(d_model=512, num_layers=6, num_heads=8, d_ff=2048, d_kv=64).items()):
        raise ValueError("Main-Small requires 6 layers, 8 heads, D512, FFN2048, d_kv64")
    native, provenance = _verified_native(repo)
    kwargs = {key: value for key, value in c.items() if key not in _T5_FIELDS}
    defaults = dict(transformer_backbone="google/flan-t5-small", mask_ratio=.3,
                    patch_dropout=.1, head_dropout=.1, add_positional_embedding=True,
                    enable_gradient_checkpointing=True)
    for key, value in defaults.items():
        kwargs.setdefault(key, value)
    kwargs.update(t5_config={key: c[key] for key in _T5_FIELDS if key in c},
                  d_model=c["d_model"], task_name={
                      "pretrain": "reconstruction", "forecast": "forecasting"
                  }.get(mode, mode),
                  transformer_type="encoder_only", randomly_initialize_backbone=True,
                  freeze_embedder=False, freeze_encoder=False, freeze_head=False)
    if mode == "forecast":
        kwargs["forecast_horizon"] = horizon
    model = native.MOMENT(Namespace(**kwargs))
    count = sum(p.numel() for p in model.parameters())
    reconstruction_count = analytic_parameter_count(c)
    if mode in {"pretrain", "reconstruction"} and count != reconstruction_count:
        raise ValueError(f"Native parameter count {count} differs from analytic {reconstruction_count}")
    if c.get("expected_parameter_count", reconstruction_count) != reconstruction_count:
        raise ValueError("Expected reconstruction parameter count differs from the native Small architecture")
    if mode == "forecast":
        expected_head = (64 * c["d_model"] + 1) * horizon
        if sum(p.numel() for p in model.head.parameters()) != expected_head:
            raise ValueError("Native forecast head does not map 64 Small tokens to the requested horizon")
    provenance.update(model_config_sha256=fingerprint(c), parameter_count=count,
                      reconstruction_parameter_count=reconstruction_count, mode=mode,
                      initialization="random T5Model(config).get_encoder(); same as Main-Small training")
    model.moment_base_provenance = provenance
    configure_trainable(model)
    return model

"""Use the frozen Small/v1 VQ+MoE encoder with existing downstream heads.

This adapter adds the unpooled embedding and forecast method contracts expected
by the downstream helpers. It never edits the pretrained implementation or
relaxes strict backbone/checkpoint tensor loading.
"""
from copy import deepcopy
from pathlib import Path
import sys

import torch

from moment_base.common import fingerprint, source_manifest

V1_ROOT = Path(__file__).resolve().parent.parent
SOURCE = V1_ROOT / "source"
PACKAGE = SOURCE / "moment"

for _name, _module in tuple(sys.modules.items()):
    if _name == "moment" or _name.startswith("moment."):
        _location = getattr(_module, "__file__", None)
        if _location is None or not Path(_location).resolve().is_relative_to(PACKAGE):
            raise ImportError(f"Another MOMENT package is already imported: {_name}: {_location}")
sys.path.insert(0, str(SOURCE))
from moment.common import TASKS
from moment.data.base import TimeseriesOutputs
from moment.models.moment import MOMENT
from moment.utils.masking import Masking

if not Path(sys.modules[MOMENT.__module__].__file__).resolve().is_relative_to(PACKAGE):
    raise ImportError("Downstream must use the version-local enhanced MOMENT source")


def native_provenance(repo, model_config):
    """The same identity is used by checkpoint mapping and every model factory."""
    if Path(repo).resolve() != SOURCE:
        raise ValueError(f"Enhanced native source must be this version's source directory: {SOURCE}")
    return dict(source_sha256=fingerprint(source_manifest(PACKAGE)),
                model_config_sha256=fingerprint(model_config))


class DownstreamMOMENT(MOMENT):
    def embed(self, x_enc, input_mask=None, reduction="mean", **kwargs):
        if reduction == "mean":
            return super().embed(x_enc=x_enc, input_mask=input_mask, reduction=reduction, **kwargs)
        if reduction != "none":
            raise ValueError("Embedding reduction must be mean or none")
        input_mask = self._input_mask(x_enc, input_mask)
        batch_size, n_channels, _ = x_enc.shape
        normalized = self.normalizer(x=x_enc, mask=input_mask, mode="norm")
        normalized = torch.nan_to_num(normalized, nan=0., posinf=0., neginf=0.)
        patches = self.tokenizer(x=normalized)
        embedded = self._embed_patches(patches, mask=input_mask, input_mask=input_mask)
        n_patches = embedded.shape[2]
        embedded = embedded.reshape(batch_size * n_channels, n_patches, self.configs.d_model)
        attention_mask = Masking.convert_seq_to_patch_view(
            input_mask, self.patch_len, self.configs.patch_stride_len,
        ).repeat_interleave(n_channels, dim=0)
        encoded = self._run_encoder(embedded, attention_mask).last_hidden_state
        encoded = encoded.reshape(batch_size, n_channels, n_patches, self.configs.d_model)
        return self._attach_auxiliary(TimeseriesOutputs(
            embeddings=encoded, input_mask=input_mask, metadata=reduction))

    def forecast(self, x_enc, input_mask=None, **kwargs):
        return self.long_forecast(x_enc=x_enc, input_mask=input_mask, **kwargs)


def build_native(repo, model_config, mode, horizon=None):
    if mode not in {"pretrain", "reconstruction", "forecast", "embedding"}:
        raise ValueError(f"Unsupported downstream model mode: {mode}")
    if mode == "forecast" and (type(horizon) is not int or horizon < 1):
        raise ValueError("Forecast horizon must be a positive integer")
    provenance = native_provenance(repo, model_config)
    original_settings = model_config.get("vq_pretrain_settings")
    if not isinstance(original_settings, dict):
        raise ValueError("model_config must retain checkpoint settings.model as vq_pretrain_settings")
    settings = deepcopy(original_settings)
    for key, expected in (("seq_len", 512), ("patch_len", 8), ("patch_stride_len", 8)):
        if model_config.get(key) != expected or settings.get(key) != expected:
            raise ValueError(f"Downstream {key} must match the frozen pretraining geometry")
    if model_config.get("d_model") != settings.get("d_model"):
        raise ValueError("Downstream d_model differs from checkpoint architecture")
    settings["device"] = "cpu"
    settings["task_name"] = (TASKS.LONG_HORIZON_FORECASTING if mode == "forecast" else TASKS.PRETRAINING)
    if mode == "forecast":
        settings["forecast_horizon"] = horizon
    model = DownstreamMOMENT(settings)
    model.moment_base_provenance = provenance
    return model

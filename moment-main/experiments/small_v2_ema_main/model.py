"""Attach the existing v2-EMA modules to the actual containing Main model.

The native Main reconstruction method still owns RevIN, tokenization,
embedding, encoder invocation and reconstruction head. An embedding hook adds
the unchanged task VQ stage; the original FFN in each encoder block becomes
the unchanged sparse MoE. No Research model class is imported.
"""
from argparse import Namespace
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import sys

import torch

from compat.ema_task_vq import EMATaskVQ
from compat.moe_block import SparseMoE
from compat.vq_vae import VQVAE


HERE = Path(__file__).resolve().parent
VQ_CONFIG = HERE / "configs/vq_ema.json"


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class _V2EMAAdapter:
    """Mixin preceding Main MOMENT in the runtime class's method resolution."""

    def __init__(self, config, specs, ema_decay):
        self._requested_specs = deepcopy(specs)
        self._requested_ema_decay = ema_decay
        super().__init__(config)
        # Match the old build sequence: dense T5 -> MoE -> VQVAE -> head,
        # then replace the initial quantizer with its task-specific EMA banks.
        self.vq_vae = EMATaskVQ(self.vq_vae, specs, decay=ema_decay)
        self.configs = self.config  # Old loss engine's coefficient interface.
        self._vq_visible_mask = None
        self.patch_embedding.register_forward_hook(self._quantize_embedded)

    def _get_head(self, task_name):
        if not hasattr(self, "_moe_layers"):
            self._moe_layers = []
            for block in self.encoder.block:
                ffn = block.layer[-1]
                ffn.DenseReluDense = SparseMoE(
                    ffn.DenseReluDense, self.config.d_model,
                    num_experts=self.config.moe_num_experts,
                    top_k=self.config.moe_top_k)
                self._moe_layers.append(ffn.DenseReluDense)
            self.vq_vae = VQVAE(
                self.config.d_model, latent_dim=self.config.vq_latent_dim,
                codebook_size=self.config.vq_initial_codebook_size,
                commitment_cost=self.config.vq_commitment_cost)
            self._last_vq_result = None
            self._last_moe_aux_loss = None
        return super()._get_head(task_name)

    def _quantize_embedded(self, _module, _inputs, embedded):
        if self._vq_visible_mask is None:
            raise RuntimeError("Use the reconstruction entry point to bind the VQ patch mask")
        visible = self._vq_visible_mask[:, None, :].expand(embedded.shape[:-1])
        self._last_vq_result = self.vq_vae(embedded, valid_mask=visible)
        return self._last_vq_result.hidden_states

    def reconstruction(self, *, x_enc, input_mask=None, mask=None, **kwargs):
        from momentfm.utils.masking import Masking

        if self.training and getattr(self.encoder, "gradient_checkpointing", False):
            raise RuntimeError("Disable encoder gradient checkpointing when training MoE, as in v2-ema")
        if input_mask is None:
            input_mask = torch.ones_like(x_enc[:, 0, :], dtype=torch.long)
        if input_mask.shape != (x_enc.shape[0], x_enc.shape[-1]):
            raise ValueError("input_mask must have shape [batch, sequence_length]")
        input_mask = input_mask.to(x_enc.device)
        if mask is None:
            mask = self.mask_generator.generate_mask(x=x_enc, input_mask=input_mask).to(x_enc.device)
        self._vq_visible_mask = Masking.convert_seq_to_patch_view(
            mask * input_mask, self.patch_len, self.config.patch_stride_len).bool()
        attention_mask = Masking.convert_seq_to_patch_view(
            input_mask, self.patch_len).repeat_interleave(x_enc.shape[1], dim=0).bool()
        for layer in self._moe_layers:
            layer.set_token_mask(attention_mask)
        self._last_vq_result = None
        try:
            # This is the real Main reconstruction implementation, not a copy.
            outputs = super().reconstruction(x_enc=x_enc, input_mask=input_mask, mask=mask, **kwargs)
        finally:
            self._vq_visible_mask = None
        zero = self.head.linear.weight.new_zeros(())
        self._last_moe_aux_loss = torch.stack([layer.aux_loss for layer in self._moe_layers]).mean()
        outputs.moe_aux_loss = self._last_moe_aux_loss
        vq = self._last_vq_result
        outputs.vq_loss = vq.loss if vq is not None else zero
        outputs.vq_codebook_loss = vq.codebook_loss if vq is not None else zero
        outputs.vq_commitment_loss = vq.commitment_loss if vq is not None else zero
        outputs.vq_indices = vq.indices if vq is not None else None
        outputs.vq_perplexity = vq.perplexity if vq is not None else zero
        outputs.aux_loss = self.config.vq_loss_coef * outputs.vq_loss + self.config.moe_aux_loss_coef * outputs.moe_aux_loss
        return outputs


def build_model(config_path, specs, ema_decay=.99, *, project_root=None):
    """Build random 6-layer Main Small and the original VQ/MoE/EMA modules."""
    root = Path(project_root or Path(__file__).resolve().parents[2]).resolve()
    expected = root / "momentfm/models/moment.py"
    if not expected.is_file():
        raise FileNotFoundError(f"Main model is missing at {expected}; deploy into the actual Main project")
    sys.path.insert(0, str(root))
    native = importlib.import_module("momentfm.models.moment")
    actual = Path(native.__file__).resolve()
    if actual != expected.resolve():
        raise ImportError(f"Refusing another MOMENT package: imported {actual}, expected {expected}")
    t5 = json.loads(Path(config_path).read_text(encoding="utf-8"))
    if any(t5.get(name) != expected_value for name, expected_value in
           dict(d_model=512, num_layers=6, num_heads=8, d_ff=2048, d_kv=64).items()):
        raise ValueError("This experiment requires Small D512, 6 layers, 8 heads, FFN2048")
    vq = json.loads(VQ_CONFIG.read_text(encoding="utf-8"))
    config = Namespace(
        task_name="reconstruction", transformer_backbone="google/flan-t5-small",
        transformer_type="encoder_only", t5_config=t5, d_model=512,
        seq_len=512, patch_len=8, patch_stride_len=8, mask_ratio=.3,
        randomly_initialize_backbone=True, enable_gradient_checkpointing=False,
        freeze_embedder=False, freeze_encoder=False, freeze_head=False,
        patch_dropout=.1, head_dropout=.1, add_positional_embedding=True,
        value_embedding_bias=False, revin_affine=False, orth_gain=1.41,
        vq_latent_dim=vq["vq_latent_dim"], vq_initial_codebook_size=vq["vq_initial_codebook_size"],
        vq_commitment_cost=vq["vq_commitment_cost"], vq_loss_coef=vq["vq_loss_coef"],
        moe_num_experts=vq["moe_num_experts"], moe_top_k=vq["moe_top_k"],
        moe_aux_loss_coef=vq["moe_aux_loss_coef"],
    )
    adapter_type = type("SmallV2EMAMain", (_V2EMAAdapter, native.MOMENT), {"__module__": __name__})
    model = adapter_type(config, specs, ema_decay)
    cfg = model.encoder.config
    architecture = dict(num_layers=len(model.encoder.block), num_heads=cfg.num_heads, d_ff=cfg.d_ff, d_model=cfg.d_model)
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if total != trainable or len(model._moe_layers) != 6:
        raise ValueError("Unexpected frozen parameters or missing sparse MoE layers")
    source = dict(
        model_file=str(actual), model_sha256=file_sha256(actual),
        model_source_files={p.relative_to(root).as_posix(): file_sha256(p)
                            for p in sorted((root / "momentfm").rglob("*.py"))},
        architecture=architecture, total_parameters=total, trainable_parameters=trainable,
        t5_config_sha256=file_sha256(config_path), adapter_file=str(Path(__file__).resolve()),
        adapter_sha256=file_sha256(__file__), compatibility_manifest_sha256=file_sha256(HERE / "compat/SOURCE.json"),
        quantizer_info=dict(vq, ema_decay=ema_decay, banks=len(specs), allocated_codewords=sum(s["size"] for s in specs.values())),
        gradient_checkpointing=False,
    )
    return model, source


def weights_digest(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, list(value.shape), str(value.dtype)]).encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()

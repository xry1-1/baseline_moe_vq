"""Reversible, inference-only VQ dispatch; checkpoint tensors stay untouched."""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor
import torch.nn.functional as F


def _snapshot(value: Any, memo=None) -> Any:
    memo = {} if memo is None else memo
    if isinstance(value, Tensor):
        if id(value) not in memo:
            memo[id(value)] = value.detach().clone()
        return memo[id(value)]
    if isinstance(value, dict):
        return {key: _snapshot(item, memo) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_snapshot(item, memo) for item in value)
    return value


class VQRuntime:
    """Override one VQVAE instance's forward, retaining the source return type.

    ``last`` is replaced on every invocation and owns detached tensor snapshots.
    Leading batch/channel dimensions become groups; the final token dimension
    remains intact so policy change caps are enforced separately per channel.
    ``forced`` maps flattened group/token offsets to original codebook IDs and
    bypasses policy retrieval, for independent counterfactual probes only.
    """

    def __init__(self, model, policy):
        self.model = model
        self.policy = policy
        self.quantizer = getattr(model, "vq_vae", model)
        if self.quantizer is None or not all(hasattr(self.quantizer, name) for name in
                                            ("encoder", "codebook", "decoder", "latent_dim")):
            raise ValueError("VQRuntime requires a source VQVAE or a model with vq_vae")
        if isinstance(getattr(self.quantizer.forward, "__self__", None), VQRuntime):
            raise ValueError("This quantizer already has a VQRuntime")
        self.mode = "adaptive"
        self.forced: dict[int, int] | None = None
        self.last: dict | None = None
        self._original_forward = self.quantizer.forward
        self._had_instance_forward = "forward" in self.quantizer.__dict__
        self._closed = False
        self.quantizer.forward = self._forward

    def reset(self):
        self.last = None
        self.forced = None

    def close(self):
        """Restore exactly the instance/class dispatch that preceded the hook."""
        if not self._closed:
            if self._had_instance_forward:
                self.quantizer.forward = self._original_forward
            else:
                delattr(self.quantizer, "forward")
            self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _reference_diagnostics(self, logits, indices, valid):
        """Populate the policy audit schema without querying adaptive memory."""
        probabilities = torch.softmax(logits, dim=-1)
        log_normalizers = torch.logsumexp(logits, dim=-1)
        count = int(getattr(getattr(self.policy, "config", None), "candidates", 4))
        candidates = torch.argsort(logits, dim=-1, descending=True, stable=True)[..., :count]
        reasons = torch.where(valid, 2, 1).long()
        zeros = torch.zeros_like(valid, dtype=torch.float32)
        return dict(
            base_logits=logits, adapt_logits=logits, base_indices=indices, indices=indices,
            base_probabilities=probabilities, probabilities=probabilities,
            base_log_normalizers=log_normalizers, log_normalizers=log_normalizers,
            kl=zeros, changed_mask=torch.zeros_like(valid), fallback_mask=valid,
            fallback_codes=reasons, fallback_reasons=reasons.cpu().tolist(),
            fallback_reason_names=getattr(self.policy, "fallback_reason_names", {
                0: "accepted", 1: "invalid", 2: "cold_or_disabled",
            }), valid_mask=valid, advantages=torch.zeros_like(logits),
            normalized_advantages=torch.zeros_like(logits), correction_scale=zeros,
            candidate_actions=candidates, candidate_support=torch.zeros_like(candidates),
            candidate_q=torch.zeros_like(candidates, dtype=torch.float32), state_values=zeros,
            neighbor_count=torch.zeros_like(indices), nearest_similarity=torch.full_like(zeros, -1.),
        )

    @torch.no_grad()
    def _forward(self, x: Tensor, valid_mask: Tensor | None = None):
        q = self.quantizer
        if q.training or getattr(q, "_collect_memory", False):
            raise RuntimeError("Inference VQ requires eval mode and disabled source memory collection")
        if self.mode not in ("static", "adaptive"):
            raise ValueError("runtime.mode must be static or adaptive")

        # Source forward preserves exact static/beta-zero rounding, hidden tokens,
        # source diagnostics and the VQOutput class without changing eval buffers.
        base = self._original_forward(x, valid_mask=valid_mask)
        shape = x.shape[:-1]
        patches = shape[-1]
        groups = x.numel() // (patches * x.shape[-1])
        valid = (torch.ones(shape, dtype=torch.bool, device=x.device) if valid_mask is None
                 else torch.broadcast_to(valid_mask.to(x.device, torch.bool), shape))
        flat_valid = valid.reshape(-1)
        flat_x = x.reshape(-1, q.d_model)
        latents = torch.zeros(flat_x.shape[0], q.latent_dim, device=x.device, dtype=torch.float32)
        encoded = None
        if flat_valid.any():
            encoded = q.encoder(flat_x[flat_valid])
            latents[flat_valid] = encoded.float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            codebook = q.codebook.weight.float()
            tau = float(getattr(getattr(self.policy, "config", None), "tau", 1.0))
            if not tau > 0:
                raise ValueError("policy temperature must be positive")
            logits = torch.zeros(flat_x.shape[0], q.codebook_size, device=x.device, dtype=torch.float32)
            if flat_valid.any():
                visible_latent = latents[flat_valid]
                # Compact valid rows match the source GEMM dimensions exactly;
                # masked placeholders can otherwise alter nearest-tie rounding.
                logits[flat_valid] = -(visible_latent.square().sum(-1, keepdim=True)
                                       + codebook.square().sum(-1)[None]
                                       - 2. * visible_latent @ codebook.T) / tau
        grouped_latents = latents.reshape(groups, patches, q.latent_dim)
        grouped_valid = valid.reshape(groups, patches)
        grouped_logits = logits.reshape(groups, patches, q.codebook_size)
        base_indices = base.indices.reshape(groups, patches)
        indices = base_indices.clone()
        diagnostics = self._reference_diagnostics(grouped_logits, base_indices, grouped_valid)
        adapted_logits = grouped_logits
        if self.forced is not None:
            for token, action in self.forced.items():
                if (isinstance(token, bool) or isinstance(action, bool)
                        or int(token) != token or int(action) != action
                        or not 0 <= token < flat_valid.numel()
                        or not 0 <= action < q.codebook_size):
                    raise ValueError("forced entries require valid flattened offsets and codebook IDs")
                if flat_valid[int(token)]:
                    indices.reshape(-1)[int(token)] = int(action)
            diagnostics["forced"] = True
        elif self.mode == "adaptive":
            indices, selected_diagnostics = self.policy.select(grouped_latents, codebook, grouped_valid)
            diagnostics.update(selected_diagnostics)
            indices = torch.as_tensor(indices, device=x.device, dtype=torch.long).reshape(groups, patches)
            if ((indices[grouped_valid] < 0) | (indices[grouped_valid] >= q.codebook_size)).any():
                raise ValueError("Policy selected an invalid codebook ID")
            indices = indices.masked_fill(~grouped_valid, -1)
            adapted_logits = diagnostics.get("adapt_logits", grouped_logits)
            adapted_logits = torch.as_tensor(adapted_logits, device=x.device, dtype=torch.float32)
            adapted_logits = adapted_logits.reshape_as(grouped_logits)

        diagnostics.update(base_logits=grouped_logits, adapt_logits=adapted_logits,
                           base_indices=base_indices, indices=indices)

        self.last = _snapshot(dict(
            latents=grouped_latents, valid_mask=grouped_valid,
            base_logits=grouped_logits, adapt_logits=adapted_logits,
            base_indices=base_indices, indices=indices,
            policy_diagnostics=diagnostics, mode=self.mode,
        ))
        if torch.equal(indices, base_indices):
            return base

        # Match the source's exact straight-through expression, rather than using
        # quantized vectors directly (which can change floating-point rounding).
        selected = indices.reshape(-1)[flat_valid]
        latent = latents[flat_valid]
        with torch.autocast(device_type=x.device.type, enabled=False):
            quantized = F.embedding(selected, codebook)
            codebook_loss = F.mse_loss(quantized, latent.detach())
            commitment_loss = F.mse_loss(latent, quantized.detach())
            loss = codebook_loss + q.commitment_cost * commitment_loss
            straight_through = latent + (quantized - latent).detach()
        decoded = q.decoder(straight_through.to(encoded.dtype)).to(x.dtype)
        hidden = flat_x.clone()
        hidden[flat_valid] = decoded
        counts = torch.bincount(selected, minlength=q.codebook_size)
        probabilities = counts.float() / selected.numel()
        nonzero = probabilities[probabilities > 0]
        perplexity = torch.exp(-(nonzero * nonzero.log()).sum())
        return type(base)(hidden.reshape_as(x), loss, codebook_loss, commitment_loss,
                          indices.reshape(shape), perplexity)

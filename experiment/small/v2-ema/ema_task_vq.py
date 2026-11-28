"""Count-weighted EMA for the existing Small v2 nearest-code quantizer."""
from __future__ import annotations

from itertools import accumulate
from math import isfinite
from pathlib import Path

import torch
from torch import nn

from small.v2.task_vq import TaskVQ


class _EMABank(nn.Module):
    def __init__(self, bank):
        super().__init__()
        self.size = bank.size
        self.task = bank.task
        for name in ("centers", "visits", "activation_counts", "memory_counts"):
            self.register_buffer(name, getattr(bank, name))

    def offer(self, points, targets, code_limit):
        """The inherited forward path offers a ReCast sample here."""
        # EMA uses the actual forward code IDs captured by EMATaskVQ.forward.
        return None


class EMATaskVQ(TaskVQ):
    """Observe TRAIN code hits during forward and update centers on refresh()."""

    def __init__(self, v1_vq, specs, *, decay=0.99):
        if not isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("EMA decay must be finite and in [0, 1)")
        # Replay v2 initialization so initial centers and forward routing
        # match. Only the temporary reservoirs need a capacity here.
        capacity = max((spec["size"] for spec in specs.values()
                        if spec["task"] in {"classification", "anomaly"}), default=1)
        super().__init__(v1_vq, specs, reservoir_size=capacity)
        self._banks = nn.ModuleList(_EMABank(bank) for bank in self._banks)
        self.decay = float(decay)
        self._offsets = tuple(accumulate((bank.size for bank in self._banks), initial=0))
        device = self.encoder.weight.device
        size = self._offsets[-1]
        self.register_buffer("_device_offsets", torch.tensor(
            self._offsets, device=device, dtype=torch.long), persistent=False)
        self.register_buffer("ema_mass", torch.zeros(size, device=device, dtype=torch.float32))
        self.register_buffer("pending_count", torch.zeros(size, device=device, dtype=torch.long))
        self.register_buffer("pending_sum", torch.zeros(
            size, self.latent_dim, device=device, dtype=torch.float32))

    def _flat_targets(self, x, flat_mask):
        # EMA assignments follow forward nearest-code hits for every task.
        return None

    def forward(self, x, valid_mask=None):
        if not self.training or self._collect_memory:
            return super().forward(x, valid_mask)

        latents = None

        def observe(_encoder, _inputs, encoded):
            nonlocal latents
            latents = encoded.detach()

        hook = self.encoder.register_forward_hook(observe)
        try:
            result = super().forward(x, valid_mask)
        finally:
            hook.remove()
        if latents is not None:
            self._record_hits(result.indices, latents)
        return result

    @torch.no_grad()
    def _record_hits(self, indices, latents):
        flat = indices.reshape(-1)
        valid = flat >= 0
        chosen = flat[valid]
        tokens_per_row = flat.numel() // len(self._route)
        banks = torch.tensor(self._route, device=indices.device, dtype=torch.long)
        banks = banks.repeat_interleave(tokens_per_row)[valid]
        global_ids = chosen + self._device_offsets[banks]
        # Unique destinations and a stable reduction avoid CUDA scatter
        # addition races. All accumulation remains in FP32 under autocast.
        order = torch.argsort(global_ids, stable=True)
        codes, counts = torch.unique_consecutive(global_ids[order], return_counts=True)
        sums = torch.segment_reduce(latents[order].float(), "sum", lengths=counts)
        self.pending_count.index_copy_(0, codes, self.pending_count[codes] + counts)
        self.pending_sum.index_copy_(0, codes, self.pending_sum[codes] + sums)

    @torch.no_grad()
    def refresh(self):
        """Apply buffered hits once after a successful optimizer update."""
        codes = self.pending_count.nonzero(as_tuple=True)[0]
        counts = self.pending_count[codes]
        ends = torch.searchsorted(codes, self._device_offsets[1:])
        totals = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
        # Transfer the offsets and sample counts together instead of
        # synchronizing for each bank.
        markers = torch.stack((ends, totals[ends]), dim=1).tolist()
        start = previous_total = 0
        summary = {}
        for number, (key, bank, (end, total)) in enumerate(zip(self.specs, self._banks, markers)):
            if end > start:
                updated = codes[start:end]
                local = updated - self._offsets[number]
                hits = counts[start:end].float()
                weight = hits * (1.0 - self.decay)
                mass = self.decay * self.ema_mass[updated] + weight
                means = self.pending_sum[updated] / hits[:, None]
                centers = torch.lerp(bank.centers[local].float(), means, (weight / mass)[:, None])
                bank.centers.index_copy_(0, local, centers.to(bank.centers.dtype))
                bank.visits.index_copy_(0, local, bank.visits[local] + 1)
                self.ema_mass.index_copy_(0, updated, mass)
            summary[key] = dict(task=bank.task, size=bank.size, sample_count=total - previous_total,
                                updated_codes=end - start)
            start, previous_total = end, total
        self.pending_count.index_fill_(0, codes, 0)
        self.pending_sum.index_fill_(0, codes, 0.)
        return summary

    @torch.no_grad()
    def export_memory(self, path):
        banks = {}
        for number, (key, bank) in enumerate(zip(self.specs, self._banks)):
            indices = bank.memory_counts.nonzero(as_tuple=True)[0]
            offset = slice(self._offsets[number], self._offsets[number + 1])
            banks[key] = dict(
                spec=self.specs[key], codebook=bank.centers.cpu().clone(),
                memory_bank=bank.centers[indices].cpu(), memory_indices=indices.cpu(),
                memory_counts=bank.memory_counts.cpu().clone(),
                activation_counts=bank.activation_counts.cpu().clone(),
                refresh_visits=bank.visits.cpu().clone(), ema_mass=self.ema_mass[offset].cpu().clone(),
            )
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(format_version=2, update_method="ema", decay=self.decay, banks=banks,
                        d_model=self.d_model, latent_dim=self.latent_dim,
                        commitment_cost=self.commitment_cost), target)

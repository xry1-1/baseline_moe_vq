"""Task-specific codebooks with bounded TRAIN-only refresh reservoirs."""
from __future__ import annotations

from copy import deepcopy
from math import isfinite
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .vq_vae import VQOutput
from .recast import refresh_codebook


_SEARCH_BLOCK = 512


def _nearest_codes(latents, centers):
    latent_norm = latents.square().sum(1, keepdim=True)
    center_norm = centers.square().sum(1)
    if len(centers) <= _SEARCH_BLOCK:
        distances = latent_norm + center_norm - 2. * latents @ centers.t()
        return distances.argmin(1)
    best_distance = latents.new_full((len(latents),), torch.inf)
    best_index = torch.zeros(len(latents), dtype=torch.long, device=latents.device)
    for start in range(0, len(centers), _SEARCH_BLOCK):
        block = slice(start, start + _SEARCH_BLOCK)
        distances = latent_norm + center_norm[block] - 2. * latents @ centers[block].t()
        distance, index = distances.min(1)
        best_index = torch.where(distance < best_distance, start + index, best_index)
        best_distance = torch.minimum(best_distance, distance)
    return best_index


class _Bank(nn.Module):
    def __init__(self, initial, size, task, capacity):
        super().__init__()
        self.task = task
        self.categorical = task in {"classification", "anomaly"}
        self.size = size
        slots = size if self.categorical else 1
        if capacity < slots:
            raise ValueError(f"Reservoir needs at least {slots} entries for {task}")
        width, surplus = divmod(capacity, slots)
        self.slices = tuple(slice(slot * width + min(slot, surplus),
                                  (slot + 1) * width + min(slot + 1, surplus))
                            for slot in range(slots))
        centers = initial.new_empty((size, initial.shape[1]))
        copied = min(size, len(initial))
        centers[:copied].copy_(initial[:copied])
        if size > copied:
            centers[copied:].uniform_(-1. / len(initial), 1. / len(initial))
        self.register_buffer("centers", centers)
        self.register_buffer("visits", centers.new_zeros(size, dtype=torch.long))
        self.register_buffer("activation_counts", torch.zeros_like(self.visits))
        self.register_buffer("memory_counts", torch.zeros_like(self.visits))
        self.register_buffer("points", centers.new_zeros((capacity, initial.shape[1])))
        self.register_buffer("priorities", centers.new_full((capacity,), -torch.inf))
        self.register_buffer("max_observed_limit", centers.new_zeros((), dtype=torch.long))

    def offer(self, points, targets, code_limit):
        """Keep a uniform sample by retaining the largest independent priorities."""
        if not self.categorical:
            self.max_observed_limit.clamp_min_(code_limit)
            self._offer(points, self.slices[0])
        elif targets is not None:
            for slot in targets.unique().tolist():
                if slot == -1:
                    continue
                if not 0 <= slot < self.size:
                    raise ValueError(f"Invalid {self.task} target {slot} for {self.size} slots")
                self._offer(points[targets == slot], self.slices[slot])

    def _offer(self, points, destination):
        priorities = self.priorities[destination]
        reservoir = self.points[destination]
        offered = torch.rand(len(points), device=points.device, dtype=priorities.dtype)
        merged = torch.cat((priorities, offered))
        winners = merged.topk(priorities.numel(), sorted=False).indices
        reservoir.copy_(torch.cat((reservoir, points))[winners])
        priorities.copy_(merged[winners])

    def refresh(self, gamma):
        populated = torch.isfinite(self.priorities)
        points = self.points[populated]
        if len(points) == 0:
            return dict(task=self.task, size=self.size, sample_count=0, updated_codes=0)
        assignments = None
        size = self.size
        if self.categorical:
            assignments = torch.cat([
                torch.full((section.stop - section.start,), slot, device=points.device,
                           dtype=torch.long)
                for slot, section in enumerate(self.slices)
            ])[populated]
        else:
            visited = self.visits.nonzero(as_tuple=True)[0]
            last_visited = int(visited[-1]) + 1 if len(visited) else 0
            # Retain every covered slot and admit at most one new seed per point.
            size = min(int(self.max_observed_limit), max(last_visited, len(visited) + len(points)))
        old_visits = self.visits[:size]
        centers, visits = refresh_codebook(self.centers[:size], points, assignments, old_visits,
                                           gamma=gamma)
        updated = int((visits > old_visits).sum().item())
        self.centers[:size].copy_(centers)
        old_visits.copy_(visits)
        self.priorities.fill_(-torch.inf)
        self.points.zero_()
        return dict(task=self.task, size=self.size, sample_count=len(points), updated_codes=updated)


class TaskVQ(nn.Module):
    """Reuse Small's encoder/decoder while routing by a known task bank.

    Targets guide the refresh reservoirs during TRAIN. Forward nearest-code
    search considers the bank prefix selected by the row's code limit.
    """

    def __init__(self, v1_vq, specs, *, gamma=0.1, reservoir_size=2048):
        super().__init__()
        if not isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError("gamma must be finite and in (0, 1]")
        if type(reservoir_size) is not int or reservoir_size < 1:
            raise ValueError("reservoir_size must be a positive integer")
        if not specs:
            raise ValueError("At least one task bank is required")
        self.encoder = v1_vq.encoder
        self.decoder = v1_vq.decoder
        self.d_model = v1_vq.d_model
        self.latent_dim = v1_vq.latent_dim
        self.commitment_cost = v1_vq.commitment_cost
        self.gamma = gamma
        self.reservoir_size = reservoir_size
        self.specs = {}
        self._bank_number = {}
        self._banks = nn.ModuleList()
        initial = v1_vq.codebook.weight.detach()
        for key in sorted(specs):
            spec = specs[key]
            size, task = spec["size"], spec["task"]
            if not isinstance(key, str) or not key or not isinstance(task, str) or not task:
                raise ValueError("Each bank key and task must be a nonempty string")
            if type(size) is not int or size < 1:
                raise ValueError("Each bank size must be a positive integer")
            self._bank_number[key] = len(self._banks)
            self.specs[key] = deepcopy(spec)
            self._banks.append(_Bank(initial, size, task, reservoir_size))
        self._route = None
        self._code_limits = ()
        self._limits_by_bank = {}
        self._targets = None
        self._collect_memory = False

    @property
    def codebooks(self):
        return {key: bank.centers for key, bank in zip(self.specs, self._banks)}

    def route(self, banks: list[str], targets: Tensor | None = None,
              code_limits: list[int | None] | None = None):
        """Bind bank keys, optional row-specific prefixes and TRAIN targets."""
        try:
            route = tuple(self._bank_number[key] for key in banks)
        except KeyError as exc:
            raise ValueError(f"Unknown task bank {exc.args[0]!r}") from exc
        if targets is not None and (targets.ndim not in (1, 2) or targets.dtype != torch.long
                                    or len(targets) != len(route)):
            raise ValueError("Targets must be a LongTensor with one row per bank key")
        if code_limits is None:
            code_limits = [None] * len(route)
        elif len(code_limits) != len(route):
            raise ValueError("Supply one code limit per bank key")
        effective_limits = []
        limits_by_bank = {}
        for number, limit in zip(route, code_limits):
            size = self._banks[number].size
            if limit is None:
                limit = size
            if type(limit) is not int or not 1 <= limit <= size:
                raise ValueError(f"Code limit must be an integer within bank size {size}")
            effective_limits.append(limit)
            limits_by_bank.setdefault(number, set()).add(limit)
        self._route = route
        self._code_limits = effective_limits
        self._limits_by_bank = limits_by_bank
        self._targets = targets

    def _flat_targets(self, x, flat_mask):
        targets = self._targets
        if targets is None or not self.training or self._collect_memory:
            return None
        if targets.ndim == 1:
            targets = targets.reshape(targets.shape[0], *([1] * (x.ndim - 2)))
        elif x.ndim > 3:
            targets = targets.reshape(targets.shape[0], *([1] * (x.ndim - 3)),
                                      targets.shape[1])
        try:
            targets = torch.broadcast_to(targets.to(x.device), x.shape[:-1])
        except RuntimeError as exc:
            raise ValueError("Targets must broadcast over the routed input patches") from exc
        return targets.reshape(-1)[flat_mask]

    def forward(self, x, valid_mask=None):
        if x.ndim < 2 or x.shape[-1] != self.d_model or not x.is_floating_point():
            raise ValueError(f"Expected a floating-point input with final dimension {self.d_model}")
        if self._route is None or len(self._route) != x.shape[0]:
            raise ValueError("Bind one task bank per input row before quantizing")
        if valid_mask is None:
            valid_mask = torch.ones(x.shape[:-1], device=x.device, dtype=torch.bool)
        else:
            try:
                valid_mask = torch.broadcast_to(valid_mask.to(device=x.device, dtype=torch.bool),
                                                x.shape[:-1])
            except RuntimeError as exc:
                raise ValueError("Validity mask must broadcast over the input patches") from exc

        flat_mask = valid_mask.reshape(-1)
        flat_x = x.reshape(-1, self.d_model)
        indices = torch.full(x.shape[:-1], -1, device=x.device, dtype=torch.long)
        if not flat_mask.any():
            zero = flat_x[:0].float().sum()
            for parameter in self.parameters():
                zero = zero + parameter.reshape(-1)[:0].float().sum()
            return VQOutput(x, zero, zero, zero, indices, zero.detach())

        encoded = self.encoder(flat_x[flat_mask])
        tokens_per_row = flat_mask.numel() // len(self._route)
        bank_numbers = torch.tensor(self._route, device=x.device, dtype=torch.long)
        token_banks = bank_numbers.repeat_interleave(tokens_per_row)[flat_mask]
        row_limits = torch.tensor(self._code_limits, device=x.device, dtype=torch.long)
        token_limits = row_limits.repeat_interleave(tokens_per_row)[flat_mask]
        targets = self._flat_targets(x, flat_mask)
        with torch.autocast(device_type=x.device.type, enabled=False):
            latent = encoded.float()
            quantized = torch.empty_like(latent)
            selected = torch.empty(len(latent), device=x.device, dtype=torch.long)
            routing_counts = []
            for number, limits in sorted(self._limits_by_bank.items()):
                bank = self._banks[number]
                in_bank = token_banks == number
                bank_latent = latent[in_bank]
                if not len(bank_latent):
                    continue
                centers = bank.centers.float()
                if len(limits) == 1:
                    largest_limit = next(iter(limits))
                    chosen = _nearest_codes(bank_latent.detach(), centers[:largest_limit])
                else:
                    bank_limits = token_limits[in_bank]
                    chosen = torch.empty(len(bank_latent), device=x.device, dtype=torch.long)
                    largest_limit = 0
                    for limit in sorted(limits):
                        in_limit = bank_limits == limit
                        matching = bank_latent[in_limit]
                        if len(matching):
                            chosen[in_limit] = _nearest_codes(matching.detach(), centers[:limit])
                            largest_limit = limit
                selected[in_bank] = chosen
                quantized[in_bank] = centers[chosen]
                with torch.no_grad():
                    counts = torch.bincount(chosen, minlength=largest_limit)
                    routing_counts.append(counts)
                    if self._collect_memory:
                        bank.memory_counts[:largest_limit].add_(counts)
                    elif self.training:
                        bank.activation_counts[:largest_limit].add_(counts)
                        bank.offer(bank_latent.detach(), targets[in_bank] if targets is not None else None,
                                   largest_limit)
            codebook_loss = F.mse_loss(quantized, latent.detach())
            commitment_loss = F.mse_loss(latent, quantized)
            loss = codebook_loss + self.commitment_cost * commitment_loss
            straight_through = latent + (quantized - latent).detach()
            probabilities = torch.cat(routing_counts).float() / len(latent)
            perplexity = torch.exp(-torch.special.xlogy(probabilities, probabilities).sum())

        decoded = self.decoder(straight_through.to(encoded.dtype)).to(x.dtype)
        hidden_states = flat_x.clone()
        hidden_states[flat_mask] = decoded
        indices.reshape(-1)[flat_mask] = selected
        return VQOutput(hidden_states.reshape_as(x), loss, codebook_loss,
                        commitment_loss, indices, perplexity)

    @torch.no_grad()
    def refresh(self):
        return {key: bank.refresh(self.gamma) for key, bank in zip(self.specs, self._banks)}

    @torch.no_grad()
    def begin_memory_collection(self):
        for bank in self._banks:
            bank.memory_counts.zero_()
        self._collect_memory = True

    def end_memory_collection(self):
        self._collect_memory = False

    @property
    def active_codes(self):
        return sum(int(bank.memory_counts.count_nonzero().item()) for bank in self._banks)

    @torch.no_grad()
    def export_memory(self, path):
        exported = {}
        for key, bank in zip(self.specs, self._banks):
            indices = bank.memory_counts.nonzero(as_tuple=True)[0]
            exported[key] = dict(spec=self.specs[key], codebook=bank.centers.cpu().clone(),
                                 memory_bank=bank.centers[indices].cpu(),
                                 memory_indices=indices.cpu(), memory_counts=bank.memory_counts.cpu().clone(),
                                 activation_counts=bank.activation_counts.cpu().clone(),
                                 refresh_visits=bank.visits.cpu().clone())
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(format_version=2, banks=exported, d_model=self.d_model,
                        latent_dim=self.latent_dim, commitment_cost=self.commitment_cost,
                        gamma=self.gamma, reservoir_size=self.reservoir_size), target)

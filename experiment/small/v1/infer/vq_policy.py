"""Reference-anchored VQ decisions with bounded, inference-only reward correction."""
from dataclasses import dataclass
from math import floor, isfinite

import torch

try:
    from .experience import ExperienceMemory
except ImportError:
    from experience import ExperienceMemory


@dataclass(frozen=True)
class PolicyConfig:
    beta: float = 1.
    tau: float = 1.
    candidates: int = 4
    neighbors: int = 8
    min_support: int = 2
    min_similarity: float = .8
    max_kl: float = .02
    max_changed_fraction: float = .05
    max_distance_ratio: float = 1.5
    memory_capacity: int = 8192

    def __post_init__(self):
        for name in ('candidates', 'neighbors', 'min_support', 'memory_capacity'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f'{name} must be a positive integer')
        for name in ('beta', 'tau', 'min_similarity', 'max_kl',
                     'max_changed_fraction', 'max_distance_ratio'):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not isfinite(value):
                raise ValueError(f'{name} must be finite')
        if self.beta < 0 or self.tau <= 0 or self.max_kl < 0:
            raise ValueError('beta and max_kl must be nonnegative; tau must be positive')
        if not -1 <= self.min_similarity <= 1:
            raise ValueError('min_similarity must be between -1 and 1')
        if not 0 <= self.max_changed_fraction <= .05:
            raise ValueError('max_changed_fraction must respect the hard 5% ceiling')
        if self.max_distance_ratio < 1:
            raise ValueError('max_distance_ratio must be at least 1')


class VQPolicy:
    """Keep original code vectors fixed and modify only the current code decision.

    Flattened latent rows may accompany a two-dimensional valid mask to preserve
    independent sequence/channel groups. Masked rows always receive index -1.
    Corrections use retrieved action reward means minus the neighborhood reward
    mean. Unseen or undersupported actions have zero advantage. A deterministic
    backtracking scale satisfies KL(adapted || reference), then distance and
    per-group patch-count guards can restore individual reference rows. A changed
    winner must remain within the original candidates and have its own support.
    """
    fallback_reason_names = {
        0: 'accepted', 1: 'invalid', 2: 'cold_or_disabled', 3: 'insufficient_support',
        4: 'unchanged', 5: 'kl_or_numeric_guard', 6: 'distance_guard', 7: 'change_cap',
        8: 'candidate_guard', 9: 'winner_support_guard',
    }

    def __init__(self, config=None, memory=None):
        self.config = PolicyConfig() if config is None else config
        if not isinstance(self.config, PolicyConfig):
            raise ValueError('config must be a PolicyConfig')
        self.memory = ExperienceMemory(self.config.memory_capacity) if memory is None else memory
        if not isinstance(self.memory, ExperienceMemory):
            raise ValueError('memory must be an ExperienceMemory')

    @staticmethod
    def _shape(latents, valid_mask):
        if not isinstance(latents, torch.Tensor) or latents.ndim not in (2, 3):
            raise ValueError('latents must have shape [N,D] or [N,P,D]')
        if not latents.is_floating_point() or latents.shape[-1] == 0:
            raise ValueError('latents must be floating-point vectors')
        if valid_mask is None:
            shape = latents.shape[:-1]
            mask = torch.ones(shape, dtype=torch.bool, device=latents.device)
        else:
            mask = torch.as_tensor(valid_mask, dtype=torch.bool, device=latents.device)
            if latents.ndim == 2:
                if mask.ndim not in (1, 2) or mask.numel() != latents.shape[0]:
                    raise ValueError('valid_mask must contain one entry per flattened latent')
            else:
                try:
                    mask = torch.broadcast_to(mask, latents.shape[:-1])
                except RuntimeError as error:
                    raise ValueError('valid_mask must broadcast to [N,P]') from error
            shape = mask.shape
        return shape, mask.reshape(-1)

    @torch.no_grad()
    def select(self, latents, codebook, valid_mask=None):
        shape, valid = self._shape(latents, valid_mask)
        device = latents.device
        book = torch.as_tensor(codebook, device=device).detach().float()
        if (book.ndim != 2 or book.shape[0] == 0 or book.shape[1] != latents.shape[-1]
                or not torch.isfinite(book).all()):
            raise ValueError('codebook must contain finite [K,D] vectors')
        with torch.autocast(device_type=device.type, enabled=False):
            vectors = latents.detach().reshape(-1, latents.shape[-1]).float()
            if not torch.isfinite(vectors[valid]).all():
                raise ValueError('visible canonical latents must be finite')
            vectors = vectors.masked_fill(~valid.unsqueeze(1), 0.)
            # Match the pretrained VQVAE expression exactly; avoid changing ties
            # through cdist, normalization or clipping of reference distances.
            visible = vectors[valid]
            distances = torch.zeros(vectors.shape[0], book.shape[0], dtype=torch.float32, device=device)
            distances[valid] = (visible.square().sum(1, keepdim=True)
                                + book.square().sum(1).unsqueeze(0) - 2. * visible @ book.t())
            base_logits = -distances / self.config.tau
            if not torch.isfinite(base_logits).all():
                raise ValueError('reference squared-distance logits overflow float32')
            base_indices = distances.argmin(1)
            base_indices[~valid] = -1
            base_log_probs = torch.log_softmax(base_logits, dim=1)
            base_probs = base_log_probs.exp()
            adapt_logits = base_logits.clone()
            advantages = torch.zeros_like(base_logits)
            candidate_actions = torch.argsort(distances, dim=1, stable=True)[:, :self.config.candidates]
            audit = dict(candidate_actions=candidate_actions,
                         candidate_support=torch.zeros_like(candidate_actions),
                         candidate_q=torch.zeros_like(candidate_actions, dtype=torch.float32),
                         state_values=torch.zeros_like(base_indices, dtype=torch.float32),
                         neighbor_count=torch.zeros_like(base_indices),
                         nearest_similarity=torch.full_like(base_indices, -1., dtype=torch.float32),
                         normalized_advantages=torch.zeros_like(base_logits))
            correction_scale = torch.zeros(vectors.shape[0], dtype=torch.float32, device=device)
            reasons = torch.full_like(base_indices, 2)
            reasons[~valid] = 1
            if len(self.memory) and self.config.beta > 0 and valid.any():
                self._correct(vectors, valid, distances, base_logits, base_log_probs,
                              base_indices, adapt_logits, advantages, correction_scale, reasons,
                              shape, audit)
            indices = adapt_logits.argmax(1)
            indices[~valid] = -1
            log_probs = torch.log_softmax(adapt_logits, dim=1)
            probabilities = log_probs.exp()
            kl = (probabilities * (log_probs - base_log_probs)).sum(1).clamp_min(0.)
            changed = (indices != base_indices) & valid
            def shaped(value):
                return value.reshape(*shape, *value.shape[1:])
            diagnostics = dict(
                base_logits=shaped(base_logits), adapt_logits=shaped(adapt_logits),
                base_indices=shaped(base_indices), indices=shaped(indices),
                base_probabilities=shaped(base_probs), probabilities=shaped(probabilities),
                base_log_normalizers=shaped(torch.logsumexp(base_logits, dim=1)),
                log_normalizers=shaped(torch.logsumexp(adapt_logits, dim=1)),
                kl=shaped(kl), changed_mask=shaped(changed),
                fallback_mask=shaped(valid & ~changed), fallback_codes=shaped(reasons),
                fallback_reasons=shaped(reasons).cpu().tolist(),
                fallback_reason_names=dict(self.fallback_reason_names),
                valid_mask=valid.reshape(shape), advantages=shaped(advantages),
                correction_scale=shaped(correction_scale),
            )
            diagnostics.update({key: shaped(value) for key, value in audit.items()})
        return shaped(indices), diagnostics

    def _correct(self, vectors, valid, distances, base_logits, base_log_probs,
                 base_indices, adapt_logits, advantages, scales, reasons, shape, audit):
        rows = torch.nonzero(valid, as_tuple=False).flatten()
        retrieved = self.memory.query(vectors[rows], neighbors=self.config.neighbors,
                                      min_similarity=self.config.min_similarity, include_states=False)
        actions = retrieved['actions'].to(vectors.device)
        rewards = retrieved['rewards'].to(vectors.device)
        supported = retrieved['valid'].to(vectors.device) & (actions < base_logits.shape[1])
        count = supported.sum(1)
        values = (rewards * supported).sum(1) / count.clamp_min(1)
        candidates = audit['candidate_actions'][rows]
        audit['state_values'][rows] = values
        audit['neighbor_count'][rows] = count
        audit['nearest_similarity'][rows] = retrieved['similarities'][:, 0].to(vectors.device)
        # Neighbor count is small; aggregate candidate rewards without materializing
        # a [tokens, codebook, memory] tensor.
        eligible = torch.zeros(rows.numel(), dtype=torch.bool, device=vectors.device)
        for column in range(candidates.shape[1]):
            action = candidates[:, column]
            matches = supported & (actions == action.unsqueeze(1))
            support = matches.sum(1)
            known = support >= self.config.min_support
            q = (rewards * matches).sum(1) / support.clamp_min(1)
            audit['candidate_support'][rows, column] = support
            audit['candidate_q'][rows, column] = torch.where(known, q, 0.)
            advantage = torch.where(known, q - values, 0.)
            advantages[rows, action] = advantage
            eligible |= known
        norm = advantages[rows].abs().amax(1, keepdim=True)
        normalized = advantages[rows] / norm.clamp_min(torch.finfo(torch.float32).tiny)
        audit['normalized_advantages'][rows] = normalized
        delta = self.config.beta * normalized
        eligible &= (count >= self.config.min_support) & (norm.squeeze(1) > 0)
        reasons[rows] = 3
        scale = eligible.float()
        reference = base_logits[rows]
        reference_logp = base_log_probs[rows]
        # Halving keeps corrections on the original-reference ray. No iteration
        # reads the previous prediction, so repeated calls never accumulate drift.
        for _ in range(32):
            proposed = reference + delta * scale.unsqueeze(1)
            logp = torch.log_softmax(proposed, dim=1)
            kl = (logp.exp() * (logp - reference_logp)).sum(1).clamp_min(0.)
            bad = ~torch.isfinite(kl) | (kl > self.config.max_kl)
            if not bad.any():
                break
            scale[bad] *= .5
        proposed = reference + delta * scale.unsqueeze(1)
        logp = torch.log_softmax(proposed, dim=1)
        kl = (logp.exp() * (logp - reference_logp)).sum(1).clamp_min(0.)
        numeric_ok = torch.isfinite(proposed).all(1) & torch.isfinite(kl) & (kl <= self.config.max_kl)
        choices = proposed.argmax(1)
        changed = eligible & numeric_ok & (choices != base_indices[rows])
        reasons[rows[eligible]] = 4
        reasons[rows[eligible & ~numeric_ok]] = 5
        candidate_matches = choices.unsqueeze(1) == candidates
        candidate_ok = candidate_matches.any(1)
        reasons[rows[changed & ~candidate_ok]] = 8
        changed &= candidate_ok
        winner_support = (audit['candidate_support'][rows] * candidate_matches).sum(1)
        winner_ok = winner_support >= self.config.min_support
        reasons[rows[changed & ~winner_ok]] = 9
        changed &= winner_ok
        original_distance = distances[rows, base_indices[rows]].clamp_min(0.)
        proposed_distance = distances[rows, choices].clamp_min(0.)
        distance_ok = proposed_distance <= original_distance * self.config.max_distance_ratio
        reasons[rows[changed & ~distance_ok]] = 6
        changed &= distance_ok
        scores = proposed.gather(1, choices.unsqueeze(1)).squeeze(1) - proposed.gather(
            1, base_indices[rows].unsqueeze(1)).squeeze(1)
        accepted = torch.zeros_like(valid)
        groups = 1 if len(shape) == 1 else shape[0]
        patches = valid.numel() // groups if groups else 0
        for group in range(groups):
            begin, end = group * patches, (group + 1) * patches
            cap = floor(int(valid[begin:end].sum()) * self.config.max_changed_fraction)
            local = torch.nonzero(changed & (rows >= begin) & (rows < end), as_tuple=False).flatten()
            if local.numel():
                reasons[rows[local]] = 7
                order = torch.argsort(scores[local], descending=True, stable=True)[:cap]
                accepted[rows[local[order]]] = True
        keep = accepted[rows]
        adapt_logits[rows[keep]] = proposed[keep]
        scales[rows[keep]] = scale[keep]
        reasons[accepted] = 0

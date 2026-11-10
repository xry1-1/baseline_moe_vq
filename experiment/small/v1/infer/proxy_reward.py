"""Unlabelled, independently normalized reconstruction counterfactuals.

Experiences are indexed by the main prediction's observed-input canonical
latent. Rewards are conditional reconstruction measurements under a separate
masked-input normalization; they are not claims about true task reward.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite

import torch


@dataclass(frozen=True)
class ProxyConfig:
    mask_ratio: float = .125
    candidates: int = 4
    max_channels: int = 1
    seed: int = 0
    reward_clip: float = 1.0
    eps: float = 1e-8
    max_distance_ratio: float = 1.5

    def __post_init__(self):
        if not isfinite(self.mask_ratio) or not 0 < self.mask_ratio < 1:
            raise ValueError("mask_ratio must be in (0, 1)")
        for name, value in (("candidates", self.candidates), ("max_channels", self.max_channels)):
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.candidates > 4:
            raise ValueError("At most four proxy candidate actions are permitted")
        if not isfinite(self.reward_clip) or self.reward_clip <= 0:
            raise ValueError("reward_clip must be finite and positive")
        if not isfinite(self.eps) or self.eps <= 0:
            raise ValueError("eps must be finite and positive")
        if not isfinite(self.max_distance_ratio) or self.max_distance_ratio < 1:
            raise ValueError("max_distance_ratio must be finite and at least one")


class ProxyReward:
    """Evaluate at most one visible probe patch per selected channel.

    The caller must finish *all* main prediction channels before invoking
    ``observe``. Supply a distinct pretrained reconstruction model and its own
    VQRuntime; fitted forecasting/classification heads never enter this model.
    Memory updates happen after every counterfactual forward has finished.
    """

    def __init__(self, reconstruction_model, reconstruction_runtime, policy=None,
                 config: ProxyConfig | dict | None = None):
        self.model = reconstruction_model
        self.runtime = reconstruction_runtime
        self.policy = policy if policy is not None else reconstruction_runtime.policy
        self.config = (ProxyConfig(**config) if isinstance(config, dict)
                       else config if config is not None else ProxyConfig())
        if self.runtime.model is not self.model:
            raise ValueError("Proxy model and runtime must refer to the same independent model")
        if not callable(getattr(self.model, "reconstruct", None)):
            raise ValueError("Proxy requires a model with its frozen pretrained reconstruction head")
        if self.model.training or any(parameter.requires_grad for parameter in self.model.parameters()):
            raise ValueError("Freeze the reconstruction model and set eval mode before constructing the proxy")
        self.generator = torch.Generator(device="cpu").manual_seed(self.config.seed)

    def state_dict(self):
        return dict(format_version=1, config=asdict(self.config),
                    generator_state=self.generator.get_state().clone())

    def load_state_dict(self, state):
        if (state.get("format_version") != 1 or state.get("config") != asdict(self.config)):
            raise ValueError("Proxy state/configuration mismatch")
        generator = torch.Generator(device="cpu")
        generator.set_state(torch.as_tensor(state["generator_state"], device="cpu", dtype=torch.uint8))
        self.generator = generator

    @torch.inference_mode()
    def observe(self, x, observed, *, canonical):
        """Consume only observed values, never labels or future targets.

        ``x`` has shape [channels,1,512], ``observed`` [channels,512],
        and ``canonical`` is the corresponding main runtime's immutable ``last``
        snapshot. Nonobserved entries are erased before the first model call.
        Artificial holdout targets are scored only at originally observed steps.
        """
        if x.ndim != 3 or x.shape[1:] != (1, 512) or not x.is_floating_point():
            raise ValueError("Proxy x must be floating-point [channels,1,512]")
        if observed.shape != (x.shape[0], 512):
            raise ValueError("Proxy observed must be [channels,512]")
        if canonical is None:
            raise ValueError("Supply the canonical capture from completed main inference")
        observed = observed.to(device=x.device, dtype=torch.bool)
        safe = torch.where(observed[:, None], x, torch.zeros_like(x))
        if not torch.isfinite(safe).all():
            raise ValueError("Actually observed proxy values must be finite")
        latent = torch.as_tensor(canonical["latents"])
        valid = torch.as_tensor(canonical["valid_mask"], dtype=torch.bool, device="cpu")
        if (latent.ndim != 3 or latent.shape[:2] != (x.shape[0], 64)
                or latent.shape[-1] != self.runtime.quantizer.latent_dim
                or valid.shape != (x.shape[0], 64)):
            raise ValueError("Canonical capture must match input channels, patches and latent dimension")
        if not torch.isfinite(latent[valid.to(latent.device)]).all():
            raise ValueError("Canonical observed latents must be finite")
        fully_observed = observed.cpu().reshape(-1, 64, 8).all(-1)
        eligible = valid & fully_observed
        channels = torch.nonzero(eligible.sum(-1) >= 2, as_tuple=False).flatten()
        summary = dict(experiences=0, evaluations=0, probes=[], reward_kind="conditional_masked_reconstruction")
        if channels.numel() == 0:
            summary["skipped"] = "fewer_than_two_fully_observed_canonical_patches"
            return summary
        order = torch.randperm(channels.numel(), generator=self.generator)
        channels = channels[order[:self.config.max_channels]].tolist()
        pending = []
        previous_mode, previous_forced = self.runtime.mode, self.runtime.forced
        try:
            # Probe choices must not depend on experiences produced in this call.
            self.runtime.mode = "static"
            self.runtime.forced = None
            for channel in channels:
                patches = torch.nonzero(eligible[channel], as_tuple=False).flatten()
                probe_offset = int(torch.randint(patches.numel(), (), generator=self.generator))
                patch = int(patches[probe_offset])
                hide_pool = patches[patches != patch]
                hidden_count = max(1, min(hide_pool.numel(), int(patches.numel() * self.config.mask_ratio)))
                hidden = hide_pool[torch.randperm(hide_pool.numel(), generator=self.generator)[:hidden_count]]
                visibility = observed[channel:channel + 1].clone()
                visibility.reshape(1, 64, 8)[:, hidden.to(x.device)] = False
                target_mask = observed[channel:channel + 1] & ~visibility
                if not target_mask.any() or not visibility.reshape(1, 64, 8)[0, patch].all():
                    raise RuntimeError("Proxy must hide observed patches while keeping its probe visible")
                inputs = torch.where(visibility[:, None], safe[channel:channel + 1], 0.)
                target = safe[channel:channel + 1][target_mask[:, None]].float()

                # Nearest candidates use MAIN canonical coordinates and original
                # code IDs. Only their effects use the masked proxy coordinates.
                state = latent[channel, patch].detach().float()
                with torch.autocast(device_type=state.device.type, enabled=False):
                    codebook = self.runtime.quantizer.codebook.weight.detach().float().to(state.device)
                    distances = (state.square().sum() + codebook.square().sum(-1)
                                 - 2. * state @ codebook.T).clamp_min(0.)
                nearest = torch.argsort(distances, stable=True)[:self.config.candidates]
                limit = distances[nearest[0]] * self.config.max_distance_ratio + self.config.eps
                actions = nearest[distances[nearest] <= limit].cpu().tolist()
                self.runtime.forced = None
                baseline = self.model.reconstruct(
                    x_enc=inputs, input_mask=observed[channel:channel + 1], mask=visibility,
                ).reconstruction
                base_mse = (baseline[target_mask[:, None]].float() - target).square().mean()
                summary["evaluations"] += 1
                if not torch.isfinite(base_mse):
                    continue
                rewards = []
                for action in actions:
                    self.runtime.forced = {patch: action}
                    candidate = self.model.reconstruct(
                        x_enc=inputs, input_mask=observed[channel:channel + 1], mask=visibility,
                    ).reconstruction
                    mse = (candidate[target_mask[:, None]].float() - target).square().mean()
                    summary["evaluations"] += 1
                    if not torch.isfinite(mse):
                        continue
                    reward = ((base_mse - mse) / base_mse.clamp_min(self.config.eps))
                    reward = float(reward.clamp(-self.config.reward_clip, self.config.reward_clip))
                    pending.append((state.cpu().clone(), action, reward))
                    rewards.append(dict(action=action, reward=reward, mse=float(mse)))
                summary["probes"].append(dict(
                    channel=channel, patch=patch, hidden_patches=hidden.tolist(),
                    baseline_mse=float(base_mse), rewards=rewards,
                ))
        finally:
            self.runtime.mode = previous_mode
            self.runtime.forced = previous_forced
        for state, action, reward in pending:
            self.policy.memory.add(state, action, reward)
        summary["experiences"] = len(pending)
        return summary

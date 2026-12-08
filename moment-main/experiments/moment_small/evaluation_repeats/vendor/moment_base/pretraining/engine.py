"""Hidden-point-weighted native reconstruction updates.

The corrected partial-patch policy preserves observed points in incomplete
patches as visible. It deliberately differs from native mask generation there.
CPU float32 fixtures establish mathematical weighting, not dropout equivalence.
"""
from __future__ import annotations

from contextlib import nullcontext
import math

import torch

from moment_base.pretraining.timing import timed_section

MASK_POLICY = 'full-observed-patch-uniform-ceil-keep-partial-visible-v1'


def _integer(value, name, minimum=0):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


def cosine_rate(update_index: int, total_updates: int, initial: float,
                minimum: float) -> float:
    """LR used by zero-based update_index; inclusive endpoints for N>=2.

    For the one-update software fixture the only rate is initial. The production
    two-epoch budget has many updates. A completed budget has no next rate.
    """
    _integer(total_updates, 'total_updates', 1)
    _integer(update_index, 'update_index')
    if update_index >= total_updates:
        raise ValueError('update_index is outside total_updates')
    if not (math.isfinite(initial) and math.isfinite(minimum)
            and 0 <= minimum <= initial and initial > 0):
        raise ValueError('learning rates must be finite with 0 <= minimum <= initial')
    if total_updates == 1 or update_index == 0:
        return float(initial)
    if update_index == total_updates - 1:
        return float(minimum)
    return minimum + (initial - minimum) * (1 + math.cos(
        math.pi * update_index / (total_updates - 1))) / 2


def make_visible_mask(valid: torch.Tensor, mask_ratio: float = 0.3,
                      patch_len: int = 8, *, generator=None) -> torch.Tensor:
    """CPU bool[N,512], True=visible; one CPU draw for the logical group.

    Select a uniform ordering among fully observed patches, retaining native
    ceil((1-ratio)*n_full). Incomplete patches retain all observed points.
    Invalid points are False and never become loss targets.
    Optional CPU generator isolates fixed downstream VAL/TEST masks; omission
    preserves the existing checkpointed global CPU RNG trajectory.
    """
    valid = torch.as_tensor(valid, device='cpu')
    if valid.dtype != torch.bool or valid.ndim != 2 or valid.shape[1] != 512:
        raise ValueError('valid must be bool[N,512]')
    if patch_len != 8:
        raise ValueError('pretraining requires patch_len=8')
    if not math.isfinite(mask_ratio) or not 0 <= mask_ratio <= 1:
        raise ValueError('mask_ratio must be finite in [0,1]')
    full = valid.reshape(-1, 64, 8).all(-1)
    # A single full-group random draw makes mask trajectory microchunk invariant.
    noise = torch.rand(full.shape, generator=generator)
    noise.masked_fill_(~full, float('inf'))
    order = noise.argsort(dim=1)
    ranks = order.argsort(dim=1)
    keep = torch.ceil(full.sum(1).double() * (1 - mask_ratio)).long()
    hidden_patches = full & (ranks >= keep[:, None])
    return valid & ~hidden_patches.repeat_interleave(8, dim=1)


def _fixed_mask(value, valid, identities):
    supplied = torch.as_tensor(value, device='cpu')
    if supplied.shape != valid.shape or not ((supplied == 0) | (supplied == 1)).all():
        raise ValueError('visible_mask must be binary [logical_batch,512]')
    visible = supplied.bool() & valid
    hidden = valid & ~visible
    for i, identity in enumerate(identities):
        if hidden[i].any() and not visible[i].any():
            raise ValueError(f'Hidden targets have no visible observed point: {identity}')
        full = valid[i].reshape(64, 8).all(-1)
        hidden_patch = hidden[i].reshape(64, 8)
        if (hidden_patch[~full]).any():
            raise ValueError(f'Incomplete patch observed points must stay visible: {identity}')
        counts = hidden_patch[full].sum(-1)
        if ((counts != 0) & (counts != 8)).any():
            raise ValueError(f'visible_mask must hide whole observed patches: {identity}')
    return visible


def perform_update(model, optimizer, examples: list[dict], cfg: dict) -> dict:
    """Consume one logical group, backpropagate SSE/total_hidden, clip/step once.

    cfg uses configs/pretrain.json keys; CPU callers must choose float32.
    Optional scheduler_state={'completed_updates':K,'total_updates':N} is mutable:
    this update uses cosine_rate(K,N,...), then increments K after step succeeds.
    Saved optimizer LR is the last-used LR; calculate next LR from saved K.
    Optional visible_mask is a fixed binary full-group mask with True=visible.
    Returned seconds covers preparation, H2D, forward/backward and optimizer,
    with synchronized CUDA boundaries, but excludes caller data waiting/VAL.
    """
    micro = _integer(cfg.get('micro_batch', 256), 'micro_batch', 1)
    effective = _integer(cfg.get('effective_batch', 2048), 'effective_batch', 1)
    if not examples or len(examples) > effective:
        raise ValueError('logical batch must have 1..effective_batch samples')
    if not isinstance(optimizer, torch.optim.AdamW):
        raise ValueError('pretraining requires AdamW')
    if cfg.get('scheduler', 'cosine') != 'cosine':
        raise ValueError('pretraining requires cosine scheduler')
    precision = cfg.get('precision', 'bfloat16')
    if precision not in {'float32', 'bfloat16'}:
        raise ValueError('precision must be float32 or bfloat16')
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError('model has no parameters')
    device = parameters[0].device
    if any(p.device != device for p in parameters):
        raise ValueError('model parameters must be on one device')
    if precision == 'bfloat16' and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
        raise ValueError('bfloat16 pretraining requires supported CUDA; CPU fixtures use float32')
    clip_norm = float(cfg.get('gradient_clip_norm', 5.0))
    if not math.isfinite(clip_norm) or clip_norm <= 0:
        raise ValueError('gradient_clip_norm must be finite and positive')
    scheduler = cfg.get('scheduler_state')
    rate = None
    next_rate = None
    if scheduler is not None:
        if not isinstance(scheduler, dict):
            raise ValueError('scheduler_state must be a mutable dict')
        completed = _integer(scheduler['completed_updates'], 'completed_updates')
        total = _integer(scheduler['total_updates'], 'total_updates', 1)
        initial = float(cfg.get('learning_rate', 1e-4))
        minimum = float(cfg.get('minimum_learning_rate', 1e-5))
        rate = cosine_rate(completed, total, initial, minimum)
        if completed + 1 < total:
            next_rate = cosine_rate(completed + 1, total, initial, minimum)

    with timed_section(device) as elapsed:
        values, validity, identities = [], [], []
        for row in examples:
            identity = str(row['sample_id'])
            x = torch.as_tensor(row['x'], dtype=torch.float32, device='cpu')
            valid = torch.as_tensor(row['x_valid'], device='cpu')
            if x.shape != (1, 512) or valid.shape != x.shape or valid.dtype != torch.bool:
                raise ValueError(f'Pretraining requires x float[C1,512], x_valid bool: {identity}')
            if not torch.isfinite(x[valid]).all():
                raise ValueError(f'Nonfinite observed value: {identity}')
            values.append(torch.where(valid, x, 0))
            validity.append(valid[0])
            identities.append(identity)
        x = torch.stack(values)
        valid = torch.stack(validity)
        visible = (_fixed_mask(cfg['visible_mask'], valid, identities)
                   if 'visible_mask' in cfg else
                   make_visible_mask(valid, float(cfg.get('mask_ratio', 0.3))))
        hidden = valid & ~visible
        counts = hidden.sum(1)
        hidden_count = int(counts.sum())
        for i, identity in enumerate(identities):
            if counts[i] > 0 and not visible[i].any():
                raise ValueError(f'Hidden targets have no visible observed point: {identity}')
        if hidden_count == 0:
            raise ValueError('Logical batch has zero hidden observed targets')
        active = torch.nonzero(counts > 0, as_tuple=True)[0]
        zero_ids = [identities[i] for i in range(len(examples)) if counts[i] == 0]
        model.train(True)
        optimizer.zero_grad(set_to_none=True)
        squared_sum = 0.0
        try:
            for start in range(0, len(active), micro):
                indices = active[start:start + micro]
                chunk_x = x[indices].to(device)
                chunk_valid = valid[indices].to(device)
                chunk_visible = visible[indices].to(device)
                chunk_hidden = hidden[indices].to(device)
                autocast = (torch.autocast('cuda', dtype=torch.bfloat16)
                            if precision == 'bfloat16' else nullcontext())
                with autocast:
                    output = model(x_enc=chunk_x, input_mask=chunk_valid.long(),
                                   mask=chunk_visible.long())
                prediction = output.reconstruction.float()
                if prediction.shape != chunk_x.shape:
                    raise ValueError('Native reconstruction shape differs from x')
                # Select first: missing/pad and non-target output never enter SSE.
                residual = prediction[:, 0, :][chunk_hidden] - chunk_x[:, 0, :][chunk_hidden]
                loss_sum = residual.square().sum(dtype=torch.float32)
                if not torch.isfinite(loss_sum):
                    names = [identities[int(i)] for i in indices]
                    raise ValueError(f'Nonfinite hidden reconstruction loss: {names}')
                (loss_sum / hidden_count).backward()
                squared_sum += float(loss_sum.detach())
            grad_norm = torch.nn.utils.clip_grad_norm_(parameters, clip_norm, error_if_nonfinite=True)
            if rate is not None:
                for group in optimizer.param_groups:
                    group['lr'] = rate
            optimizer.step()
            if scheduler is not None:
                scheduler['completed_updates'] = completed + 1
        except BaseException:
            optimizer.zero_grad(set_to_none=True)
            raise
    return dict(loss=squared_sum / hidden_count, squared_sum=squared_sum,
                hidden_count=hidden_count, consumed_samples=len(examples),
                zero_loss_rows=len(zero_ids), zero_loss_sample_ids=zero_ids,
                gradient_norm=float(grad_norm), learning_rate=float(optimizer.param_groups[0]['lr']),
                next_learning_rate=next_rate, mask_policy=MASK_POLICY,
                precision=precision, update_seconds=elapsed['seconds'])

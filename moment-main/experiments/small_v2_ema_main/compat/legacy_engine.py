"""Masked shared-cache updates with hidden-point and auxiliary-token weighting.

Input rows already have the fixed cache layout and scaling. The caller owns
epoch ordering, the learning-rate schedule, persistence, and split selection.
MoE balance is computed within each microbatch: token weighting does not make
that nonlinear objective identical to routing one full effective batch.
"""
from __future__ import annotations

from contextlib import nullcontext
import hashlib
import math

import torch


MASK_POLICY = "full-observed-patch-uniform-ceil-keep-partial-visible-v1"


def should_log(step: int) -> bool:
    """Console loss cadence; ``step`` counts successful optimizer updates."""
    return ((100 <= step <= 1000 and step % 100 == 0)
            or (step >= 2000 and step % 1000 == 0))


def _positive_integer(value, name):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def _visible_mask(valid, mask_ratio, generator=None):
    # Match moment_base.pretraining.engine.make_visible_mask exactly, including
    # a full-group CPU draw so training masks do not depend on microbatch size.
    full = valid.reshape(-1, 64, 8).all(-1)
    noise = torch.rand(full.shape, generator=generator)
    noise.masked_fill_(~full, float("inf"))
    order = noise.argsort(dim=1)
    ranks = order.argsort(dim=1)
    keep = torch.ceil(full.sum(1).double() * (1 - mask_ratio)).long()
    hidden_patches = full & (ranks >= keep[:, None])
    return valid & ~hidden_patches.repeat_interleave(8, dim=1)


def _cpu_tensor(value):
    # Copy NumPy/memmap inputs without sharing a read-only cache mapping.
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu")
    return torch.tensor(value, device="cpu")


def prepare_rows(rows, mask_ratio=0.3, seed=None):
    """Return CPU float32[B,1,512] and bool[B,512] valid/visible masks.

    Only fully observed length-eight patches may be hidden. The observed
    points in partial patches stay visible; invalid values become zero in x.
    Training draws from the checkpointed global CPU RNG once per logical group.
    A fixed seed uses independent SHA256(seed, sample_id) CPU generators, making
    validation masks stable across order and batch boundaries without changing
    training RNG state. No split, normalization, transpose, or crop occurs here.
    """
    if not math.isfinite(mask_ratio) or not 0 <= mask_ratio <= 1:
        raise ValueError("mask_ratio must be finite in [0,1]")
    if not rows:
        raise ValueError("rows must contain at least one sample")
    if seed is not None and (not isinstance(seed, int) or isinstance(seed, bool)):
        raise ValueError("seed must be an integer or None")
    values, validity = [], []
    for row in rows:
        identity = row.get("sample_id", "<unknown>")
        x = _cpu_tensor(row["x"]).to(dtype=torch.float32)
        valid = _cpu_tensor(row["x_valid"])
        if x.shape != (1, 512) or valid.shape != (1, 512) or valid.dtype != torch.bool:
            raise ValueError(f"requires x[1,512] and bool x_valid[1,512]: {identity}")
        if not torch.isfinite(x[valid]).all():
            raise ValueError(f"Nonfinite observed value: {identity}")
        values.append(torch.where(valid, x, 0))
        validity.append(valid[0])
    x, valid = torch.stack(values), torch.stack(validity)
    if seed is None:
        visible = _visible_mask(valid, mask_ratio)
    else:
        masks = []
        for row, row_valid in zip(rows, valid):
            if "sample_id" not in row:
                raise ValueError("fixed evaluation masks require sample_id")
            digest = hashlib.sha256(f"{seed}\0{row['sample_id']}".encode("utf-8")).digest()
            generator = torch.Generator(device="cpu")
            generator.manual_seed(int.from_bytes(digest[:8], "big"))
            masks.append(_visible_mask(row_valid[None, :], mask_ratio, generator))
        visible = torch.cat(masks)
    return x, valid, visible


def _execution(model, precision):
    if precision not in {"float32", "bfloat16"}:
        raise ValueError("precision must be float32 or bfloat16; fp16 is unsupported")
    parameters = list(model.parameters())
    if not parameters:
        raise ValueError("model must have parameters")
    device = parameters[0].device
    if any(parameter.device != device for parameter in parameters):
        raise ValueError("all model parameters must be on one device")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("only CUDA and CPU fixtures are supported")
    if precision == "bfloat16" and (device.type != "cuda" or not torch.cuda.is_bf16_supported()):
        raise ValueError("bfloat16 requires supported CUDA; CPU fixtures use float32")
    return parameters, device


def _autocast(precision):
    return (torch.autocast("cuda", dtype=torch.bfloat16)
            if precision == "bfloat16" else nullcontext())


def _coefficient(model, name, default):
    configs = getattr(model, "configs", None)
    value = configs.get(name, default) if isinstance(configs, dict) else getattr(configs, name, default)
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return value


def _patch_counts(valid, visible):
    return (int(valid.reshape(-1, 64, 8).all(-1).sum()),
            int(visible.reshape(-1, 64, 8).all(-1).sum()))


def _active_rows(x, valid, visible):
    hidden = valid & ~visible
    active = hidden.any(1)
    if ((~visible.any(1)) & active).any():
        raise ValueError("hidden targets require a visible observed point")
    return x[active], valid[active], visible[active], hidden[active]


def _forward_sums(model, x, valid, visible, hidden, precision):
    with _autocast(precision):
        output = model(x_enc=x, input_mask=valid.long(), mask=visible.long())
    prediction = output.reconstruction.float()
    if prediction.shape != x.shape:
        raise ValueError("reconstruction shape differs from cached x")
    # Index targets before subtracting: padding and non-target outputs cannot
    # turn an otherwise finite hidden SSE into NaN.
    residual = prediction[:, 0][hidden] - x[:, 0][hidden]
    squared_sum = residual.square().sum(dtype=torch.float32)
    auxiliaries = {}
    for name in ("vq_loss", "vq_codebook_loss", "vq_commitment_loss", "moe_aux_loss"):
        value = getattr(output, name, None)
        if value is None:
            value = squared_sum.new_zeros(())
        if not isinstance(value, torch.Tensor) or value.numel() != 1:
            raise ValueError(f"{name} must be a scalar tensor")
        auxiliaries[name] = value.float().reshape(())
    if not torch.isfinite(squared_sum) or any(not torch.isfinite(v) for v in auxiliaries.values()):
        raise ValueError("Nonfinite reconstruction or auxiliary loss")
    return squared_sum, auxiliaries


def _empty_sums(consumed_samples):
    return dict(squared_sum=0.0, hidden_count=0, consumed_samples=consumed_samples,
                vq_loss_sum=0.0, codebook_loss_sum=0.0, commitment_loss_sum=0.0,
                visible_patch_count=0, moe_aux_loss_sum=0.0, valid_patch_count=0)


def _record_sums(sums, squared_sum, auxiliary, valid_count, visible_count):
    sums["squared_sum"] += float(squared_sum.detach())
    for output_name, sum_name in (("vq_loss", "vq_loss_sum"),
                                  ("vq_codebook_loss", "codebook_loss_sum"),
                                  ("vq_commitment_loss", "commitment_loss_sum")):
        sums[sum_name] += float(auxiliary[output_name].detach()) * visible_count
    sums["moe_aux_loss_sum"] += float(auxiliary["moe_aux_loss"].detach()) * valid_count
    sums["visible_patch_count"] += visible_count
    sums["valid_patch_count"] += valid_count


def perform_update(model, optimizer, rows, micro_batch=256, precision="bfloat16",
                   clip=5.0, mask_ratio=0.3):
    """Consume one logical batch; accumulate gradients, clip, and step once.

    Reconstruction uses SSE / global hidden-point count. Raw VQ fitting losses
    use visible full-patch fractions; MoE auxiliary uses valid full-patch
    fractions. Rows without hidden targets are consumed but excluded from all
    objectives. A whole zero-target group does not update optimizer state.
    FP32 master parameters and CUDA BF16 autocast need no gradient scaler.
    """
    _positive_integer(micro_batch, "micro_batch")
    clip = float(clip)
    if not math.isfinite(clip) or clip <= 0:
        raise ValueError("clip must be finite and positive")
    parameters, device = _execution(model, precision)
    vq_coef = _coefficient(model, "vq_loss_coef", 1.0)
    moe_coef = _coefficient(model, "moe_aux_loss_coef", 0.01)
    x, valid, visible = prepare_rows(rows, mask_ratio=mask_ratio)
    x, valid, visible, hidden = _active_rows(x, valid, visible)
    sums = _empty_sums(len(rows))
    sums["hidden_count"] = int(hidden.sum())
    optimizer.zero_grad(set_to_none=True)
    if sums["hidden_count"] == 0:
        return dict(sums, loss=0.0, reconstruction_loss=0.0, vq_loss=0.0,
                    vq_codebook_loss=0.0, vq_commitment_loss=0.0, moe_aux_loss=0.0,
                    gradient_norm=0.0, optimizer_updated=False)
    total_valid, total_visible = _patch_counts(valid, visible)
    model.train(True)
    try:
        for start in range(0, len(x), micro_batch):
            chunk = slice(start, start + micro_batch)
            valid_count, visible_count = _patch_counts(valid[chunk], visible[chunk])
            squared_sum, auxiliary = _forward_sums(
                model, x[chunk].to(device), valid[chunk].to(device),
                visible[chunk].to(device), hidden[chunk].to(device), precision)
            objective = squared_sum / sums["hidden_count"]
            if total_visible:
                objective = objective + vq_coef * auxiliary["vq_loss"] * (visible_count / total_visible)
            if total_valid:
                objective = objective + moe_coef * auxiliary["moe_aux_loss"] * (valid_count / total_valid)
            objective.backward()
            _record_sums(sums, squared_sum, auxiliary, valid_count, visible_count)
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
        optimizer.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    reconstruction = sums["squared_sum"] / sums["hidden_count"]
    vq = sums["vq_loss_sum"] / total_visible if total_visible else 0.0
    moe = sums["moe_aux_loss_sum"] / total_valid if total_valid else 0.0
    return dict(sums, loss=reconstruction + vq_coef * vq + moe_coef * moe,
                reconstruction_loss=reconstruction, vq_loss=vq, moe_aux_loss=moe,
                vq_codebook_loss=sums["codebook_loss_sum"] / total_visible if total_visible else 0.0,
                vq_commitment_loss=sums["commitment_loss_sum"] / total_visible if total_visible else 0.0,
                gradient_norm=float(gradient_norm), optimizer_updated=True)


@torch.no_grad()
def evaluate_rows(model, rows, precision="bfloat16", mask_ratio=0.3, seed=13):
    """Evaluate one caller-sized microbatch; return sums for global aggregation.

    Divide squared_sum by hidden_count over the entire VAL split. For VQ,
    divide *_loss_sum by visible_patch_count; for MoE divide moe_aux_loss_sum
    by valid_patch_count. MoE still reflects microbatch-local balancing. Model
    mode is restored and validation does not change the training CPU RNG.
    """
    _, device = _execution(model, precision)
    x, valid, visible = prepare_rows(rows, mask_ratio=mask_ratio, seed=seed)
    x, valid, visible, hidden = _active_rows(x, valid, visible)
    sums = _empty_sums(len(rows))
    sums["hidden_count"] = int(hidden.sum())
    if not sums["hidden_count"]:
        return sums
    training = model.training
    model.eval()
    try:
        squared_sum, auxiliary = _forward_sums(model, x.to(device), valid.to(device),
                                              visible.to(device), hidden.to(device), precision)
        valid_count, visible_count = _patch_counts(valid, visible)
        _record_sums(sums, squared_sum, auxiliary, valid_count, visible_count)
    finally:
        model.train(training)
    return sums

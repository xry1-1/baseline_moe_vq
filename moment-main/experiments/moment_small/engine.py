"""Masked-point reconstruction objective, shared by training and validation."""
from contextlib import nullcontext
import math

import torch


def cosine_lr(batch, total_batches, initial=1e-4, final=1e-5):
    """Use the initial LR on the first batch and final LR on the last batch."""
    if not 1 <= batch <= total_batches:
        raise ValueError("Batch number is outside the two-epoch training budget")
    fraction = (batch - 1) / max(1, total_batches - 1)
    return final + .5 * (initial - final) * (1 + math.cos(math.pi * fraction))


def masked_batch(model, x, valid, *, micro_batch, device, precision,
                 optimizer=None, visible=None):
    """One logical batch, with one mask and one denominator across microbatches.

    Inputs are CPU float32 [B,1,512] and bool [B,512]. Loss is in the cache's
    input scale, after Main's usual RevIN denormalization. Padding is excluded.
    No-context/no-target rows cannot define this reconstruction task and are
    counted separately. Optimizer steps are never silently skipped for NaNs.
    """
    if (x.ndim != 3 or tuple(x.shape[1:]) != (1, 512)
            or valid.shape != (len(x), 512) or valid.dtype != torch.bool
            or x.dtype != torch.float32 or x.device.type != "cpu"
            or valid.device.type != "cpu" or micro_batch < 1):
        raise ValueError("Expected CPU float32 [B,1,512] and bool [B,512]")
    if not torch.isfinite(x[:, 0][valid]).all():
        raise ValueError("Cache marked a nonfinite observation as valid")
    if precision not in {"float32", "bfloat16"}:
        raise ValueError("Unsupported precision")
    if visible is None:
        visible = model.mask_generator.generate_mask(x=x, input_mask=valid.long()).bool()
    if visible.shape != valid.shape or visible.device.type != "cpu":
        raise ValueError("Visible mask must have CPU shape [B,512]")
    visible = visible.bool() & valid
    hidden = valid & ~visible
    context_ok, target_ok = visible.any(dim=1), hidden.any(dim=1)
    active = context_ok & target_ok
    metrics = dict(active_rows=int(active.sum()), no_context_rows=int((~context_ok).sum()),
                   no_target_rows=int((~target_ok).sum()))
    x = torch.where(valid[:, None, :], x, 0)[active]
    valid, visible, hidden = valid[active], visible[active], hidden[active]
    targets = int(hidden.sum())
    metrics.update(hidden_count=targets, squared_error_sum=0., loss=None,
                   reconstruction_loss=None, gradient_norm=None,
                   optimizer_step_applied=False)
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    if not targets:
        return metrics
    error_sum = 0.
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(x), micro_batch):
            chunk = slice(start, start + micro_batch)
            values = x[chunk].to(device, non_blocking=True)
            target = hidden[chunk].to(device, non_blocking=True)
            autocast = (torch.autocast("cuda", dtype=torch.bfloat16)
                        if precision == "bfloat16" else nullcontext())
            with autocast:
                output = model(x_enc=values,
                               input_mask=valid[chunk].to(device, dtype=torch.long),
                               mask=visible[chunk].to(device, dtype=torch.long))
            # Select before squaring: padded or otherwise unscored positions
            # must not contaminate gradients through 0 * NaN.
            residual = output.reconstruction[:, 0].float()[target] - values[:, 0][target]
            chunk_error = residual.square().sum()
            if not torch.isfinite(chunk_error):
                raise FloatingPointError("Nonfinite masked reconstruction loss; optimizer was not stepped")
            if optimizer is not None:
                (chunk_error / targets).backward()
            error_sum += float(chunk_error.detach())
    gradient = None
    if optimizer is not None:
        try:
            gradient = float(torch.nn.utils.clip_grad_norm_(
                model.parameters(), 5.0, error_if_nonfinite=True))
        except RuntimeError as exc:
            raise FloatingPointError("Nonfinite gradient; optimizer was not stepped") from exc
        optimizer.step()
    loss = error_sum / targets
    return dict(metrics, squared_error_sum=error_sum, loss=loss,
                reconstruction_loss=loss, gradient_norm=gradient,
                optimizer_step_applied=optimizer is not None)

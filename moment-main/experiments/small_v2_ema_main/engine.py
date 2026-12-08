"""Old EMA objectives and update timing, with additive logging statistics."""
import math

import numpy as np

from compat import training_engine as legacy
from compat import legacy_engine


LOSSES = ("loss", "reconstruction_loss", "vq_loss", "vq_codebook_loss",
          "vq_commitment_loss", "moe_aux_loss")
SUM_FIELDS = ("squared_sum", "hidden_count", "consumed_samples", "vq_loss_sum",
              "codebook_loss_sum", "commitment_loss_sum", "visible_patch_count",
              "moe_aux_loss_sum", "valid_patch_count")


def cosine_lr(batch, total_batches, initial=1e-4, final=1e-5):
    if not 1 <= batch <= total_batches:
        raise ValueError("Batch number is outside the two-epoch training budget")
    fraction = (batch-1) / max(1, total_batches-1)
    return final + .5*(initial-final)*(1+math.cos(math.pi*fraction))


def layout_counts(rows, mask_ratio=.3):
    """Counts implied by the unchanged legacy mask; no random draw is made."""
    valid = np.stack([row["x_valid"] for row in rows]).reshape(len(rows), 512)
    full = valid.reshape(len(rows), 64, 8).all(-1).sum(-1)
    keep = np.ceil(full.astype(np.float64)*(1-mask_ratio)).astype(np.int64)
    active = full > keep
    return dict(active_rows=int(active.sum()), no_target_rows=int((~active).sum()),
                no_context_rows=int((~valid.any(-1)).sum()),
                valid_patch_count=int(full[active].sum()),
                visible_patch_count=int(keep[active].sum()),
                hidden_count=int((full[active]-keep[active]).sum())*8)


def _sums_from_update(result, counts, consumed):
    """Expose legacy sufficient statistics without changing its computation."""
    hidden, visible, valid = (counts[key] for key in
                              ("hidden_count", "visible_patch_count", "valid_patch_count"))
    return dict(squared_sum=result["reconstruction_loss"]*hidden,
                vq_loss_sum=result["vq_loss"]*visible,
                codebook_loss_sum=result["vq_codebook_loss"]*visible,
                commitment_loss_sum=result["vq_commitment_loss"]*visible,
                moe_aux_loss_sum=result["moe_aux_loss"]*valid,
                hidden_count=hidden, visible_patch_count=visible,
                valid_patch_count=valid, consumed_samples=consumed)


def run_batch(model, rows, *, micro_batch, device, precision, optimizer=None, seed=13):
    """Call the original V2 loss engine. EMA refresh belongs after this returns."""
    counts = layout_counts(rows)
    if optimizer is not None:
        result = legacy.perform_update(model, optimizer, rows, micro_batch=micro_batch,
                                       precision=precision, clip=5., mask_ratio=.3)
        result.setdefault("gradient_norm", 0.)
        sums = _sums_from_update(result, counts, len(rows))
        applied = result["optimizer_updated"]
    else:
        previous = model.training
        sums = legacy_engine._empty_sums(0)
        model.eval()
        try:
            for start in range(0, len(rows), micro_batch):
                measured = legacy.evaluate_rows(model, rows[start:start+micro_batch],
                                                 precision=precision, mask_ratio=.3, seed=seed)
                for key in SUM_FIELDS:
                    sums[key] += measured[key]
        finally:
            model.train(previous)
        result = dict(legacy.summarize(sums, 1., .01), gradient_norm=0.)
        applied = False
    if result["hidden_count"] != counts["hidden_count"]:
        raise ValueError("Legacy mask policy and logged target counts disagree")
    return dict(result, **{k: v for k, v in counts.items() if k != "hidden_count"},
                sums=sums, squared_error_sum=sums["squared_sum"], optimizer_step_applied=applied)


def summarize(sums):
    return legacy.summarize(sums, 1., .01)


def refresh_codebooks(model, step, update_on_hit=True):
    """Apply the old EMA once per successful step, or buffer until step5000."""
    interval = 1 if update_on_hit else 5000
    if step < 1 or step % interval:
        return None
    banks = model.vq_vae.refresh()
    active = [bank for bank in banks.values() if bank["updated_codes"]]
    return dict(step=step, refresh_every=interval, updated_banks=len(active),
                updated_codes=sum(bank["updated_codes"] for bank in active),
                sample_count=sum(bank["sample_count"] for bank in banks.values()))

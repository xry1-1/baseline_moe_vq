"""V1 masked reconstruction with a task route for each surviving row."""
from __future__ import annotations

import numpy as np
import torch

from . import legacy_engine as v1


def set_routes(model, rows, training):
    targets = torch.from_numpy(np.stack([row["code_targets"] for row in rows])) if training else None
    model.vq_vae.route([row["bank"] for row in rows], targets,
                       [row.get("code_limit") for row in rows])


def _inputs(rows, mask_ratio, seed=None):
    x, valid, visible = v1.prepare_rows(rows, mask_ratio=mask_ratio, seed=seed)
    selected = (valid & ~visible).any(dim=1)
    x, valid, visible, hidden = v1._active_rows(x, valid, visible)
    active_rows = [rows[index] for index in selected.nonzero(as_tuple=True)[0].tolist()]
    return x, valid, visible, hidden, active_rows


def _get_sums(model, rows, x, valid, visible, hidden, device, precision, training):
    set_routes(model, rows, training)
    return v1._forward_sums(model, x.to(device), valid.to(device), visible.to(device),
                            hidden.to(device), precision)


def summarize(sums, vq_coef, moe_coef):
    reconstruction = sums["squared_sum"] / max(sums["hidden_count"], 1)
    visible_count = max(sums["visible_patch_count"], 1)
    vq = sums["vq_loss_sum"] / visible_count
    moe = sums["moe_aux_loss_sum"] / max(sums["valid_patch_count"], 1)
    return dict(loss=reconstruction + vq_coef * vq + moe_coef * moe,
                reconstruction_loss=reconstruction, vq_loss=vq, moe_aux_loss=moe,
                vq_codebook_loss=sums["codebook_loss_sum"] / visible_count,
                vq_commitment_loss=sums["commitment_loss_sum"] / visible_count,
                hidden_count=sums["hidden_count"], consumed_samples=sums["consumed_samples"])


def perform_update(model, optimizer, rows, *, micro_batch, precision, clip, mask_ratio):
    parameters, device = v1._execution(model, precision)
    vq_coef = v1._coefficient(model, "vq_loss_coef", 1.0)
    moe_coef = v1._coefficient(model, "moe_aux_loss_coef", .01)
    x, valid, visible, hidden, active_rows = _inputs(rows, mask_ratio)
    sums = v1._empty_sums(len(rows))
    sums["hidden_count"] = int(hidden.sum())
    optimizer.zero_grad(set_to_none=True)
    if not sums["hidden_count"]:
        return dict(summarize(sums, vq_coef, moe_coef), optimizer_updated=False)
    total_valid, total_visible = v1._patch_counts(valid, visible)
    model.train()
    try:
        for start in range(0, len(x), micro_batch):
            chunk = slice(start, start + micro_batch)
            valid_count, visible_count = v1._patch_counts(valid[chunk], visible[chunk])
            squared_sum, auxiliary = _get_sums(model, active_rows[chunk], x[chunk], valid[chunk],
                visible[chunk], hidden[chunk], device, precision, training=True)
            objective = squared_sum / sums["hidden_count"]
            if total_visible:
                objective = objective + vq_coef * auxiliary["vq_loss"] * (visible_count / total_visible)
            if total_valid:
                objective = objective + moe_coef * auxiliary["moe_aux_loss"] * (valid_count / total_valid)
            objective.backward()
            v1._record_sums(sums, squared_sum, auxiliary, valid_count, visible_count)
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, clip, error_if_nonfinite=True)
        optimizer.step()
    except BaseException:
        optimizer.zero_grad(set_to_none=True)
        raise
    return dict(summarize(sums, vq_coef, moe_coef), gradient_norm=float(gradient_norm), optimizer_updated=True)


@torch.no_grad()
def evaluate_rows(model, rows, *, precision, mask_ratio, seed):
    _, device = v1._execution(model, precision)
    x, valid, visible, hidden, active_rows = _inputs(rows, mask_ratio, seed=seed)
    sums = v1._empty_sums(len(rows))
    sums["hidden_count"] = int(hidden.sum())
    if sums["hidden_count"]:
        squared_sum, auxiliary = _get_sums(model, active_rows, x, valid, visible, hidden, device, precision,
                                           training=False)
        valid_count, visible_count = v1._patch_counts(valid, visible)
        v1._record_sums(sums, squared_sum, auxiliary, valid_count, visible_count)
    return sums

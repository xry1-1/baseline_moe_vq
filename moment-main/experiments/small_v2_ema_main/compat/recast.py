"""Reliability-guided refresh of VQ latent centroids from training patches."""
from __future__ import annotations

import math

import torch
from torch import Tensor


_EPSILON = 1e-8
_POINT_CHUNK = 1024
_CENTER_CHUNK = 256


def _cluster_sum(values: Tensor, assignments: Tensor, counts: Tensor) -> Tensor:
    # Stable ordering keeps each code's summation order independent of GPU atomics.
    order = torch.argsort(assignments, stable=True)
    return torch.segment_reduce(values[order], "sum", lengths=counts)


def _pooled_log_ratio(values: Tensor) -> Tensor:
    # log(exp(value) / (exp(total) + epsilon)), without exponentiating total.
    total = values.sum()
    return values - total - torch.log1p(_EPSILON * torch.exp(-total))


def reliability_terms(previous: Tensor, centers: Tensor, points: Tensor, assignments: Tensor) -> Tensor:
    """Return representational quality, historical consistency and OOD sensitivity (Eq. 10–13)."""
    previous, centers, points = (tensor.double() for tensor in (previous, centers, points))
    counts = torch.bincount(assignments, minlength=len(centers))
    point_errors = (points - centers[assignments]).square().sum(dim=1)
    reconstruction = _cluster_sum(point_errors, assignments, counts)
    drift = (centers - previous).square().sum(dim=1)
    energies = []
    for center_block in centers.split(_CENTER_CHUNK):
        energy = centers.new_zeros(len(center_block))
        for point_block in points.split(_POINT_CHUNK):
            energy += torch.cdist(point_block, center_block, p=1).sum(dim=0)
        energies.append(energy)
    energy = torch.cat(energies)
    return torch.stack((
        -torch.expm1(_pooled_log_ratio(reconstruction)),
        torch.exp(_pooled_log_ratio(drift)),
        -torch.expm1(_pooled_log_ratio(energy)),
    ), dim=-1)


def fuse_reliability(scores: Tensor, gamma: float, *, normalize: bool = False) -> Tensor:
    """Compute the fixed-temperature soft minimum in Eq. 15.

    The KL radius in Eq. 14 constrains a distribution. Its dual optimizes over
    temperature. Eq. 15 fixes the temperature and uses an unnormalized sum.
    Normalization adds gamma * log(3), giving a neutral zero for zero scores.
    """
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    scores = scores.double()
    minimum = scores.amin(dim=-1, keepdim=True)
    logits = (minimum - scores) / gamma
    if normalize:
        # At least one logit is zero. log1p/expm1 retain precision near zero.
        return minimum.squeeze(-1) - gamma * torch.log1p(torch.expm1(logits).mean(dim=-1))
    return minimum.squeeze(-1) - gamma * torch.logsumexp(logits, dim=-1)


def _nearest_centers(points: Tensor, centers: Tensor) -> Tensor:
    assignments = []
    for point_block in points.split(_POINT_CHUNK):
        best_distance = points.new_full((len(point_block),), math.inf)
        best_index = torch.zeros(len(point_block), device=points.device, dtype=torch.long)
        for block_number, center_block in enumerate(centers.split(_CENTER_CHUNK)):
            distances = torch.cdist(point_block, center_block, compute_mode="donot_use_mm_for_euclid_dist")
            distance, index = distances.min(dim=1)
            best_index = torch.where(distance < best_distance, index + block_number * _CENTER_CHUNK, best_index)
            best_distance = torch.minimum(best_distance, distance)
        assignments.append(best_index)
    return torch.cat(assignments)


def _cluster_means(points: Tensor, assignments: Tensor, fallback: Tensor) -> tuple[Tensor, Tensor]:
    counts = torch.bincount(assignments, minlength=len(fallback))
    sums = _cluster_sum(points, assignments, counts)
    means = sums / counts.clamp_min(1).unsqueeze(-1)
    covered = counts > 0
    return torch.where(covered.unsqueeze(-1), means, fallback), covered


@torch.no_grad()
def refresh_codebook(
    previous: Tensor, points: Tensor, assignments: Tensor | None, visits: Tensor,
    *, gamma: float, iterations: int = 4,
) -> tuple[Tensor, Tensor]:
    """Return this refresh's codebook and counts of covered refreshes per code.

    Class IDs fix cluster membership when provided. Unsupervised banks use
    warm-started Lloyd iterations with a local, fixed-seed point sample for
    codes awaiting their first assignment.
    """
    if previous.ndim != 2 or not all(previous.shape) or not previous.is_floating_point():
        raise ValueError("previous must be a nonempty floating-point codebook matrix")
    if points.ndim != 2 or points.shape[1] != previous.shape[1] or not points.is_floating_point():
        raise ValueError("points must be a floating-point matrix with the codebook's latent width")
    if visits.shape != previous.shape[:1] or visits.dtype != torch.long or torch.any(visits < 0):
        raise ValueError("visits must contain one nonnegative int64 count per code")
    if type(iterations) is not int or iterations < 1:
        raise ValueError("iterations must be a positive integer")
    if not math.isfinite(gamma) or gamma <= 0:
        raise ValueError("gamma must be finite and positive")
    if assignments is not None:
        if assignments.shape != points.shape[:1] or assignments.dtype not in (
            torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64,
        ):
            raise ValueError("assignments must contain one integer class ID per point")
        assignments = assignments.to(device=previous.device, dtype=torch.long)
        if torch.any((assignments < 0) | (assignments >= len(previous))):
            raise ValueError("assignment is outside the codebook")
    if not len(points):
        return previous.clone(), visits.clone()

    points = points.to(device=previous.device, dtype=torch.float64)
    original = previous.double()
    if not torch.isfinite(points).all() or not torch.isfinite(original).all():
        raise ValueError("points and codebook must be finite")
    seen = visits.to(device=previous.device)
    if assignments is None:
        candidates = original.clone()
        unvisited = torch.nonzero(seen == 0, as_tuple=True)[0][:len(points)]
        generator = torch.Generator(device="cpu").manual_seed(0)
        seeds = torch.randperm(len(points), generator=generator, device="cpu")[:len(unvisited)]
        candidates[unvisited] = points[seeds.to(points.device)]
        for _ in range(iterations):
            assignments = _nearest_centers(points, candidates)
            candidates, covered = _cluster_means(points, assignments, candidates)
        candidates = torch.where(covered.unsqueeze(-1), candidates, original)
    else:
        candidates, covered = _cluster_means(points, assignments, original)

    scores = reliability_terms(original, candidates, points, assignments)
    updated_visits = seen + covered
    # Adapt Eq. 16 as a convex step toward each candidate. Direct multiplication
    # by the unnormalized score can shrink or flip latent centroids.
    gate = fuse_reliability(scores, gamma, normalize=True).clamp(0., 1.)
    step = gate / updated_visits.clamp_min(1)
    step = torch.where(seen == 0, 1., step)
    updated = torch.lerp(original, candidates, step.unsqueeze(-1))
    updated = torch.where(covered.unsqueeze(-1), updated, original)
    return updated.to(dtype=previous.dtype), updated_visits.to(device=visits.device)

"""Training-only teacher targets and losses. No teacher is used by the predictors."""

import numpy as np
import torch
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial import cKDTree
from torch.nn import functional


def neighborhood(points, donors, queries):
    if np.intersect1d(donors, queries).size:
        raise ValueError("query labels must not be donors")
    distances, local = cKDTree(points[donors]).query(
        points[queries], k=8, distance_upper_bound=np.nextafter(12.0, np.inf), workers=1
    )
    available = local < len(donors)
    neighbor = np.zeros_like(local) if not len(donors) else donors[local.clip(max=len(donors) - 1)]
    return distances, neighbor, available


def transfer(dense, truth, queries, distances, neighbors, available):
    current = dense[queries, None]
    sampled = np.where(available, dense[neighbors], 0)
    anchor = np.where(available, truth[neighbors], 0)
    residual = anchor - sampled
    separation = np.abs(sampled - current)
    valid = (
        available
        & (sampled > 0)
        & (current > 0)
        & (separation <= np.maximum(1, 0.04 * current))
        & (abs(residual) <= 4)
    )
    weight = np.where(valid, np.exp(-separation / 1.5) / (1 + distances) ** 2, 0)
    mass = weight.sum(axis=1)
    delta = (weight * residual.clip(-2, 2)).sum(axis=1) / np.maximum(mass, 1e-12)
    target = (current[:, 0] + delta).clip(min=0).astype(np.float32)
    nearest = np.where(available[:, 0], anchor[:, 0], current[:, 0])
    return nearest, target, mass > 0


def blend(primary, peer):
    weight = ((14 - primary) / 5).clip(0, 1)
    mixed = np.where(
        weight < 0.5, primary + weight * (peer - primary), peer - (1 - weight) * (peer - primary)
    )
    return np.where((primary > 0) & (peer > 0), mixed, np.maximum(primary, peer))


def make_targets(truth, lrc, gt_teacher):
    """Return the four stored supervision maps for a single Train128 stereo pair.

    Inputs are H x W disparity arrays in native pixels, with zero for missing labels.
    The student loss uses truth directly wherever a label is present.
    """
    truth, first, second = (np.asarray(x, dtype=np.float32) for x in (truth, lrc, gt_teacher))
    if truth.ndim != 2 or truth.shape != first.shape or truth.shape != second.shape:
        raise ValueError("Need matching H x W ground truth and teacher disparities")
    if not all(np.isfinite(x).all() for x in (truth, first, second)) or (truth < 0).any():
        raise ValueError("Expected finite maps and nonnegative ground truth")
    points = np.indices(truth.shape, dtype=np.int32).reshape(2, -1).T
    flat = truth.ravel()
    donors = np.flatnonzero(flat > 0)
    queries = np.flatnonzero(flat == 0)
    distances, neighbors, available = neighborhood(points, donors, queries)
    absolute = blend(first, second)
    surface = absolute.copy()
    active = np.zeros(flat.shape, np.bool_)
    _, surface.ravel()[queries], active[queries] = transfer(
        absolute.ravel(), flat, queries, distances, neighbors, available
    )
    edges = (
        maximum_filter(absolute, 5, mode="nearest") - minimum_filter(absolute, 5, mode="nearest")
    ) >= 3
    confidence = np.where(
        (first > 0) & (second > 0), 1 / (1 + 0.22 * abs(first - second)), 0.35
    ) * (absolute > 0)
    return dict(
        absolute=absolute.astype(np.float16),
        surface=surface.astype(np.float16),
        confidence=confidence.astype(np.float16),
        flags=active.reshape(truth.shape).astype(np.uint8) + 2 * edges.astype(np.uint8),
    )


def student_loss(prediction, truth, far, initial, absolute, target, confidence, flags):
    def average(value, weight):
        return (value * weight).sum() / weight.sum().clamp_min(1)

    valid = truth > 0
    threshold = torch.maximum(torch.full_like(truth, 3.0), truth * 0.05)
    previous = (initial - truth).abs() / threshold
    weights = valid * (1.0 + 2 * (previous > 0.55) + 4 * (previous > 1))
    supervised = functional.smooth_l1_loss(prediction, truth, reduction="none", beta=0.4).clamp(
        max=22
    )
    relative = (prediction - truth).abs() / threshold
    depth = (
        380 * (prediction.clamp_min(2).reciprocal() - truth.clamp_min(2).reciprocal()).abs()
    ).clamp(max=22)
    anchor = flags.long().bitwise_and(1) > 0
    edge = flags >= 2
    use = (
        (~valid)
        & (confidence > 0.6)
        & (absolute > 0)
        & (
            (absolute - initial).abs()
            < torch.maximum(torch.full_like(absolute, 12.0), 0.12 * absolute)
        )
    )
    weight = use * confidence * (0.22 + 0.78 * anchor) * (1 + 1.5 * edge)
    peer = functional.smooth_l1_loss(prediction, target, reduction="none", beta=0.35).clamp(max=16)
    peer_ratio = (prediction - target).abs() / torch.maximum(
        torch.full_like(target, 3.0), 0.05 * target
    )
    far_hint = (absolute >= 4.75) & (absolute <= 10)
    distance = (
        380 * (prediction.clamp_min(2).reciprocal() - target.clamp_min(2).reciprocal()).abs()
    ).clamp(max=12)
    stable = torch.where(valid, previous < 0.4, ~use)
    hold = functional.smooth_l1_loss(prediction, initial, reduction="none", beta=0.5)
    return (
        average(supervised, weights)
        + 1.4 * average(torch.sigmoid((relative - 0.89) * 8), valid)
        + 0.34 * average(depth, far * valid)
        + 0.72 * average(peer + 0.5 * torch.sigmoid((peer_ratio - 0.85) * 8), weight)
        + 0.32 * average(distance, weight * far_hint)
        + 0.12 * average(hold, stable)
    )


def focal_tail_loss(pred, truth, far, magnified):
    # Inputs are in native pixels. Discount isolated misses in sparsely labeled crops.
    support = (far > 0) & (truth > 0) & magnified.reshape(-1, 1, 1, 1)
    excess = ((pred - truth).abs() - 1).relu()
    weight = (8 / truth.clamp_min(4)).detach()
    denom = torch.maximum((support & (excess > 0)).sum(), 0.2 * support.sum()).clamp_min(64)
    return (weight * excess.log1p() * support).sum() / denom

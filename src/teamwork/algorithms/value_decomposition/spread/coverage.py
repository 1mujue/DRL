"""A dense team reward derived from coverage, with no assigned targets."""

import numpy as np

from ....evaluation.metrics.spread.rules import COVERAGE_RADIUS, spread_distances


def coverage_reward(env):
    distances = spread_distances(env.task_snapshot())
    near = np.exp(-0.5 * (distances / (3 * COVERAGE_RADIUS)) ** 2)
    covered = distances < COVERAGE_RADIUS
    return float(np.mean(0.6 * near + 0.4 * covered))


def counterfactual_goal_loss(local_values, batch):
    """Score all own choices given teammates' actual choices from replay."""
    import torch
    from torch.nn import functional as F

    count = local_values.shape[-1]
    observations = batch["observations"][:, :-1]
    offset = observations[..., 4 : 4 + 2 * count].unflatten(-1, (count, 2))
    quality = torch.exp(-torch.linalg.vector_norm(offset, dim=-1) / 0.7)
    chosen = F.one_hot(batch["actions"], count)
    other = ~torch.eye(count, dtype=torch.bool, device=chosen.device)[..., None]
    # Axes are sample, time, ego, teammate, and landmark.
    contribution = (chosen * quality).unsqueeze(-3).masked_fill(~other, 0)
    teammate_best = contribution.amax(dim=-2)
    unclaimed = (chosen.sum(dim=-2, keepdim=True) - chosen) == 0
    marginal = 0.6 * unclaimed + 0.4 * (quality - teammate_best).clamp_min(0)
    centered = local_values - local_values.mean(dim=-1, keepdim=True)
    target = marginal - marginal.mean(dim=-1, keepdim=True)
    return F.mse_loss(centered[batch["filled"].bool()], target[batch["filled"].bool()])

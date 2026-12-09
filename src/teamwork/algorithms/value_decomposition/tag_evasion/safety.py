"""A local predictive action mask and a training-only survival reward in Tag."""

import numpy as np

from .coach import MOVES


def predictive_boundary_actions(observations, spec):
    mask = np.empty((len(spec.agents), 5), dtype=bool)
    for i, agent in enumerate(spec.agents):
        velocity, position = observations[agent][:2], observations[agent][2:4]
        speed = 0.75 * velocity + 0.4 * MOVES
        speed *= 1.3 / np.maximum(1.3, np.linalg.norm(speed, axis=-1, keepdims=True))
        future = position + 0.1 * velocity + 0.15 * speed
        excursion = np.abs(future).max(axis=-1)
        allowed = excursion <= 0.985
        if not allowed.any():
            allowed[excursion.argmin()] = True
        mask[i] = allowed
    return mask


def bounded_clearance(snapshot):
    positions, sizes, predators = (snapshot[k] for k in ("positions", "sizes", "predators"))
    prey = positions[~predators]
    distance = np.linalg.norm(positions[predators, None] - prey[None], axis=-1)
    clearance = (distance - sizes[predators, None] - sizes[None, ~predators]).min(axis=0)
    edge = np.abs(prey).max(axis=-1)
    safe = (clearance >= 0) & (edge <= 1.0)
    return float(np.mean(
        0.5 * safe + 0.5 * np.clip(clearance / 0.5, 0, 1)
        - np.maximum(0, edge - 0.9) - (edge > 1)
    ))

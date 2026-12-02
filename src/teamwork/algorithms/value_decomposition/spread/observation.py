"""Assign Spread landmarks from each agent's initial MPE observation."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment


def landmark_geometry(observations, count):
    landmarks = observations[..., 4 : 4 + 2 * count].unflatten(-1, (count, 2))
    teammates = observations[..., 4 + 2 * count : 2 + 4 * count].unflatten(-1, (count - 1, 2))
    own = torch.linalg.vector_norm(landmarks, dim=-1)
    other = torch.linalg.vector_norm(landmarks.unsqueeze(-2) - teammates.unsqueeze(-3), dim=-1)
    return landmarks, own, other


def coordination_features(observations, count):
    """Each landmark's distances to self and to the nearest teammate."""
    _, own, other = landmark_geometry(observations, count)
    return torch.cat((own, other.amin(dim=-1)), dim=-1)


def landmark_action_features(observations, count):
    """Describe every candidate in the same coordinates, independent of its ID."""
    goal, own, other = landmark_geometry(observations, count)
    agent = observations[..., :4].unsqueeze(-2).expand(*goal.shape[:-1], 4)
    others = other.sort(dim=-1).values
    return torch.cat((agent, goal, own.unsqueeze(-1), others), dim=-1)


class SpreadGoals:
    """Keep a one-to-one assignment fixed for the episode.

    Full-visibility Spread observations contain every landmark and every other
    agent in stable world order. Insert the missing self row at the known agent
    index. All distances can then be computed in the observing agent's frame.
    """

    def __init__(self, spec):
        count = len(spec.agents)
        if any(width != 6 * count for width in spec.observation_sizes):
            raise ValueError("Spread goal input requires full, unmasked MPE Spread observations")
        self.count = count
        self.targets = None

    def reset(self):
        self.targets = None

    def pack(self, packed):
        count = self.count
        landmarks = packed[:, 4 : 4 + 2 * count].reshape(count, count, 2)
        if self.targets is None:
            teammates = packed[:, 4 + 2 * count : 2 + 4 * count].reshape(count, count - 1, 2)
            targets = []
            for i, (goals, others) in enumerate(zip(landmarks, teammates, strict=True)):
                positions = np.insert(others.astype(np.float64), i, 0, axis=0)
                distances = np.linalg.norm(positions[:, None] - goals.astype(np.float64)[None], axis=-1)
                _, assignment = linear_sum_assignment(distances)
                targets.append(assignment[i])
            self.targets = np.asarray(targets)
        # Replace absolute self position with the goal offset in the four network inputs.
        packed[:, 2:4] = landmarks[np.arange(count), self.targets]
        return packed

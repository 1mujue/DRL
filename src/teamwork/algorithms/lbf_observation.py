"""Relative coordinates for the 8x8 one-food LBF observation."""

import torch
from torch import nn


class LBFRelativeObservations(nn.Module):
    """Represent positions relative to each agent using its existing observations."""

    def forward(self, observation):
        own = observation[..., 3:5]
        return torch.cat(
            (
                (observation[..., :2] - own) / 7,
                (observation[..., 6:8] - own) / 7,
                own / 7,
                observation[..., [2, 5, 8]] / 3,
                observation[..., 9:],
            ),
            dim=-1,
        )

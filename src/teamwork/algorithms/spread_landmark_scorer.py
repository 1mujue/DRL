"""Permutation-equivariant scoring for the freely selectable Spread landmarks."""

import torch
from torch import nn


def validate_landmark_scorer(config):
    enabled = config.get("landmark_scorer", False)
    if type(enabled) is not bool:
        raise ValueError("landmark_scorer must be boolean")
    context = config.get("spread_landmark_context", False)
    if type(context) is not bool or context and not enabled:
        raise ValueError("Spread landmark context requires landmark_scorer")
    motion = config.get("env_kwargs", {}).get("landmark_motion_context", False)
    if motion and not context:
        raise ValueError("Spread motion context requires the contextual landmark scorer")
    if enabled:
        settings = config.get("env_kwargs", {})
        if (
            config["env"] != "spread"
            or settings.get("action_mode") != "landmark"
            or settings.get("num_agent_neighbors") is not None
        ):
            raise ValueError(
                "The landmark scorer requires Spread landmarks and full neighbor observations"
            )


class LandmarkScorer(nn.Module):
    """Apply the same learned function to every landmark independently."""

    feature_count = 7
    context_feature_count = 16
    motion_feature_count = 21

    def __init__(self, count, score_network, *, context=False, motion=False):
        super().__init__()
        self.count = count
        self.context = context
        self.motion = motion
        self.score_network = score_network

    def forward(self, observation):
        end = 4 + 2 * self.count
        landmarks = observation[..., 4:end].unflatten(-1, (self.count, 2))
        if self.count == 1:
            nearest_other = torch.zeros_like(landmarks[..., :1])
        else:
            neighbors = observation[..., end : end + 2 * (self.count - 1)].unflatten(
                -1, (self.count - 1, 2)
            )
            relative = landmarks.unsqueeze(-2) - neighbors.unsqueeze(-3)
            nearest_other = torch.linalg.vector_norm(relative, dim=-1).amin(dim=-1, keepdim=True)
        distance = torch.linalg.vector_norm(landmarks, dim=-1, keepdim=True)
        velocity = observation[..., :2].unsqueeze(-2).expand_as(landmarks)
        features = torch.cat(
            (landmarks, velocity, distance, nearest_other, nearest_other - distance),
            dim=-1,
        )
        if self.context:
            features = (
                torch.cat(
                    (features, self._context(landmarks, distance, neighbors, velocity)), dim=-1
                )
                if self.count > 1
                else torch.cat(
                    (features, torch.zeros_like(features[..., :1]).expand(*features.shape[:-1], 9)),
                    dim=-1,
                )
            )
        if self.motion:
            previous = observation[..., -(3 * self.count - 2) :]
            selected = previous[..., : self.count].unsqueeze(-1)
            if self.count > 1:
                shifts = previous[..., self.count :].unflatten(-1, (self.count - 1, 2))
                features = torch.cat(
                    (features, self._motion(landmarks, distance, neighbors, shifts, selected)),
                    dim=-1,
                )
            else:
                extras = torch.cat((selected, torch.zeros_like(features[..., :4])), dim=-1)
                features = torch.cat((features, extras), dim=-1)
        return self.score_network(features).squeeze(-1)

    def _motion(self, landmarks, distance, neighbors, shifts, selected):
        relative = landmarks.unsqueeze(-2) - neighbors.unsqueeze(-3)
        gaps = torch.linalg.vector_norm(relative, dim=-1)
        estimated = torch.linalg.vector_norm(relative - 3.0 * shifts.unsqueeze(-3), dim=-1)
        projected = estimated.amin(dim=-1, keepdim=True)
        approaching = torch.relu(gaps - estimated)
        pressure = (torch.exp(-torch.square(estimated / 0.30)) * approaching).sum(
            dim=-1, keepdim=True
        )
        return torch.cat(
            (
                selected,
                projected,
                projected - distance,
                pressure,
                (gaps.amin(dim=-1, keepdim=True) - projected),
            ),
            dim=-1,
        )

    def _context(self, landmarks, distance, neighbors, velocity):
        identity = torch.eye(self.count, dtype=torch.bool, device=landmarks.device)
        # Use distances derived from local observations to describe competing choices.
        distances = torch.linalg.vector_norm(
            landmarks.unsqueeze(-2) - neighbors.unsqueeze(-3),
            dim=-1,
        )
        alternatives = (
            distances.unsqueeze(-3)
            .masked_fill(
                identity.unsqueeze(-1),
                torch.inf,
            )
            .amin(dim=-2)
        )
        own_alternative = (
            distance.squeeze(-1)
            .unsqueeze(-2)
            .masked_fill(identity, torch.inf)
            .amin(dim=-1, keepdim=True)
        )
        target_separation = (
            torch.linalg.vector_norm(
                landmarks.unsqueeze(-2) - landmarks.unsqueeze(-3),
                dim=-1,
            )
            .masked_fill(identity, torch.inf)
            .amin(dim=-1, keepdim=True)
        )
        heading = (velocity * landmarks).sum(dim=-1, keepdim=True) / distance.clamp_min(0.01)
        return torch.cat(
            (
                own_alternative - distance,
                (distances - alternatives).amin(dim=-1, keepdim=True),
                (distances - alternatives).mean(dim=-1, keepdim=True),
                (distances < distance).to(distances.dtype).mean(dim=-1, keepdim=True),
                torch.exp(-torch.square(distances / 0.25)).sum(dim=-1, keepdim=True),
                target_separation,
                heading,
                torch.linalg.vector_norm(velocity, dim=-1, keepdim=True),
                (distances - distance).mean(dim=-1, keepdim=True),
            ),
            dim=-1,
        )

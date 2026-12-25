"""Learn one scoring function for the native actions of the Tag prey."""

import torch
from torch import nn

from .vdn_mat_dec.environments.motion_features import PreyMotionFeatures


def validate_tag_action_scorer(config):
    enabled = config.get("tag_action_scorer", False)
    if type(enabled) is not bool:
        raise ValueError("tag_action_scorer must be boolean")
    pursuit = config.get("tag_pursuit_scorer", False)
    settings = config.get("env_kwargs", {})
    if (
        type(pursuit) is not bool
        or pursuit
        and (
            config["env"] != "tag"
            or config.get("train_team") != "predators"
            or settings.get("action_mode", "movement") != "movement"
            or settings.get("num_good", 1) != 1
            or settings.get("num_adversaries", 3) < 2
            or settings.get("num_obstacles", 2) < 1
            or settings.get("curriculum", False)
            or settings.get("num_agent_neighbors") is not None
            or settings.get("num_landmark_neighbors") is not None
        )
    ):
        raise ValueError("Tag pursuit scoring requires the native full-view pursuit task")
    geometry = config.get("tag_prey_pressure_features", False)
    if (
        type(geometry) is not bool
        or geometry
        and (
            config.get("algorithm") != "vdn"
            or not enabled
            or not config.get("env_kwargs", {}).get("prey_extended_motion")
        )
    ):
        raise ValueError("Tag prey pressure features require VDN and extended action scoring")
    if enabled and (
        config["env"] != "tag" or not config.get("env_kwargs", {}).get("prey_motion_features")
    ):
        raise ValueError("Tag action scoring requires prey motion features")


class TagActionScorer(nn.Module):
    """Combine local context with motion features for each independently available action."""

    input_size = 14
    extended_input_size = 26
    pressure_input_size = 34
    action_count = 5

    def __init__(self, network, *, extended=False, pressure=False, predator_count=3):
        super().__init__()
        self.network = network
        self.extended = extended
        self.pressure = pressure
        self.predator_count = predator_count
        self.feature_count = (
            PreyMotionFeatures.extended_feature_count
            if extended
            else PreyMotionFeatures.feature_count
        )

    def forward(self, observation):
        candidates = observation[..., -self.feature_count :].unflatten(-1, (self.action_count, -1))
        geometry = candidates[..., :4]
        if self.extended:
            geometry = torch.cat((geometry, candidates[..., 6:]), dim=-1)
        relative = geometry - geometry.mean(dim=-2, keepdim=True)
        base = geometry.mean(dim=-2, keepdim=True).expand_as(geometry)
        features = torch.cat((candidates, relative, base), dim=-1)
        if self.pressure:
            features = torch.cat(
                (features, self._pressure_features(observation, candidates)), dim=-1
            )
        return self.network(features).squeeze(-1)

    def _pressure_features(self, observation, candidates):
        end = observation.shape[-1] - self.feature_count
        predators = observation[..., end - 2 * self.predator_count : end].unflatten(
            -1, (self.predator_count, 2)
        )
        # Compare each candidate's motion against the whole observed pursuer set.
        motion = 0.1 * (observation[..., None, :2] + 2.3125 * candidates[..., 4:6])
        relative = predators.unsqueeze(-3) - motion.unsqueeze(-2)
        distance = torch.linalg.vector_norm(relative, dim=-1)
        nearest = distance.kthvalue(1, dim=-1, keepdim=True).values
        second = distance.kthvalue(min(2, self.predator_count), dim=-1, keepdim=True).values
        approach = (predators.unsqueeze(-3) * motion.unsqueeze(-2)).sum(dim=-1)
        approach = approach / torch.linalg.vector_norm(predators, dim=-1).unsqueeze(-2).clamp_min(
            0.04
        )
        pressure = (1.0 - distance / 0.8).clamp_min(0.0)
        return torch.cat(
            (
                nearest,
                second,
                second - nearest,
                distance.mean(dim=-1, keepdim=True),
                approach.amax(dim=-1, keepdim=True),
                approach.mean(dim=-1, keepdim=True),
                pressure.sum(dim=-1, keepdim=True),
                torch.linalg.vector_norm(pressure, dim=-1, keepdim=True),
            ),
            dim=-1,
        )


class TagPursuitScorer(nn.Module):
    """Learn an action value from rotation-consistent local motion descriptors."""

    input_size = 15

    def __init__(self, network, landmark_count):
        super().__init__()
        self.network = network
        self.landmark_end = 4 + 2 * landmark_count
        self.register_buffer("motors", torch.from_numpy(0.75 * PreyMotionFeatures.motors).float())

    def forward(self, observation):
        features = pursuit_features(observation, self.motors, self.landmark_end)
        return self.network(features).squeeze(-1)


def pursuit_features(observation, motors, landmark_end):
    """Describe each Tag movement action from one current local observation."""
    own_velocity = observation[..., None, :2]
    own_position = observation[..., None, 2:4]
    blocks = observation[..., 4:landmark_end].unflatten(-1, (-1, 2))
    peers = observation[..., landmark_end:-4].unflatten(-1, (-1, 2))
    target = observation[..., None, -4:-2]
    target_velocity = observation[..., None, -2:]
    candidate = 0.75 * own_velocity + motors
    speed = torch.linalg.vector_norm(candidate, dim=-1, keepdim=True)
    candidate = candidate / speed.clamp_min(1.0)
    motion = 0.1 * (own_velocity + 1.75 * candidate)
    prey_future = target + 0.245 * target_velocity - motion
    block_gaps = torch.linalg.vector_norm(blocks.unsqueeze(-3) - motion.unsqueeze(-2), dim=-1)
    team_gaps = torch.linalg.vector_norm(peers.unsqueeze(-3) - motion.unsqueeze(-2), dim=-1)
    other_prey_gap = torch.linalg.vector_norm(peers - target, dim=-1).amin(dim=-1, keepdim=True)
    target_gap = torch.linalg.vector_norm(target, dim=-1).expand_as(speed[..., 0])
    block_gap = block_gaps.amin(dim=-1)
    return torch.stack(
        (
            (motors.abs().sum(dim=-1) == 0).expand_as(target_gap).to(observation.dtype),
            target_gap,
            torch.linalg.vector_norm(prey_future, dim=-1),
            (motors * target).sum(dim=-1),
            (motors * target_velocity).sum(dim=-1),
            (motors * own_velocity).sum(dim=-1),
            (candidate * target).sum(dim=-1),
            (candidate * target_velocity).sum(dim=-1),
            block_gap,
            (0.30 - block_gap).clamp_min(0.0),
            team_gaps.amin(dim=-1),
            team_gaps.mean(dim=-1),
            other_prey_gap.expand_as(target_gap),
            torch.linalg.vector_norm(candidate, dim=-1),
            (own_position + motion).abs().amax(dim=-1),
        ),
        dim=-1,
    )

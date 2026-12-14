"""A learned encoder for raw Tag opponent and obstacle observations."""

import torch
from torch import nn


class TagEvasionEncoder(nn.Module):
    """Use shared weights for equivalent objects across the two observed frames."""

    output_size = 52

    def __init__(self, landmark_count, observation_size):
        super().__init__()
        self.obstacle_end = 4 + 2 * landmark_count
        self.frame_size = observation_size // 2
        self.threat = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())
        self.obstacle = nn.Sequential(nn.Linear(2, 16), nn.SiLU(), nn.Linear(16, 16), nn.SiLU())

    def forward(self, observation):
        current, past = observation.split(self.frame_size, dim=-1)
        opponents = current[..., self.obstacle_end :].unflatten(-1, (-1, 2))
        past_opponents = past[..., self.obstacle_end :].unflatten(-1, (-1, 2))
        threats = self.threat(torch.cat((opponents, past_opponents), dim=-1))
        obstacles = self.obstacle(current[..., 4 : self.obstacle_end].unflatten(-1, (-1, 2)))
        return torch.cat(
            (
                current[..., :4],
                threats.amax(dim=-2),
                threats.mean(dim=-2),
                obstacles.amax(dim=-2),
            ),
            dim=-1,
        )


def validate_evasion_encoder(config):
    spread = config.get("spread_directional_movement", False)
    if (
        type(spread) is not bool
        or spread
        and (
            config["env"] != "spread"
            or config.get("landmark_scorer")
            or config.get("env_kwargs", {}).get("action_mode", "movement") != "movement"
        )
    ):
        raise ValueError("Spread directional movement requires the native actions")
    enabled = config.get("tag_evasion_encoder", False)
    directional = config.get("tag_directional_policy", False)
    settings = config.get("env_kwargs", {})
    if type(directional) is not bool or directional and enabled:
        raise ValueError("Choose one Tag evasion model")
    if (
        type(enabled) is not bool
        or (enabled or directional)
        and (
            config["env"] != "tag"
            or config.get("train_team") != "prey"
            or not settings.get("prey_observation_history")
            or settings.get("num_obstacles", 2) < 1
            or settings.get("num_adversaries", 3) < 1
            or settings.get("num_agent_neighbors") is not None
            or settings.get("num_landmark_neighbors") is not None
            or config.get("tag_action_scorer")
            or config.get("tag_pursuit_scorer")
        )
    ):
        raise ValueError("Tag evasion encoder requires unmodified full observations with history")


class TagDirectionalPolicy(nn.Module):
    """Tie learned filters across compass directions in one policy forward pass."""

    def __init__(self, observation_size, width):
        super().__init__()
        self.observation_size = observation_size
        self.width = width
        self.input_layer = nn.Linear(observation_size, width)
        self.direction = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 1))
        self.wait = nn.Linear(width, 1)
        self.register_buffer(
            "frames",
            torch.tensor(
                [
                    [[1, 0], [0, 1]],
                    [[1, 0], [0, -1]],
                    [[0, 1], [-1, 0]],
                    [[0, 1], [1, 0]],
                    [[-1, 0], [0, -1]],
                    [[-1, 0], [0, 1]],
                    [[0, -1], [1, 0]],
                    [[0, -1], [-1, 0]],
                ],
                dtype=torch.float32,
            ),
            persistent=False,
        )

    def forward(self, observation):
        canonical = self.input_layer.weight.unflatten(-1, (-1, 2))
        kernels = torch.einsum("wpi,gij->gwpj", canonical, self.frames)
        hidden = torch.nn.functional.linear(
            observation,
            kernels.flatten(0, 1).flatten(-2),
            self.input_layer.bias.repeat(len(self.frames)),
        )
        directions = torch.nn.functional.silu(hidden)
        directions = directions.unflatten(-1, (4, 2, self.width)).amax(dim=-2)
        opposite = directions.roll(2, dims=-2)
        sides = (directions.roll(1, dims=-2) + directions.roll(-1, dims=-2)) * 0.5
        scores = self.direction(torch.cat((directions, opposite, sides), dim=-1)).squeeze(-1)
        wait = self.wait(directions.mean(dim=-2))
        return torch.cat((wait, scores[..., [2, 0, 3, 1]]), dim=-1)

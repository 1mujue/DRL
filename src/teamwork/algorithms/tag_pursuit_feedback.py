"""Training reward for the selected pursuit action using the preceding local view."""

import numpy as np
import torch

from .tag_action_scorer import pursuit_features
from .vdn_mat_dec.environments.motion_features import PreyMotionFeatures


class TagPursuitFeedback:
    """Add a bounded motion hint early in training, then return to outcome rewards."""

    def __init__(self, agents, landmark_end, weight, total_steps):
        self.agents = agents
        self.landmark_end = landmark_end
        self.weight = weight
        self.fade_steps = max(1, int(0.8 * total_steps))
        self.step = 0
        self.motors = torch.from_numpy(0.75 * PreyMotionFeatures.motors).float()

    def reset(self, observations):
        self.previous = np.stack([observations[agent] for agent in self.agents])

    @torch.no_grad()
    def apply(self, shaped_rewards, observations, actions):
        if self.step >= self.fade_steps:
            return
        if actions is None:
            raise ValueError("Tag pursuit feedback requires the executed actions")
        following = np.stack([observations[agent] for agent in self.agents])
        chosen = torch.as_tensor([actions[agent] for agent in self.agents], dtype=torch.long)
        features = pursuit_features(torch.as_tensor(self.previous), self.motors, self.landmark_end)
        selected = features[torch.arange(len(self.agents)), chosen]
        coast = features[:, 0]
        # Compare the chosen action with coasting, in the same observed frame.
        approach = coast[:, 2] - selected[:, 2]
        obstacle = coast[:, 9] - selected[:, 9]
        team = (0.16 - coast[:, 10]).clamp_min(0) - (0.16 - selected[:, 10]).clamp_min(0)
        edge = (coast[:, 14] - 0.85).clamp_min(0) - (selected[:, 14] - 0.85).clamp_min(0)
        score = ((approach + 0.45 * obstacle + 0.20 * team + 0.30 * edge) / 0.06).clamp(-1, 1)
        actual_motion = np.linalg.norm(following[:, 2:4] - self.previous[:, 2:4], axis=1)
        stalled = (chosen != 0) & (selected[:, 13] > 0.24) & torch.as_tensor(actual_motion < 0.015)
        scale = self.weight * (1.0 - self.step / self.fade_steps)
        bonuses = scale * (score - 0.25 * stalled)
        for agent, bonus in zip(self.agents, bonuses.tolist(), strict=True):
            shaped_rewards[agent] += bonus
        self.previous = following
        self.step += 1

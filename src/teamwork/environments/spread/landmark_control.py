"""Spread with a selectable landmark as each agent's action."""

import numpy as np
from gymnasium.spaces import Discrete

from ..adapters.mpe import MPEEnvironment


class LandmarkControlSpread(MPEEnvironment):
    """The policy chooses a landmark every step; a local controller steers toward it."""

    def __init__(self, env):
        super().__init__(env)
        count = super().policy_metadata["landmark_count"]
        self._landmark_spaces = {agent: Discrete(count) for agent in self.possible_agents}
        self._observations = {}

    @property
    def policy_metadata(self):
        return {**super().policy_metadata, "landmark_control": True}

    def action_space(self, agent):
        return self._landmark_spaces[agent]

    def reset(self, seed=None, options=None):
        self._observations, info = super().reset(seed=seed, options=options)
        return self._observations, info

    def step(self, actions):
        movements = {}
        for agent in self.agents:
            landmark = actions[agent]
            if not self.action_space(agent).contains(landmark):
                raise ValueError(f"Invalid Spread landmark action for {agent}: {landmark}")
            obs = self._observations[agent]
            offset = obs[4 + 2 * landmark : 6 + 2 * landmark]
            steering = offset - 0.3 * obs[:2]
            axis = int(np.argmax(np.abs(steering)))
            movements[agent] = (
                0 if np.linalg.norm(steering) < 0.045 else 1 + 2 * axis + int(steering[axis] > 0)
            )
        result = super().step(movements)
        self._observations = result[0]
        return result

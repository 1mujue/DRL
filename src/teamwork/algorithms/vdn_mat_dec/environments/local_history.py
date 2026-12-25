"""Short own-action and pose histories for discrete grid observations."""

from collections import deque

import numpy as np


class LocalActionHistory:
    """Append past local measurements without selecting or replacing actions."""

    window = 8
    statistics = 4

    def __init__(self, pose, action_count, forward_action=None, carrying_index=None):
        self.pose = pose
        self.action_count = action_count
        self.forward_action = forward_action
        self.carrying_index = carrying_index
        self.reset()

    @property
    def size(self):
        return self.action_count + self.statistics

    def reset(self):
        self.poses = deque(maxlen=self.window)
        self.blocked = 0
        self.returning = False

    def observe(self, observation, action=None, reward=0.0):
        pose = self.pose(observation)
        tile = pose[:2]
        if action is not None:
            previous = self.poses[-1]
            self.blocked = (
                self.blocked + 1 if action == self.forward_action and tile == previous[:2] else 0
            )
            if self.carrying_index is not None:
                self.returning = (self.returning or reward > 0) and bool(
                    observation[self.carrying_index]
                )
        extra = np.zeros(self.size, dtype=np.float32)
        if action is not None:
            extra[action] = 1.0
        extra[-4:] = (
            self.poses.count(pose) / self.window,
            sum(previous[:2] == tile for previous in self.poses) / self.window,
            min(self.blocked, 4) / 4,
            float(self.returning),
        )
        self.poses.append(pose)
        return np.concatenate((observation, extra))

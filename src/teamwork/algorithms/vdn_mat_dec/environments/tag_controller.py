"""Translate locally chosen desired motion into native discrete MPE actions."""

import numpy as np


class TagVelocityController:
    def __init__(self, target_speed, damping=0.75, threshold=0.16):
        self.target_speed = float(target_speed)
        self.damping = float(damping)
        self.threshold = float(threshold)
        directions = (
            (0.0, 0.0),
            (-1.0, 0.0),
            (1.0, 0.0),
            (0.0, -1.0),
            (0.0, 1.0),
            (1.0, 1.0),
            (1.0, -1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
        )
        self.velocities = np.asarray(directions, dtype=np.float32)
        self.velocities[5:] /= np.sqrt(2.0)
        self.velocities *= self.target_speed

    def motor_action(self, observation, choice):
        desired = self.velocities[int(choice)]
        velocity = np.asarray(observation[:2], dtype=np.float32)
        acceleration = desired - self.damping * velocity
        if float(np.max(np.abs(acceleration))) <= self.threshold:
            return 0
        axis = int(np.argmax(np.abs(acceleration)))
        if axis == 0:
            return 2 if acceleration[0] > 0 else 1
        return 4 if acceleration[1] > 0 else 3

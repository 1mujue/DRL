"""Short-horizon motion features from a prey's current and previous observations."""

import numpy as np


class PreyMotionFeatures:
    """Describe each native motor choice in the locally observed geometry."""

    motors = 0.4 * np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    projection_factors = np.array([1.0, 1.75, 2.3125])
    lookahead = np.arange(2, 5)
    feature_count = 30
    extended_feature_count = 50

    def __init__(self, landmarks, neighbors, *, extended=False):
        self.extended = extended
        self.landmarks = landmarks
        self.neighbors = neighbors
        self.offset = 4 + 2 * landmarks

    def __call__(self, observation, previous):
        velocity, position = observation[:2], observation[2:4]
        nearest = observation[self.offset : self.offset + 2 * self.neighbors].reshape(-1, 2)
        blocks = observation[4 : self.offset].reshape(-1, 2)

        # Current force first changes velocity, which changes position on the following step.
        # Use one motor impulse followed by coasting to describe the immediate motion.
        next_velocity = 0.75 * velocity + self.motors
        speed = np.linalg.norm(next_velocity, axis=-1, keepdims=True)
        next_velocity *= 1.3 / np.maximum(speed, 1.3)
        path = 0.1 * (velocity + self.projection_factors[:, None, None] * next_velocity)
        if previous is None:
            opponent_delta = np.zeros_like(nearest)
        else:
            previous_neighbors = previous[self.offset : self.offset + 2 * self.neighbors]
            opponent_delta = (
                nearest - previous_neighbors.reshape(-1, 2) + (position - previous[2:4])
            )
            norm = np.linalg.norm(opponent_delta, axis=-1, keepdims=True)
            opponent_delta *= 0.1 / np.maximum(norm, 0.1)
        opponents = nearest + self.lookahead[:, None, None] * opponent_delta
        gap = np.linalg.norm(path[:, :, None] - opponents[:, None], axis=-1)
        nearest_gap = gap.min(axis=(0, 2))
        ending_gap = gap[-1].min(axis=-1)
        if self.landmarks:
            clearance = np.linalg.norm(path[:, :, None] - blocks, axis=-1).min(axis=(0, 2))
        else:
            clearance = np.ones(len(self.motors))
        edge = 1.0 - np.abs(path + position).max(axis=(0, 2))
        features = np.column_stack(
            (
                np.clip(nearest_gap, 0.0, 2.0),
                np.clip(ending_gap, 0.0, 2.0),
                np.clip(clearance, 0.0, 1.0),
                np.clip(edge, -1.0, 1.0),
                next_velocity,
            )
        )
        if self.extended:
            # Apply the same motor for a few steps to expose momentum trade-offs.
            long_path = []
            displacement = np.broadcast_to(0.1 * velocity, self.motors.shape).copy()
            predicted_velocity = next_velocity.copy()
            for _ in range(5):
                displacement = displacement + 0.1 * predicted_velocity
                long_path.append(displacement)
                predicted_velocity = 0.75 * predicted_velocity + self.motors
                speed = np.linalg.norm(predicted_velocity, axis=-1, keepdims=True)
                predicted_velocity *= 1.3 / np.maximum(speed, 1.3)
            future = np.asarray(long_path)
            projected = nearest + np.arange(2, 7)[:, None, None] * opponent_delta
            distances = np.linalg.norm(future[:, :, None] - projected[:, None], axis=-1)
            edge = 1.0 - np.abs(future + position).max(axis=(0, 2))
            clearance = (
                np.linalg.norm(future[:, :, None] - blocks, axis=-1).min(axis=(0, 2))
                if self.landmarks
                else np.ones(len(self.motors))
            )
            extended = np.column_stack(
                (
                    np.clip(distances.min(axis=(0, 2)), 0.0, 2.0),
                    np.clip(distances[-1].min(axis=-1), 0.0, 2.0),
                    np.clip(clearance, 0.0, 1.0),
                    np.clip(edge, -1.0, 1.0),
                )
            )
            features = np.concatenate((features, extended), axis=-1)
        return np.concatenate((observation, features.ravel())).astype(np.float32)

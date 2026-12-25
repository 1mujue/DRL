"""Turn a selected landmark into one discrete MPE movement."""

import numpy as np


class LandmarkController:
    """Steer and brake using the agent's observed velocity and target displacement."""

    def __init__(self, landmark_count):
        self.landmark_count = landmark_count

    def movement(self, observation, landmark, previous_observation=None):
        from ...algorithms.baselines.mpe import cardinal_action

        landmarks = observation[4 : 4 + 2 * self.landmark_count].reshape(-1, 2)
        desired_velocity = np.clip(5.0 * landmarks[landmark], -1.2, 1.2)
        # MPE Spread retains 75% of velocity and adds 0.5 on the selected axis.
        steering = desired_velocity - 0.75 * observation[:2]
        return cardinal_action(steering) if np.max(np.abs(steering)) > 0.25 else 0


class AvoidanceController(LandmarkController):
    """Choose a movement using the selected target and locally observed neighbors."""

    _accelerations = 0.5 * np.array([[0, 0], [-1, 0], [1, 0], [0, -1], [0, 1]])
    _clearance = 0.34

    def _desired_velocity(self, target, velocity):
        return np.clip(5.0 * target, -1.2, 1.2)

    def movement(self, observation, landmark, previous_observation=None):
        end = 4 + 2 * self.landmark_count
        neighbors = observation[end : end + 2 * (self.landmark_count - 1)].reshape(-1, 2)
        if not len(neighbors):
            return super().movement(observation, landmark)
        target = observation[4 + 2 * landmark : 6 + 2 * landmark]
        velocity = observation[:2]
        next_velocities = 0.75 * velocity + self._accelerations
        desired = self._desired_velocity(target, velocity)
        tracking_cost = np.square(next_velocities - desired).sum(axis=1)

        if previous_observation is None:
            neighbor_velocity = np.zeros_like(neighbors)
        else:
            # Convert the change in relative positions back to neighbor displacement.
            previous_neighbors = previous_observation[end : end + neighbors.size].reshape(-1, 2)
            displacement = (
                neighbors - previous_neighbors + (observation[2:4] - previous_observation[2:4])
            )
            neighbor_velocity = np.clip(displacement / 0.1, -2.0, 2.0)
        # MPE updates position before velocity. The current action starts to affect
        # position two steps ahead. Assume no further acceleration over this horizon.
        horizon = np.array([2, 3])
        mine = 0.1 * (
            velocity[None, None, :]
            + np.array([1.0, 1.75])[:, None, None] * next_velocities[None, :, :]
        )
        other = neighbors[None, :, :] + (0.1 * horizon[:, None, None]) * neighbor_velocity
        clearance = np.linalg.norm(other[:, None, :, :] - mine[:, :, None, :], axis=-1)
        contact_risk = np.square(np.maximum(self._clearance - clearance, 0.0))
        return int(np.argmin(tracking_cost + 45.0 * contact_risk.max(axis=0).sum(axis=1)))


class SettlingController(AvoidanceController):
    """Reduce drift near the selected landmark by accounting for future motion."""

    _near_gain = 3.0

    def _desired_velocity(self, target, velocity):
        # One position update occurs before an acceleration can change the trajectory.
        displacement = target - 0.1 * velocity
        # Ease from the normal approach gain to a slower response near the landmark.
        approach = np.clip((np.linalg.norm(displacement) - 0.08) / 0.14, 0.0, 1.0)
        gain = self._near_gain + (5.0 - self._near_gain) * approach
        return np.clip(gain * displacement, -1.2, 1.2)


class SettlingTightController(SettlingController):
    _clearance = 0.32


class FastSettlingController(SettlingTightController):
    _clearance = 0.34
    _near_gain = 3.4


class PredictiveSettlingController(SettlingTightController):
    """Brake earlier near a chosen landmark and soften avoidance when settling."""

    def _settling_target(self, target, projected_neighbors, landmarks):
        return target

    def movement(self, observation, landmark, previous_observation=None):
        end = 4 + 2 * self.landmark_count
        neighbor_end = end + 2 * (self.landmark_count - 1)
        neighbors = observation[end:neighbor_end].reshape(-1, 2)
        landmarks = observation[4:end].reshape(-1, 2)
        target = landmarks[landmark]
        velocity = observation[:2]
        next_velocity = 0.75 * velocity + self._accelerations
        neighbor_velocity = np.zeros_like(neighbors)
        if previous_observation is not None:
            prior = previous_observation[end:neighbor_end].reshape(-1, 2)
            motion = neighbors - prior + observation[2:4] - previous_observation[2:4]
            neighbor_velocity = np.clip(10.0 * motion, -2.0, 2.0)
        projected = neighbors + 0.25 * neighbor_velocity
        close = np.linalg.norm(target) < 0.30
        if close:
            target = self._settling_target(target, projected, landmarks)
        desired = self._desired_velocity(target, velocity)
        tracking = np.square(next_velocity - desired).sum(axis=-1)
        position = 0.1 * (velocity + 1.75 * next_velocity)
        error = np.square(position - target).sum(axis=-1)
        cost = tracking + (18.0 if close else 0.7) * error

        if len(neighbors):
            separation = np.linalg.norm(projected[None] - position[:, None], axis=-1)
            clearance = np.maximum((0.29 if close else 0.34) - separation, 0.0)
            cost += (24.0 if close else 42.0) * np.square(clearance).sum(axis=-1)
        return int(np.argmin(cost))


class ClearanceSettlingController(PredictiveSettlingController):
    """Make room for neighbors while staying near the agent's selected landmark."""

    def _settling_target(self, target, projected_neighbors, landmarks):
        away = target - projected_neighbors
        gaps = np.linalg.norm(away, axis=-1, keepdims=True)
        shortfall = np.maximum(0.325 - gaps, 0.0)
        offset = (away * (shortfall / np.maximum(gaps, 1e-6))).sum(axis=0)
        # Keep the aim within the landmark's 0.1 coverage radius.
        offset *= min(1.0, 0.075 / max(float(np.linalg.norm(offset)), 1e-6))
        return target + offset


class SpacedSettlingController(PredictiveSettlingController):
    """Settle inside the selected landmark's coverage radius with more clearance."""

    def _settling_target(self, target, projected_neighbors, landmarks):
        away = target - landmarks
        separation = np.linalg.norm(away, axis=-1, keepdims=True)
        # The selected landmark itself has zero direction and contributes nothing.
        weights = np.maximum(0.31 - separation, 0.0)
        shift = (away * (weights / np.maximum(separation, 1e-6))).sum(axis=0)
        shift *= min(0.38, 0.065 / max(float(np.linalg.norm(shift)), 1e-6))
        return target + shift


class HorizonSettlingController(FastSettlingController):
    """Plan discrete braking near the selected landmark using local motion."""

    _contact_weight = 7.0
    _first_moves = np.repeat(np.arange(5), 5)
    _follow_up = np.tile(np.arange(5), 5)
    _planned_actions = tuple(
        AvoidanceController._accelerations[moves] for moves in (_first_moves, _follow_up)
    )

    def movement(self, observation, landmark, previous_observation=None):
        end = 4 + 2 * self.landmark_count
        neighbors = observation[end : end + 2 * (self.landmark_count - 1)].reshape(-1, 2)
        target = observation[4 + 2 * landmark : 6 + 2 * landmark]
        if np.dot(target, target) >= 0.48**2 or not np.any(
            np.square(neighbors - target).sum(axis=1) < 0.52**2
        ):
            return super().movement(observation, landmark, previous_observation)

        neighbor_velocity = np.zeros_like(neighbors)
        if previous_observation is not None:
            prior = previous_observation[end : end + neighbors.size].reshape(-1, 2)
            displacement = neighbors - prior + observation[2:4] - previous_observation[2:4]
            neighbor_velocity = np.clip(10.0 * displacement, -2.0, 2.0)

        velocity = np.broadcast_to(observation[:2], (len(self._first_moves), 2)).copy()
        positions = np.zeros_like(velocity)
        costs = np.zeros(len(velocity))
        for step in range(4):
            # MPE integrates position with the old velocity. Contacts start at the
            # old positions and affect motion from the following step onward.
            separation = positions[:, None, :] - neighbors[None, :, :]
            gap = np.linalg.norm(separation, axis=-1)
            overlap = np.maximum(0.30 - gap, 0.0)
            impulse = (separation * (10.0 * overlap / np.maximum(gap, 1e-6))[..., None]).sum(axis=1)
            positions += 0.1 * velocity
            acceleration = self._planned_actions[step] if step < len(self._planned_actions) else 0.0
            velocity = 0.75 * velocity + acceleration + impulse
            neighbors = neighbors + 0.1 * neighbor_velocity
            neighbor_velocity *= 0.75

            if step == 0:
                continue
            target_gap = np.linalg.norm(positions - target, axis=-1)
            next_gap = np.linalg.norm(positions[:, None, :] - neighbors[None, :, :], axis=-1)
            clearance = np.maximum(0.305 - next_gap, 0.0)
            # The center gives spare room to brake. The broad interior band lets
            # two agents occupy separate sides of their respective target areas.
            costs += 0.40 * np.square(target_gap) + 9.0 * np.square(
                np.maximum(target_gap - 0.065, 0.0)
            )
            costs += self._contact_weight * np.square(clearance).sum(axis=-1)

        costs += 0.012 * np.square(velocity).sum(axis=-1)
        return int(self._first_moves[np.argmin(costs)])


class ClearanceHorizonController(HorizonSettlingController):
    """Apply stronger clearance costs during the same short-horizon search."""

    _contact_weight = 14.0

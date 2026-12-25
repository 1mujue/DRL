"""Action availability derived from local observations and fixed map geometry."""

import numpy as np
import torch

from .vdn_mat_dec.environments.grid import warehouse_direction_action


class PhysicalActionMask:
    def __init__(self, env, name):
        self.name = name
        simulator = env.base.unwrapped
        if name == "lbf":
            if (
                simulator._grid_observation
                or simulator.max_num_food != 1
                or simulator.sight < max(simulator.field_size)
            ):
                raise ValueError("LBF action masks require the full-view one-food vector")
            self.height, self.width = simulator.field_size
        elif name == "rware":
            if (
                not simulator.fast_obs
                or simulator.msg_bits
                or simulator.normalised_coordinates
                or simulator.sensor_range < 1
            ):
                raise ValueError("RWARE action masks require the default local vector layout")
            self.height, self.width = simulator.grid_size
            self.radius = simulator.sensor_range
            self.compass = getattr(env, "action_mode", "relative") == "compass"
        else:
            raise ValueError("Physical action masks are supported in LBF and RWARE")

    def __call__(self, observation):
        observation = np.asarray(observation)
        if self.name == "lbf":
            food = observation[:2]
            position = observation[3:5]
            delta = food - position
            y, x = position
            mask = np.array([True, y > 0, y < self.height - 1, x > 0, x < self.width - 1, False])
            if observation[2] > 0 and abs(delta).sum() == 1:
                direction = int(np.flatnonzero(delta)[0])
                mask[1 + 2 * direction + int(delta[direction] > 0)] = False
                mask[5] = True
            return mask

        x, y = observation[:2]
        carrying = bool(observation[2])
        dy, dx = ((-1, 0), (1, 0), (0, -1), (0, 1))[int(observation[3:7].argmax())]
        side = self.radius * 2 + 1
        sensors = observation[8 : 8 + side * side * 7].reshape(side, side, 7)
        center = sensors[self.radius, self.radius]
        ahead = sensors[self.radius + dy, self.radius + dx]
        forward = 0 <= x + dx < self.width and 0 <= y + dy < self.height
        forward = forward and not (carrying and ahead[5] and not ahead[0])
        toggle = not bool(observation[7]) if carrying else bool(center[5])
        mask = np.array([True, forward, True, True, toggle])
        if self.compass:
            return mask[[warehouse_direction_action(observation, action) for action in range(6)]]
        return mask


def action_mask(env, config):
    enabled = config.get("physical_action_mask", False)
    if type(enabled) is not bool:
        raise TypeError("physical_action_mask must be a boolean")
    return PhysicalActionMask(env, config["env"]) if enabled else None


def mask_scores(scores, mask):
    if mask is None:
        return scores
    return scores.masked_fill(~torch.as_tensor(mask, device=scores.device), -torch.inf)

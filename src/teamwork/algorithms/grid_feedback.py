"""Training rewards for action outcomes in LBF and RWARE."""

import math
from collections import defaultdict, deque

import numpy as np

from .physical_actions import PhysicalActionMask

GRID_FEEDBACK = (
    "action_failure_penalty",
    "repeated_pose_penalty",
    "warehouse_return_bonus",
    "warehouse_return_step_cost",
    "warehouse_traffic_penalty",
    "lbf_ready_load_bonus",
    "warehouse_aisle_progress",
    "warehouse_stall_penalty",
)


def validate_grid_feedback(config):
    for key in GRID_FEEDBACK:
        value = config.get(key, 0.0)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        if value and (
            config["env"] not in {"lbf", "rware"}
            or key.startswith("warehouse_")
            and config["env"] != "rware"
            or key.startswith("lbf_")
            and config["env"] != "lbf"
            or not config.get("env_kwargs", {}).get("local_action_history")
        ):
            raise ValueError(f"{key} requires the corresponding grid observation history")


def validate_grid_exploration(config):
    weight = config.get("grid_exploration_bias", 0.0)
    steps = config.get("grid_exploration_steps", 1)
    hold = config.get("grid_exploration_hold_steps", 0)
    if (
        type(weight) not in (int, float)
        or not math.isfinite(weight)
        or weight < 0
        or type(steps) is not int
        or steps < 1
        or type(hold) is not int
        or not 0 <= hold < steps
        or weight
        and (
            config["env"] != "rware"
            or config.get("physical_action_mask")
            or config["env_kwargs"].get("action_mode", "relative") != "relative"
        )
    ):
        raise ValueError("Grid exploration bias requires unmasked RWARE and positive decay steps")


def grid_exploration(env, config):
    return PhysicalActionMask(env, config["env"]) if config.get("grid_exploration_bias") else None


def grid_exploration_cost(mask, observation, steps, config):
    hold = config.get("grid_exploration_hold_steps", 0)
    decay = max(0.0, 1 - max(0, steps - hold) / (config["grid_exploration_steps"] - hold))
    if not decay:
        return np.zeros(5, dtype=np.float32)
    return (~mask(observation)).astype(np.float32) * config["grid_exploration_bias"] * decay


def grid_feedback(env, config):
    return GridFeedback(env, config) if any(config.get(key) for key in GRID_FEEDBACK) else None


def aisle_distances(simulator):
    """Distance to fixed public delivery stations in the native aisle layout."""
    height, width = simulator.grid_size
    deltas = ((0, -1), (0, 1), (-1, 0), (1, 0))
    left, right = (2, 3, 1, 0), (3, 2, 0, 1)
    previous = defaultdict(list)
    for y in range(height):
        for x in range(width):
            for direction, (dx, dy) in enumerate(deltas):
                state = x, y, direction
                previous[x, y, left[direction]].append(state)
                previous[x, y, right[direction]].append(state)
                nx, ny = x + dx, y + dy
                if 0 <= nx < width and 0 <= ny < height and simulator._is_highway(nx, ny):
                    previous[nx, ny, direction].append(state)
    shortest = {
        (x, y, direction): 0 for x, y in simulator.goals for direction in range(len(deltas))
    }
    queue = deque(shortest)
    while queue:
        state = queue.popleft()
        for predecessor in previous[state]:
            if predecessor not in shortest:
                shortest[predecessor] = shortest[state] + 1
                queue.append(predecessor)
    return shortest


class GridFeedback:
    def __init__(self, env, config):
        self.environment = config["env"]
        self.physical = PhysicalActionMask(env, self.environment)
        self.failure_penalty = config.get("action_failure_penalty", 0.0)
        self.repeat_penalty = config.get("repeated_pose_penalty", 0.0)
        self.return_bonus = config.get("warehouse_return_bonus", 0.0)
        self.return_cost = config.get("warehouse_return_step_cost", 0.0)
        self.traffic_penalty = config.get("warehouse_traffic_penalty", 0.0)
        self.ready_load_bonus = config.get("lbf_ready_load_bonus", 0.0)
        self.aisle_progress = config.get("warehouse_aisle_progress", 0.0)
        self.stall_penalty = config.get("warehouse_stall_penalty", 0.0)
        if self.aisle_progress:
            simulator = env.base.unwrapped
            self.aisle_distance = aisle_distances(simulator)
            radius = simulator.sensor_range
            self.request_index = 8 + 7 * (radius * (2 * radius + 1) + radius) + 6

        self.reset()

    def reset(self):
        self.rewarded_loading_attempts = set()

    def shape(self, rewards, previous, following, actions):
        jointly_ready = self.ready_load_bonus and all(
            obs[2] > 0 and np.abs(obs[:2] - obs[3:5]).sum() == 1 for obs in previous.values()
        )
        shaped = {}
        for agent, value in rewards.items():
            prior, now, action = previous[agent], following[agent], actions[agent]
            physically_possible = self.physical(prior)[action]
            if not physically_possible:
                value -= self.failure_penalty
            if self.environment == "lbf":
                if jointly_ready and action == 5 and agent not in self.rewarded_loading_attempts:
                    value += self.ready_load_bonus
                    self.rewarded_loading_attempts.add(agent)
                moved = not np.array_equal(prior[3:5], now[3:5])
                if physically_possible and 1 <= action <= 4 and not moved:
                    value -= 0.5 * self.failure_penalty
                if now[2] > 0:
                    # Waiting alongside food can be useful while a teammate approaches.
                    ready = np.abs(now[:2] - now[3:5]).sum() == 1
                    if not ready:
                        value -= self.repeat_penalty * max(0.0, float(now[-4]) - 0.25)
            else:
                if physically_possible and action == 1 and now[-2] > 0:
                    value -= self.traffic_penalty * (0.5 + float(now[-2]))
                value -= self.repeat_penalty * max(0.0, float(now[-4]) - 0.25)
                if np.array_equal(prior[:2], now[:2]):
                    value -= self.stall_penalty * max(0.0, float(now[-3]) - 0.625)
                if prior[-1]:
                    value += self.return_bonus if not now[2] else -self.return_cost
                if self.aisle_progress and prior[2] and prior[self.request_index] and now[2]:
                    a = int(prior[0]), int(prior[1]), int(prior[3:7].argmax())
                    b = int(now[0]), int(now[1]), int(now[3:7].argmax())
                    if a in self.aisle_distance and b in self.aisle_distance:
                        value += self.aisle_progress * (
                            self.aisle_distance[a] - self.aisle_distance[b]
                        )

            shaped[agent] = value
        return shaped

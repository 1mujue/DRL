"""RWARE configuration, episode boundaries, and delivery snapshots."""

import numpy as np
from gymnasium.spaces import Box, Discrete

from ..adapters.gym_tuple import TupleParallel


def warehouse_direction_action(observation, action):
    """Realize a requested compass direction with one original simulator action."""
    if action == 0:
        return 0
    if action == 5:
        return 4
    # Native orientation indices are up, down, left, right.
    clockwise = (0, 2, 3, 1)
    current = clockwise[int(np.argmax(observation[3:7]))]
    desired = clockwise[action - 1]
    return (1, 3, 2, 2)[(desired - current) % 4]


class RWAREEnvironment(TupleParallel):
    package = "rware"
    family = "rware"
    default_id = "rware-tiny-2ag-v2"

    def __init__(
        self,
        env,
        action_mode="relative",
        station_features=False,
        *,
        local_action_history=False,
    ):
        if local_action_history and action_mode != "relative":
            raise ValueError("Warehouse history requires native relative actions")
        super().__init__(env, local_action_history=local_action_history)
        if action_mode not in {"relative", "compass"}:
            raise ValueError(f"Unknown warehouse action mode: {action_mode!r}")
        if type(station_features) is not bool:
            raise TypeError("station_features must be a boolean")
        self.action_mode = action_mode
        self.station_features = station_features
        if action_mode == "compass" or station_features:
            simulator = self.base.unwrapped
            if not simulator.fast_obs or simulator.msg_bits or simulator.normalised_coordinates:
                raise ValueError("Warehouse options require default local vector observations")
            if action_mode == "compass":
                self.action_spaces = {agent: Discrete(6) for agent in self.possible_agents}
            if station_features:
                height, width = simulator.grid_size
                self._station_coordinates = np.asarray(simulator.goals, dtype=np.float32)
                self._coordinate_scale = np.array([width - 1, height - 1], dtype=np.float32)
                self.observation_spaces = {
                    agent: Box(
                        -np.inf,
                        np.inf,
                        shape=(space.shape[0] + self._station_coordinates.size,),
                        dtype=np.float32,
                    )
                    for agent, space in self.observation_spaces.items()
                }

    @classmethod
    def from_gym(cls, render_mode=None, **kwargs):
        action_mode = kwargs.pop("action_mode", "relative")
        station_features = kwargs.pop("station_features", False)
        return super().from_gym(
            render_mode=render_mode,
            adapter_kwargs={"action_mode": action_mode, "station_features": station_features},
            **kwargs,
        )

    def _flatten(self, observations):
        local = super()._flatten(observations)
        if self.station_features:
            for agent, obs in local.items():
                relative = (self._station_coordinates - obs[:2]) / self._coordinate_scale
                local[agent] = np.concatenate((obs, relative.ravel()))
        return local

    def step(self, actions):
        if self.action_mode == "compass":
            if set(actions) != set(self.agents) or any(
                not self.action_space(agent).contains(action) for agent, action in actions.items()
            ):
                raise ValueError("Compass commands must be valid for every active agent")
            actions = {
                agent: warehouse_direction_action(self._obs[agent], action)
                for agent, action in actions.items()
            }
        return super().step(actions)

    @staticmethod
    def gym_options(kwargs):
        if isinstance(kwargs.get("reward_type"), str):
            from rware.warehouse import RewardType

            kwargs["reward_type"] = RewardType[kwargs["reward_type"].upper()]
        return kwargs

    def center_request_index(self):
        base = self.base.unwrapped
        side = 2 * base.sensor_range + 1
        stride = 7 + base.msg_bits
        width = 8 + side * side * stride
        if (
            not base.fast_obs
            or base.image_obs
            or base.image_dict_obs
            or any(obs.size != width for obs in self._obs.values())
        ):
            raise ValueError("RWARE task action mask requires standard vector observations")
        return 8 + (side * side // 2) * stride + stride - 1

    def navigation_layout(self):
        """Expose the static floor plan and sensor layout for policy features."""
        base = self.base.unwrapped
        height, width = base.grid_size
        return {
            "height": int(height),
            "width": int(width),
            "goals": [[int(x), int(y)] for x, y in base.goals],
            "highway": [
                [bool(base._is_highway(x, y)) for x in range(width)] for y in range(height)
            ],
            "normalized": bool(base.normalised_coordinates),
            "center_request": self.center_request_index(),
        }

    def task_action_availability(self):
        """Use only the robot's own load bit and center sensor to gate loading."""
        from rware.warehouse import Action

        center_request = self.center_request_index()
        available = np.ones((len(self.possible_agents), len(Action)), dtype=bool)
        for i, name in enumerate(self.possible_agents):
            obs = self._obs[name]
            carrying, on_highway, requested_here = (
                bool(obs[2]),
                bool(obs[7]),
                bool(obs[center_request]),
            )
            can_toggle = not on_highway and not requested_here if carrying else requested_here
            available[i, Action.TOGGLE_LOAD.value] = can_toggle
        return available

    def episode_end(self, terminated, truncated):
        base = self.base.unwrapped
        if terminated and base.max_steps and base._cur_steps >= base.max_steps:
            return False, True
        return terminated, truncated

    def task_snapshot(self):
        reward_type = self.base.unwrapped.reward_type.name
        if reward_type == "TWO_STAGE":
            raise ValueError("RWARE metrics v1 require INDIVIDUAL or GLOBAL rewards")
        # RWARE 2.0 counts deliveries by summing individual or averaging global rewards.
        deliveries = (
            self._last_rewards.mean() if reward_type == "GLOBAL" else self._last_rewards.sum()
        )
        return {"deliveries_this_step": float(deliveries), "reward_type": reward_type}

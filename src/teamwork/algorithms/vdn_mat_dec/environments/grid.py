"""Optional observation history and warehouse controls for VDN and MAT-Dec."""

import numpy as np
from gymnasium.spaces import Box, Discrete

from teamwork.environments.lbf.environment import LBFEnvironment
from teamwork.environments.registry import make_env as make_team_env
from teamwork.environments.rware.environment import RWAREEnvironment

from .local_history import LocalActionHistory


class _HistoryMixin:
    def __init__(self, env, *, local_action_history=False):
        super().__init__(env)
        if type(local_action_history) is not bool:
            raise TypeError("local_action_history must be boolean")
        self.local_histories = (
            {
                agent: self._local_history(self.action_spaces[agent].n)
                for agent in self.possible_agents
            }
            if local_action_history
            else {}
        )
        if self.local_histories:
            self.observation_spaces = {
                agent: Box(
                    -np.inf,
                    np.inf,
                    shape=(space.shape[0] + self.local_histories[agent].size,),
                    dtype=np.float32,
                )
                for agent, space in self.observation_spaces.items()
            }
        self._policy_obs = {}

    def _local_history(self, action_count):
        simulator = self.base.unwrapped
        if self.family == "lbf":
            if simulator._grid_observation or simulator.max_num_food != 1:
                raise ValueError("LBF history requires the one-food vector observation")
            return LocalActionHistory(lambda obs: tuple(obs[3:5]), action_count)
        if not simulator.fast_obs or simulator.msg_bits or simulator.normalised_coordinates:
            raise ValueError("Warehouse history requires unnormalized local vectors")
        if simulator.reward_type.name != "INDIVIDUAL" or action_count != 5:
            raise ValueError("Warehouse history requires native actions and individual rewards")
        return LocalActionHistory(
            lambda obs: (obs[0], obs[1], int(obs[3:7].argmax()), obs[2]),
            action_count,
            forward_action=1,
            carrying_index=2,
        )

    def _current_observations(self, actions=None, rewards=None):
        self._policy_obs = self._obs
        if self.local_histories:
            self._policy_obs = {
                agent: self.local_histories[agent].observe(
                    obs,
                    actions[agent] if actions is not None else None,
                    rewards[agent] if rewards is not None else 0.0,
                )
                for agent, obs in self._obs.items()
            }
        return self._policy_obs

    def reset(self, seed=None, options=None):
        _, infos = super().reset(seed=seed, options=options)
        for history in self.local_histories.values():
            history.reset()
        return self._current_observations(), infos

    def step(self, actions):
        observations, rewards, terms, truncs, infos = super().step(actions)
        if observations:
            observations = self._current_observations(actions, rewards)
        return observations, rewards, terms, truncs, infos

    def state(self):
        return np.concatenate([self._policy_obs[a] for a in self.possible_agents])


class HistoryLBF(_HistoryMixin, LBFEnvironment):
    """Keep the simulator state intact when adding local features."""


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


class Warehouse(_HistoryMixin, RWAREEnvironment):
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


def make_grid(name, render_mode=None, *, local_action_history=False, **kwargs):
    options = {}
    if name == "rware":
        for key in ("action_mode", "station_features"):
            if key in kwargs:
                options[key] = kwargs.pop(key)
    env = make_team_env(name, render_mode=render_mode, **kwargs)
    if local_action_history is False and not options:
        return env
    adapter = HistoryLBF if name == "lbf" else Warehouse
    try:
        return adapter(env.base, local_action_history=local_action_history, **options)
    except Exception:
        env.close()
        raise

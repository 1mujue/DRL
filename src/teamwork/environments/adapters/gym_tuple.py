"""Adapt Gymnasium tuple environments to the parallel environment contract."""

from importlib import import_module
from typing import ClassVar

import gymnasium as gym
import numpy as np

from ..base import Environment
from .local_history import LocalActionHistory


class TupleParallel(Environment):
    """Adapt fixed-population Gymnasium tuple environments (LBF / RWARE)."""

    metadata: ClassVar[dict] = {
        "name": "tuple_parallel",
        "is_parallelizable": True,
        "render_modes": [],
    }

    def __init__(self, env, *, local_action_history=False):
        self.base = env
        self.possible_agents = [f"agent_{i}" for i in range(len(env.action_space.spaces))]
        self.agents = []
        self.observation_spaces = {
            a: gym.spaces.flatten_space(s)
            for a, s in zip(self.possible_agents, env.observation_space.spaces)
        }
        self.action_spaces = dict(zip(self.possible_agents, env.action_space.spaces))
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
                agent: gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    shape=(space.shape[0] + self.local_histories[agent].size,),
                    dtype=np.float32,
                )
                for agent, space in self.observation_spaces.items()
            }
        self._obs = {}
        self._policy_obs = {}
        self._last_rewards = np.zeros(len(self.possible_agents))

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

    def observation_space(self, agent):
        return self.observation_spaces[agent]

    def action_space(self, agent):
        return self.action_spaces[agent]

    def _flatten(self, observations):
        return {
            a: gym.spaces.flatten(s, o).astype(np.float32)
            for a, s, o in zip(
                self.possible_agents, self.base.observation_space.spaces, observations
            )
        }

    def reset(self, seed=None, options=None):
        observations, _ = self.base.reset(seed=seed, options=options)
        self.agents = self.possible_agents[:]
        self._obs = self._flatten(observations)
        self._last_rewards = np.zeros(len(self.possible_agents))
        for history in self.local_histories.values():
            history.reset()
        return self._current_observations(), {a: {} for a in self.agents}

    def step(self, actions):
        if not self.agents:
            return {}, {}, {}, {}, {}
        obs, rew, terminated, truncated, _ = self.base.step(
            tuple(actions[a] for a in self.possible_agents)
        )
        terminated, truncated = self.episode_end(terminated, truncated)
        self._obs = self._flatten(obs)
        self._last_rewards = np.asarray(rew, dtype=float)
        terms = {a: bool(terminated) for a in self.agents}
        truncs = {a: bool(truncated) for a in self.agents}
        rewards = {a: float(r) for a, r in zip(self.agents, rew)}
        infos = {a: {} for a in self.agents}
        if terminated or truncated:
            self.agents = []
        return self._current_observations(actions, rewards), rewards, terms, truncs, infos

    def state(self):
        # Joint observations, not a claim to expose the simulator's hidden state.
        return np.concatenate([self._policy_obs[a] for a in self.possible_agents])

    def close(self):
        self.base.close()

    @classmethod
    def from_gym(
        cls, render_mode=None, *, adapter_kwargs=None, local_action_history=False, **kwargs
    ):
        if render_mode is not None:
            raise ValueError("External environment rendering is not yet supported by this adapter")
        import_module(cls.package)
        key = kwargs.pop("id", cls.default_id)
        return cls(
            gym.make(key, disable_env_checker=True, **cls.gym_options(kwargs)),
            local_action_history=local_action_history,
            **(adapter_kwargs or {}),
        )

    @staticmethod
    def gym_options(kwargs):
        return kwargs

    def episode_end(self, terminated, truncated):
        return terminated, truncated

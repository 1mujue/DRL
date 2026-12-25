"""Factory for the MPE2 tag scenario."""

from collections import deque
from functools import partial

import numpy as np
from gymnasium.spaces import Box, Discrete

from teamwork.environments.adapters.mpe import MPEEnvironment
from teamwork.environments.registry import make_env as make_team_env

from .motion_features import PreyMotionFeatures
from .tag_controller import TagVelocityController

TAG_BOUNDARY_LIMIT = 1.0


def _wall_collision_force(native_force, first, second):
    # Agents can land at the exact same corner. There is no direction for a
    # separating force at zero distance, but the normal Tag score counts contact.
    if np.array_equal(first.state.p_pos, second.state.p_pos):
        return [None, None]
    return native_force(first, second)


def _step_with_walls(native_step, agents):
    # Resolve contact with the wall before MPE computes rewards and observations.
    native_step()
    for agent in agents:
        position = agent.state.p_pos
        velocity = agent.state.p_vel
        blocked = (position >= TAG_BOUNDARY_LIMIT) & (velocity > 0)
        blocked |= (position <= -TAG_BOUNDARY_LIMIT) & (velocity < 0)
        np.clip(position, -TAG_BOUNDARY_LIMIT, TAG_BOUNDARY_LIMIT, out=position)
        velocity[blocked] = 0.0


class VelocityTag(MPEEnvironment):
    """Let each agent choose desired motion, then translate it locally to MPE motor actions."""

    def __init__(self, env):
        super().__init__(env)
        roles = self.policy_metadata["roles"]
        self.controllers = {
            agent: TagVelocityController(1.15 if not roles[agent] else 0.9)
            for agent in self.possible_agents
        }
        self.action_spaces = {
            agent: Discrete(len(self.controllers[agent].velocities))
            for agent in self.possible_agents
        }
        self._observations = None

    @property
    def policy_metadata(self):
        return {**super().policy_metadata, "action_mode": "velocity"}

    def action_space(self, agent):
        return self.action_spaces[agent]

    def reset(self, seed=None, options=None):
        observations, infos = super().reset(seed=seed, options=options)
        self._observations = observations
        return observations, infos

    def step(self, actions):
        if set(actions) != set(self.agents):
            raise ValueError("Desired-motion choices must cover all active agents")
        motors = {}
        for agent, choice in actions.items():
            if not self.action_space(agent).contains(choice):
                raise ValueError(f"Invalid desired-motion choice for {agent}: {choice!r}")
            motors[agent] = self.controllers[agent].motor_action(self._observations[agent], choice)
        result = super().step(motors)
        self._observations = result[0]
        return result


class MotionObservationTag(MPEEnvironment):
    """Append motion features for the prey while preserving every native action."""

    def __init__(self, env, *, extended=False):
        super().__init__(env)
        metadata = self.policy_metadata
        self.prey = next(agent for agent, predator in metadata["roles"].items() if not predator)
        self.features = PreyMotionFeatures(
            metadata["landmark_count"], len(self.possible_agents) - 1, extended=extended
        )
        feature_count = (
            self.features.extended_feature_count if extended else self.features.feature_count
        )
        base_space = self.base.observation_space(self.prey)
        self.prey_space = Box(
            -float("inf"),
            float("inf"),
            shape=(base_space.shape[0] + feature_count,),
            dtype=base_space.dtype,
        )
        self.previous = None

    def observation_space(self, agent):
        return self.prey_space if agent == self.prey else super().observation_space(agent)

    def _augment(self, observations):
        if self.prey not in observations:
            return observations
        raw = observations[self.prey]
        augmented = self.features(raw, self.previous)
        self.previous = raw.copy()
        return {**observations, self.prey: augmented}

    def reset(self, seed=None, options=None):
        self.previous = None
        observations, infos = super().reset(seed=seed, options=options)
        return self._augment(observations), infos

    def step(self, actions):
        observations, rewards, terminated, truncated, infos = super().step(actions)
        return self._augment(observations), rewards, terminated, truncated, infos


class RawObservationHistoryTag(MPEEnvironment):
    """Expose the prey's current and two-steps-old native observation."""

    def __init__(self, env):
        super().__init__(env)
        (self.prey,) = (a for a, predator in self.policy_metadata["roles"].items() if not predator)
        space = self.base.observation_space(self.prey)
        self.prey_space = Box(np.tile(space.low, 2), np.tile(space.high, 2), dtype=space.dtype)
        self._history = deque(maxlen=3)

    def observation_space(self, agent):
        return self.prey_space if agent == self.prey else super().observation_space(agent)

    def _with_history(self, observations):
        if self.prey not in observations:
            return observations
        self._history.append(observations[self.prey].copy())
        return {**observations, self.prey: np.concatenate((self._history[-1], self._history[0]))}

    def reset(self, seed=None, options=None):
        observations, infos = super().reset(seed=seed, options=options)
        self._history.clear()
        return self._with_history(observations), infos

    def step(self, actions):
        observations, rewards, terminated, truncated, infos = super().step(actions)
        return self._with_history(observations), rewards, terminated, truncated, infos


def make_tag(
    render_mode=None,
    *,
    action_mode="movement",
    prey_motion_features=False,
    prey_extended_motion=False,
    hard_boundary=False,
    prey_observation_history=False,
    **kwargs,
):
    if (
        type(prey_observation_history) is not bool
        or prey_observation_history
        and (action_mode != "movement" or prey_motion_features or kwargs.get("num_good", 1) != 1)
    ):
        raise ValueError("Tag raw observation history requires one prey and native movement")
    if type(hard_boundary) is not bool:
        raise ValueError("hard_boundary must be a boolean")
    if type(prey_motion_features) is not bool:
        raise ValueError("prey_motion_features must be a boolean")
    if type(prey_extended_motion) is not bool or prey_extended_motion and not prey_motion_features:
        raise ValueError("prey_extended_motion requires prey_motion_features")
    if prey_motion_features and (
        action_mode != "movement"
        or kwargs.get("num_good", 1) != 1
        or kwargs.get("num_adversaries", 3) < 1
        or kwargs.get("num_agent_neighbors") is not None
        or kwargs.get("num_landmark_neighbors") is not None
        or kwargs.get("curriculum", False)
    ):
        raise ValueError(
            "Tag motion features require one prey, native movement and full observations"
        )
    if action_mode not in {"movement", "velocity"}:
        raise ValueError(f"Unknown Tag action mode: {action_mode!r}")
    env = make_team_env("tag", render_mode=render_mode, **kwargs)
    if hard_boundary:
        world = env.unwrapped.world
        world.step = partial(_step_with_walls, world.step, world.agents)
        world.get_collision_force = partial(_wall_collision_force, world.get_collision_force)
    if action_mode == "movement":
        if prey_motion_features:
            return MotionObservationTag(env.base, extended=prey_extended_motion)
        if prey_observation_history:
            return RawObservationHistoryTag(env.base)
        return env
    return VelocityTag(env.base)

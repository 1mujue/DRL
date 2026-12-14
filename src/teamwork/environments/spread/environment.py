"""Factory for the MPE2 spread scenario."""

import numpy as np
from gymnasium.spaces import Box, Discrete

from ..adapters.mpe import MPEEnvironment, make_mpe
from .controller import (
    AvoidanceController,
    ClearanceHorizonController,
    ClearanceSettlingController,
    FastSettlingController,
    HorizonSettlingController,
    LandmarkController,
    PredictiveSettlingController,
    SettlingTightController,
    SpacedSettlingController,
)

_CONTROLLERS = {
    "pd": LandmarkController,
    "avoidance": AvoidanceController,
    "settling-tight": SettlingTightController,
    "settling-fast": FastSettlingController,
    "clearance-settling": ClearanceSettlingController,
    "spaced-settling": SpacedSettlingController,
    "predictive-settling": PredictiveSettlingController,
    "horizon-settling": HorizonSettlingController,
    "horizon-clearance": ClearanceHorizonController,
}


class LandmarkSpread(MPEEnvironment):
    """Expose landmark indices as actions, leaving the MPE world unchanged."""

    def __init__(self, env, *, controller_type=LandmarkController, motion_context=False):
        super().__init__(env)
        landmark_count = self.policy_metadata["landmark_count"]
        self.controller = controller_type(landmark_count)
        self.motion_context = motion_context
        self.landmark_count = landmark_count
        self.neighbor_start = 4 + 2 * landmark_count
        self.neighbor_end = self.neighbor_start + 2 * (landmark_count - 1)
        if motion_context:
            self._observation_spaces = {
                agent: Box(
                    -np.inf,
                    np.inf,
                    shape=(self.base.observation_space(agent).shape[0] + 3 * landmark_count - 2,),
                    dtype=np.float32,
                )
                for agent in self.possible_agents
            }
        self._previous_observations = {}
        self._spaces = {agent: Discrete(landmark_count) for agent in self.possible_agents}

    @property
    def policy_metadata(self):
        return {**super().policy_metadata, "action_mode": "landmark"}

    def action_space(self, agent):
        return self._spaces[agent]

    def observation_space(self, agent):
        if self.motion_context:
            return self._observation_spaces[agent]
        return super().observation_space(agent)

    def _with_motion_context(self, observations, previous, actions):
        if not self.motion_context:
            return observations
        result = {}
        for agent, obs in observations.items():
            last_choice = np.zeros(self.landmark_count, dtype=np.float32)
            neighbor_delta = np.zeros(2 * (self.landmark_count - 1), dtype=np.float32)
            if agent in previous:
                last_choice[actions[agent]] = 1.0
                last = previous[agent]
                neighbor_delta = (
                    obs[self.neighbor_start : self.neighbor_end]
                    - last[self.neighbor_start : self.neighbor_end]
                ).reshape(-1, 2)
                neighbor_delta += obs[2:4] - last[2:4]
                neighbor_delta = np.clip(neighbor_delta.ravel(), -0.20, 0.20)
            result[agent] = np.concatenate((obs, last_choice, neighbor_delta)).astype(np.float32)
        return result

    def reset(self, seed=None, options=None):
        observations, infos = super().reset(seed=seed, options=options)
        self._observations = observations
        self._previous_observations = {}
        return self._with_motion_context(observations, {}, {}), infos

    def step(self, actions):
        if set(actions) != set(self.agents):
            raise ValueError("Landmark choices must cover all active agents")
        movements = {}
        for agent, landmark in actions.items():
            if not self.action_space(agent).contains(landmark):
                raise ValueError(f"Invalid landmark choice for {agent}: {landmark!r}")
            movements[agent] = self.controller.movement(
                self._observations[agent], landmark, self._previous_observations.get(agent)
            )
        result = super().step(movements)
        self._previous_observations = self._observations
        self._observations = result[0]
        observations = self._with_motion_context(
            self._observations, self._previous_observations, actions
        )
        return (observations, *result[1:])


def make_spread(
    render_mode=None,
    *,
    landmark_control=False,
    action_mode="movement",
    landmark_controller="pd",
    landmark_motion_context=False,
    **kwargs,
):
    if type(landmark_control) is not bool:
        raise ValueError("landmark_control must be a boolean")
    if landmark_control and any(
        kwargs.get(key) is not None
        for key in (
            "radius",
            "num_agent_neighbors",
            "num_landmark_neighbors",
        )
    ):
        raise ValueError("Spread landmark actions require full observations in landmark order")
    if landmark_control:
        if action_mode != "movement" or landmark_controller != "pd" or landmark_motion_context:
            raise ValueError("Use one Spread landmark-control mode")
        from .landmark_control import LandmarkControlSpread

        env = make_mpe("spread", render_mode=render_mode, **kwargs)
        return LandmarkControlSpread(env.base)
    if type(landmark_motion_context) is not bool or (
        landmark_motion_context
        and (action_mode != "landmark" or kwargs.get("num_agent_neighbors") is not None)
    ):
        raise ValueError(
            "Spread motion context requires landmark actions and full neighbor observations"
        )
    if landmark_controller not in _CONTROLLERS:
        raise ValueError(f"Unknown Spread landmark controller: {landmark_controller!r}")
    if landmark_controller != "pd" and (
        action_mode != "landmark" or kwargs.get("num_agent_neighbors") is not None
    ):
        raise ValueError(
            "Spread avoidance requires landmark actions and full neighbor observations"
        )
    if action_mode == "movement":
        return make_mpe("spread", render_mode=render_mode, **kwargs)
    if action_mode != "landmark":
        raise ValueError(f"Unknown Spread action mode: {action_mode!r}")
    if kwargs.get("num_landmark_neighbors") is not None:
        raise ValueError("Landmark selection requires all landmarks in the local observation")
    env = make_mpe("spread", render_mode=render_mode, **kwargs)
    return LandmarkSpread(
        env.base,
        controller_type=_CONTROLLERS[landmark_controller],
        motion_context=landmark_motion_context,
    )

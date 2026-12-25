"""Transform local observations and actions for Tag training augmentation."""

import numpy as np

from .vdn_mat_dec.environments.motion_features import PreyMotionFeatures

_IDENTITY = np.eye(2, dtype=np.float32)
_ROTATIONS = (
    _IDENTITY,
    -_IDENTITY,
    np.array([[0, -1], [1, 0]], dtype=np.float32),
    np.array([[0, 1], [-1, 0]], dtype=np.float32),
)
_REFLECTIONS = (
    np.diag([-1, 1]).astype(np.float32),
    np.diag([1, -1]).astype(np.float32),
    np.array([[0, 1], [1, 0]], dtype=np.float32),
    np.array([[0, -1], [-1, 0]], dtype=np.float32),
)
MODES = {
    "rotate": _ROTATIONS,
    "dihedral": (
        _ROTATIONS[0],
        *_REFLECTIONS[:2],
        _ROTATIONS[1],
        _REFLECTIONS[2],
        *_ROTATIONS[2:],
        _REFLECTIONS[3],
    ),
}


def transform_observation(observation, native_size, transform, inverse_actions):
    value = observation.copy()
    native = observation[:native_size].reshape(-1, 2)
    value[:native_size] = (native @ transform.T).ravel()
    if len(value) > native_size:
        action_features = observation[native_size:].reshape(5, -1)[inverse_actions].copy()
        action_features[:, 4:6] = action_features[:, 4:6] @ transform.T
        value[native_size:] = action_features.ravel()
    return value


def validate_tag_training_symmetry(config):
    mode = config.get("tag_training_symmetry")
    settings = config.get("env_kwargs", {})
    if mode is not None and (
        not isinstance(mode, str)
        or mode not in MODES
        or config["env"] != "tag"
        or settings.get("action_mode", "movement") != "movement"
        or not config.get("train_opponent")
    ):
        raise ValueError("Tag training symmetry requires native movement and fixed opponents")


def tag_training_environment(env, config):
    mode = config.get("tag_training_symmetry")
    return TagTrainingSymmetry(env, mode, config["seed"]) if mode else env


class TagTrainingSymmetry:
    """Sample one coordinate frame per episode and map its actions to the world."""

    def __init__(self, env, mode, seed):
        self.env = env
        self.transforms = MODES[mode]
        self.rng = np.random.default_rng(seed + 621_409)
        self.native_sizes = {
            agent: env.base.observation_space(agent).shape[0] for agent in env.possible_agents
        }

    def __getattr__(self, name):
        return getattr(self.env, name)

    def _observations(self, observations):
        return {
            agent: transform_observation(
                observation,
                self.native_sizes[agent],
                self.transform,
                self.inverse_actions,
            )
            for agent, observation in observations.items()
        }

    def reset(self, seed=None, options=None):
        self.transform = self.transforms[self.rng.integers(len(self.transforms))]
        motors = PreyMotionFeatures.motors
        rotated_to_world = motors @ self.transform
        self.to_world = np.argmin(
            np.linalg.norm(rotated_to_world[:, None] - motors, axis=-1),
            axis=-1,
        )
        self.inverse_actions = self.to_world
        observations, infos = self.env.reset(seed=seed, options=options)
        return self._observations(observations), infos

    def step(self, actions):
        world_actions = {agent: int(self.to_world[action]) for agent, action in actions.items()}
        observations, *result = self.env.step(world_actions)
        return (self._observations(observations), *result)

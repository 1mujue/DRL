from types import SimpleNamespace

import numpy as np
import pytest
import torch

from teamwork.algorithms.tag_symmetry import MODES, transform_observation
from teamwork.algorithms.training import tag_episode_opponent, validate_tag_random_opponent_mix
from teamwork.algorithms.vdn_mat_dec.environments import make_env
from teamwork.algorithms.vdn_mat_dec.environments.motion_features import PreyMotionFeatures


def test_rotating_tag_observations_transforms_motion_features():
    env = make_env("tag", prey_motion_features=True, prey_extended_motion=True)
    try:
        observations, _ = env.reset(seed=32)
        prey = next(a for a in env.agents if not env.policy_metadata["roles"][a])
        native_size = env.base.observation_space(prey).shape[0]
        next_obs, *_ = env.step(dict.fromkeys(env.agents, 4))
        features = PreyMotionFeatures(2, 3, extended=True)
        motors = PreyMotionFeatures.motors
        for transform in MODES["dihedral"]:
            rotated = motors @ transform
            inverse_actions = np.argmin(np.linalg.norm(rotated[:, None] - motors, axis=-1), axis=-1)
            view = transform_observation(next_obs[prey], native_size, transform, inverse_actions)
            before = (observations[prey][:native_size].reshape(-1, 2) @ transform.T).ravel()
            after = (next_obs[prey][:native_size].reshape(-1, 2) @ transform.T).ravel()
            np.testing.assert_allclose(view, features(after, before), atol=1e-6)
    finally:
        env.close()


def test_training_opponent_mix_is_limited_to_single_team_tag():
    config = {
        "algorithm": "vdn",
        "env": "tag",
        "train_team": "prey",
        "train_opponent": "rule",
        "tag_random_opponent_probability": 0.25,
    }
    validate_tag_random_opponent_mix(config)
    assert tag_episode_opponent(config, SimpleNamespace(random=lambda: 0.2)) == "random"
    assert tag_episode_opponent(config, SimpleNamespace(random=lambda: 0.4)) == "rule"
    with pytest.raises(ValueError, match="single-team"):
        validate_tag_random_opponent_mix({**config, "train_team": "all"})


def test_tag_training_frames_transform_observations_and_map_back_physical_actions():
    from teamwork.algorithms.tag_symmetry import TagTrainingSymmetry
    from teamwork.algorithms.vdn_mat_dec.environments import make_env

    settings = {"prey_motion_features": True, "prey_extended_motion": True}
    unwrapped = make_env("tag", **settings)
    wrapped = TagTrainingSymmetry(make_env("tag", **settings), "dihedral", 0)
    try:
        for seed in range(8):
            first, _ = unwrapped.reset(seed=seed)
            augmented, _ = wrapped.reset(seed=seed)
            for a, obs in first.items():
                expected = transform_observation(
                    obs,
                    wrapped.native_sizes[a],
                    wrapped.transform,
                    wrapped.inverse_actions,
                )
                np.testing.assert_allclose(augmented[a], expected)
            for index in range(4):
                actions = {agent: (i + index + 1) % 5 for i, agent in enumerate(unwrapped.agents)}
                labels = np.argsort(wrapped.to_world)
                _, *result = unwrapped.step(actions)
                _, *wrapped_result = wrapped.step(
                    {a: int(labels[action]) for a, action in actions.items()}
                )
                assert result == wrapped_result
                np.testing.assert_array_equal(
                    wrapped.task_snapshot()["positions"],
                    unwrapped.task_snapshot()["positions"],
                )
    finally:
        unwrapped.close()
        wrapped.close()


def test_pursuit_network_preserves_scores_under_each_native_direction_frame():
    from teamwork.algorithms.tag_action_scorer import TagPursuitScorer

    env = make_env("tag")
    try:
        obs, _ = env.reset(seed=4)
        agent = next(a for a, role in env.policy_metadata["roles"].items() if role)
        net = TagPursuitScorer(
            torch.nn.Linear(TagPursuitScorer.input_size, 1),
            env.policy_metadata["landmark_count"],
        )
        raw = torch.tensor(obs[agent])
        captured = net(raw)
        assert captured.shape == (5,)
        for frame in MODES["dihedral"]:
            view = torch.tensor((obs[agent].reshape(-1, 2) @ frame.T).ravel())
            perm = np.argmin(
                np.linalg.norm(
                    (PreyMotionFeatures.motors @ frame.T)[:, None] - PreyMotionFeatures.motors,
                    axis=-1,
                ),
                axis=-1,
            )
            torch.testing.assert_close(net(view)[perm], captured)
    finally:
        env.close()

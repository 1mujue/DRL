import importlib.util

import numpy as np
import pytest

from teamwork.algorithms.grid_feedback import GridFeedback
from teamwork.algorithms.vdn_mat_dec.environments import make_env


@pytest.mark.parametrize(
    ("name", "package", "settings"),
    [("lbf", "lbforaging", {"sight": 8}), ("rware", "rware", {"reward_type": "INDIVIDUAL"})],
)
def test_local_history_preserves_native_actions_and_rewards(name, package, settings):
    if importlib.util.find_spec(package) is None:
        pytest.skip("optional environment is unavailable")
    standard = make_env(name, **settings)
    recorded = make_env(name, local_action_history=True, **settings)
    try:
        plain, _ = standard.reset(seed=411)
        augmented, _ = recorded.reset(seed=411)
        sizes = {agent: len(o) for agent, o in plain.items()}
        for agent in plain:
            np.testing.assert_array_equal(augmented[agent][: sizes[agent]], plain[agent])
            assert not np.any(augmented[agent][sizes[agent] :])
            assert recorded.action_space(agent).n == standard.action_space(agent).n

        for index in range(13):
            actions = {
                agent: (index + i) % recorded.action_space(agent).n
                for i, agent in enumerate(recorded.agents)
            }
            plain, *original = standard.step(actions)
            augmented, *observed = recorded.step(actions)
            assert original == observed
            for agent, obs in augmented.items():
                np.testing.assert_array_equal(obs[: sizes[agent]], plain[agent])
                np.testing.assert_array_equal(
                    obs[sizes[agent] : -4],
                    np.eye(recorded.action_space(agent).n)[actions[agent]],
                )
                assert recorded.observation_space(agent).contains(obs)
            if not recorded.agents:
                break

        augmented, _ = recorded.reset(seed=411)
        for agent in augmented:
            assert not np.any(augmented[agent][sizes[agent] :])
    finally:
        standard.close()
        recorded.close()


def test_warehouse_feedback_credits_recent_delivery_only_after_successful_stow():
    if importlib.util.find_spec("rware") is None:
        pytest.skip("optional environment is unavailable")
    env = make_env("rware", reward_type="INDIVIDUAL", local_action_history=True)
    try:
        prior, _ = env.reset(seed=42)
        first, second = prior
        feedback = GridFeedback(
            env,
            {"env": "rware", "warehouse_return_bonus": 0.25, "warehouse_return_step_cost": 0.02},
        )
        following = {a: obs.copy() for a, obs in prior.items()}
        prior[first][2], prior[first][-1] = 1.0, 1.0
        following[first][2] = 1.0
        raw = dict.fromkeys(prior, 0.0)
        actions = dict.fromkeys(prior, 0)
        assert feedback.shape(raw, prior, following, actions) == {
            first: -0.02,
            second: 0.0,
        }
        following[first][2] = 0.0
        assert feedback.shape(raw, prior, following, actions) == {
            first: 0.25,
            second: 0.0,
        }
        assert raw == {first: 0.0, second: 0.0}
    finally:
        env.close()


def test_lbf_ready_load_feedback_is_one_off_and_resets():
    if importlib.util.find_spec("lbforaging") is None:
        pytest.skip("optional environment is unavailable")
    env = make_env("lbf", sight=8, local_action_history=True)
    try:
        obs, _ = env.reset(seed=42)
        first, second = obs
        obs[first][:5] = [3, 3, 2, 3, 2]
        obs[second][:5] = [3, 3, 2, 3, 4]
        feedback = GridFeedback(env, {"env": "lbf", "lbf_ready_load_bonus": 0.1})
        raw = dict.fromkeys(obs, 0.0)
        assert feedback.shape(raw, obs, obs, {first: 5, second: 0}) == {first: 0.1, second: 0.0}
        assert feedback.shape(raw, obs, obs, {first: 5, second: 0}) == raw
        assert feedback.shape(raw, obs, obs, {first: 5, second: 5}) == {first: 0.0, second: 0.1}
        feedback.reset()
        assert feedback.shape(raw, obs, obs, {first: 5, second: 5}) == {first: 0.1, second: 0.1}
    finally:
        env.close()


def test_training_exploration_reduces_invalid_action_weight_and_decays():
    from teamwork.algorithms.grid_feedback import grid_exploration_cost

    def mask(_):
        return np.array([True, False, True, True, False])

    config = {"grid_exploration_bias": 2.0, "grid_exploration_steps": 100}
    np.testing.assert_array_equal(
        grid_exploration_cost(mask, None, 50, config),
        [0.0, 1.0, 0.0, 0.0, 1.0],
    )
    np.testing.assert_array_equal(grid_exploration_cost(mask, None, 100, config), np.zeros(5))

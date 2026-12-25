import numpy as np
import pytest

from teamwork.algorithms.reward_shaping import OnlineRewardShaping, validate_reward_shaping
from teamwork.algorithms.vdn_mat_dec.environments import make_env


def test_spread_stability_rewards_sustained_coverage_and_preserves_handoff():
    env = make_env("spread", N=3, action_mode="landmark")
    try:
        observations, _ = env.reset(seed=42)
        first, second, third = observations
        config = {"env": "spread", "gamma": 0.95, "spread_stability_bonus": 1.0}
        shaper = OnlineRewardShaping(env, config, observations)
        landmarks = np.array([[0.0, 0.0], [0.12, 0.0], [0.65, 0.0]])
        for agent, position in zip(observations, ([0.06, 0], [0.65, 0], [0.9, 0]), strict=True):
            observations[agent][4:10] = (landmarks - position).ravel()
        rewards = dict.fromkeys(observations, 0.0)
        ended = dict.fromkeys(observations, False)

        def shape():
            return shaper.rewards(rewards, observations, ended)

        assert shape() == pytest.approx({first: 2.45 / 4, second: 1.90 / 4, third: 1.35 / 4})
        shape()
        shape()
        assert shape() == pytest.approx({first: 2.45, second: 1.90, third: 1.35})

        # The team keeps covering all three landmarks as two pass to a new holder.
        observations[first][4:10], observations[third][4:10] = (
            observations[third][4:10].copy(),
            observations[first][4:10].copy(),
        )
        assert shape() == pytest.approx({first: 1.35, second: 1.90, third: 1.35})
        assert rewards == dict.fromkeys(observations, 0.0)

        shaper.reset(observations)
        assert shape() == pytest.approx({first: 1.35 / 4, second: 1.90 / 4, third: 2.45 / 4})
    finally:
        env.close()


def test_spread_stability_rejects_hidden_landmarks():
    with pytest.raises(ValueError, match="all landmarks"):
        validate_reward_shaping(
            {
                "env": "spread",
                "spread_stability_bonus": 1.0,
                "env_kwargs": {"num_landmark_neighbors": 2},
            }
        )

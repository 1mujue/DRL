"""Verify that both Tag teams share the same boundary in the simulator."""

import numpy as np
import pytest

from teamwork.algorithms.vdn_mat_dec.environments import make_env
from teamwork.algorithms.vdn_mat_dec.evaluation import evaluate


@pytest.mark.parametrize("hard_boundary", [False, True])
def test_tag_wall_resolves_before_scoring_and_observation(hard_boundary):
    env = make_env("tag", hard_boundary=hard_boundary)
    try:
        env.reset(seed=10)
        world = env.unwrapped.world
        initial = [[0.89, 0.0], [-0.99, -0.6], [0.0, 0.7], [0.99, 0.0]]
        for agent, point in zip(world.agents, initial, strict=True):
            agent.state.p_pos[:] = point
            agent.state.p_vel[:] = 0
        for i, obstacle in enumerate(world.landmarks):
            obstacle.state.p_pos[:] = [-0.3 + 0.6 * i, -0.97]
        world.agents[1].state.p_vel[:] = [-0.7, 0.1]
        world.agents[-1].state.p_vel[:] = [0.7, 0.0]
        observations, rewards, *_ = env.step(dict.fromkeys(env.agents, 0))
        prey = observations[world.agents[-1].name]
        pursuer = observations[world.agents[1].name]
        assert prey[2] == pytest.approx(1.0 if hard_boundary else 1.06)
        assert pursuer[2] == pytest.approx(-1.0 if hard_boundary else -1.06)
        assert prey[0] == pytest.approx(0.0 if hard_boundary else 0.775)
        assert pursuer[0] == pytest.approx(0.0 if hard_boundary else -0.525)
        assert pursuer[1] == pytest.approx(0.075)
        assert rewards[world.agents[0].name] == (10 if hard_boundary else 0)
    finally:
        env.close()


def test_tag_experiment_evaluation_records_hard_boundary():
    report = evaluate("tag", episodes=4, seed=751, env_kwargs={"hard_boundary": True})
    assert report["benchmark"]["env_kwargs"]["hard_boundary"]
    assert all(ep["metrics"]["prey_outside_rate"] == 0 for ep in report["episodes"])


def test_coincident_agents_at_wall_still_make_finite_contact():
    env = make_env("tag", hard_boundary=True)
    try:
        env.reset(seed=10)
        world = env.unwrapped.world
        for agent, point in zip(
            world.agents, [[-1, -1], [0.8, 0.8], [0, 0.6], [-1, -1]], strict=True
        ):
            agent.state.p_pos[:] = point
            agent.state.p_vel[:] = 0
        for _ in range(3):
            observations, rewards, *_ = env.step(dict.fromkeys(env.agents, 1))
            assert all(np.isfinite(obs).all() for obs in observations.values())
            assert rewards[world.agents[0].name] == 10
            assert (np.abs(env.task_snapshot()["positions"]) <= 1.0).all()
    finally:
        env.close()

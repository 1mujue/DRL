"""Evaluation and replay must use the same per-episode Spread assignment."""

import csv

import numpy as np
import pytest
from scipy.optimize import linear_sum_assignment

from teamwork.algorithms.qmix.networks import pack_observations
from teamwork.algorithms.value_decomposition.spread.observation import SpreadGoals
from teamwork.environments.registry import make_env
from teamwork.evaluation.evaluator import evaluate
from teamwork.experiments.runner import run_training


def test_local_spread_assignment_matches_joint_geometry():
    env = make_env("spread", N=6)
    try:
        observations, _ = env.reset(seed=23)
        spec = env.describe()
        snapshot = env.task_snapshot()
        offsets = snapshot["landmarks"][None] - snapshot["positions"][:, None]
        _, targets = linear_sum_assignment(np.linalg.norm(offsets, axis=-1))
        goals = SpreadGoals(spec)
        features = goals.pack(pack_observations(observations, spec))
        assert np.array_equal(goals.targets, targets)
        np.testing.assert_allclose(features[:, 2:4], offsets[np.arange(6), targets])
        env.step({agent: 1 for agent in env.agents})
        assert np.array_equal(goals.targets, targets)
        goals.reset()
        assert goals.targets is None
    finally:
        env.close()


@pytest.mark.parametrize("algorithm", ["qtran", "qplex"])
def test_goal_checkpoint_evaluates_after_corrective_training(algorithm, tmp_path):
    model = run_training(
        {
            "algorithm": algorithm,
            "env": "spread",
            "env_kwargs": {"N": 6, "max_cycles": 3},
            "total_steps": 12,
            "seed": 0,
            "batch_size": 2,
            "learning_starts_episodes": 2,
            "spread_goal_input": True,
            "spread_corrective_demo": True,
            "task_demo_every": 2,
            "task_demo_weight": 1.0,
        },
        tmp_path / "train",
    )
    with (model.parent / "updates.csv").open(newline="", encoding="utf-8") as log:
        rows = list(csv.DictReader(log))
    assert any(row["teacher_episode"] == "False" and row["teacher_loss"] for row in rows)
    scores = evaluate("spread", checkpoint=model, episodes=2, seed=100)
    assert scores["algorithm_variant"]["spread_goal_input"]
    assert scores["algorithm_variant"]["spread_corrective_demo"]
    assert scores["comparison_allowed"]


@pytest.mark.parametrize("algorithm", ["qtran", "qplex"])
def test_landmark_control_learns_with_no_preallocation(algorithm, tmp_path):
    env = make_env("spread", N=6, landmark_control=True)
    try:
        env.reset(seed=3)
        assert all(env.action_space(agent).n == 6 for agent in env.agents)
        # Duplicate choices are accepted. The world must not overwrite them.
        env.step(dict.fromkeys(env.agents, 5))
        snapshot = env.task_snapshot()
        destination = snapshot["landmarks"][5]
        assert np.isfinite(destination).all()
    finally:
        env.close()
    model = run_training(
        {
            "algorithm": algorithm,
            "env": "spread",
            "env_kwargs": {"N": 6, "max_cycles": 3, "landmark_control": True},
            "total_steps": 12,
            "seed": 0,
            "batch_size": 2,
            "learning_starts_episodes": 2,
            "use_rnn": False,
            "spread_shared_landmark_scores": True,
            "spread_coverage_bonus": 8.0,
            "spread_goal_diversity_bonus": 3.0,
            "spread_exploration_hold": 2,
            "spread_counterfactual_weight": 1.0,
        },
        tmp_path / "train",
    )
    result = evaluate("spread", checkpoint=model, episodes=2, seed=100)
    assert result["episodes"][0]["steps"] == 3
    assert result["benchmark"]["env_kwargs"]["landmark_control"]
    assert result["algorithm_variant"]["spread_shared_landmark_scores"]
    assert result["algorithm_variant"]["spread_goal_diversity_bonus"] == 3.0
    assert not result["algorithm_variant"].get("spread_goal_input")


def test_shared_landmark_q_values_follow_candidate_permutation():
    import torch

    from teamwork.algorithms.qmix.networks import LocalQController

    env = make_env("spread", N=6, landmark_control=True)
    try:
        obs, _ = env.reset(seed=31)
        spec = env.describe()
        controller = LocalQController(spec, {
            "hidden_size": 8,
            "use_rnn": False,
            "use_last_action": True,
            "use_agent_id": False,
            "spread_shared_landmark_scores": True,
        })
        x = torch.from_numpy(pack_observations(obs, spec))[None]
        previous = torch.eye(6)[None]
        hidden = controller.initial_hidden(1)
        before, _ = controller(x, previous, hidden)
        order = torch.tensor([3, 0, 2, 5, 4, 1])
        permuted = x.clone()
        permuted[..., 4:16] = x[..., 4:16].unflatten(-1, (6, 2))[..., order, :].flatten(-2)
        after, _ = controller(permuted, previous[..., order], hidden)
        torch.testing.assert_close(after, before[..., order])
    finally:
        env.close()

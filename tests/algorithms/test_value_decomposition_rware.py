"""RWARE task mask, static route features and policy reload."""

import pytest
import torch

from teamwork.algorithms.value_decomposition.rware.navigation import delivery_distances
from teamwork.environments.registry import make_env
from teamwork.evaluation.evaluator import evaluate
from teamwork.experiments.runner import run_training


def test_mask_tracks_shelf_request_and_load_from_local_observation():
    pytest.importorskip("rware")
    env = make_env("rware", sensor_range=3)
    try:
        observations, _ = env.reset(seed=2)
        first = env.possible_agents[0]
        own = observations[first]
        request = env.center_request_index()
        own[2], own[7], own[request] = 0, 0, 0
        assert not env.task_action_availability()[0, 4]
        own[request] = 1
        assert env.task_action_availability()[0, 4]
        own[2] = 1
        assert not env.task_action_availability()[0, 4]
        own[request] = 0
        assert env.task_action_availability()[0, 4]
        own[7] = 1
        assert not env.task_action_availability()[0, 4]
        assert env.task_action_availability()[0, :4].all()
    finally:
        env.close()


def test_static_cost_is_zero_after_forward_at_the_goal():
    pytest.importorskip("rware")
    env = make_env("rware")
    try:
        env.reset(seed=2)
        layout = env.navigation_layout()
        table = delivery_distances(layout)
        x, y = layout["goals"][0]
        assert (table[y, x, :, 0] == 0).all()
        assert table[y-1, x, 1, 0] > table[y-1, x, 1, 1] == 0
    finally:
        env.close()


@pytest.mark.parametrize("algorithm", ["qtran", "qplex"])
def test_rware_guided_training_reloads_native_actions(algorithm, tmp_path):
    pytest.importorskip("rware")
    model = run_training(
        {
            "algorithm": algorithm,
            "env": "rware",
            "env_kwargs": {"sensor_range": 3, "max_steps": 24},
            "total_steps": 72,
            "seed": 4,
            "use_rnn": False,
            "batch_size": 2,
            "learning_starts_episodes": 2,
            "task_demo_every": 2,
            "task_demo_weight": 2.0,
            "rware_task_mask": True,
            "rware_demo_noop_weight": 0.2,
            "rware_correction_every": 6,
            "rware_navigation_features": True,
        },
        tmp_path / "run",
    )
    data = torch.load(model, weights_only=True, map_location="cpu")
    assert data["spec"]["action_counts"] == (5, 5)
    assert data["config"]["rware_navigation_layout"]["width"] == 10
    assert data["updates"] == 2
    scores = evaluate("rware", checkpoint=model, episodes=2, seed=101)
    assert scores["algorithm_variant"]["rware_task_mask"]
    assert scores["algorithm_variant"]["rware_navigation_features"]
    assert len(scores["episodes"]) == 2

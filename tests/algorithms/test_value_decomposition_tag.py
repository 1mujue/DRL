"""Tag self-play checkpoints train and restore both roles."""

import csv

import pytest
import torch

from teamwork.evaluation.evaluator import evaluate
from teamwork.experiments.runner import run_training


@pytest.mark.parametrize("algorithm", ["qtran", "qplex"])
@pytest.mark.parametrize("rule_probability", [0.0, 0.5])
def test_tag_self_play_trains_and_evaluates_both_teams(algorithm, rule_probability, tmp_path):
    model = run_training(
        {
            "algorithm": algorithm,
            "env": "tag",
            "env_kwargs": {"max_cycles": 5},
            "total_steps": 60,
            "seed": 0,
            "tag_self_play": True,
            "tag_progress_weight": 1.0,
            "tag_rule_predator_probability": rule_probability,
            "tag_prey_boundary_guard": True,
            "batch_size": 2,
            "learning_starts_episodes": 2,
        },
        tmp_path / "train",
    )
    checkpoint = torch.load(model, map_location="cpu", weights_only=True)
    assert checkpoint["updates"]["prey"] == 11
    if rule_probability:
        assert 0 < checkpoint["updates"]["predators"] < checkpoint["updates"]["prey"]
    else:
        assert checkpoint["updates"]["predators"] == checkpoint["updates"]["prey"]
    assert len(checkpoint["teams"]["predators"]["spec"]["agents"]) == 3
    assert len(checkpoint["teams"]["prey"]["spec"]["agents"]) == 1
    with (model.parent / "updates.csv").open(newline="", encoding="utf-8") as log:
        assert {row["team"] for row in csv.DictReader(log)} == {"predators", "prey"}

    for team in ("predators", "prey"):
        output = evaluate("tag", checkpoint=model, team=team, opponent="rule", seed=100, episodes=2)
        assert output["comparison_allowed"]
        assert output["benchmark"]["team"] == team
        assert output["algorithm_variant"]["tag_prey_boundary_guard"]
        assert output["algorithm_variant"].get("tag_rule_predator_probability", 0) == rule_probability
        assert len(output["episodes"]) == 2


def test_predictive_guard_allows_tangential_moves():
    import numpy as np

    from teamwork.algorithms.value_decomposition.tag import team_specs
    from teamwork.algorithms.value_decomposition.tag_evasion.safety import (
        predictive_boundary_actions,
    )
    from teamwork.environments.registry import make_env

    env = make_env("tag")
    try:
        observations, _ = env.reset(seed=3)
        spec = team_specs(env)["prey"]
        prey = spec.agents[0]
        observations[prey][:4] = np.array([0.0, 0.6, 0.96, 0.0])
        mask = predictive_boundary_actions(observations, spec)[0]
        assert not mask[2]
        assert mask[1] and mask[3] and mask[4]
    finally:
        env.close()


@pytest.mark.parametrize("algorithm", ["qtran", "qplex"])
def test_tag_coaching_still_updates_both_teams(algorithm, tmp_path):
    model = run_training(
        {
            "algorithm": algorithm,
            "env": "tag",
            "env_kwargs": {"max_cycles": 5},
            "total_steps": 25,
            "seed": 3,
            "tag_self_play": True,
            "tag_prey_boundary_guard": True,
            "tag_prey_guard_mode": "predictive",
            "tag_prey_safety_weight": 4.0,
            "tag_prey_coach_weight": 3.0,
            "tag_prey_demo_every": 3,
            "tag_predator_coach_weight": 3.0,
            "tag_coach_updates": 2,
            "tag_coach_symmetry": True,
            "batch_size": 2,
            "learning_starts_episodes": 2,
            "use_rnn": False,
        },
        tmp_path / "train",
    )
    checkpoint = torch.load(model, map_location="cpu", weights_only=True)
    assert checkpoint["updates"] == {"prey": 4, "predators": 4}
    with (model.parent / "updates.csv").open(newline="", encoding="utf-8") as log:
        assert {r["team"] for r in csv.DictReader(log) if r["coach_loss"]} == {"prey", "predators"}
    report = evaluate("tag", checkpoint=model, seed=101, episodes=2)
    assert report["algorithm_variant"]["tag_prey_guard_mode"] == "predictive"
    assert len(report["episodes"]) == 2


@pytest.mark.parametrize("algorithm", ["qtran", "qplex"])
@pytest.mark.parametrize("role", ["predators", "prey"])
def test_tag_fixed_rule_trains_and_saves_only_selected_team(algorithm, role, tmp_path):
    model = run_training(
        {
            "algorithm": algorithm,
            "env": "tag",
            "env_kwargs": {"max_cycles": 4},
            "total_steps": 16,
            "seed": 3,
            "train_team": role,
            "train_opponent": "rule",
            "tag_self_play": True,
            "tag_prey_boundary_guard": True,
            "tag_prey_guard_mode": "predictive",
            "tag_prey_safety_weight": 4.0,
            "tag_prey_coach_weight": 3.0,
            "tag_prey_demo_every": 3,
            "tag_predator_coach_weight": 3.0,
            "batch_size": 2,
            "learning_starts_episodes": 2,
            "use_rnn": False,
        },
        tmp_path / "train",
    )
    checkpoint = torch.load(model, map_location="cpu", weights_only=True)
    assert set(checkpoint["teams"]) == {role}
    assert checkpoint["updates"] == {role: 3}
    with (model.parent / "updates.csv").open(newline="", encoding="utf-8") as log:
        assert {row["team"] for row in csv.DictReader(log)} == {role}
    with pytest.raises(ValueError, match="must match fixed-opponent training"):
        evaluate("tag", checkpoint=model, episodes=1)
    result = evaluate("tag", checkpoint=model, team=role, opponent="rule", seed=101, episodes=2)
    assert result["training_setup"] == {"team": role, "opponent": "rule"}
    assert not result["algorithm_variant"]["tag_self_play"]
    assert result["algorithm_variant"]["tag_prey_boundary_guard"] == (role == "prey")

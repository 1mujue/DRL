"""Verify both Tag actor groups learn and the public evaluator can load them."""

import csv
import json
import sys
from pathlib import Path

import pytest
import torch
import yaml

from teamwork.algorithms.mappo import trainer
from teamwork.algorithms.mappo.networks import MAPPOModel
from teamwork.cli import main
from teamwork.environments.registry import make_env

TAG_CONFIG = Path(__file__).resolve().parents[2] / "configs/algorithms/mappo/tag.yaml"


def test_tag_cli_updates_both_roles_and_preserves_raw_rewards(tmp_path, monkeypatch):
    config = yaml.safe_load(TAG_CONFIG.read_text(encoding="utf-8"))
    assert config["env_kwargs"] == {
        "num_adversaries": 3, "num_good": 1, "num_obstacles": 2, "max_cycles": 50,
    }
    assert config["reward_aggregation"] == "individual"

    episode_returns = []

    def capture_training_env(name, **kwargs):
        env = make_env(name, **kwargs)
        actual_step = env.step
        returns = dict.fromkeys(env.possible_agents, 0.0)

        def record_rewards(actions):
            transition = actual_step(actions)
            _, rewards, _, truncations, _ = transition
            for agent, reward in rewards.items():
                returns[agent] += reward
            if all(truncations.values()):
                episode_returns.append(returns.copy())
                for agent in returns:
                    returns[agent] = 0.0
            return transition

        env.step = record_rewards
        return env

    monkeypatch.setattr(trainer, "make_env", capture_training_env)
    out = tmp_path / "tag"
    monkeypatch.setattr(sys, "argv", [
        "marl", "train", "--config", str(TAG_CONFIG), "--steps", "100", "--out", str(out),
    ])
    main()

    checkpoint = out / "model.pt"
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["steps"] == 100
    assert saved["config"]["env_kwargs"] == config["env_kwargs"]
    assert saved["training_contract"]["reward_scope"] == "individual_agents"
    assert saved["training_contract"]["reward_aggregation"] == "individual"
    report = json.loads((out / "training.json").read_text(encoding="utf-8"))
    assert report["requested_joint_steps"] == 100

    env = make_env("tag", **config["env_kwargs"])
    try:
        env.reset(seed=config["seed"])
        torch.manual_seed(config["seed"])
        initial = MAPPOModel(env.describe(), saved["config"])
        roles = env.policy_metadata["roles"]
        predators = {initial.agent_to_group[a] for a, predator in roles.items() if predator}
        prey = {initial.agent_to_group[a] for a, predator in roles.items() if not predator}
        assert len(predators) == len(prey) == 1
        assert not predators & prey
        for group in predators | prey:
            assert any(
                not torch.equal(value, saved["model"][f"actors.{group}.{name}"])
                for name, value in initial.actors[group].named_parameters()
            ), f"Actor group {group} did not learn"
    finally:
        env.close()

    with (out / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert [int(row["steps"]) for row in rows] == [50, 100]
    assert len(episode_returns) == len(rows)
    for row, expected in zip(rows, episode_returns, strict=True):
        assert {agent: float(row[agent]) for agent in expected} == pytest.approx(expected)

    result_path = out / "eval.json"
    monkeypatch.setattr(sys, "argv", [
        "marl", "evaluate", "--checkpoint", str(checkpoint),
        "--episodes", "2", "--seed", "10000", "--out", str(result_path),
    ])
    main()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["env"] == "tag" and result["algorithm"] == "mappo_ff"
    assert result["training_steps"] == 100
    assert set(result["mean_returns"]) == set(roles)
    assert {"prey_return", "capture_success", "prey_outside_rate"} <= set(result["summary"])

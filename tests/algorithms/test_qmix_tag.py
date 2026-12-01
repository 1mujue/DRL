"""Tag 的两个阵营独立学习，步数和产物仍遵守公共接口。"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from teamwork.algorithms import make_algorithm
from teamwork.algorithms.qmix import trainer
from teamwork.algorithms.qmix.learner import QMIXLearner
from teamwork.algorithms.qmix.replay import EpisodeReplay
from teamwork.cli import main as cli_main
from teamwork.environments.registry import make_env

TAG_CONFIG = Path(__file__).resolve().parents[2] / "configs/algorithms/qmix/tag.yaml"


def test_tag_cli_updates_both_teams_and_reloads(tmp_path, monkeypatch):
    config = yaml.safe_load(TAG_CONFIG.read_text(encoding="utf-8"))
    assert config["env_kwargs"] == {
        "num_adversaries": 3, "num_good": 1, "num_obstacles": 2, "max_cycles": 50,
    }
    config["env_kwargs"]["max_cycles"] = 4
    config.update(total_steps=13, hidden_size=8, mixing_size=4, hypernet_size=8,
                  batch_size=2, learning_starts_episodes=2, replay_capacity=4,
                  checkpoint_interval=8)
    config_path = tmp_path / "tag.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    out = tmp_path / "run"
    changed = Counter()
    observed_rewards = []
    train_batch = QMIXLearner.train_batch
    add_episode = EpisodeReplay.add

    def observe_environment(*args, **kwargs):
        env = make_env(*args, **kwargs)
        step = env.step

        def observe_step(actions):
            transition = step(actions)
            observed_rewards.append(transition[1].copy())
            return transition

        monkeypatch.setattr(env, "step", observe_step)
        return env

    def check_replay_rewards(replay, episode):
        # Every replay transition must use only the rewards from its owners.
        length = len(episode["actions"])
        expected = [
            np.mean([rewards[agent] for agent in replay.spec.agents])
            for rewards in observed_rewards[-length:]
        ]
        np.testing.assert_allclose(episode["rewards"], expected)
        return add_episode(replay, episode)

    def record_update(learner, batch):
        count = len(learner.controller.spec.agents)
        assert batch["actions"].shape[-1] == count
        before = [parameter.detach().clone() for parameter in learner.controller.parameters()]
        diagnostics = train_batch(learner, batch)
        if any(not torch.equal(old, new) for old, new in zip(before, learner.controller.parameters())):
            changed[count] += 1
        return diagnostics

    monkeypatch.setattr(trainer, "make_env", observe_environment)
    monkeypatch.setattr(EpisodeReplay, "add", check_replay_rewards)
    monkeypatch.setattr(QMIXLearner, "train_batch", record_update)
    monkeypatch.setattr(sys, "argv", ["marl", "train", "--config", str(config_path), "--out", str(out)])
    cli_main()
    checkpoint = out / "model.pt"
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["steps"] == 13
    assert len(observed_rewards) == 13
    assert saved["training_contract"]["reward_scope"] == "separate_tag_teams"
    assert changed[3] > 0 and changed[1] > 0
    expected_updates = 3 * config["updates_per_episode"]
    for team in ("predators", "prey"):
        assert saved["teams"][team]["updates"] == expected_updates
    assert set(saved["teams"]["predators"]["spec"]["agents"]).isdisjoint(
        saved["teams"]["prey"]["spec"]["agents"]
    )
    periodic = out / "checkpoints" / "step_000000008.pt"
    assert torch.load(periodic, weights_only=True)["steps"] == 8
    with (out / "updates.csv").open(encoding="utf-8", newline="") as file:
        assert Counter(row["team"] for row in csv.DictReader(file)) == {
            "predators": expected_updates, "prey": expected_updates,
        }
    with (out / "episodes.csv").open(encoding="utf-8", newline="") as file:
        episodes = list(csv.DictReader(file))
    assert set(saved["spec"]["agents"]) <= set(episodes[0])
    assert [int(row["steps"]) for row in episodes] == [4, 8, 12]

    env = make_env("tag", **config["env_kwargs"])
    try:
        observations, _ = env.reset(seed=10000)
        algorithm = make_algorithm("qmix")
        policy = algorithm.load_policy(checkpoint)
        actions = policy.act(observations)
        assert algorithm.load_policy(checkpoint, env, observations).act(observations) == actions
        assert set(actions) == set(observations)
        assert all(env.action_space(agent).contains(action) for agent, action in actions.items())
        predator_hidden = policy.policies["predators"].hidden.clone()
        prey = policy.policies["prey"].controller.spec.agents[0]
        different = {**observations, prey: np.zeros_like(observations[prey])}
        policy.reset()
        policy.act(different)
        torch.testing.assert_close(policy.policies["predators"].hidden, predator_hidden)
        policy.reset()
        assert policy.act(observations) == actions
    finally:
        env.close()

    output = out / "eval.json"
    monkeypatch.setattr(sys, "argv", [
        "marl", "evaluate", "--checkpoint", str(checkpoint), "--team", "prey",
        "--opponent", "rule", "--episodes", "2", "--out", str(output),
    ])
    cli_main()
    report = json.loads(output.read_text(encoding="utf-8"))
    assert report["training_steps"] == 13
    assert report["benchmark"]["team"] == "prey"
    assert report["comparison_allowed"]
    assert {"predator_return", "prey_return", "capture_success"} <= set(report["summary"])


@pytest.mark.parametrize("overrides, message", [
    ({"env": "spread", "tag_self_play": True}, "only supported in Tag"),
    ({"env": "tag", "tag_self_play": "yes"}, "must be a boolean"),
    ({"env": "tag", "tag_self_play": True, "env_kwargs": {"num_good": 2}}, "one prey"),
])
def test_tag_cannot_accidentally_change_experiment_conditions(tmp_path, overrides, message):
    out = tmp_path / "invalid"
    with pytest.raises((TypeError, ValueError), match=message):
        make_algorithm("qmix").train({"total_steps": 10, **overrides}, out)
    assert not out.exists()

"""MAPPO 场景配置的可比条件和实际 API 链路，不检验训练收敛。"""

import importlib.util
import json
from pathlib import Path

import pytest
import torch
import yaml

from teamwork.algorithms import make_algorithm
from teamwork.algorithms.mappo.networks import MAPPOModel
from teamwork.environments.registry import make_env
from teamwork.evaluation.evaluator import evaluate

CONFIGS = Path(__file__).resolve().parents[2] / "configs" / "algorithms"
SCENARIOS = ("spread", "spread6", "lbf", "lbf_partial", "rware")


def load_config(method, scenario):
    return yaml.safe_load((CONFIGS / method / f"{scenario}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_paired_scenarios_keep_the_same_task_reward_and_budget(scenario):
    mappo, qmix = (load_config(method, scenario) for method in ("mappo", "qmix"))
    for field in (
        "env",
        "env_kwargs",
        "seed",
        "total_steps",
        "reward_aggregation",
        "gamma",
        "checkpoint_interval",
    ):
        assert mappo[field] == qmix[field], field
    assert mappo["algorithm"] == "mappo_ff" and qmix["algorithm"] == "qmix"
    assert mappo["reward_aggregation"] == "mean"
    assert mappo["total_steps"] == (500_000 if scenario.startswith("spread") else 100_000)


@pytest.mark.parametrize("method", ["mappo", "qmix"])
def test_spread6_keeps_spread3_environment_settings_except_team_size(method):
    spread3 = load_config(method, "spread")
    spread6 = load_config(method, "spread6")
    assert spread3["env_kwargs"]["N"] == 3
    assert spread6["env_kwargs"].pop("N") == 6
    del spread3["env_kwargs"]["N"]
    for field in ("env", "env_kwargs", "total_steps", "reward_aggregation"):
        assert spread3[field] == spread6[field], field


def test_lbf_visibility_variant_changes_only_the_information_condition():
    for method in ("mappo", "qmix"):
        full, partial = (load_config(method, name) for name in ("lbf", "lbf_partial"))
        assert full["env_kwargs"]["sight"] == 8
        assert partial["env_kwargs"]["sight"] == 2
        partial["env_kwargs"]["sight"] = 8
        assert full == partial


@pytest.mark.parametrize("scenario", SCENARIOS)
def test_mappo_scenario_trains_and_deploys_through_public_api(tmp_path, scenario, monkeypatch):
    config = load_config("mappo", scenario)
    family = config["env"]
    package = {"lbf": "lbforaging", "rware": "rware"}.get(family)
    if package and importlib.util.find_spec(package) is None:
        pytest.skip(f"optional environment {package} not installed")
    # 只缩短测试回合和预算；场景原配置的视野、agent、奖励条件仍保留。
    horizon = {"spread": "max_cycles", "lbf": "max_episode_steps", "rware": "max_steps"}[family]
    config["env_kwargs"][horizon] = 3
    config.update(
        total_steps=7,
        rollout_steps=4,
        epochs=1,
        hidden_size=8,
        batch_size=16,
        checkpoint_interval=0,
    )
    critic_calls = 0
    values = MAPPOModel.values

    def count_values(model, states):
        nonlocal critic_calls
        critic_calls += 1
        return values(model, states)

    if scenario == "spread6":
        monkeypatch.setattr(MAPPOModel, "values", count_values)
    algorithm = make_algorithm(config["algorithm"])
    checkpoint = algorithm.train(config, tmp_path / scenario)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved["steps"] == 7
    assert saved["config"]["env_kwargs"] == config["env_kwargs"]
    contract = json.loads((checkpoint.parent / "training_contract.json").read_text("utf-8"))
    assert contract["reward_aggregation"] == "mean"
    env = make_env(family, **config["env_kwargs"])
    try:
        observations, _ = env.reset(seed=10000)
        if scenario == "spread6":
            assert len(observations) == env.policy_metadata["landmark_count"] == 6
        deployed = algorithm.load_policy(checkpoint)
        checked = algorithm.load_policy(checkpoint, env, observations)
        actions = deployed.act(observations)
        assert checked.act(observations) == actions
        assert all(env.action_space(agent).contains(action) for agent, action in actions.items())
    finally:
        env.close()

    if scenario == "spread6":
        # Seven bootstrap evaluations plus one start, two resets and one learner update.
        assert critic_calls == 11
        result = evaluate(family, checkpoint=checkpoint, episodes=1, seed=10000)
        assert result["training_steps"] == 7
        assert len(result["episodes"][0]["returns"]) == 6
        assert 0 <= result["summary"]["final_coverage"]["mean"] <= 1

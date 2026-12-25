"""Regression coverage for VDN and MAT-Dec through the public SDK."""

import pytest
import torch

from teamwork.api import AlgorithmAPI, AlgorithmAPIError, TrainingRequest
from teamwork.environments.registry import make_env


@pytest.mark.parametrize(
    "algorithm,parameters,expected_updates",
    [
        ("vdn", {"batch_size": 4, "warmup_steps": 4, "hidden_size": 8}, 5),
        (
            "mat_dec",
            {"rollout_steps": 4, "batch_size": 4, "epochs": 1, "embedding_dim": 8},
            2,
        ),
    ],
)
def test_cooperative_algorithms_through_sdk(tmp_path, algorithm, parameters, expected_updates):
    with AlgorithmAPI(tmp_path) as api:
        record = api.train(
            TrainingRequest(
                algorithm,
                steps=8,
                parameters=parameters,
                env_kwargs={"max_cycles": 2},
            ),
            timeout=60,
        )
        run_id = record["run_id"]
        assert record["status"] == "succeeded"
        artifacts = api.artifacts(run_id)
        data = torch.load(artifacts["checkpoint"]["path"], weights_only=True)
        assert data["updates"] == expected_updates
        env = make_env("spread", max_cycles=2)
        try:
            observations, _ = env.reset(seed=0)
            with api.open_policy(run_id, seed=7) as policy:
                actions = policy.predict(observations)
                assert all(env.action_space(a).contains(v) for a, v in actions.items())
                assert policy.predict_batch([observations, observations]) == [actions, actions]
        finally:
            env.close()
        result = api.evaluate(run_id, {"episodes": 1})["result"]
        assert result["algorithm"] == algorithm
        assert result["episodes"][0]["steps"] == 2

        # Feed real trainer output through the running-task parser. Completed tasks
        # override parsed steps, which would conceal an incompatible log format.
        pending_id = api.store.create({"total_steps": 16}, {}, "progress-test")
        api.store.update(pending_id, status="running")
        (api.store.path(pending_id) / "train.log").write_text(api.logs(run_id), encoding="utf-8")
        progress = api.status(pending_id)["progress"]
        assert progress == {"logged_steps": 8, "requested_steps": 16, "fraction": 0.5}


@pytest.mark.parametrize(
    "algorithm,parameters",
    [
        ("vdn", {"batch_size": 2, "warmup_steps": 1, "hidden_size": 8}),
        ("mat_dec", {"rollout_steps": 2, "batch_size": 2, "epochs": 1, "embedding_dim": 8}),
    ],
)
def test_joint_tag_trains_and_loads_both_teams(tmp_path, algorithm, parameters):
    with AlgorithmAPI(tmp_path) as api:
        record = api.train(
            TrainingRequest(
                algorithm,
                env="tag",
                steps=4,
                parameters=parameters,
                env_kwargs={"max_cycles": 2},
            ),
            timeout=60,
        )
        assert record["status"] == "succeeded"
        run_id = record["run_id"]
        checkpoint = api.artifacts(run_id)["checkpoint"]["path"]
        data = torch.load(checkpoint, weights_only=True)
        updates = data["updates_by_team"]
        assert set(updates) == {"predators", "prey"} and min(updates.values()) > 0

        env = make_env("tag", max_cycles=2)
        try:
            observations, _ = env.reset(seed=0)
            with api.open_policy(run_id) as policy:
                assert set(policy.predict(observations)) == set(env.possible_agents)
        finally:
            env.close()

        result = api.evaluate(run_id, {"episodes": 1})["result"]
        assert result["training_setup"] == {"team": "all", "opponent": None}
        assert len(result["episodes"][0]["returns"]) == 4
        assert "capture_success" in result["episodes"][0]["metrics"]


@pytest.mark.parametrize("clip", [1.0, 2.0])
def test_mat_dec_invalid_clip_creates_no_task(tmp_path, clip):
    with AlgorithmAPI(tmp_path) as api:
        with pytest.raises(AlgorithmAPIError):
            api.submit_training(TrainingRequest("mat_dec", parameters={"clip": clip}))
        assert api.list_runs() == []


@pytest.mark.parametrize("algorithm", ["vdn", "mat_dec"])
@pytest.mark.parametrize("team,agent_count", [("predators", 3), ("prey", 1)])
def test_fixed_opponent_tag_only_saves_and_evaluates_trained_team(
    tmp_path,
    algorithm,
    team,
    agent_count,
):
    from teamwork.algorithms.vdn_mat_dec.evaluation import evaluate
    from teamwork.api.policy import PolicySession
    from teamwork.evaluation.evaluator import evaluate as team_evaluate
    from teamwork.experiments.runner import run_training

    checkpoint = run_training(
        {
            "env": "tag",
            "algorithm": algorithm,
            "total_steps": 8,
            "seed": 0,
            "env_kwargs": {"max_cycles": 2},
            "train_team": team,
            "train_opponent": "rule",
            "hidden_size": 8,
            "embedding_dim": 8,
            "batch_size": 2,
            "warmup_steps": 1,
            "rollout_steps": 2,
            "epochs": 1,
        },
        tmp_path / "solo",
    )
    data = torch.load(checkpoint, weights_only=True)
    assert set(data["updates_by_team"]) == {team}
    assert data["updates_by_team"][team] > 0
    if algorithm == "vdn":
        assert len(data["agents"]) == agent_count
    else:
        assert set(data["model"]) == {team}

    env = make_env("tag", **data["config"]["env_kwargs"])
    try:
        observations, _ = env.reset(seed=0)
        with PolicySession(checkpoint) as policy:
            actions = policy.predict(observations)
        assert len(actions) == agent_count
        assert all(agent.startswith("adversary_") == (team == "predators") for agent in actions)
    finally:
        env.close()

    original = team_evaluate("tag", checkpoint=checkpoint, episodes=1, team=team, opponent="rule")
    for opponent in ("rule", "random"):
        result = evaluate("tag", checkpoint=checkpoint, episodes=1, team=team, opponent=opponent)
        assert result["training_setup"] == {"team": team, "opponent": "rule"}
        assert result["benchmark"]["opponent"] == opponent
        if opponent == "rule":
            assert result["episodes"] == original["episodes"]
        assert len(result["episodes"][0]["returns"]) == 4
    wrong_team = "prey" if team == "predators" else "predators"
    with pytest.raises(ValueError, match="trained Tag team"):
        evaluate("tag", checkpoint=checkpoint, episodes=1, team=wrong_team, opponent="rule")

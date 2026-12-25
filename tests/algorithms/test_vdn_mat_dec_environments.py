"""Keep the VDN and MAT-Dec experiments independent of the team registry."""

from contextlib import closing

import numpy as np
import pytest

from teamwork.algorithms.vdn_mat_dec.environments import make_env
from teamwork.algorithms.vdn_mat_dec.evaluation import evaluate
from teamwork.environments.registry import environment_registration
from teamwork.environments.registry import make_env as team_env
from teamwork.evaluation.evaluator import evaluate as team_evaluate
from teamwork.experiments.runner import run_training


@pytest.mark.parametrize(
    "name,options",
    [
        ("spread", {"N": 3}),
        ("spread", {"N": 6}),
        ("spread", {"landmark_control": True}),
        ("tag", {}),
        ("lbf", {"sight": 8}),
        ("rware", {"reward_type": "INDIVIDUAL"}),
    ],
)
def test_standard_settings_keep_team_adapter(name, options):
    for package in environment_registration(name).packages:
        pytest.importorskip(package)
    with closing(team_env(name, **options)) as team, closing(make_env(name, **options)) as own:
        assert type(team) is type(own)
        original, _ = team.reset(seed=17)
        actual, _ = own.reset(seed=17)
        assert team.describe() == own.describe()
        for agent in original:
            np.testing.assert_array_equal(original[agent], actual[agent])


def test_hard_boundary_is_local_to_one_world():
    registration = environment_registration("tag")
    settings = {"max_cycles": 3}
    before = team_evaluate("tag", episodes=1, env_kwargs=settings)
    with closing(make_env("tag", hard_boundary=True)) as bounded, closing(team_env("tag")) as team:
        for env, expected in [(bounded, 1.0), (team, 1.06)]:
            env.reset(seed=10)
            world = env.unwrapped.world
            prey = world.agents[-1]
            prey.state.p_pos[:] = [0.99, 0]
            prey.state.p_vel[:] = [0.7, 0]
            observations, *_ = env.step(dict.fromkeys(env.agents, 0))
            assert observations[prey.name][2] == pytest.approx(expected)
    assert environment_registration("tag") is registration
    after = team_evaluate("tag", episodes=1, env_kwargs=settings)
    assert before == after
    private = evaluate("tag", episodes=1, env_kwargs=settings)
    assert private["episodes"] == before["episodes"]
    assert private["benchmark_id"] != before["benchmark_id"]


@pytest.mark.parametrize("algorithm", ["vdn", "mat_dec"])
@pytest.mark.parametrize(
    "name,options",
    [
        ("spread", {"action_mode": "landmark", "landmark_motion_context": True, "max_cycles": 4}),
        ("tag", {"hard_boundary": True, "prey_observation_history": True, "max_cycles": 4}),
        ("lbf", {"local_action_history": True, "max_episode_steps": 4}),
        ("rware", {"local_action_history": True, "station_features": True, "max_steps": 4}),
    ],
)
def test_extensions_round_trip_through_training(tmp_path, algorithm, name, options):
    for package in environment_registration(name).packages:
        pytest.importorskip(package)
    config = {
        "env": name,
        "algorithm": algorithm,
        "env_kwargs": options,
        "total_steps": 8,
        "seed": 1,
        "batch_size": 2,
        "warmup_steps": 2,
        "hidden_size": 8,
        "embedding_dim": 8,
        "rollout_steps": 4,
        "epochs": 1,
    }
    if name == "spread":
        config.update(landmark_scorer=True, spread_landmark_context=True)
    checkpoint = run_training(config, tmp_path / "model")
    result = evaluate(name, checkpoint=checkpoint, episodes=1)
    control = evaluate(name, env_kwargs=options, episodes=1, policy="rule")
    assert result["benchmark_id"] == control["benchmark_id"]
    assert result["algorithm"] == algorithm
    assert options.items() <= result["benchmark"]["env_kwargs"].items()
    assert 0 < result["episodes"][0]["steps"] <= 4
    if name == "tag":
        assert result["training_conditions"]["reward_aggregation"] == "per_team_mean"
        assert result["episodes"][0]["metrics"]["prey_outside_rate"] == 0

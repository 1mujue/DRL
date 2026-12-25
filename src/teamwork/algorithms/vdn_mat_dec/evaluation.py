"""Evaluate VDN and MAT-Dec variants using the team's metric definitions."""

import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from teamwork.algorithms.registry import make_algorithm
from teamwork.algorithms.training import JOINT_TAG_ALGORITHMS, validate_training_scope
from teamwork.environments.registry import environment_registration
from teamwork.evaluation.evaluator import _code_hash, _training_initialization
from teamwork.evaluation.evaluator import _training_conditions as team_conditions
from teamwork.evaluation.metrics import (
    make_metrics,
    protocol_description,
    resolved_env_kwargs,
    summarize,
)
from teamwork.experiments.runner import seed_all

from .baselines import baseline_actions, make_baseline_policy
from .environments import make_env


def _protocol_hash(name, registration):
    # Include the same sources for models and controls in a given scenario.
    sources = {
        "spread": ("environments/spread.py", "environments/spread_controller.py"),
        "tag": (
            "environments/tag.py",
            "environments/tag_controller.py",
            "environments/motion_features.py",
        ),
        "lbf": (
            "environments/grid.py",
            "environments/local_history.py",
            "baselines/lbf/__init__.py",
            "baselines/lbf/policy.py",
        ),
        "rware": (
            "environments/grid.py",
            "environments/local_history.py",
            "baselines/rware/__init__.py",
            "baselines/rware/policy.py",
        ),
    }
    files = ("evaluation.py", "environments/__init__.py", "baselines/__init__.py", *sources[name])
    return _code_hash(
        (*registration.benchmark_sources, *(f"algorithms/vdn_mat_dec/{path}" for path in files))
    )


def _training_conditions(config, env_kwargs):
    conditions = team_conditions(config, env_kwargs)
    if config["env"] == "tag" and config.get("train_team", "all") == "all":
        for key in ("reward_aggregation", "configured_reward_aggregation"):
            conditions[key] = "per_team_" + conditions[key]
    return conditions


def _algorithm_variant(config):
    keys = (
        "physical_action_mask",
        "progress_bonus",
        "exploration_bonus",
        "tag_contact_bonus",
        "tag_distance_reward",
        "tag_boundary_weight",
        "tag_prey_progress_bonus",
        "tag_prey_distance_cap",
        "tag_prey_boundary_weight",
        "tag_prey_capture_penalty",
        "tag_safety_reward",
        "warehouse_pickup_bonus",
        "warehouse_route_bonus",
        "local_reward_weight",
        "warehouse_requested_drop_penalty",
        "warehouse_local_td_weight",
        "warehouse_load_heads",
        "tag_action_scorer",
        "tag_survival_training",
        "tag_prey_pressure_features",
        "tag_training_symmetry",
        "tag_pursuit_scorer",
        "tag_pursuit_feedback",
        "tag_evasion_encoder",
        "tag_directional_policy",
        "spread_directional_movement",
        "spread_coverage_bonus",
        "spread_full_coverage_bonus",
        "spread_distinct_choice_bonus",
        "spread_collision_penalty",
        "spread_stability_bonus",
        "action_failure_penalty",
        "repeated_pose_penalty",
        "warehouse_traffic_penalty",
        "lbf_ready_load_bonus",
        "grid_exploration_bias",
        "grid_exploration_steps",
        "grid_exploration_hold_steps",
        "warehouse_return_bonus",
        "warehouse_return_step_cost",
        "warehouse_aisle_progress",
        "warehouse_stall_penalty",
        "landmark_scorer",
        "spread_landmark_context",
        "share_q_network",
        "lbf_relative_observation",
        "exploration_hold_steps",
        "double_q",
        "n_step",
        "positive_samples",
        "tag_rule_opponent_probability",
        "tag_random_opponent_probability",
        "opponent_pool_size",
        "opponent_snapshot_interval",
        "opponent_pool_probability",
    )
    return {key: config[key] for key in keys if key in config} or None


def evaluate(
    name,
    policy="random",
    episodes=10,
    seed=10000,
    checkpoint=None,
    env_kwargs=None,
    gif=None,
    opponent=None,
    team="all",
    deterministic=True,
    *,
    opponent_checkpoint=None,
    record_trace=False,
):
    if name not in {"tag", "spread", "lbf", "rware"}:
        raise ValueError("Choose Spread, Tag, LBF or RWARE")
    if episodes < 1:
        raise ValueError("episodes must be positive")
    if opponent is not None and opponent not in ("random", "rule"):
        raise ValueError("Choose random or rule as the fixed opponent")
    if opponent and (name != "tag" or team not in {"predators", "prey"}):
        raise ValueError("opponent requires Tag and --team predators/prey")
    if opponent_checkpoint is not None and (
        name != "tag"
        or team not in {"predators", "prey"}
        or opponent is not None
        or checkpoint is None
    ):
        raise ValueError("A Tag opponent checkpoint requires two checkpoints and a selected team")
    if team != "all" and not (opponent or opponent_checkpoint):
        raise ValueError("Selecting a Tag team requires a fixed opponent")
    data = None
    if checkpoint:
        data = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if data["config"]["env"] != name:
            raise ValueError("Checkpoint environment mismatch")
        if data["config"]["algorithm"] not in JOINT_TAG_ALGORITHMS:
            raise ValueError("Choose a VDN or MAT-Dec checkpoint")
        validate_training_scope(data["config"])
        trained_team = data["config"].get("train_team", "all")
        if trained_team != "all" and team != trained_team:
            raise ValueError("Evaluation team must match the trained Tag team")
        trained = resolved_env_kwargs(name, data["config"].get("env_kwargs"))
        if env_kwargs is not None and resolved_env_kwargs(name, env_kwargs) != trained:
            raise ValueError("Evaluation settings do not match checkpoint environment")
        env_kwargs = trained
    opponent_data = None
    opponent_hash = None
    if opponent_checkpoint is not None:
        opponent_data = torch.load(opponent_checkpoint, map_location="cpu", weights_only=True)
        opponent_config = opponent_data["config"]
        if (
            opponent_config["env"] != "tag"
            or opponent_config["algorithm"] not in JOINT_TAG_ALGORITHMS
            or opponent_config.get("train_team", "all") != "all"
            or opponent_config.get("train_opponent") is not None
            or data["config"].get("train_team", "all") != "all"
            or data["config"].get("train_opponent") is not None
            or resolved_env_kwargs("tag", opponent_config.get("env_kwargs")) != env_kwargs
        ):
            raise ValueError("Use jointly trained Tag checkpoints with matching environments")
        validate_training_scope(opponent_config)
        with Path(opponent_checkpoint).open("rb") as stream:
            opponent_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    initialization = _training_initialization(data)
    settings = resolved_env_kwargs(name, env_kwargs)
    if record_trace and name != "spread":
        raise ValueError("VDN and MAT-Dec traces require Spread")
    seed_all(seed)
    env = make_env(name, render_mode="rgb_array" if gif else None, **settings)
    rows, frames = [], []
    benchmark = None
    opponent_policy = None
    try:
        execution_policy = None if data else make_baseline_policy(name, policy, env)
        for ep in range(episodes):
            obs, _ = env.reset(seed=seed + ep)
            if ep == 0:
                packages = {}
                registration = environment_registration(name)
                for package in ("pettingzoo", "gymnasium", "numpy", *registration.packages):
                    try:
                        packages[package] = importlib.metadata.version(package)
                    except importlib.metadata.PackageNotFoundError:
                        packages[package] = None
                benchmark = {
                    "protocol": protocol_description(name),
                    "env_kwargs": settings,
                    "spaces": asdict(env.describe()),
                    "environment_packages": packages,
                    "evaluation_seeds": list(range(seed, seed + episodes)),
                    "deterministic": deterministic,
                    "opponent": "checkpoint" if opponent_checkpoint else opponent,
                    "team": team,
                    **({"opponent_model_sha256": opponent_hash} if opponent_hash else {}),
                    "protocol_code_sha256": _protocol_hash(name, registration),
                }
                if data:
                    algorithm = make_algorithm(data["config"]["algorithm"])
                    execution_policy = algorithm.load_policy(checkpoint, env, obs)
                if opponent_data is not None:
                    opponent_policy = make_algorithm(
                        opponent_data["config"]["algorithm"]
                    ).load_policy(opponent_checkpoint, env, obs)
            for i, agent in enumerate(env.agents):
                env.action_space(agent).seed(seed + ep * 100 + i)
            if execution_policy:
                execution_policy.reset()
            if opponent_policy:
                opponent_policy.reset()
            suite = make_metrics(name)
            initial = env.task_snapshot()
            suite.reset(initial)
            trace = [initial] if record_trace else None
            totals = dict.fromkeys(env.possible_agents, 0.0)
            steps = 0
            while env.agents:
                if execution_policy:
                    actions = execution_policy.act(obs, deterministic=deterministic)
                else:
                    actions = baseline_actions(env, obs, policy)
                if opponent_policy or opponent:
                    other = (
                        opponent_policy.act(obs, deterministic=deterministic)
                        if opponent_policy
                        else baseline_actions(env, obs, opponent)
                    )
                    roles = env.policy_metadata["roles"]
                    actions = {
                        agent: actions[agent]
                        if roles[agent] == (team == "predators")
                        else other[agent]
                        for agent in env.agents
                    }
                if gif and ep == 0:
                    frames.append(env.render())
                obs, rewards, _, _, _ = env.step(actions)
                steps += 1
                for agent, reward in rewards.items():
                    totals[agent] += float(reward)
                snapshot = env.task_snapshot()
                suite.observe(snapshot)
                if trace is not None:
                    trace.append(snapshot)
            if gif and ep == 0:
                frames.append(env.render())
            metrics = suite.finish(totals, env.possible_agents)
            expected = {d["name"] for d in benchmark["protocol"]["metrics"]}
            if set(metrics) != expected:
                raise ValueError("Metric suite output does not match its registered definitions")
            row = {"seed": seed + ep, "steps": steps, "returns": totals, "metrics": metrics}
            if trace is not None:
                trace = [{key: value.tolist() for key, value in sample.items()} for sample in trace]
                row["trace"] = {"control_hz": env.metadata.get("render_fps", 10), "samples": trace}
            rows.append(row)
        if gif:
            gif = Path(gif)
            gif.parent.mkdir(parents=True, exist_ok=True)
            fps = env.metadata.get("render_fps", 10)
            imageio.mimsave(gif, frames, duration=round(1000 / fps), loop=0)
    finally:
        env.close()
    benchmark_id = hashlib.sha256(
        json.dumps(benchmark, ensure_ascii=False, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": 2,
        "env": name,
        "algorithm": data["config"]["algorithm"] if data else policy,
        "algorithm_variant": _algorithm_variant(data["config"]) if data else None,
        "training_seed": data["config"]["seed"] if data else None,
        "training_episode_seed_start": (
            data["config"].get("episode_seed_start", data["config"]["seed"]) if data else None
        ),
        "training_steps": data.get("steps") if data else None,
        "training_setup": {
            "team": data["config"].get("train_team", "all"),
            "opponent": data["config"].get("train_opponent"),
        }
        if data
        else None,
        "training_initialization": initialization,
        "training_env_kwargs": trained if data else None,
        "warm_start_sha256": data["config"].get("warm_start_sha256") if data else None,
        "training_conditions": _training_conditions(data["config"], trained) if data else None,
        "model_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest() if data else None,
        "checkpoint": str(checkpoint) if checkpoint else None,
        **({"opponent_checkpoint": str(opponent_checkpoint)} if opponent_checkpoint else {}),
        "benchmark_id": benchmark_id,
        "benchmark": benchmark,
        # 双方同时更换策略，会同时改变对手强度，不允许直接作为算法排行榜。
        "comparison_allowed": name != "tag" or bool(opponent or opponent_checkpoint),
        "episodes": rows,
        "summary": summarize(rows),
        "mean_returns": {a: float(np.mean([r["returns"][a] for r in rows])) for a in totals},
    }

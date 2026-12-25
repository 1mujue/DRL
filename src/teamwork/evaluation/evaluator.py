"""公共评估器：执行策略只提供动作，指标由场景协议唯一决定。"""

import hashlib
import importlib.metadata
import json
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch

from ..algorithms.baselines import SCRIPTED_HANDOVER_POLICY, baseline_actions, make_baseline_policy
from ..algorithms.names import CENTRALIZED_PPO, canonical_algorithm_name
from ..algorithms.registry import make_algorithm
from ..algorithms.training import JOINT_TAG_ALGORITHMS, validate_training_scope
from ..environments.registry import environment_registration, make_env
from ..experiments.runner import seed_all
from .metrics import make_metrics, protocol_description, resolved_env_kwargs, summarize
from .robotics.two_arm_lift.timing import GRASP_CONFIRMATION_STEPS, LiftTimingTrial


def save_result(result, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def _code_hash(extra_sources=()):
    # 同一版本号下源码意外改变，也不得悄悄与旧口径结果合并。
    root = Path(__file__).resolve().parents[1]
    files = (
        "evaluation/evaluator.py",
        "evaluation/metrics/base.py",
        "evaluation/metrics/registry.py",
        "environments/base.py",
        "environments/registry.py",
        "algorithms/baselines/__init__.py",
        *extra_sources,
    )
    sources = [root / file for file in files]
    sources.extend(sorted((root / "evaluation/metrics").glob("*/rules.py")))
    content = b"".join(path.read_bytes() for path in sources)
    return hashlib.sha256(content).hexdigest()


def _training_initialization(data):
    if data is None:
        return None
    config = data["config"]
    cloning = config.get("behavior_cloning")
    if cloning is not None:
        if not isinstance(cloning, dict):
            raise ValueError("Invalid demonstration provenance")
        digest = cloning.get("demonstration_sha256")
        steps = cloning.get("demonstration_joint_steps")
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)
            or type(steps) is not int
            or steps < 1
        ):
            raise ValueError("Checkpoint is missing valid demonstration provenance")
        if cloning.get("method") != "behavior_cloning":
            raise ValueError("Unknown demonstration initialization method")
        method = "behavior_cloning_then_online" if data.get("steps", 0) else "behavior_cloning"
        return {
            "method": method,
            "demonstration_sha256": digest,
            "demonstration_joint_steps": steps,
        }
    if config.get("warm_start_checkpoint") or config.get("warm_start_sha256"):
        return {
            "method": "checkpoint_warm_start",
            "checkpoint_sha256": config.get("warm_start_sha256"),
        }
    return {"method": "from_scratch"}


def _training_conditions(config, env_kwargs):
    """从已保存配置还原训练奖励模式，包括旧版 checkpoint 的默认值。"""
    algorithm = canonical_algorithm_name(config["algorithm"])
    reward_divisor = 1.0
    if algorithm in {"ippo", "iql", CENTRALIZED_PPO}:
        reward = "individual"
    elif algorithm in {"coma", "maac"}:
        reward = "first_agent"
        reward_divisor = config.get("reward_scale", 10.0)
    elif algorithm in {"vdn", "mat_dec"}:
        reward = config.get("team_reward", "mean")
        if config["env"] == "tag" and config.get("train_team", "all") == "all":
            reward = "per_team_" + reward
    elif algorithm == "mappo_ff":
        reward = config.get("reward_aggregation", "individual")
    elif algorithm in {"qmix", "qtran", "qplex", "happo", "hasac_discrete"}:
        reward = config.get("reward_aggregation", "mean")
    else:
        reward = None
    if reward is None:
        return None

    # Spread 在 local_ratio=0 时给所有 agent 同一个全局奖励。
    # 取单人、均值或原样共享会得到相同标量，奖励除数仍需单独对比。
    shared_spread = config["env"] == "spread" and env_kwargs.get("local_ratio") == 0
    effective_reward = (
        "shared"
        if shared_spread and reward in {"individual", "mean", "first_agent", "shared"}
        else reward
    )
    return {
        "reward_aggregation": effective_reward,
        "configured_reward_aggregation": reward,
        "reward_divisor": reward_divisor,
        "mask_unavailable_actions": algorithm in {"qmix", "qtran", "qplex"}
        and config.get("mask_unavailable_actions", False),
    }


def _algorithm_variant(config):
    algorithm = config["algorithm"]
    if algorithm in {"vdn", "mat_dec"}:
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
    if algorithm not in {"qmix", "qtran", "qplex"}:
        return None
    variant = {
        "replay_capacity": config.get("replay_capacity", 256),
        "positive_replay_capacity": config.get("positive_replay_capacity", 0),
        "positive_replay_samples": config.get("positive_replay_samples", 0),
    }
    for key in (
        "task_progress_weight",
        "task_demo_every",
        "task_demo_weight",
        "task_demo_updates",
        "spread_goal_input",
        "spread_corrective_demo",
        "spread_coordination_features",
        "spread_coverage_bonus",
        "spread_shared_landmark_scores",
        "spread_goal_diversity_bonus",
        "spread_exploration_hold",
        "spread_counterfactual_weight",
        "rware_task_mask",
        "rware_correction_every",
        "rware_demo_noop_weight",
        "rware_navigation_features",
    ):
        if config.get(key):
            variant[key] = config[key]
    if config.get("tag_self_play"):
        variant["tag_self_play"] = config.get("train_team", "all") == "all"
        variant["tag_progress_weight"] = config.get("tag_progress_weight", 0.0)
        variant["tag_prey_boundary_guard"] = config.get("tag_prey_boundary_guard", False)
        if config.get("tag_rule_predator_probability"):
            variant["tag_rule_predator_probability"] = config["tag_rule_predator_probability"]
        for key in (
            "tag_prey_guard_mode",
            "tag_prey_safety_weight",
            "tag_prey_coach_weight",
            "tag_predator_coach_weight",
            "tag_prey_demo_every",
            "tag_coach_updates",
            "tag_coach_symmetry",
        ):
            if config.get(key):
                variant[key] = config[key]
    if algorithm == "qplex":
        variant["gradient_mode"] = config.get("gradient_mode", "dueling")
        variant["lbf_demo_every"] = config.get("lbf_demo_every", 0)
        variant["successful_action_loss_weight"] = config.get("successful_action_loss_weight", 0.0)
    return variant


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
    pot_mass_scale=None,
    opponent_checkpoint=None,
    record_trace=False,
    lift_timing=None,
    gripper_delay_steps=0,
    delayed_arm="arm_1",
):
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
        validate_training_scope(data["config"])
        trained_team = data["config"].get("train_team", "all")
        if trained_team != "all":
            algorithm = canonical_algorithm_name(data["config"]["algorithm"])
            if algorithm in JOINT_TAG_ALGORITHMS:
                if team != trained_team:
                    raise ValueError("Evaluation team must match the trained Tag team")
            elif team != trained_team or opponent != data["config"].get("train_opponent"):
                raise ValueError("Evaluation team and opponent must match fixed-opponent training")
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
            or canonical_algorithm_name(opponent_config["algorithm"]) not in JOINT_TAG_ALGORITHMS
            or canonical_algorithm_name(data["config"]["algorithm"]) not in JOINT_TAG_ALGORITHMS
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
    if type(gripper_delay_steps) is not int or gripper_delay_steps < 0:
        raise ValueError("gripper_delay_steps must be a nonnegative integer")
    if lift_timing is not None and (
        name != "two_arm_lift"
        or not data
        or data["config"].get("actor_type") != "lift_pose"
        or not env_kwargs.get("pose_feedback")
    ):
        raise ValueError("Lift timing requires a TwoArmLift lift_pose checkpoint")
    if gripper_delay_steps and lift_timing is None:
        raise ValueError("Select a lift timing mode to apply the gripper delay")
    initialization = _training_initialization(data)
    settings = resolved_env_kwargs(name, env_kwargs)
    if pot_mass_scale is not None:
        if name != "two_arm_lift":
            raise ValueError("Pot mass evaluation is only supported for two_arm_lift")
        settings.pop("pot_mass_range", None)
        settings["pot_mass_scale"] = pot_mass_scale
    if record_trace and name not in {"spread", "two_arm_lift", "two_arm_handover"}:
        raise ValueError("Task traces are supported for Spread and the two robotic environments")
    if not data and policy == SCRIPTED_HANDOVER_POLICY and not settings.get("pose_feedback"):
        raise ValueError("scripted_handover requires pose_feedback in the environment config")
    seed_all(seed)
    env = make_env(name, render_mode="rgb_array" if gif else None, **settings)
    rows, frames = [], []
    benchmark = None
    timing_trial = None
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
                    "protocol_code_sha256": _code_hash(registration.benchmark_sources),
                }
                if data:
                    algorithm = make_algorithm(data["config"]["algorithm"])
                    execution_policy = algorithm.load_policy(checkpoint, env, obs)
                if opponent_data is not None:
                    opponent_policy = make_algorithm(
                        opponent_data["config"]["algorithm"]
                    ).load_policy(opponent_checkpoint, env, obs)
                if lift_timing is not None:
                    timing_trial = LiftTimingTrial(
                        execution_policy, lift_timing, env.horizon, delayed_arm, gripper_delay_steps
                    )
                    benchmark["gripper_delay"] = {"arm": delayed_arm, "steps": gripper_delay_steps}
            for i, agent in enumerate(env.agents):
                env.action_space(agent).seed(seed + ep * 100 + i)
            if timing_trial:
                timing_trial.reset()
            elif execution_policy:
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
                if timing_trial:
                    actions = timing_trial.act(
                        obs, env.local_grasp_contacts(), deterministic=deterministic
                    )
                elif execution_policy:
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
                    if timing_trial:
                        snapshot = {**snapshot, "control": timing_trial.diagnostic}
                    trace.append(snapshot)
            if gif and ep == 0:
                frames.append(env.render())
            metrics = suite.finish(totals, env.possible_agents)
            expected = {d["name"] for d in benchmark["protocol"]["metrics"]}
            if set(metrics) != expected:
                raise ValueError("Metric suite output does not match its registered definitions")
            row = {"seed": seed + ep, "steps": steps, "returns": totals, "metrics": metrics}
            if trace is not None:
                if name == "spread":
                    trace = [
                        {key: value.tolist() for key, value in sample.items()} for sample in trace
                    ]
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
        "algorithm": canonical_algorithm_name(data["config"]["algorithm"]) if data else policy,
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
        **(
            {"lift_timing": {"mode": lift_timing, "confirmation_steps": GRASP_CONFIRMATION_STEPS}}
            if timing_trial
            else {}
        ),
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

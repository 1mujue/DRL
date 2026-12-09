"""QMIX、QTRAN 和 QPLEX 共用的回合采样与离策略训练循环。

合作团队使用显式配置的共享奖励。回放保存回合前缀和真实截断末状态，
GRU 从回合起点展开。QMIX、QTRAN 和 QPLEX 可启用 Tag 双方自我对局。
"""

import csv
import json
import math
import random
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from ...environments.base import state
from ...environments.registry import make_env
from ...evaluation.metrics import resolved_env_kwargs
from ..training import TAG_TEAM_Q_ALGORITHMS, validate_training_scope
from .algorithm import QMIXPolicy, resolve_device
from .availability import value_decomposition_availability
from .learner import QMIXLearner
from .networks import pack_observations
from .replay import EpisodeReplay

DEFAULTS = {
    "algorithm": "qmix",
    "seed": 0,
    "device": "cpu",
    "gamma": 0.99,
    "lr": 0.0005,
    "hidden_size": 64,
    "mixing_size": 32,
    "hypernet_size": 64,
    "use_rnn": True,
    "use_last_action": True,
    "use_agent_id": True,
    "double_q": True,
    "replay_capacity": 256,
    "batch_size": 16,
    "learning_starts_episodes": 16,
    "updates_per_episode": 1,
    "target_update_interval": 200,
    "max_grad_norm": 10.0,
    "rmsprop_alpha": 0.99,
    "optimizer_eps": 0.00001,
    "epsilon_start": 1.0,
    "epsilon_finish": 0.05,
    "epsilon_anneal_steps": 50000,
    "evaluation_epsilon": 0.05,
    "reward_aggregation": "mean",
    "checkpoint_interval": 10000,
    "mask_unavailable_actions": False,
    "positive_replay_capacity": 0,
    "positive_replay_samples": 0,
}


def resolve_config(config, *, algorithm="qmix", algorithm_defaults=None):
    if not isinstance(config, dict):
        raise TypeError("QMIX config must be a dictionary")
    # 在创建环境或输出前检查序列化，深拷贝避免接口调用改变调用方配置。
    json.dumps(config, allow_nan=False)
    result = {**DEFAULTS, **(algorithm_defaults or {}), "algorithm": algorithm, **deepcopy(config)}
    if result["algorithm"] != algorithm:
        raise ValueError(f"Configuration requires algorithm={algorithm!r}")
    if not isinstance(result.get("env"), str) or not result["env"]:
        raise ValueError("QMIX config requires an environment name")
    tag_self_play = result.get("tag_self_play", False)
    if type(tag_self_play) is not bool:
        raise TypeError("tag_self_play must be a boolean")
    if tag_self_play and result["env"] != "tag":
        raise ValueError("tag_self_play is only supported in Tag")
    if result["env"] == "tag" and (
        not tag_self_play or (algorithm != "qmix" and algorithm not in TAG_TEAM_Q_ALGORITHMS)
    ):
        raise ValueError("Team Q requires one cooperative team unless Tag self-play is enabled")
    train_team = result.get("train_team", "all")
    if tag_self_play:
        validate_training_scope(result)
    elif train_team != "all" or result.get("train_opponent") is not None:
        raise ValueError(
            f"{algorithm} requires one cooperative team; Tag needs a fixed-team wrapper"
        )
    if "env_kwargs" in result and not isinstance(result["env_kwargs"], dict):
        raise TypeError("QMIX env_kwargs must be a dictionary")
    try:
        result["env_kwargs"] = resolved_env_kwargs(result["env"], result.get("env_kwargs"))
    except KeyError:
        # 自定义注册环境可以没有公共评估协议；训练仅依赖环境接口及显式参数。
        result["env_kwargs"] = result.get("env_kwargs", {})
    if tag_self_play and algorithm == "qmix":
        settings = result["env_kwargs"]
        if (settings["num_adversaries"], settings["num_good"], settings["num_obstacles"]) != (
            3,
            1,
            2,
        ):
            raise ValueError("QMIX Tag requires three predators, one prey and two obstacles")
    for key in (
        "total_steps",
        "hidden_size",
        "mixing_size",
        "hypernet_size",
        "replay_capacity",
        "batch_size",
        "learning_starts_episodes",
        "updates_per_episode",
        "target_update_interval",
        "epsilon_anneal_steps",
    ):
        if (
            isinstance(result.get(key), bool)
            or not isinstance(result.get(key), int)
            or result[key] < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
    for key in (
        "seed",
        "checkpoint_interval",
        "positive_replay_capacity",
        "positive_replay_samples",
    ):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    positive_capacity = result["positive_replay_capacity"]
    positive_samples = result["positive_replay_samples"]
    if bool(positive_capacity) != bool(positive_samples):
        raise ValueError("Set both positive replay settings, or leave both at zero")
    if positive_samples > positive_capacity or positive_samples >= result["batch_size"]:
        raise ValueError(
            "positive_replay_samples must fit the archive and leave room for uniform samples"
        )
    if positive_samples and result["env"] != "lbf":
        raise ValueError("Positive replay is only supported in LBF")
    if max(result["batch_size"], result["learning_starts_episodes"]) > result["replay_capacity"]:
        raise ValueError("Replay capacity must accommodate batch_size and learning_starts_episodes")
    tag_weight = result.get("tag_progress_weight", 0.0)
    if type(tag_weight) not in (float, int) or not math.isfinite(tag_weight) or tag_weight < 0:
        raise ValueError("tag_progress_weight must be finite and nonnegative")
    tag_boundary = result.get("tag_prey_boundary_guard", False)
    if type(tag_boundary) is not bool:
        raise ValueError("tag_prey_boundary_guard must be a boolean")
    tag_rule_probability = result.get("tag_rule_predator_probability", 0.0)
    if type(tag_rule_probability) not in (float, int) or not 0 <= tag_rule_probability < 1:
        raise ValueError("tag_rule_predator_probability must be in [0, 1)")
    if train_team != "all" and tag_rule_probability:
        raise ValueError("Tag opponent mixing applies only when both teams train")
    if (tag_weight or tag_boundary or tag_rule_probability) and (
        not tag_self_play or algorithm == "qmix"
    ):
        raise ValueError("Tag shaping, guards and rule mixing require QTRAN or QPLEX Tag self-play")
    guard_mode = result.get("tag_prey_guard_mode", "inward")
    if guard_mode not in ("inward", "predictive") or (guard_mode != "inward" and not tag_boundary):
        raise ValueError("Predictive Tag masking requires tag_prey_boundary_guard")
    coach_keys = ("tag_prey_safety_weight", "tag_prey_coach_weight", "tag_predator_coach_weight")
    for key in coach_keys:
        value = result.get(key, 0.0)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
        if value and (not tag_self_play or algorithm == "qmix"):
            raise ValueError(f"{key} requires QTRAN or QPLEX Tag self-play")
    coach_symmetry = result.get("tag_coach_symmetry", False)
    if type(coach_symmetry) is not bool or (
        coach_symmetry and (not tag_self_play or algorithm == "qmix")
    ):
        raise ValueError("Tag coach symmetry requires Tag self-play")
    for key, minimum in (("tag_prey_demo_every", 0), ("tag_coach_updates", 1)):
        value = result.get(key, minimum)
        if (
            type(value) is not int
            or value < minimum
            or (value != minimum and (not tag_self_play or algorithm == "qmix"))
        ):
            raise ValueError(f"Invalid {key}")
    if train_team == "predators":
        for key in (
            "tag_prey_boundary_guard",
            "tag_prey_guard_mode",
            "tag_prey_safety_weight",
            "tag_prey_coach_weight",
            "tag_prey_demo_every",
        ):
            result.pop(key, None)
    elif train_team == "prey":
        result.pop("tag_predator_coach_weight", None)
    if (result.get("tag_prey_coach_weight") or result.get("tag_prey_demo_every")) and (
        result["env_kwargs"].get("num_good", 1) != 1
    ):
        raise ValueError("The Tag evasion coach requires exactly one prey")
    progress_weight = result.get("task_progress_weight", 0.0)
    if (
        type(progress_weight) not in (float, int)
        or not math.isfinite(progress_weight)
        or progress_weight < 0
    ):
        raise ValueError("task_progress_weight must be finite and nonnegative")
    if progress_weight and (
        result["env"] not in {"spread", "rware"} or algorithm not in {"qtran", "qplex"}
    ):
        raise ValueError("task_progress_weight supports QTRAN and QPLEX in Spread or RWARE")
    demo_interval = result.get("task_demo_every", 0)
    demo_weight = result.get("task_demo_weight", 0.0)
    demo_updates = result.get("task_demo_updates", 1)
    if type(demo_updates) is not int or demo_updates < 1:
        raise ValueError("task_demo_updates must be a positive integer")
    if type(demo_interval) is not int or demo_interval < 0:
        raise ValueError("task_demo_every must be a nonnegative integer")
    if type(demo_weight) not in (float, int) or not math.isfinite(demo_weight) or demo_weight < 0:
        raise ValueError("task_demo_weight must be finite and nonnegative")
    if demo_weight and not demo_interval:
        raise ValueError("task_demo_weight requires task demonstrations")
    if demo_interval and (
        result["env"] not in {"spread", "rware"} or algorithm not in {"qtran", "qplex"}
    ):
        raise ValueError("Task demonstrations support QTRAN and QPLEX in Spread or RWARE")
    rware_mask = result.get("rware_task_mask", False)
    rware_correction = result.get("rware_correction_every", 0)
    noop_weight = result.get("rware_demo_noop_weight", 1.0)
    if type(rware_mask) is not bool or type(rware_correction) is not int or rware_correction < 0:
        raise ValueError("Invalid RWARE task mask or correction interval")
    if type(noop_weight) not in (int, float) or not 0 < noop_weight <= 1:
        raise ValueError("rware_demo_noop_weight must be in (0, 1]")
    rware_navigation = result.get("rware_navigation_features", False)
    if type(rware_navigation) is not bool:
        raise ValueError("rware_navigation_features must be boolean")
    if (rware_mask or rware_correction or noop_weight != 1 or rware_navigation) and (
        result["env"] != "rware" or algorithm not in {"qtran", "qplex"}
    ):
        raise ValueError("RWARE task options require QTRAN or QPLEX in RWARE")
    if (rware_correction or noop_weight != 1) and not (demo_interval and demo_weight):
        raise ValueError("RWARE corrections and weighting require task demonstration supervision")
    goal_input = result.get("spread_goal_input", False)
    corrective_demo = result.get("spread_corrective_demo", False)
    if type(goal_input) is not bool or type(corrective_demo) is not bool:
        raise ValueError("Spread goal and corrective demonstration options must be boolean")
    if goal_input and (algorithm not in {"qtran", "qplex"} or result["env"] != "spread"):
        raise ValueError("Spread goal input requires QTRAN or QPLEX in Spread")
    coordination = result.get("spread_coordination_features", False)
    coverage_bonus = result.get("spread_coverage_bonus", 0.0)
    if type(coordination) is not bool:
        raise ValueError("spread_coordination_features must be boolean")
    if (
        type(coverage_bonus) not in (float, int)
        or not math.isfinite(coverage_bonus)
        or coverage_bonus < 0
    ):
        raise ValueError("spread_coverage_bonus must be finite and nonnegative")
    landmark_control = result["env"] == "spread" and result["env_kwargs"].get("landmark_control")
    diversity_bonus = result.get("spread_goal_diversity_bonus", 0.0)
    if (
        type(diversity_bonus) not in (float, int)
        or not math.isfinite(diversity_bonus)
        or diversity_bonus < 0
    ):
        raise ValueError("spread_goal_diversity_bonus must be finite and nonnegative")
    if diversity_bonus and not landmark_control:
        raise ValueError("Spread goal diversity requires landmark control")
    counterfactual = result.get("spread_counterfactual_weight", 0.0)
    if (
        type(counterfactual) not in (float, int)
        or not math.isfinite(counterfactual)
        or counterfactual < 0
    ):
        raise ValueError("spread_counterfactual_weight must be finite and nonnegative")
    if counterfactual and not landmark_control:
        raise ValueError("Spread counterfactual goal loss requires landmark control")
    exploration_hold = result.get("spread_exploration_hold", 0)
    if (
        type(exploration_hold) is not int
        or exploration_hold < 0
        or (exploration_hold and not landmark_control)
    ):
        raise ValueError(
            "Spread exploration hold requires landmark control and a nonnegative step count"
        )
    shared_scores = result.get("spread_shared_landmark_scores", False)
    if type(shared_scores) is not bool:
        raise ValueError("spread_shared_landmark_scores must be boolean")
    if shared_scores and (not landmark_control or coordination or result["use_rnn"]):
        raise ValueError("Shared landmark scores require feedforward landmark control")
    if coordination or coverage_bonus or landmark_control:
        if algorithm not in {"qtran", "qplex"} or result["env"] != "spread":
            raise ValueError("Spread coverage options require QTRAN or QPLEX in Spread")
        if goal_input or demo_interval or progress_weight:
            raise ValueError("Unassigned Spread options cannot use assignment or demonstrations")
    if (goal_input or coordination) and any(
        result["env_kwargs"].get(key) is not None
        for key in (
            "radius",
            "num_agent_neighbors",
            "num_landmark_neighbors",
        )
    ):
        raise ValueError("Spread goal input requires full visibility")
    if corrective_demo and not (goal_input and demo_interval and demo_weight):
        raise ValueError(
            "Spread corrective demonstrations require goal input and weighted demonstrations"
        )
    for key in ("lr", "max_grad_norm", "optimizer_eps"):
        if isinstance(result[key], bool) or not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("gamma", "epsilon_start", "epsilon_finish", "evaluation_epsilon", "rmsprop_alpha"):
        if (
            isinstance(result[key], bool)
            or not math.isfinite(result[key])
            or not 0 <= result[key] <= 1
        ):
            raise ValueError(f"{key} must lie in [0, 1]")
    if result["rmsprop_alpha"] == 1 or result["epsilon_finish"] > result["epsilon_start"]:
        raise ValueError("Require rmsprop_alpha < 1 and epsilon_finish <= epsilon_start")
    for key in (
        "use_rnn",
        "use_last_action",
        "use_agent_id",
        "double_q",
        "mask_unavailable_actions",
    ):
        if not isinstance(result[key], bool):
            raise TypeError(f"{key} must be a boolean")
    if result["mask_unavailable_actions"] and result["env"] != "lbf":
        raise ValueError("mask_unavailable_actions is currently available only for LBF")
    if result["reward_aggregation"] not in {"mean", "sum", "shared"}:
        raise ValueError("reward_aggregation must be mean, sum or shared")
    if algorithm == "qplex":
        if type(result["attention_heads"]) is not int or result["attention_heads"] < 1:
            raise ValueError("attention_heads must be a positive integer")
        result.setdefault("gradient_mode", "dueling")
        if result["gradient_mode"] not in ("dueling", "dmaq"):
            raise ValueError("gradient_mode must be dueling or dmaq")
        demo_every = result.setdefault("lbf_demo_every", 0)
        imitation_weight = result.setdefault("successful_action_loss_weight", 0.0)
        if type(demo_every) is not int or demo_every < 0:
            raise ValueError("lbf_demo_every must be a nonnegative integer")
        if (
            type(imitation_weight) not in (float, int)
            or not math.isfinite(imitation_weight)
            or imitation_weight < 0
        ):
            raise ValueError("successful_action_loss_weight must be finite and nonnegative")
        if (demo_every or imitation_weight) and (
            result["env"] != "lbf" or not result["mask_unavailable_actions"]
        ):
            raise ValueError("QPLEX demonstrations and action supervision require masked LBF")
        if demo_every and result["env_kwargs"].get("id") != "Foraging-8x8-2p-1f-coop-v3":
            raise ValueError(
                "QPLEX demonstrations require the default two-player, one-food LBF task"
            )
    if algorithm == "qtran":
        for key in ("opt_loss_weight", "nopt_loss_weight"):
            value = result[key]
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{key} must be finite and nonnegative")
    json.dumps(result, allow_nan=False)
    return result


def aggregate_reward(rewards, agents, mode):
    """仅构造 learner 的团队奖励，episodes.csv 仍记录原始个体回报。"""
    if set(rewards) != set(agents):
        raise ValueError("Team Q rewards must cover the fixed team")
    values = np.asarray([rewards[agent] for agent in agents], dtype=np.float64)
    if values.shape != (len(agents),) or not np.isfinite(values).all():
        raise ValueError("Team Q learning requires finite scalar rewards")
    if mode == "mean":
        return float(values.mean())
    if mode == "sum":
        return float(values.sum())
    if mode == "shared":
        if not np.allclose(values, values[0], rtol=1e-6, atol=1e-6):
            raise ValueError("shared reward mode requires identical rewards for all agents")
        return float(values[0])
    raise ValueError("Unknown team reward aggregation")


def epsilon_at(steps, config):
    fraction = min(steps / config["epsilon_anneal_steps"], 1.0)
    return config["epsilon_start"] + fraction * (config["epsilon_finish"] - config["epsilon_start"])


def training_contract(config, implementation="qmix_local_q_v1"):
    contract = {
        "algorithm": config["algorithm"],
        "implementation": implementation,
        "reward_aggregation": config["reward_aggregation"],
        "reward_scope": "one_cooperative_team",
        "execution": "own_observation_own_previous_action_static_agent_id",
        "central_state": "mixer_during_training_only",
        "target_update_unit": "learner_updates",
        "replay_unit": "episodes",
        "mask_unavailable_actions": config.get("mask_unavailable_actions", False),
        "replay_capacity": config["replay_capacity"],
        "positive_replay_capacity": config.get("positive_replay_capacity", 0),
        "positive_replay_samples": config.get("positive_replay_samples", 0),
        "use_rnn": config["use_rnn"],
        "resume_supported": False,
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
            contract[key] = config[key]
    if config["algorithm"] == "qplex":
        contract["gradient_mode"] = config.get("gradient_mode", "dueling")
        contract["lbf_demo_every"] = config.get("lbf_demo_every", 0)
        contract["successful_action_loss_weight"] = config.get("successful_action_loss_weight", 0.0)
    return contract


def save_checkpoint(path, learner, config, spec, steps, implementation="qmix_local_q_v1"):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "format": f"teamwork.{config['algorithm']}.v1",
            "config": config,
            "steps": steps,
            "updates": learner.updates,
            "spec": asdict(spec),
            "controller": learner.controller.state_dict(),
            "mixer": learner.mixer.state_dict(),
            "training_contract": training_contract(config, implementation),
            "resume_supported": False,
        },
        temporary,
    )
    temporary.replace(path)


def environment_state(env, spec):
    values = state(env).copy()
    if values.shape != (spec.state_size,) or not np.isfinite(values).all():
        raise ValueError("Team Q learning requires a finite fixed-size centralized state")
    return values


def train(
    config,
    out,
    *,
    algorithm="qmix",
    learner_factory=QMIXLearner,
    algorithm_defaults=None,
    implementation="qmix_local_q_v1",
):
    config = resolve_config(config, algorithm=algorithm, algorithm_defaults=algorithm_defaults)
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"Run directory already exists: {out}")
    device = resolve_device(config["device"])
    random.seed(config["seed"])
    np.random.seed(config["seed"] % (2**32))
    torch.manual_seed(config["seed"])
    torch.set_num_threads(1)
    env = make_env(config["env"], **config["env_kwargs"])
    try:
        observations, _ = env.reset(seed=config["seed"])
        if config.get("tag_self_play"):
            from ..value_decomposition.tag import train_tag

            out.mkdir(parents=True, exist_ok=False)
            (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
            if algorithm == "qmix":
                implementation = "qmix_tag_self_play_v1"
            return train_tag(
                env, observations, out, config, learner_factory, device, implementation
            )
        roles = set(env.policy_metadata.get("roles", {}).values())
        if len(roles) > 1:
            raise ValueError(
                "Team Q learning cannot combine opposing roles in one cooperative team"
            )
        spec = env.describe()
        if config.get("rware_navigation_features"):
            config["rware_navigation_layout"] = env.navigation_layout()
        learner = learner_factory(spec, config, device)
        pack_observations(observations, spec)
        environment_state(env, spec)
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (out / "training_contract.json").write_text(
            json.dumps(training_contract(config, implementation), indent=2), encoding="utf-8"
        )
        return collect_and_train(
            env, observations, learner, spec, config, out, device, implementation
        )
    finally:
        env.close()


def collect_and_train(
    env,
    observations,
    learner,
    spec,
    config,
    out,
    device,
    implementation="qmix_local_q_v1",
):
    coverage_bonus = config.get("spread_coverage_bonus", 0.0)
    diversity_bonus = config.get("spread_goal_diversity_bonus", 0.0)
    exploration_hold = config.get("spread_exploration_hold", 0)
    if coverage_bonus:
        from ..value_decomposition.spread.coverage import coverage_reward

    weight = config.get("task_progress_weight", 0.0)
    potential_fn = None
    if weight:
        from ..value_decomposition.progress import POTENTIALS

        potential_fn = POTENTIALS[config["env"]]
    teacher_every = config.get("task_demo_every", 0)
    teacher_factory = None
    if teacher_every:
        from ..value_decomposition.teachers import TEACHERS

        teacher_factory = TEACHERS[config["env"]]
    teacher_weight = config.get("task_demo_weight", 0.0)
    teacher_updates = config.get("task_demo_updates", 1)
    corrective_demo = config.get("spread_corrective_demo", False)
    rware_correction = config.get("rware_correction_every", 0)
    if rware_correction:
        from ..value_decomposition.rware.correction import WarehouseCorrection

    noop_weight = config.get("rware_demo_noop_weight", 1.0)
    action_availability = value_decomposition_availability(config, env, spec)
    replay = EpisodeReplay(
        spec,
        config["replay_capacity"],
        config["seed"] + 1,
        use_action_availability=action_availability is not None,
        positive_replay_capacity=config.get("positive_replay_capacity", 0),
        positive_replay_samples=config.get("positive_replay_samples", 0),
    )
    demo_every = config.get("lbf_demo_every", 0) if config["algorithm"] == "qplex" else 0
    if demo_every:
        from ..qplex.lbf.teacher import demo_actions

    rng = np.random.default_rng(config["seed"])
    policy = QMIXPolicy(learner.controller, config["evaluation_epsilon"])
    for index, agent in enumerate(spec.agents):
        env.action_space(agent).seed(config["seed"] + index)
    steps = episodes = 0
    updates_fields = [
        "update",
        "steps",
        "episodes",
        "epsilon",
        "replay_episodes",
        "loss",
        "grad_norm",
        "td_error_abs",
        "q_total_mean",
        "target_mean",
        "valid_transitions",
        *learner.extra_metrics,
    ]
    if teacher_factory:
        updates_fields.extend(("teacher_episode", "teacher_loss"))
    if replay.positive_replay_samples:
        updates_fields.extend(("positive_replay_episodes", "positive_sampled_episodes"))
    with (
        (out / "episodes.csv").open("w", encoding="utf-8", newline="") as episode_file,
        (out / "updates.csv").open("w", encoding="utf-8", newline="") as update_file,
    ):
        episode_writer = csv.DictWriter(episode_file, fieldnames=["episode", "steps", *spec.agents])
        update_writer = csv.DictWriter(update_file, fieldnames=updates_fields)
        episode_writer.writeheader()
        update_writer.writeheader()
        while steps < config["total_steps"]:
            policy.reset()
            demonstration = demo_actions(env) if demo_every and episodes % demo_every == 0 else None
            packed = policy.pack(observations)
            teacher = correction = None
            if teacher_factory and episodes % teacher_every == 0:
                teacher = (
                    teacher_factory(env, targets=policy.spread_goals.targets)
                    if policy.spread_goals is not None
                    else teacher_factory(env)
                )
            elif corrective_demo:
                correction = teacher_factory(env, targets=policy.spread_goals.targets)
            elif rware_correction:
                correction = WarehouseCorrection(env)
            labels = [] if correction is not None else None
            trajectory = {
                "observations": [packed],
                "states": [environment_state(env, spec)],
                "actions": [],
                "rewards": [],
                "terminated": [],
                "truncated": [],
            }
            available_actions = None
            if action_availability is not None:
                available_actions = action_availability()
                trajectory["available_actions"] = [available_actions]
            returns = dict.fromkeys(spec.agents, 0.0)
            potential = potential_fn(env) if potential_fn is not None else None
            exploratory_actions = None
            while steps < config["total_steps"]:
                epsilon = epsilon_at(steps, config)
                if teacher is not None:
                    actions = teacher.act(observations)
                elif demonstration is None:
                    if exploration_hold and len(trajectory["actions"]) % exploration_hold == 0:
                        # Independent random targets persist briefly so exploration reaches them.
                        exploratory_actions = rng.integers(
                            spec.action_counts[0], size=len(spec.agents)
                        )
                    actions = policy.sample_actions(
                        observations,
                        epsilon,
                        rng,
                        available_actions=available_actions,
                        exploratory_actions=exploratory_actions,
                    )
                else:
                    actions = next(demonstration, None)
                    if actions is None:
                        raise ValueError(
                            "LBF demonstration ended before the environment terminated"
                        )
                if correction is not None:
                    if rware_correction and len(labels) % rware_correction:
                        labels.append([-100] * len(spec.agents))
                    else:
                        coach_actions = correction.act(observations)
                        labels.append([coach_actions[agent] for agent in spec.agents])
                next_obs, rewards, terminated, truncated, _ = env.step(actions)
                if set(terminated) != set(spec.agents) or set(truncated) != set(spec.agents):
                    raise ValueError(
                        "Team Q learning requires fixed-population termination dictionaries"
                    )
                if len(set(terminated.values())) != 1 or len(set(truncated.values())) != 1:
                    raise ValueError(
                        "Team Q learning currently requires synchronous team episode endings"
                    )
                terminal, time_limit = all(terminated.values()), all(truncated.values())
                ended = terminal or time_limit
                if not ended and set(env.agents) != set(spec.agents):
                    raise ValueError("Team Q learning agent population changed during collection")
                if terminal:
                    # 真终止后无需 bootstrap，可以使用占位末状态；截断必须保留真实末状态。
                    next_packed = np.zeros_like(trajectory["observations"][0])
                    next_state = np.zeros(spec.state_size, np.float32)
                else:
                    next_packed = policy.pack(next_obs)
                    next_state = environment_state(env, spec)
                team_reward = aggregate_reward(rewards, spec.agents, config["reward_aggregation"])
                if coverage_bonus:
                    team_reward += coverage_bonus * coverage_reward(env)
                if diversity_bonus:
                    team_reward += diversity_bonus * len(set(actions.values())) / len(spec.agents)
                if potential_fn is not None:
                    following = 0.0 if terminal else potential_fn(env)
                    team_reward += weight * (config["gamma"] * following - potential)
                    potential = following
                steps += 1
                cutoff = steps == config["total_steps"]
                trajectory["observations"].append(next_packed)
                trajectory["states"].append(next_state)
                if action_availability is not None:
                    available_actions = action_availability()
                    trajectory["available_actions"].append(available_actions)
                trajectory["actions"].append([actions[agent] for agent in spec.agents])
                trajectory["rewards"].append(team_reward)
                trajectory["terminated"].append(float(terminal))
                trajectory["truncated"].append(float(time_limit or (cutoff and not terminal)))
                for agent in spec.agents:
                    returns[agent] += float(rewards[agent])
                observations = next_obs
                if ended or cutoff:
                    replay.add({key: np.asarray(values) for key, values in trajectory.items()})
                    teacher_loss = None
                    if (teacher is not None or correction is not None) and teacher_weight:
                        for _ in range(teacher_updates):
                            teacher_loss = learner.imitate_episode(
                                trajectory,
                                device,
                                teacher_weight,
                                teacher_actions=labels,
                                noop_weight=noop_weight,
                            )
                    if ended:
                        episodes += 1
                        episode_writer.writerow({"episode": episodes, "steps": steps, **returns})
                        episode_file.flush()
                    if len(replay) >= max(config["batch_size"], config["learning_starts_episodes"]):
                        for _ in range(config["updates_per_episode"]):
                            batch = replay.sample(config["batch_size"], device)
                            metrics = learner.train_batch(batch)
                            if teacher_factory:
                                metrics.update(
                                    teacher_episode=teacher is not None, teacher_loss=teacher_loss
                                )
                            if replay.positive_replay_samples:
                                metrics["positive_replay_episodes"] = len(replay.positive_episodes)
                                positive = (batch["rewards"] > 0).any(dim=1)
                                completed = batch["terminated"].bool().any(dim=1)
                                metrics["positive_sampled_episodes"] = int(
                                    (positive & completed).sum()
                                )
                            update_writer.writerow(
                                {
                                    "update": learner.updates,
                                    "steps": steps,
                                    "episodes": episodes,
                                    "epsilon": epsilon,
                                    "replay_episodes": len(replay),
                                    **metrics,
                                }
                            )
                            update_file.flush()
                if config["checkpoint_interval"] and steps % config["checkpoint_interval"] == 0:
                    save_checkpoint(
                        out / "checkpoints" / f"step_{steps:09d}.pt",
                        learner,
                        config,
                        spec,
                        steps,
                        implementation,
                    )
                if ended or cutoff:
                    print(
                        f"steps={steps} episodes={episodes} updates={learner.updates} "
                        f"replay={len(replay)} epsilon={epsilon:.4f}",
                        flush=True,
                    )
                    if not cutoff:
                        observations, _ = env.reset(seed=config["seed"] + episodes)
                    break
    checkpoint = out / "model.pt"
    save_checkpoint(checkpoint, learner, config, spec, steps, implementation)
    return checkpoint

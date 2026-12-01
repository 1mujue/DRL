"""QMIX 独立训练循环；公共 runner 仍负责默认场景参数与 training.json。

合作环境使用一个团队；Tag 的追捕方和逃避方使用独立网络、同阵营奖励和回放。
回放保存回合前缀和真实截断末状态，GRU 从回合起点展开。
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
from .algorithm import (
    COOPERATIVE_FORMAT,
    TAG_FORMAT,
    TAG_TEAM_SIZES,
    QMIXPolicy,
    resolve_device,
    select_observations,
    subset_spec,
)
from .learner import QMIXLearner
from .networks import pack_observations
from .replay import EpisodeReplay

DEFAULTS = {
    "algorithm": "qmix", "seed": 0,
    "device": "cpu", "gamma": 0.99, "lr": 0.0005,
    "hidden_size": 64, "mixing_size": 32, "hypernet_size": 64,
    "use_rnn": True, "use_last_action": True, "use_agent_id": True,
    "double_q": True, "replay_capacity": 256, "batch_size": 16,
    "learning_starts_episodes": 16, "updates_per_episode": 1,
    "target_update_interval": 200, "max_grad_norm": 10.0,
    "rmsprop_alpha": 0.99, "optimizer_eps": 0.00001,
    "epsilon_start": 1.0, "epsilon_finish": 0.05, "epsilon_anneal_steps": 50000,
    "evaluation_epsilon": 0.05, "reward_aggregation": "mean", "checkpoint_interval": 10000,
    "tag_self_play": False,
}


def resolve_config(config):
    if not isinstance(config, dict):
        raise TypeError("QMIX config must be a dictionary")
    # 在创建环境或输出前检查序列化，深拷贝避免接口调用改变调用方配置。
    json.dumps(config, allow_nan=False)
    result = {**DEFAULTS, **deepcopy(config)}
    if result.get("algorithm") != "qmix":
        raise ValueError("QMIX configuration requires algorithm='qmix'")
    if not isinstance(result.get("env"), str) or not result["env"]:
        raise ValueError("QMIX config requires an environment name")
    if not isinstance(result["tag_self_play"], bool):
        raise TypeError("tag_self_play must be a boolean")
    if result["env"] == "tag" and not result["tag_self_play"]:
        raise ValueError("QMIX requires one cooperative team unless Tag uses tag_self_play=True")
    if result["tag_self_play"] and result["env"] != "tag":
        raise ValueError("tag_self_play is only supported in Tag")
    if "env_kwargs" in result and not isinstance(result["env_kwargs"], dict):
        raise TypeError("QMIX env_kwargs must be a dictionary")
    try:
        result["env_kwargs"] = resolved_env_kwargs(result["env"], result.get("env_kwargs"))
    except KeyError:
        # 自定义注册环境可以没有公共评估协议；训练仅依赖环境接口及显式参数。
        result["env_kwargs"] = result.get("env_kwargs", {})
    if result["tag_self_play"]:
        settings = result["env_kwargs"]
        if (settings["num_adversaries"], settings["num_good"], settings["num_obstacles"]) != (3, 1, 2):
            raise ValueError("QMIX Tag requires three predators, one prey and two obstacles")
    for key in (
        "total_steps", "hidden_size", "mixing_size", "hypernet_size", "replay_capacity",
        "batch_size", "learning_starts_episodes", "updates_per_episode",
        "target_update_interval", "epsilon_anneal_steps",
    ):
        if (
            isinstance(result.get(key), bool) or not isinstance(result.get(key), int)
            or result[key] < 1
        ):
            raise ValueError(f"{key} must be a positive integer")
    for key in ("seed", "checkpoint_interval"):
        if isinstance(result[key], bool) or not isinstance(result[key], int) or result[key] < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
    if max(result["batch_size"], result["learning_starts_episodes"]) > result["replay_capacity"]:
        raise ValueError("Replay capacity must accommodate batch_size and learning_starts_episodes")
    for key in ("lr", "max_grad_norm", "optimizer_eps"):
        if isinstance(result[key], bool) or not math.isfinite(result[key]) or result[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    for key in ("gamma", "epsilon_start", "epsilon_finish", "evaluation_epsilon", "rmsprop_alpha"):
        if isinstance(result[key], bool) or not math.isfinite(result[key]) or not 0 <= result[key] <= 1:
            raise ValueError(f"{key} must lie in [0, 1]")
    if result["rmsprop_alpha"] == 1 or result["epsilon_finish"] > result["epsilon_start"]:
        raise ValueError("Require rmsprop_alpha < 1 and epsilon_finish <= epsilon_start")
    for key in ("use_rnn", "use_last_action", "use_agent_id", "double_q"):
        if not isinstance(result[key], bool):
            raise TypeError(f"{key} must be a boolean")
    if result["reward_aggregation"] not in {"mean", "sum", "shared"}:
        raise ValueError("reward_aggregation must be mean, sum or shared")
    json.dumps(result, allow_nan=False)
    return result


def aggregate_reward(rewards, agents, mode):
    """仅构造 learner 的团队奖励，episodes.csv 仍记录原始个体回报。"""
    if set(rewards) != set(agents):
        raise ValueError("QMIX rewards must cover the fixed team")
    values = np.asarray([rewards[agent] for agent in agents], dtype=np.float64)
    if values.shape != (len(agents),) or not np.isfinite(values).all():
        raise ValueError("QMIX requires finite scalar rewards")
    if mode == "mean":
        return float(values.mean())
    if mode == "sum":
        return float(values.sum())
    if mode == "shared":
        if not np.allclose(values, values[0], rtol=1e-6, atol=1e-6):
            raise ValueError("shared reward mode requires identical rewards for all agents")
        return float(values[0])
    raise ValueError("Unknown QMIX reward aggregation")


def epsilon_at(steps, config):
    fraction = min(steps / config["epsilon_anneal_steps"], 1.0)
    return config["epsilon_start"] + fraction * (config["epsilon_finish"] - config["epsilon_start"])


def training_contract(config):
    tag = config["tag_self_play"]
    return {
        "algorithm": "qmix", "implementation": "qmix_tag_self_play_v1" if tag else "qmix_local_q_v1",
        "reward_aggregation": config["reward_aggregation"],
        "reward_scope": "separate_tag_teams" if tag else "one_cooperative_team",
        "execution": "own_observation_own_previous_action_static_agent_id",
        "central_state": "mixer_during_training_only",
        "target_update_unit": "learner_updates", "replay_unit": "episodes",
        "use_rnn": config["use_rnn"], "resume_supported": False,
    }


def save_checkpoint(path, teams, config, spec, steps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    data = {
        "config": config, "steps": steps, "spec": asdict(spec),
        "training_contract": training_contract(config), "resume_supported": False,
    }
    if config["tag_self_play"]:
        data["format"] = TAG_FORMAT
        data["teams"] = {name: team.checkpoint() for name, team in teams.items()}
        data["updates"] = sum(team.learner.updates for team in teams.values())
    else:
        data.update(teams["cooperative"].checkpoint(), format=COOPERATIVE_FORMAT)
    torch.save(data, temporary)
    temporary.replace(path)


def environment_state(env, spec):
    values = state(env).copy()
    if values.shape != (spec.state_size,) or not np.isfinite(values).all():
        raise ValueError("QMIX requires a finite fixed-size centralized state")
    return values


def split_teams(spec, roles, tag_self_play):
    if not tag_self_play:
        if len(set(roles.values())) > 1:
            raise ValueError("QMIX cannot combine opposing roles in one cooperative team")
        return {"cooperative": spec}
    if set(roles) != set(spec.agents):
        raise ValueError("QMIX Tag requires a known role for every agent")
    teams = {
        "predators": tuple(agent for agent in spec.agents if roles[agent]),
        "prey": tuple(agent for agent in spec.agents if not roles[agent]),
    }
    if {name: len(agents) for name, agents in teams.items()} != TAG_TEAM_SIZES:
        raise ValueError("QMIX Tag requires three predators and one prey")
    return {name: subset_spec(spec, agents) for name, agents in teams.items()}


class _TrainingTeam:
    """A single learning objective, replay buffer, and local execution policy."""

    def __init__(self, spec, config, device, seed):
        self.spec = spec
        self.learner = QMIXLearner(spec, config, device)
        self.replay = EpisodeReplay(spec, config["replay_capacity"], seed + 1)
        self.policy = QMIXPolicy(self.learner.controller, config["evaluation_epsilon"])
        self.rng = np.random.default_rng(seed)

    def start_episode(self, observations, global_state):
        self.policy.reset()
        self.trajectory = {
            "observations": [pack_observations(select_observations(observations, self.spec), self.spec)],
            "states": [global_state], "actions": [], "rewards": [], "terminated": [], "truncated": [],
        }

    def act(self, observations, epsilon):
        local = select_observations(observations, self.spec)
        return self.policy.sample_actions(local, epsilon, self.rng)

    def record(self, observations, global_state, actions, reward, terminal, truncated):
        trajectory = self.trajectory
        if terminal:
            packed = np.zeros_like(trajectory["observations"][0])
        else:
            packed = pack_observations(select_observations(observations, self.spec), self.spec)
        trajectory["observations"].append(packed)
        trajectory["states"].append(global_state)
        trajectory["actions"].append([actions[agent] for agent in self.spec.agents])
        trajectory["rewards"].append(reward)
        trajectory["terminated"].append(float(terminal))
        trajectory["truncated"].append(float(truncated))

    def checkpoint(self):
        return {
            "spec": asdict(self.spec), "updates": self.learner.updates,
            "controller": self.learner.controller.state_dict(),
            "mixer": self.learner.mixer.state_dict(),
        }


def train(config, out):
    config = resolve_config(config)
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
        spec = env.describe()
        roles = env.policy_metadata.get("roles", {})
        team_specs = split_teams(spec, roles, config["tag_self_play"])
        teams = {
            name: _TrainingTeam(team_spec, config, device, config["seed"] + 2 * index)
            for index, (name, team_spec) in enumerate(team_specs.items())
        }
        pack_observations(observations, spec)
        environment_state(env, spec)
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        (out / "training_contract.json").write_text(
            json.dumps(training_contract(config), indent=2), encoding="utf-8"
        )
        return collect_and_train(env, observations, teams, spec, config, out, device)
    finally:
        env.close()


def collect_and_train(env, observations, teams, spec, config, out, device):
    tag = config["tag_self_play"]
    agents = set(spec.agents)
    warmup = max(config["batch_size"], config["learning_starts_episodes"])
    for index, agent in enumerate(spec.agents):
        env.action_space(agent).seed(config["seed"] + index)
    steps = episodes = 0
    updates_fields = [
        "update", "steps", "episodes", "epsilon", "replay_episodes", "loss", "grad_norm",
        "td_error_abs", "q_total_mean", "target_mean", "valid_transitions",
    ]
    if tag:
        updates_fields.insert(0, "team")
    with (
        (out / "episodes.csv").open("w", encoding="utf-8", newline="") as episode_file,
        (out / "updates.csv").open("w", encoding="utf-8", newline="") as update_file,
    ):
        episode_writer = csv.DictWriter(episode_file, fieldnames=["episode", "steps", *spec.agents])
        update_writer = csv.DictWriter(update_file, fieldnames=updates_fields)
        episode_writer.writeheader()
        update_writer.writeheader()
        while steps < config["total_steps"]:
            global_state = environment_state(env, spec)
            for team in teams.values():
                team.start_episode(observations, global_state)
            returns = dict.fromkeys(spec.agents, 0.0)
            while steps < config["total_steps"]:
                epsilon = epsilon_at(steps, config)
                actions = {}
                for team in teams.values():
                    actions.update(team.act(observations, epsilon))
                next_obs, rewards, terminated, truncated, _ = env.step(actions)
                if set(terminated) != agents or set(truncated) != agents:
                    raise ValueError("QMIX requires fixed-population termination dictionaries")
                if len(set(terminated.values())) != 1 or len(set(truncated.values())) != 1:
                    raise ValueError("QMIX currently requires synchronous team episode endings")
                terminal, time_limit = all(terminated.values()), all(truncated.values())
                ended = terminal or time_limit
                if not ended and set(env.agents) != agents:
                    raise ValueError("QMIX agent population changed during collection")
                if set(rewards) != agents or (not terminal and set(next_obs) != agents):
                    raise ValueError("QMIX observations and rewards must cover the fixed population")
                if terminal:
                    # 真终止后无需 bootstrap，可以使用占位末状态；截断必须保留真实末状态。
                    next_state = np.zeros(spec.state_size, np.float32)
                else:
                    next_state = environment_state(env, spec)
                steps += 1
                cutoff = steps == config["total_steps"]
                for team in teams.values():
                    team_rewards = {agent: rewards[agent] for agent in team.spec.agents}
                    reward = aggregate_reward(team_rewards, team.spec.agents, config["reward_aggregation"])
                    team.record(
                        next_obs, next_state, actions, reward,
                        terminal, time_limit or (cutoff and not terminal),
                    )
                for agent in spec.agents:
                    returns[agent] += float(rewards[agent])
                observations = next_obs
                if ended or cutoff:
                    if ended:
                        episodes += 1
                        episode_writer.writerow({"episode": episodes, "steps": steps, **returns})
                        episode_file.flush()
                    for name, team in teams.items():
                        replay, learner = team.replay, team.learner
                        replay.add({key: np.asarray(values) for key, values in team.trajectory.items()})
                        if len(replay) < warmup:
                            continue
                        for _ in range(config["updates_per_episode"]):
                            metrics = learner.train_batch(replay.sample(config["batch_size"], device))
                            if tag:
                                metrics["team"] = name
                            update_writer.writerow({
                                "update": learner.updates, "steps": steps, "episodes": episodes,
                                "epsilon": epsilon, "replay_episodes": len(replay), **metrics,
                            })
                            update_file.flush()
                if config["checkpoint_interval"] and steps % config["checkpoint_interval"] == 0:
                    save_checkpoint(
                        out / "checkpoints" / f"step_{steps:09d}.pt", teams, config, spec, steps
                    )
                if ended or cutoff:
                    update_counts = {name: team.learner.updates for name, team in teams.items()}
                    updates = update_counts if tag else update_counts["cooperative"]
                    replay_size = len(next(iter(teams.values())).replay)
                    print(
                        f"steps={steps} episodes={episodes} updates={updates} "
                        f"replay={replay_size} epsilon={epsilon:.4f}", flush=True,
                    )
                    if not cutoff:
                        observations, _ = env.reset(seed=config["seed"] + episodes)
                    break
    checkpoint = out / "model.pt"
    save_checkpoint(checkpoint, teams, config, spec, steps)
    return checkpoint

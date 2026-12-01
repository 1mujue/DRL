"""Independent actors with local or centralized per-agent values.

Feedforward PPO baselines and configurable discrete IPPO optimizations
(role-grouped parameter sharing with agent IDs, observation/value running
normalization, orthogonal initialization, linear LR decay, self-imitation
learning on positive-return trajectories, and local-observation action masking).
"""

import csv
import hashlib
import json
import math
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box
from torch import nn
from torch.distributions import Categorical
from torch.nn import functional as F

from ...environments.base import state
from ...environments.registry import make_env
from ...evaluation.metrics import resolved_env_kwargs
from ...experiments.runner import seed_all, write_provenance
from ..action_mask import local_valid_action_mask
from ..mat_dec.model import TransformerCritic
from ..names import (
    CENTRALIZED_PPO,
    CENTRALIZED_PPO_CONTINUOUS,
    canonical_algorithm_name,
)
from ..robotics.pose_actor import LiftPoseActor
from ..training import training_agents, with_opponent_actions
from .continuous import SquashedNormal

HAPPO = "happo_continuous"
MAT_DEC = "mat_dec_continuous"
CONTINUOUS = frozenset({"ippo_continuous", CENTRALIZED_PPO_CONTINUOUS, HAPPO, MAT_DEC})
CENTRALIZED = frozenset({CENTRALIZED_PPO, CENTRALIZED_PPO_CONTINUOUS, HAPPO, MAT_DEC})

DEFAULTS = {
    "device": "cpu",
    "rollout_steps": 256,
    "batch_size": 64,
    "epochs": 4,
    "lr": 0.0003,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "entropy_coef": 0.01,
}

OPTIONAL_DEFAULTS = {
    "hidden_size": 64,
    "share_policy": False,
    "obs_norm": False,
    "value_norm": False,
    "orthogonal_init": False,
    "lr_decay": False,
    "local_action_mask": False,
    "sil_coef": 0.0,
    "sil_capacity": 4096,
    "sil_batch_size": 64,
    "sil_updates": 4,
    "intrinsic_reward_coef": 0.0,
    "huber_value_loss": False,
    "role_balanced_updates": False,
    "self_play_history_prob": 0.0,
}


def _init_linear(layer: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer


def mlp(n_in, n_out, hidden_size=64, *, orthogonal=False, out_gain=1.0):
    layers = [
        nn.Linear(n_in, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, hidden_size),
        nn.Tanh(),
        nn.Linear(hidden_size, n_out),
    ]
    if orthogonal:
        _init_linear(layers[0], math.sqrt(2.0))
        _init_linear(layers[2], math.sqrt(2.0))
        _init_linear(layers[4], out_gain)
    return nn.Sequential(*layers)


class RunningStats(nn.Module):
    def __init__(self, shape):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(1e-4, dtype=torch.float32))

    @torch.no_grad()
    def update(self, batch: torch.Tensor):
        batch = batch.detach().reshape(-1, *self.mean.shape).float()
        if batch.numel() == 0:
            return
        batch_mean = batch.mean(dim=0)
        batch_var = batch.var(dim=0, unbiased=False)
        batch_count = float(batch.shape[0])
        delta = batch_mean - self.mean
        total = self.count + batch_count
        self.mean.copy_(self.mean + delta * (batch_count / total))
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / total)
        self.var.copy_((m2 / total).clamp(min=1e-6))
        self.count.copy_(total)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return ((x - self.mean) / (self.var.sqrt() + 1e-8)).clamp(-10.0, 10.0)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * (self.var.sqrt() + 1e-8) + self.mean


class Agent(nn.Module):
    def __init__(
        self,
        observation_size,
        actions,
        value_size,
        *,
        hidden_size=64,
        orthogonal=False,
        id_vec=None,
        shared_core=None,
        obs_stats=None,
        val_stats=None,
        mask_env=None,
        mask_env_kwargs=None,
    ):
        super().__init__()
        id_dim = 0 if id_vec is None else len(id_vec)
        if shared_core is not None:
            self.actor, self.critic = shared_core
        else:
            self.actor = mlp(
                observation_size + id_dim,
                actions,
                hidden_size=hidden_size,
                orthogonal=orthogonal,
                out_gain=0.01,
            )
            self.critic = mlp(
                value_size + (id_dim if value_size == observation_size else 0),
                1,
                hidden_size=hidden_size,
                orthogonal=orthogonal,
                out_gain=1.0,
            )
        if id_vec is not None:
            self.register_buffer("id_vec", torch.as_tensor(id_vec, dtype=torch.float32))
        else:
            self.id_vec = None
        self.obs_stats = obs_stats
        self.val_stats = val_stats
        self.actions_n = actions
        self.local_value = value_size == observation_size
        self.mask_env = mask_env
        self.mask_env_kwargs = mask_env_kwargs

    def _encode_obs(self, observation: torch.Tensor) -> torch.Tensor:
        x = self.obs_stats.normalize(observation) if self.obs_stats is not None else observation
        if self.id_vec is not None:
            id_expanded = self.id_vec.expand(*x.shape[:-1], -1)
            x = torch.cat([x, id_expanded], dim=-1)
        return x

    def _encode_val(self, value_input: torch.Tensor) -> torch.Tensor:
        if self.local_value:
            return self._encode_obs(value_input)
        return value_input

    def value(self, value_input: torch.Tensor) -> torch.Tensor:
        return self.critic(self._encode_val(value_input)).squeeze(-1)

    def denormalized_value(self, value_input: torch.Tensor) -> torch.Tensor:
        raw = self.value(value_input)
        return self.val_stats.denormalize(raw) if self.val_stats is not None else raw

    def distribution(self, observation: torch.Tensor) -> Categorical:
        logits = self.actor(self._encode_obs(observation))
        if self.mask_env is not None:
            mask = local_valid_action_mask(
                self.mask_env, observation, self.actions_n, self.mask_env_kwargs
            )
            logits = logits.masked_fill(~mask, -1e9)
        return Categorical(logits=logits)

    def environment_action(self, distribution, action):
        return action.item()


class SILBuffer:
    """Per-group ring buffer storing positive-return (obs, action, mc_return) tuples."""

    def __init__(self, capacity: int, obs_dim: int):
        self.observations = np.empty((capacity, obs_dim), dtype=np.float32)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.returns = np.empty(capacity, dtype=np.float32)
        self.agent_indices = np.empty(capacity, dtype=np.int64)
        self.capacity = capacity
        self.position = 0
        self.size = 0

    def add_episode(self, obs_list, act_list, rew_list, gamma: float, agent_idx: int):
        ret = 0.0
        discounted = []
        for r in reversed(rew_list):
            ret = float(r) + gamma * ret
            discounted.append(ret)
        discounted.reverse()
        if max(discounted, default=0.0) <= 0.0:
            return
        for obs, act, mc_ret in zip(obs_list, act_list, discounted):
            if mc_ret <= 0.0:
                continue
            i = self.position
            self.observations[i] = obs
            self.actions[i] = act
            self.returns[i] = mc_ret
            self.agent_indices[i] = agent_idx
            self.position = (i + 1) % self.capacity
            self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int, device):
        n = min(batch_size, self.size)
        ids = np.random.choice(self.size, n, replace=False)
        return (
            torch.as_tensor(self.observations[ids], device=device),
            torch.as_tensor(self.actions[ids], device=device),
            torch.as_tensor(self.returns[ids], device=device),
            self.agent_indices[ids],
        )


class ContinuousActor(nn.Module):
    def __init__(self, observation_size, action_space, *, stochastic=True):
        if (
            not isinstance(action_space, Box)
            or len(action_space.shape) != 1
            or not np.isfinite(action_space.low).all()
            or not np.isfinite(action_space.high).all()
            or np.any(action_space.high <= action_space.low)
        ):
            raise ValueError("Continuous PPO requires a flat, finite, nonempty Box action space")
        dimensions = action_space.shape[0]
        if dimensions < 1:
            raise ValueError("Continuous PPO requires a nonempty Box action space")
        super().__init__()
        self.actor = mlp(observation_size, dimensions)
        if stochastic:
            self.log_std = nn.Parameter(torch.full((dimensions,), -0.5))
        low = torch.as_tensor(action_space.low, dtype=torch.float32)
        high = torch.as_tensor(action_space.high, dtype=torch.float32)
        self.register_buffer("action_center", (high + low) / 2, persistent=False)
        self.register_buffer("action_scale", (high - low) / 2, persistent=False)

    def distribution(self, observation):
        return SquashedNormal(
            self.actor(observation),
            self.log_std.clamp(-5, 2).exp(),
            self.action_center,
            self.action_scale,
        )

    def bounded(self, latent):
        return self.action_center + self.action_scale * latent.tanh()

    def clip(self, actions):
        return actions.clamp(
            self.action_center - self.action_scale, self.action_center + self.action_scale
        )

    def environment_action(self, distribution, action):
        return distribution.action(action).cpu().numpy()


class ContinuousAgent(ContinuousActor):
    def __init__(self, observation_size, action_space, value_size):
        super().__init__(observation_size, action_space)
        self.critic = mlp(value_size, 1)

    def value(self, value_input):
        return self.critic(value_input).squeeze(-1)

    def denormalized_value(self, value_input):
        return self.value(value_input)


class TokenValue(nn.Module):
    def __init__(self, encoder, sizes, index):
        super().__init__()
        self.encoder = encoder
        self.sizes = sizes
        self.index = index

    def values(self, joint_observations):
        return self.encoder(joint_observations.split(self.sizes, dim=-1))

    def forward(self, joint_observations):
        return self.values(joint_observations)[..., self.index : self.index + 1]


def configure_actor(model, env, observation_size, actor_type):
    if actor_type in {"lift_pose", "handover_pose"}:
        name = "two_arm_lift" if actor_type == "lift_pose" else "two_arm_handover"
        if (
            not isinstance(model, ContinuousActor)
            or not getattr(env, "pose_feedback", False)
            or env.metadata.get("name") != name
        ):
            raise ValueError(f"{actor_type} requires continuous control with {name} pose_feedback")
        phases = env.horizon if actor_type == "lift_pose" else env.pose_phases
        model.actor = LiftPoseActor(observation_size, phases)
    elif actor_type != "mlp":
        raise ValueError(f"Unknown actor type: {actor_type}")
    return model


def gae(rewards, values, next_values, terminated, episode_end, gamma, lam):
    """Bootstrap time limits, cut GAE traces at all reset boundaries."""
    advantages = torch.zeros_like(rewards)
    carry = torch.zeros_like(rewards[0])
    for t in reversed(range(len(rewards))):
        delta = rewards[t] + gamma * (1 - terminated[t]) * next_values[t] - values[t]
        carry = delta + gamma * lam * (1 - episode_end[t]) * carry
        advantages[t] = carry
    return advantages, advantages + values


def _agent_roles(env, names):
    metadata = getattr(env, "policy_metadata", None) or {}
    roles = metadata.get("roles", {})
    return {a: roles.get(a, False) for a in names}


def create_agents(
    env,
    observations,
    algorithm,
    device,
    names=None,
    *,
    actor_type="mlp",
    config=None,
):
    algorithm = canonical_algorithm_name(algorithm)
    names = env.possible_agents if names is None else names
    cfg = {**OPTIONAL_DEFAULTS, **(config or {})}
    if algorithm == MAT_DEC:
        sizes = tuple(len(observations[name]) for name in names)
        global_size = sum(sizes)
    else:
        global_size = len(state(env)) if algorithm in CENTRALIZED else None

    if algorithm in CONTINUOUS:
        agents = {}
        for agent in names:
            observation_size = len(observations[agent])
            value_size = global_size if global_size is not None else observation_size
            action_space = env.action_space(agent)
            model = ContinuousAgent(observation_size, action_space, value_size)
            agents[agent] = configure_actor(model, env, observation_size, actor_type).to(device)
        if algorithm == HAPPO:
            critic = next(iter(agents.values())).critic
            for agent in agents.values():
                agent.critic = critic
        elif algorithm == MAT_DEC:
            encoder = TransformerCritic(sizes, width=64, heads=1, blocks=1).to(device)
            for index, agent in enumerate(agents.values()):
                agent.critic = TokenValue(encoder, sizes, index)
        return agents

    roles = _agent_roles(env, names)
    hidden_size = int(cfg.get("hidden_size", 64))
    orthogonal = bool(cfg.get("orthogonal_init", False))
    share_policy = bool(cfg.get("share_policy", False))
    use_obs_norm = bool(cfg.get("obs_norm", False))
    use_val_norm = bool(cfg.get("value_norm", False))
    mask_env = cfg.get("env") if cfg.get("local_action_mask", False) else None
    mask_env_kwargs = cfg.get("env_kwargs") if mask_env else None

    groups: dict[tuple, list[str]] = {}
    for agent in names:
        key = (
            (roles[agent], len(observations[agent]), env.action_space(agent).n)
            if share_policy
            else (agent,)
        )
        groups.setdefault(key, []).append(agent)

    agents = {}
    for group_names in groups.values():
        first = group_names[0]
        obs_size = len(observations[first])
        n_act = env.action_space(first).n
        val_size = global_size if global_size is not None else obs_size
        id_dim = len(group_names) if share_policy else 0
        shared_core = None
        if share_policy:
            actor = mlp(
                obs_size + id_dim,
                n_act,
                hidden_size=hidden_size,
                orthogonal=orthogonal,
                out_gain=0.01,
            )
            critic = mlp(
                val_size + (id_dim if val_size == obs_size else 0),
                1,
                hidden_size=hidden_size,
                orthogonal=orthogonal,
                out_gain=1.0,
            )
            shared_core = (actor, critic)
        shared_obs_stats = RunningStats((obs_size,)) if (share_policy and use_obs_norm) else None
        shared_val_stats = RunningStats(()) if (share_policy and use_val_norm) else None

        for idx, agent in enumerate(group_names):
            id_vec = None
            if share_policy:
                id_vec = np.zeros(len(group_names), dtype=np.float32)
                id_vec[idx] = 1.0
            obs_stats = (
                shared_obs_stats
                if share_policy
                else (RunningStats((obs_size,)) if use_obs_norm else None)
            )
            val_stats = (
                shared_val_stats if share_policy else (RunningStats(()) if use_val_norm else None)
            )
            model = Agent(
                obs_size,
                n_act,
                val_size,
                hidden_size=hidden_size,
                orthogonal=orthogonal,
                id_vec=id_vec,
                shared_core=shared_core,
                obs_stats=obs_stats,
                val_stats=val_stats,
                mask_env=mask_env,
                mask_env_kwargs=mask_env_kwargs,
            )
            agents[agent] = configure_actor(model, env, obs_size, actor_type).to(device)
    return {a: agents[a] for a in names}


def _normalize_advantage(adv: torch.Tensor) -> torch.Tensor:
    centered = adv - adv.mean()
    std = adv.std(unbiased=False)
    if float(std.item()) < 1e-6:
        return torch.zeros_like(adv)
    return centered / (std + 1e-8)


def _update_happo(agents, optimizers, critic_optimizer, buffers, config, device):
    names = list(agents)
    shared = buffers[names[0]]
    training_rewards = torch.as_tensor(
        np.mean([buffers[name]["rew"] for name in names], axis=0),
        dtype=torch.float32,
        device=device,
    )
    advantages, targets = gae(
        training_rewards,
        torch.stack(shared["val"]),
        torch.stack(shared["next"]),
        torch.as_tensor(shared["term"], device=device),
        torch.as_tensor(shared["end"], device=device),
        config["gamma"],
        config["gae_lambda"],
    )
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    joint_states = torch.stack(shared["vin"])
    horizon = len(targets)
    actor_order = torch.randperm(len(names)).tolist()
    log_correction = torch.zeros_like(advantages)
    for index in actor_order:
        name = names[index]
        model = agents[name]
        observations = torch.stack(buffers[name]["obs"])
        actions = torch.stack(buffers[name]["act"])
        old_log_probs = torch.stack(buffers[name]["logp"])
        weighted_advantage = advantages * log_correction.exp()
        for _ in range(config["epochs"]):
            for ids in torch.randperm(horizon, device=device).split(config["batch_size"]):
                distribution = model.distribution(observations[ids])
                ratio = (distribution.log_prob(actions[ids]) - old_log_probs[ids]).exp()
                clip = config["clip"]
                objective = torch.minimum(
                    ratio * weighted_advantage[ids],
                    ratio.clamp(1 - clip, 1 + clip) * weighted_advantage[ids],
                )
                loss = -objective.mean() - config["entropy_coef"] * distribution.entropy().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite HAPPO actor loss")
                opt = optimizers[name]
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_([*model.actor.parameters(), model.log_std], 0.5)
                opt.step()
        with torch.no_grad():
            log_correction += model.distribution(observations).log_prob(actions) - old_log_probs
    critic = agents[names[0]]
    for _ in range(config["epochs"]):
        for ids in torch.randperm(horizon, device=device).split(config["batch_size"]):
            loss = (critic.value(joint_states[ids]) - targets[ids]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite HAPPO critic loss")
            critic_optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.critic.parameters(), 0.5)
            critic_optimizer.step()


def _joint_value_input(env, observations, algorithm):
    if algorithm == MAT_DEC:
        return np.concatenate([observations[name] for name in env.possible_agents])
    if algorithm in CENTRALIZED:
        return state(env)
    return None


def _update_token_value(critic, optimizer, buffers, targets, config, device):
    inputs = torch.stack(next(iter(buffers.values()))["vin"])
    targets = torch.stack(list(targets.values()), dim=-1)
    for _ in range(config["epochs"]):
        for ids in torch.randperm(len(inputs), device=device).split(config["batch_size"]):
            loss = (critic.values(inputs[ids]) - targets[ids]).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MAT-Dec critic loss")
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(critic.parameters(), 0.5)
            optimizer.step()


def initialize_from_checkpoint(agents, config):
    path = Path(config["warm_start_checkpoint"])
    data = torch.load(path, map_location="cpu", weights_only=True)
    origin = data["config"]
    if canonical_algorithm_name(origin["algorithm"]) != canonical_algorithm_name(
        config["algorithm"]
    ):
        raise ValueError("Warm-start checkpoint differs in algorithm")
    if origin["env"] != config["env"]:
        raise ValueError("Warm-start checkpoint differs in env")
    origin_settings = resolved_env_kwargs(origin["env"], origin.get("env_kwargs"))
    target_settings = config["env_kwargs"]
    if config.get("allow_lift_mass_transfer") is True and config["env"] == "two_arm_lift":
        mass_parameters = {"pot_mass_scale", "pot_mass_range"}
        origin_settings = {
            key: value for key, value in origin_settings.items() if key not in mass_parameters
        }
        target_settings = {
            key: value for key, value in target_settings.items() if key not in mass_parameters
        }
    if origin_settings != target_settings:
        raise ValueError("Warm-start checkpoint differs in env_kwargs")
    if "behavior_cloning" in origin:
        if config.get("behavior_cloning", origin["behavior_cloning"]) != origin["behavior_cloning"]:
            raise ValueError("Warm-start checkpoint has different behavior-cloning provenance")
        config["behavior_cloning"] = origin["behavior_cloning"]
    if origin.get("actor_type", "mlp") != config.get("actor_type", "mlp"):
        raise ValueError("Warm-start checkpoint uses a different actor type")
    if data["agents"].keys() != agents.keys():
        raise ValueError("Warm-start checkpoint uses different agents")
    for name, model in agents.items():
        model.load_state_dict(data["agents"][name])
    config["warm_start_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()


def _role_groups(env, agents, share_policy: bool) -> list[list[str]]:
    names = list(agents)
    if not share_policy:
        return [[a] for a in names]
    roles = _agent_roles(env, names)
    grouped: dict[tuple, list[str]] = {}
    for a in names:
        key = (roles[a], id(agents[a].actor))
        grouped.setdefault(key, []).append(a)
    return list(grouped.values())


def train(config, out):
    config = {
        **DEFAULTS,
        **config,
        "algorithm": canonical_algorithm_name(config["algorithm"]),
        "env_kwargs": resolved_env_kwargs(config["env"], config.get("env_kwargs")),
    }
    seed_all(config["seed"])
    device = torch.device(config.get("device", "cpu"))
    env = make_env(config["env"], **config.get("env_kwargs", {}))
    out = Path(out)
    try:
        obs, _ = env.reset(seed=config["seed"])
        for i, a in enumerate(env.possible_agents):
            env.action_space(a).seed(config["seed"] + i)
        names = training_agents(env, config)
        agents = create_agents(
            env,
            obs,
            config["algorithm"],
            device,
            names,
            actor_type=config.get("actor_type", "mlp"),
            config=config,
        )
        if config.get("warm_start_checkpoint"):
            initialize_from_checkpoint(agents, config)
        out.mkdir(parents=True, exist_ok=False)
    except Exception:
        env.close()
        raise

    sequential = config["algorithm"] == HAPPO
    attention = config["algorithm"] == MAT_DEC
    shared_critic = sequential or attention
    share_policy = bool(config.get("share_policy", False)) and config["algorithm"] not in CONTINUOUS
    groups = _role_groups(env, agents, share_policy)

    if share_policy:
        group_optimizers = [
            torch.optim.Adam(agents[grp[0]].parameters(), lr=config["lr"]) for grp in groups
        ]
    else:
        optimizers = {
            a: torch.optim.Adam(
                [*model.actor.parameters(), model.log_std] if shared_critic else model.parameters(),
                lr=config["lr"],
            )
            for a, model in agents.items()
        }
    if shared_critic:
        critic_optimizer = torch.optim.Adam(
            next(iter(agents.values())).critic.parameters(), lr=config["lr"]
        )

    sil_coef = float(config.get("sil_coef", 0.0))
    sil_buffers = None
    ep_trajs = None
    if sil_coef > 0.0 and config["algorithm"] not in CONTINUOUS:
        sil_cap = int(config.get("sil_capacity", 4096))
        sil_buffers = [SILBuffer(sil_cap, len(obs[grp[0]])) for grp in groups]
        ep_trajs = {a: {"obs": [], "act": [], "rew": []} for a in names}

    intrinsic_coef = float(config.get("intrinsic_reward_coef", 0.0))
    ep_obs_counts = {a: {} for a in names} if intrinsic_coef > 0.0 else None
    use_huber = bool(config.get("huber_value_loss", False))
    role_balanced = bool(config.get("role_balanced_updates", False))
    sp_hist_prob = float(config.get("self_play_history_prob", 0.0))
    roles_map = _agent_roles(env, names)
    has_opposing_roles = len(set(roles_map.values())) > 1
    sp_archive: list[dict[str, dict]] = []
    active_hist_agents = None

    updates = 0
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    write_provenance(out, device)
    centralized = config["algorithm"] in CENTRALIZED
    episode, steps, ep_seed = 0, 0, config["seed"]
    returns = dict.fromkeys(env.possible_agents, 0.0)
    names = list(agents)
    metrics = (out / "episodes.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(metrics, fieldnames=["episode", "steps"] + list(returns))
    writer.writeheader()
    try:
        while steps < config["total_steps"]:
            if config.get("lr_decay", False):
                frac = max(1.0 - steps / max(1, config["total_steps"]), 0.05)
                cur_lr = config["lr"] * frac
                target_opts = group_optimizers if share_policy else list(optimizers.values())
                for opt in target_opts:
                    for pg in opt.param_groups:
                        pg["lr"] = cur_lr

            buffers = {
                a: {
                    k: []
                    for k in (
                        "obs",
                        "vin",
                        "act",
                        "logp",
                        "val",
                        "next",
                        "rew",
                        "term",
                        "end",
                        "w",
                    )
                }
                for a in names
            }
            horizon = min(config.get("rollout_steps", 256), config["total_steps"] - steps)
            for _ in range(horizon):
                global_obs = _joint_value_input(env, obs, config["algorithm"])
                actions = {}
                with torch.no_grad():
                    if config.get("obs_norm", False):
                        for grp in groups:
                            obs_batch = torch.as_tensor(
                                np.stack([obs[a] for a in grp]), dtype=torch.float32, device=device
                            )
                            agents[grp[0]].obs_stats.update(obs_batch)
                    for a, model in agents.items():
                        local = torch.as_tensor(obs[a], dtype=torch.float32, device=device)
                        vin = torch.as_tensor(global_obs, device=device) if centralized else local
                        use_hist = active_hist_agents is not None and a in active_hist_agents
                        act_model = active_hist_agents[a] if use_hist else model
                        distribution = act_model.distribution(local)
                        action = distribution.sample()
                        b = buffers[a]
                        for key, value in (
                            ("obs", local),
                            ("vin", vin),
                            ("act", action),
                            ("logp", distribution.log_prob(action)),
                            ("val", model.denormalized_value(vin)),
                            ("w", 0.0 if use_hist else 1.0),
                        ):
                            b[key].append(value)
                        actions[a] = act_model.environment_action(distribution, action)
                actions = with_opponent_actions(env, obs, actions, config)
                next_obs, rewards, terminated, truncated, _ = env.step(actions)
                next_state = _joint_value_input(env, next_obs, config["algorithm"])
                end = all(terminated[a] or truncated[a] for a in env.possible_agents)
                with torch.no_grad():
                    for a, model in agents.items():
                        b = buffers[a]
                        vin = torch.as_tensor(
                            next_state if centralized else next_obs[a],
                            dtype=torch.float32,
                            device=device,
                        )
                        train_rew = float(rewards[a])
                        if ep_obs_counts is not None:
                            okey = np.round(next_obs[a], 1).astype(np.float16).tobytes()
                            cnt = ep_obs_counts[a].get(okey, 0) + 1
                            ep_obs_counts[a][okey] = cnt
                            cur_int = intrinsic_coef * max(
                                0.0, 1.0 - steps / max(1.0, 0.7 * config["total_steps"])
                            )
                            train_rew += cur_int / math.sqrt(cnt)
                        b["next"].append(model.denormalized_value(vin))
                        b["rew"].append(train_rew)
                        b["term"].append(float(terminated[a]))
                        b["end"].append(float(end))
                        if ep_trajs is not None:
                            ep_trajs[a]["obs"].append(np.asarray(obs[a], dtype=np.float32))
                            ep_trajs[a]["act"].append(int(actions[a]))
                            ep_trajs[a]["rew"].append(float(rewards[a]))
                for a in returns:
                    returns[a] += rewards[a]
                obs = next_obs
                steps += 1
                if end:
                    if ep_obs_counts is not None:
                        for a in names:
                            ep_obs_counts[a].clear()
                    if sil_buffers is not None:
                        gamma = config.get("gamma", 0.99)
                        for g_idx, grp in enumerate(groups):
                            for member_idx, a in enumerate(grp):
                                sil_buffers[g_idx].add_episode(
                                    ep_trajs[a]["obs"],
                                    ep_trajs[a]["act"],
                                    ep_trajs[a]["rew"],
                                    gamma,
                                    member_idx,
                                )
                                ep_trajs[a] = {"obs": [], "act": [], "rew": []}
                    episode += 1
                    writer.writerow({"episode": episode, "steps": steps, **returns})
                    metrics.flush()
                    returns = dict.fromkeys(env.possible_agents, 0.0)
                    ep_seed += 1
                    obs, _ = env.reset(seed=ep_seed)
                    active_hist_agents = None
                    if (
                        sp_hist_prob > 0.0
                        and has_opposing_roles
                        and sp_archive
                        and np.random.random() < sp_hist_prob
                    ):
                        snap = sp_archive[int(np.random.randint(len(sp_archive)))]
                        # Sample historical pursuit team (`roles_map[a] == True`)
                        active_hist_agents = {}
                        hist_clones = create_agents(
                            env,
                            obs,
                            config["algorithm"],
                            device,
                            names,
                            actor_type=config.get("actor_type", "mlp"),
                            config=config,
                        )
                        for ha, hm in hist_clones.items():
                            if roles_map[ha]:
                                hm.load_state_dict(snap[ha])
                                hm.eval()
                                active_hist_agents[ha] = hm

            if sequential:
                _update_happo(agents, optimizers, critic_optimizer, buffers, config, device)
                updates += 1
                print(f"steps={steps} episodes={episode} updates={updates}", flush=True)
                continue

            if share_policy:
                max_grp_len = max(len(g) for g in groups)
                for g_idx, grp in enumerate(groups):
                    opt = group_optimizers[g_idx]
                    lead = agents[grp[0]]
                    obs_all, vin_all, act_all, logp_all, adv_all, targ_all, m_idx_all, w_all = (
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                        [],
                    )
                    for m_idx, a in enumerate(grp):
                        b = {
                            k: torch.stack(v)
                            if isinstance(v[0], torch.Tensor)
                            else torch.tensor(v, dtype=torch.float32, device=device)
                            for k, v in buffers[a].items()
                        }
                        adv, targets = gae(
                            b["rew"],
                            b["val"],
                            b["next"],
                            b["term"],
                            b["end"],
                            config.get("gamma", 0.99),
                            config.get("gae_lambda", 0.95),
                        )
                        obs_all.append(b["obs"])
                        vin_all.append(b["vin"])
                        act_all.append(b["act"])
                        logp_all.append(b["logp"])
                        adv_all.append(adv)
                        targ_all.append(targets)
                        w_all.append(b["w"])
                        m_idx_all.append(
                            torch.full((horizon,), m_idx, dtype=torch.long, device=device)
                        )
                    obs_cat = torch.cat(obs_all, dim=0)
                    vin_cat = torch.cat(vin_all, dim=0)
                    act_cat = torch.cat(act_all, dim=0)
                    logp_cat = torch.cat(logp_all, dim=0)
                    w_cat = torch.cat(w_all, dim=0)
                    valid_idx = torch.nonzero(w_cat > 0.5, as_tuple=False).squeeze(-1)
                    if valid_idx.numel() == 0:
                        continue
                    obs_cat = obs_cat[valid_idx]
                    vin_cat = vin_cat[valid_idx]
                    act_cat = act_cat[valid_idx]
                    logp_cat = logp_cat[valid_idx]
                    adv_cat = _normalize_advantage(torch.cat(adv_all, dim=0)[valid_idx])
                    targ_cat = torch.cat(targ_all, dim=0)[valid_idx]
                    m_cat = torch.cat(m_idx_all, dim=0)[valid_idx]
                    if lead.val_stats is not None:
                        lead.val_stats.update(targ_cat)
                        norm_targ = lead.val_stats.normalize(targ_cat)
                    else:
                        norm_targ = targ_cat

                    id_eye = torch.eye(len(grp), dtype=torch.float32, device=device)
                    total_n = obs_cat.shape[0]
                    base_epochs = int(config.get("epochs", 4))
                    grp_epochs = (
                        base_epochs * max(1, round(max_grp_len / len(grp)))
                        if role_balanced
                        else base_epochs
                    )
                    for _ in range(grp_epochs):
                        for ids in torch.randperm(total_n, device=device).split(
                            config.get("batch_size", 64)
                        ):
                            mb_obs = obs_cat[ids]
                            mb_ids = id_eye[m_cat[ids]]
                            x_obs = (
                                lead.obs_stats.normalize(mb_obs)
                                if lead.obs_stats is not None
                                else mb_obs
                            )
                            feat = torch.cat([x_obs, mb_ids], dim=-1)
                            logits = lead.actor(feat)
                            if lead.mask_env is not None:
                                mask = local_valid_action_mask(
                                    lead.mask_env, mb_obs, lead.actions_n, lead.mask_env_kwargs
                                )
                                logits = logits.masked_fill(~mask, -1e9)
                            dist = Categorical(logits=logits)
                            ratio = (dist.log_prob(act_cat[ids]) - logp_cat[ids]).exp()
                            clip = config.get("clip", 0.2)
                            policy_loss = -torch.min(
                                ratio * adv_cat[ids],
                                ratio.clamp(1 - clip, 1 + clip) * adv_cat[ids],
                            ).mean()
                            v_feat = feat if lead.local_value else vin_cat[ids]
                            v_pred = lead.critic(v_feat).squeeze(-1)
                            value_loss = (
                                F.huber_loss(v_pred, norm_targ[ids], delta=10.0)
                                if use_huber
                                else (v_pred - norm_targ[ids]).square().mean()
                            )
                            loss = (
                                policy_loss
                                + 0.5 * value_loss
                                - config["entropy_coef"] * dist.entropy().mean()
                            )
                            if not torch.isfinite(loss):
                                raise FloatingPointError("Nonfinite PPO loss")
                            opt.zero_grad()
                            loss.backward()
                            nn.utils.clip_grad_norm_(lead.parameters(), 0.5)
                            opt.step()

                    if sil_buffers is not None and sil_buffers[g_idx].size > 0:
                        sil_bs = int(config.get("sil_batch_size", 64))
                        for _ in range(int(config.get("sil_updates", 4))):
                            s_obs, s_act, s_ret, s_m = sil_buffers[g_idx].sample(sil_bs, device)
                            s_ids = id_eye[torch.as_tensor(s_m, dtype=torch.long, device=device)]
                            sx = (
                                lead.obs_stats.normalize(s_obs)
                                if lead.obs_stats is not None
                                else s_obs
                            )
                            s_feat = torch.cat([sx, s_ids], dim=-1)
                            s_logits = lead.actor(s_feat)
                            if lead.mask_env is not None:
                                s_mask = local_valid_action_mask(
                                    lead.mask_env, s_obs, lead.actions_n, lead.mask_env_kwargs
                                )
                                s_logits = s_logits.masked_fill(~s_mask, -1e9)
                            s_dist = Categorical(logits=s_logits)
                            v_raw = lead.critic(s_feat).squeeze(-1)
                            v_denorm = (
                                lead.val_stats.denormalize(v_raw)
                                if lead.val_stats is not None
                                else v_raw
                            )
                            sil_adv = (
                                torch.maximum(s_ret - v_denorm.detach(), s_ret)
                                if intrinsic_coef > 0.0
                                else (s_ret - v_denorm.detach())
                            ).clamp(min=0.0, max=10.0)
                            if float(sil_adv.max().item()) <= 0.0:
                                continue
                            p_sil = -(s_dist.log_prob(s_act) * sil_adv).mean()
                            if lead.val_stats is not None:
                                s_ret_norm = lead.val_stats.normalize(s_ret)
                                v_sil = 0.5 * (s_ret_norm - v_raw).clamp(min=0.0).square().mean()
                            else:
                                v_sil = 0.5 * (s_ret - v_raw).clamp(min=0.0).square().mean()
                            sil_loss = sil_coef * (p_sil + 0.5 * v_sil)
                            opt.zero_grad()
                            sil_loss.backward()
                            nn.utils.clip_grad_norm_(lead.parameters(), 0.5)
                            opt.step()
            else:
                value_targets = {}
                for g_idx, a in enumerate(names):
                    model = agents[a]
                    b = {
                        k: torch.stack(v)
                        if isinstance(v[0], torch.Tensor)
                        else torch.tensor(v, dtype=torch.float32, device=device)
                        for k, v in buffers[a].items()
                    }
                    adv, targets = gae(
                        b["rew"],
                        b["val"],
                        b["next"],
                        b["term"],
                        b["end"],
                        config.get("gamma", 0.99),
                        config.get("gae_lambda", 0.95),
                    )
                    use_safe_norm = bool(
                        config.get("obs_norm")
                        or config.get("value_norm")
                        or config.get("sil_coef", 0.0) > 0
                        or config.get("local_action_mask")
                    )
                    adv = (
                        _normalize_advantage(adv)
                        if use_safe_norm
                        else (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
                    )
                    if attention:
                        value_targets[a] = targets
                    if not attention and getattr(model, "val_stats", None) is not None:
                        model.val_stats.update(targets)
                        norm_targets = model.val_stats.normalize(targets)
                    else:
                        norm_targets = targets
                    for _ in range(config.get("epochs", 4)):
                        for ids in torch.randperm(horizon, device=device).split(
                            config.get("batch_size", 64)
                        ):
                            dist = model.distribution(b["obs"][ids])
                            ratio = (dist.log_prob(b["act"][ids]) - b["logp"][ids]).exp()
                            clip = config.get("clip", 0.2)
                            policy_loss = -torch.min(
                                ratio * adv[ids], ratio.clamp(1 - clip, 1 + clip) * adv[ids]
                            ).mean()
                            loss = policy_loss
                            if not attention:
                                v_pred = model.value(b["vin"][ids])
                                value_loss = (
                                    F.huber_loss(v_pred, norm_targets[ids], delta=10.0)
                                    if use_huber
                                    else (v_pred - norm_targets[ids]).square().mean()
                                )
                                loss = loss + 0.5 * value_loss
                            loss = loss - config["entropy_coef"] * dist.entropy().mean()
                            if not torch.isfinite(loss):
                                raise FloatingPointError("Nonfinite PPO loss")
                            optimizers[a].zero_grad()
                            loss.backward()
                            parameters = (
                                [*model.actor.parameters(), model.log_std]
                                if attention
                                else model.parameters()
                            )
                            nn.utils.clip_grad_norm_(parameters, 0.5)
                            optimizers[a].step()

                    if sil_buffers is not None and sil_buffers[g_idx].size > 0:
                        sil_bs = int(config.get("sil_batch_size", 64))
                        for _ in range(int(config.get("sil_updates", 4))):
                            s_obs, s_act, s_ret, _ = sil_buffers[g_idx].sample(sil_bs, device)
                            s_dist = model.distribution(s_obs)
                            v_denorm = model.denormalized_value(s_obs)
                            sil_adv = (
                                torch.maximum(s_ret - v_denorm.detach(), s_ret)
                                if intrinsic_coef > 0.0
                                else (s_ret - v_denorm.detach())
                            ).clamp(min=0.0, max=10.0)
                            if float(sil_adv.max().item()) <= 0.0:
                                continue
                            p_sil = -(s_dist.log_prob(s_act) * sil_adv).mean()
                            v_raw = model.value(s_obs)
                            if model.val_stats is not None:
                                s_ret_norm = model.val_stats.normalize(s_ret)
                                v_sil = 0.5 * (s_ret_norm - v_raw).clamp(min=0.0).square().mean()
                            else:
                                v_sil = 0.5 * (s_ret - v_raw).clamp(min=0.0).square().mean()
                            sil_loss = sil_coef * (p_sil + 0.5 * v_sil)
                            optimizers[a].zero_grad()
                            sil_loss.backward()
                            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                            optimizers[a].step()

                if attention:
                    _update_token_value(
                        agents[names[0]].critic,
                        critic_optimizer,
                        buffers,
                        value_targets,
                        config,
                        device,
                    )
            updates += 1
            if sp_hist_prob > 0.0 and has_opposing_roles and updates % 8 == 1:
                snap = {a: deepcopy(m.state_dict()) for a, m in agents.items()}
                if len(sp_archive) >= 8:
                    sp_archive.pop(0)
                sp_archive.append(snap)
            print(f"steps={steps} episodes={episode} updates={updates}", flush=True)
        torch.save(
            {
                "config": config,
                "steps": steps,
                "updates": updates,
                "agents": {a: p.state_dict() for a, p in agents.items()},
            },
            out / "model.pt",
        )
    finally:
        metrics.close()
        env.close()
    return out / "model.pt"


def load_policy(checkpoint, env, observations, expected_algorithm=None):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    algorithm = canonical_algorithm_name(data["config"]["algorithm"])
    if expected_algorithm is not None and algorithm != canonical_algorithm_name(expected_algorithm):
        raise ValueError("Checkpoint algorithm mismatch")
    agents = create_agents(
        env,
        observations,
        algorithm,
        "cpu",
        training_agents(env, data["config"]),
        actor_type=data["config"].get("actor_type", "mlp"),
        config=data["config"],
    )
    for a, model in agents.items():
        model.load_state_dict(data["agents"][a])
        model.eval()
    return agents, data

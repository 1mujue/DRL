"""独立 DQN 及可配置优化变体（参数共享+ID、LayerNorm、Double+Dueling Q、多步 TD、正样本回放与局部动作掩码）。"""

import csv
import json
import math
from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from ...environments.registry import make_env
from ...evaluation.metrics import resolved_env_kwargs
from ...experiments.runner import seed_all, write_provenance
from ..action_mask import local_valid_action_mask
from ..training import training_agents, with_opponent_actions

DEFAULTS = {
    "device": "cpu",
    "hidden_size": 64,
    "lr": 0.0005,
    "gamma": 0.99,
    "buffer_size": 50000,
    "batch_size": 64,
    "learning_starts": 1000,
    "train_interval": 4,
    "target_update_interval": 200,
    "max_grad_norm": 10.0,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_steps": 50000,
    "eval_epsilon": 0.05,
}

OPTIONAL_DEFAULTS = {
    "share_policy": False,
    "layer_norm": False,
    "double_q": False,
    "dueling": False,
    "n_step": 1,
    "positive_replay_fraction": 0.0,
    "positive_buffer_size": 8192,
    "local_action_mask": False,
    "obs_norm": False,
    "lr_decay": False,
    "polyak_tau": 0.0,
    "group_update_scale": False,
    "intrinsic_reward_coef": 0.0,
    "updates_per_train": 1,
    "self_play_history_prob": 0.0,
}


class QNetwork(nn.Sequential):
    def __init__(self, observations, actions, hidden_size):
        super().__init__(
            nn.Linear(observations, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, actions),
        )


class ConfigurableQCore(nn.Module):
    def __init__(
        self, in_dim: int, actions: int, hidden_size: int, *, layer_norm=False, dueling=False
    ):
        super().__init__()
        if layer_norm:
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.LayerNorm(hidden_size),
                nn.ReLU(),
            )
        else:
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, hidden_size),
                nn.ReLU(),
                nn.Linear(hidden_size, hidden_size),
                nn.ReLU(),
            )
        self.dueling = dueling
        if dueling:
            self.value_head = nn.Linear(hidden_size, 1)
            self.adv_head = nn.Linear(hidden_size, actions)
        else:
            self.q_head = nn.Linear(hidden_size, actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.trunk(x)
        if self.dueling:
            val = self.value_head(h)
            adv = self.adv_head(h)
            return val + adv - adv.mean(dim=-1, keepdim=True)
        return self.q_head(h)


class RunningMeanStd(nn.Module):
    def __init__(self, shape: tuple[int, ...], eps: float = 1e-4):
        super().__init__()
        self.register_buffer("mean", torch.zeros(shape, dtype=torch.float32))
        self.register_buffer("var", torch.ones(shape, dtype=torch.float32))
        self.register_buffer("count", torch.tensor(eps, dtype=torch.float32))

    @torch.no_grad()
    def update(self, x: torch.Tensor) -> None:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        batch_mean = x.mean(dim=0)
        batch_var = x.var(dim=0, unbiased=False)
        batch_count = float(x.shape[0])
        delta = batch_mean - self.mean
        tot_count = self.count + batch_count
        new_mean = self.mean + delta * (batch_count / tot_count)
        m_a = self.var * self.count
        m_b = batch_var * batch_count
        m2 = m_a + m_b + delta.square() * (self.count * batch_count / tot_count)
        self.mean.copy_(new_mean)
        self.var.copy_(m2 / tot_count)
        self.count.copy_(tot_count)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp((x - self.mean) / torch.sqrt(self.var + 1e-8), -10.0, 10.0)


class QAgentWrapper(nn.Module):
    def __init__(
        self,
        core: nn.Module,
        actions: int,
        *,
        id_vec=None,
        obs_rms: RunningMeanStd | None = None,
        mask_env=None,
        mask_env_kwargs=None,
    ):
        super().__init__()
        self.core = core
        self.actions_n = actions
        if id_vec is not None:
            self.register_buffer("id_vec", torch.as_tensor(id_vec, dtype=torch.float32))
        else:
            self.id_vec = None
        self.obs_rms = obs_rms
        self.mask_env = mask_env
        self.mask_env_kwargs = mask_env_kwargs

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        x = self.obs_rms.normalize(observation) if self.obs_rms is not None else observation
        if self.id_vec is not None:
            id_expanded = self.id_vec.expand(*x.shape[:-1], -1)
            x = torch.cat([x, id_expanded], dim=-1)
        q = self.core(x)
        if self.mask_env is not None:
            mask = local_valid_action_mask(
                self.mask_env, observation, self.actions_n, self.mask_env_kwargs
            )
            q = q.masked_fill(~mask, -1e9)
        return q


class ReplayBuffer:
    def __init__(self, capacity, observation_size, id_dim=0):
        self.observations = np.empty((capacity, observation_size), dtype=np.float32)
        self.next_observations = np.empty_like(self.observations)
        self.actions = np.empty(capacity, dtype=np.int64)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.float32)
        self.discounts = np.ones(capacity, dtype=np.float32)
        self.id_vecs = np.zeros((capacity, id_dim), dtype=np.float32) if id_dim > 0 else None
        self.capacity, self.position, self.size = capacity, 0, 0

    def add(
        self,
        observation,
        action,
        reward,
        next_observation,
        terminated,
        discount=None,
        id_vec=None,
    ):
        i = self.position
        self.observations[i] = observation
        self.next_observations[i] = next_observation
        self.actions[i], self.rewards[i], self.terminated[i] = action, reward, terminated
        if discount is not None:
            self.discounts[i] = discount
        if self.id_vecs is not None and id_vec is not None:
            self.id_vecs[i] = id_vec
        self.position = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, device, *, with_meta=False):
        ids = np.random.choice(self.size, batch_size, replace=False)
        base = tuple(
            torch.as_tensor(array[ids], device=device)
            for array in (
                self.observations,
                self.actions,
                self.rewards,
                self.next_observations,
                self.terminated,
            )
        )
        if not with_meta:
            return base
        disc = torch.as_tensor(self.discounts[ids], device=device)
        id_tensor = (
            torch.as_tensor(self.id_vecs[ids], device=device) if self.id_vecs is not None else None
        )
        return (*base, disc, id_tensor)


class NStepAccumulator:
    def __init__(self, n_step: int, gamma: float):
        self.n_step = n_step
        self.gamma = gamma
        self.window = deque()

    def push(self, obs, act, rew, next_obs, terminated, episode_done):
        self.window.append(
            (
                np.array(obs, dtype=np.float32, copy=True),
                int(act),
                float(rew),
                np.array(next_obs, dtype=np.float32, copy=True),
                float(terminated),
            )
        )
        ready = []
        if len(self.window) >= self.n_step and not episode_done:
            ready.append(self._pop_one())
        if episode_done:
            while self.window:
                ready.append(self._pop_one())
        return ready

    def _pop_one(self):
        obs0, act0, _, _, _ = self.window[0]
        total_r = 0.0
        disc = 1.0
        last_next = self.window[0][3]
        last_term = 0.0
        for _, _, r, nxt, term in self.window:
            total_r += disc * r
            disc *= self.gamma
            last_next = nxt
            last_term = term
            if term > 0.5:
                break
        self.window.popleft()
        return obs0, act0, total_r, last_next, last_term, disc


def resolve_config(config):
    config = {**DEFAULTS, **OPTIONAL_DEFAULTS, **config}
    if config["algorithm"] != "iql":
        raise ValueError("IQL requires algorithm: iql")
    for key in (
        "total_steps",
        "hidden_size",
        "buffer_size",
        "batch_size",
        "train_interval",
        "target_update_interval",
        "epsilon_decay_steps",
        "n_step",
        "positive_buffer_size",
        "updates_per_train",
    ):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if type(config["learning_starts"]) is not int or config["learning_starts"] < 0:
        raise ValueError("learning_starts must be a nonnegative integer")
    if config["batch_size"] > config["buffer_size"]:
        raise ValueError("batch_size must not exceed buffer_size")
    for key in (
        "gamma",
        "epsilon_start",
        "epsilon_end",
        "eval_epsilon",
        "positive_replay_fraction",
        "polyak_tau",
        "self_play_history_prob",
    ):
        if not 0 <= config[key] <= 1:
            raise ValueError(f"{key} must be in [0, 1]")
    if config["epsilon_end"] > config["epsilon_start"]:
        raise ValueError("epsilon_end must not exceed epsilon_start")
    for key in ("lr", "max_grad_norm"):
        if not np.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if not np.isfinite(config["intrinsic_reward_coef"]) or config["intrinsic_reward_coef"] < 0:
        raise ValueError("intrinsic_reward_coef must be finite and nonnegative")
    for key in (
        "share_policy",
        "layer_norm",
        "double_q",
        "dueling",
        "local_action_mask",
        "obs_norm",
        "lr_decay",
        "group_update_scale",
    ):
        if type(config[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    config["env_kwargs"] = resolved_env_kwargs(config["env"], config.get("env_kwargs"))
    return config


def epsilon_at(step, config):
    fraction = min(step / config["epsilon_decay_steps"], 1.0)
    return config["epsilon_start"] + fraction * (config["epsilon_end"] - config["epsilon_start"])


def td_targets(rewards, terminated, next_values, gamma):
    # 截断仍 bootstrap；传入的必须是 reset 之前的最终观测。
    return rewards + gamma * (1 - terminated) * next_values


def _uses_enhanced_model(config) -> bool:
    return bool(
        config.get("share_policy")
        or config.get("layer_norm")
        or config.get("dueling")
        or config.get("local_action_mask")
        or config.get("obs_norm")
    )


def update(model, target, optimizer, batch, config):
    if len(batch) == 5:
        observations, actions, rewards, next_observations, terminated = batch
        discounts = config["gamma"]
        id_vecs = None
    else:
        observations, actions, rewards, next_observations, terminated, discounts, id_vecs = batch

    def eval_q(net, obs_batch):
        if isinstance(net, QAgentWrapper) and id_vecs is not None:
            normed = net.obs_rms.normalize(obs_batch) if net.obs_rms is not None else obs_batch
            feat = torch.cat([normed, id_vecs], dim=-1)
            q = net.core(feat)
            if net.mask_env is not None:
                mask = local_valid_action_mask(
                    net.mask_env, obs_batch, net.actions_n, net.mask_env_kwargs
                )
                q = q.masked_fill(~mask, -1e9)
            return q
        return net(obs_batch)

    predictions = eval_q(model, observations).gather(1, actions[:, None]).squeeze(1)
    with torch.no_grad():
        if config.get("double_q", False):
            next_actions = eval_q(model, next_observations).argmax(dim=1, keepdim=True)
            next_q = eval_q(target, next_observations).gather(1, next_actions).squeeze(1)
        else:
            next_q = eval_q(target, next_observations).max(dim=1).values
        targets = td_targets(rewards, terminated, next_q, discounts)
    loss = F.smooth_l1_loss(predictions, targets)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite IQL loss")
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"])
    optimizer.step()
    return float(loss.item())


def _agent_roles(env, names):
    metadata = getattr(env, "policy_metadata", None) or {}
    roles = metadata.get("roles", {})
    return {a: roles.get(a, False) for a in names}


def create_agents(env, observations, config):
    names = training_agents(env, config)
    if not _uses_enhanced_model(config):
        return {
            a: QNetwork(len(observations[a]), env.action_space(a).n, config["hidden_size"]).to(
                config["device"]
            )
            for a in names
        }

    roles = _agent_roles(env, names)
    share_policy = bool(config.get("share_policy", False))
    layer_norm = bool(config.get("layer_norm", False))
    dueling = bool(config.get("dueling", False))
    obs_norm = bool(config.get("obs_norm", False))
    mask_env = config["env"] if config.get("local_action_mask", False) else None
    mask_env_kwargs = config.get("env_kwargs") if mask_env else None

    groups: dict[tuple, list[str]] = {}
    for a in names:
        key = (roles[a], len(observations[a]), env.action_space(a).n) if share_policy else (a,)
        groups.setdefault(key, []).append(a)

    models = {}
    for grp in groups.values():
        first = grp[0]
        obs_dim = len(observations[first])
        n_act = env.action_space(first).n
        id_dim = len(grp) if share_policy else 0
        shared_core = (
            ConfigurableQCore(
                obs_dim + id_dim,
                n_act,
                config["hidden_size"],
                layer_norm=layer_norm,
                dueling=dueling,
            )
            if share_policy
            else None
        )
        shared_rms = RunningMeanStd((obs_dim,)) if (share_policy and obs_norm) else None
        for idx, a in enumerate(grp):
            id_vec = None
            if share_policy:
                id_vec = np.zeros(len(grp), dtype=np.float32)
                id_vec[idx] = 1.0
            core = shared_core or ConfigurableQCore(
                obs_dim,
                n_act,
                config["hidden_size"],
                layer_norm=layer_norm,
                dueling=dueling,
            )
            rms = shared_rms if share_policy else (RunningMeanStd((obs_dim,)) if obs_norm else None)
            models[a] = QAgentWrapper(
                core,
                n_act,
                id_vec=id_vec,
                obs_rms=rms,
                mask_env=mask_env,
                mask_env_kwargs=mask_env_kwargs,
            ).to(config["device"])
    return {a: models[a] for a in names}


def _sample_combined(
    main_buf: ReplayBuffer, pos_buf: ReplayBuffer | None, batch_size: int, pos_frac: float, device
):
    pos_n = 0
    if pos_buf is not None and pos_frac > 0.0 and pos_buf.size > 0:
        pos_n = min(round(batch_size * pos_frac), pos_buf.size, batch_size - 1)
    main_n = batch_size - pos_n
    main_batch = main_buf.sample(main_n, device, with_meta=True)
    if pos_n <= 0:
        return main_batch
    pos_batch = pos_buf.sample(pos_n, device, with_meta=True)
    merged = []
    for m_item, p_item in zip(main_batch, pos_batch):
        if m_item is None:
            merged.append(None)
        else:
            merged.append(torch.cat([m_item, p_item], dim=0))
    return tuple(merged)


def train(config, out):
    config = resolve_config(config)
    seed_all(config["seed"])
    env = make_env(config["env"], **config["env_kwargs"])
    try:
        observations, _ = env.reset(seed=config["seed"])
        for i, a in enumerate(env.possible_agents):
            env.action_space(a).seed(config["seed"] + i)
        models = create_agents(env, observations, config)
        share_policy = bool(config.get("share_policy", False))
        pos_frac = float(config.get("positive_replay_fraction", 0.0))
        use_mask = bool(config.get("local_action_mask", False))
        use_obs_norm = bool(config.get("obs_norm", False))
        lr_decay = bool(config.get("lr_decay", False))
        polyak_tau = float(config.get("polyak_tau", 0.0))
        group_update_scale = bool(config.get("group_update_scale", False))
        intrinsic_coef = float(config.get("intrinsic_reward_coef", 0.0))
        updates_per_train = int(config.get("updates_per_train", 1))
        sp_hist_prob = float(config.get("self_play_history_prob", 0.0))
        enhanced = (
            _uses_enhanced_model(config)
            or config["n_step"] > 1
            or pos_frac > 0.0
            or lr_decay
            or polyak_tau > 0.0
            or group_update_scale
            or intrinsic_coef > 0.0
            or updates_per_train > 1
            or sp_hist_prob > 0.0
        )

        names = list(models)
        if share_policy:
            roles = _agent_roles(env, names)
            groups_map: dict[tuple, list[str]] = {}
            for a in names:
                groups_map.setdefault((roles[a], id(models[a].core)), []).append(a)
            groups = list(groups_map.values())
        else:
            groups = [[a] for a in names]

        group_leads = [grp[0] for grp in groups]
        if share_policy:
            target_cores = {
                grp[0]: deepcopy(models[grp[0]].core).eval().requires_grad_(False) for grp in groups
            }
            targets = {
                a: QAgentWrapper(
                    target_cores[grp[0]],
                    models[a].actions_n,
                    id_vec=models[a].id_vec.cpu().numpy() if models[a].id_vec is not None else None,
                    obs_rms=models[grp[0]].obs_rms,
                    mask_env=models[a].mask_env,
                    mask_env_kwargs=models[a].mask_env_kwargs,
                )
                .to(config["device"])
                .eval()
                for grp in groups
                for a in grp
            }
        else:
            targets = {a: deepcopy(m).eval().requires_grad_(False) for a, m in models.items()}
            if use_obs_norm:
                for a in models:
                    targets[a].obs_rms = models[a].obs_rms

        group_optimizers = {
            lead: torch.optim.Adam(models[lead].parameters(), lr=config["lr"])
            for lead in group_leads
        }
        group_buffers = {
            grp[0]: ReplayBuffer(
                config["buffer_size"],
                len(observations[grp[0]]),
                id_dim=len(grp) if share_policy else 0,
            )
            for grp in groups
        }
        pos_buffers = {
            grp[0]: (
                ReplayBuffer(
                    config["positive_buffer_size"],
                    len(observations[grp[0]]),
                    id_dim=len(grp) if share_policy else 0,
                )
                if pos_frac > 0.0
                else None
            )
            for grp in groups
        }
        agent_to_lead = {a: grp[0] for grp in groups for a in grp}
        agent_id_np = {
            a: (
                models[a].id_vec.detach().cpu().numpy()
                if isinstance(models[a], QAgentWrapper) and models[a].id_vec is not None
                else None
            )
            for a in names
        }
        accumulators = {a: NStepAccumulator(config["n_step"], config["gamma"]) for a in names}
        ep_staging = {a: [] for a in names}

        updates = dict.fromkeys(models, 0)
        ep_obs_counts = {a: {} for a in names} if intrinsic_coef > 0.0 else None
        roles_map = _agent_roles(env, names)
        has_opposing_roles = len(set(roles_map.values())) > 1
        sp_archive: list[dict[str, dict]] = []
        active_hist_models = None
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
        (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        write_provenance(out, config["device"])
        returns = dict.fromkeys(env.possible_agents, 0.0)
        episode = 0
        with (
            (out / "episodes.csv").open("w", newline="", encoding="utf-8") as episodes,
            (out / "updates.csv").open("w", newline="", encoding="utf-8") as losses,
        ):
            writer = csv.DictWriter(episodes, fieldnames=["episode", "steps", *returns])
            writer.writeheader()
            loss_writer = csv.DictWriter(losses, fieldnames=["steps", "agent", "loss", "epsilon"])
            loss_writer.writeheader()
            for step in range(1, config["total_steps"] + 1):
                epsilon = epsilon_at(step - 1, config)
                if lr_decay:
                    cur_lr = config["lr"] * max(0.05, 1.0 - (step - 1) / config["total_steps"])
                    for opt in group_optimizers.values():
                        for pg in opt.param_groups:
                            pg["lr"] = cur_lr
                actions = {}
                with torch.no_grad():
                    for a, model in models.items():
                        obs_t = torch.as_tensor(
                            observations[a], dtype=torch.float32, device=config["device"]
                        )
                        if (
                            use_obs_norm
                            and isinstance(model, QAgentWrapper)
                            and model.obs_rms is not None
                        ):
                            model.obs_rms.update(obs_t)
                        if active_hist_models is not None and a in active_hist_models:
                            actions[a] = int(active_hist_models[a](obs_t).argmax().item())
                        elif np.random.random() < epsilon:
                            if use_mask:
                                mask = local_valid_action_mask(
                                    config["env"],
                                    obs_t,
                                    env.action_space(a).n,
                                    config["env_kwargs"],
                                )
                                valid_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
                                pick = int(np.random.randint(len(valid_idx)))
                                actions[a] = int(valid_idx[pick].item())
                            else:
                                actions[a] = int(env.action_space(a).sample())
                        else:
                            actions[a] = int(model(obs_t).argmax().item())
                joint_actions = with_opponent_actions(env, observations, actions, config)
                next_obs, rewards, terminated, truncated, _ = env.step(joint_actions)
                ep_done = all(terminated[a] or truncated[a] for a in env.possible_agents)

                if not enhanced:
                    for a in models:
                        group_buffers[a].add(
                            observations[a], actions[a], rewards[a], next_obs[a], terminated[a]
                        )
                else:
                    for a in models:
                        lead = agent_to_lead[a]
                        id_v = agent_id_np[a]
                        train_rew = float(rewards[a])
                        if ep_obs_counts is not None:
                            okey = np.round(next_obs[a], 1).astype(np.float16).tobytes()
                            cnt = ep_obs_counts[a].get(okey, 0) + 1
                            ep_obs_counts[a][okey] = cnt
                            train_rew += intrinsic_coef / math.sqrt(cnt)
                        ready = accumulators[a].push(
                            observations[a],
                            actions[a],
                            train_rew,
                            next_obs[a],
                            terminated[a],
                            ep_done,
                        )
                        for o0, a0, r_n, nxt_n, term_n, disc_n in ready:
                            group_buffers[lead].add(
                                o0, a0, r_n, nxt_n, term_n, discount=disc_n, id_vec=id_v
                            )
                            if pos_buffers[lead] is not None:
                                ep_staging[a].append((o0, a0, r_n, nxt_n, term_n, disc_n, id_v))

                for a in returns:
                    returns[a] += float(rewards[a])

                if ep_done and pos_frac > 0.0:
                    for a in models:
                        lead = agent_to_lead[a]
                        if returns[a] > 0.0 and pos_buffers[lead] is not None:
                            for o0, a0, r_n, nxt_n, term_n, disc_n, id_v in ep_staging[a]:
                                pos_buffers[lead].add(
                                    o0, a0, r_n, nxt_n, term_n, discount=disc_n, id_vec=id_v
                                )
                        ep_staging[a] = []

                if step >= config["learning_starts"] and step % config["train_interval"] == 0:
                    if not enhanced:
                        for a, model in models.items():
                            if group_buffers[a].size >= config["batch_size"]:
                                loss = update(
                                    model,
                                    targets[a],
                                    group_optimizers[a],
                                    group_buffers[a].sample(config["batch_size"], config["device"]),
                                    config,
                                )
                                updates[a] += 1
                                loss_writer.writerow(
                                    {"steps": step, "agent": a, "loss": loss, "epsilon": epsilon}
                                )
                    else:
                        for grp in groups:
                            lead = grp[0]
                            buf = group_buffers[lead]
                            base_n = len(grp) if (share_policy and group_update_scale) else 1
                            n_upd = base_n * updates_per_train
                            if buf.size >= config["batch_size"]:
                                for _ in range(n_upd):
                                    batch = _sample_combined(
                                        buf,
                                        pos_buffers[lead],
                                        config["batch_size"],
                                        pos_frac,
                                        config["device"],
                                    )
                                    loss = update(
                                        models[lead],
                                        targets[lead],
                                        group_optimizers[lead],
                                        batch,
                                        config,
                                    )
                                    updates[lead] += 1
                                    if polyak_tau > 0.0:
                                        src_m = models[lead].core if share_policy else models[lead]
                                        dst_m = (
                                            targets[lead].core if share_policy else targets[lead]
                                        )
                                        with torch.no_grad():
                                            for p, tp in zip(
                                                src_m.parameters(), dst_m.parameters()
                                            ):
                                                tp.data.mul_(1.0 - polyak_tau).add_(
                                                    p.data, alpha=polyak_tau
                                                )
                                loss_writer.writerow(
                                    {"steps": step, "agent": lead, "loss": loss, "epsilon": epsilon}
                                )
                if polyak_tau <= 0.0 and step % config["target_update_interval"] == 0:
                    if share_policy:
                        for lead in group_leads:
                            targets[lead].core.load_state_dict(models[lead].core.state_dict())
                    else:
                        for a in models:
                            targets[a].load_state_dict(models[a].state_dict())
                if sp_hist_prob > 0.0 and has_opposing_roles and step % 4000 == 0:
                    snap = {a: deepcopy(m.state_dict()) for a, m in models.items()}
                    if len(sp_archive) >= 8:
                        sp_archive.pop(0)
                    sp_archive.append(snap)
                observations = next_obs
                if ep_done:
                    if ep_obs_counts is not None:
                        for a in names:
                            ep_obs_counts[a].clear()
                    episode += 1
                    writer.writerow({"episode": episode, "steps": step, **returns})
                    episodes.flush()
                    returns = dict.fromkeys(env.possible_agents, 0.0)
                    observations, _ = env.reset(seed=config["seed"] + episode)
                    active_hist_models = None
                    if (
                        sp_hist_prob > 0.0
                        and has_opposing_roles
                        and sp_archive
                        and np.random.random() < sp_hist_prob
                    ):
                        snap = sp_archive[int(np.random.randint(len(sp_archive)))]
                        active_hist_models = {}
                        clones = create_agents(env, observations, config)
                        for ha, hm in clones.items():
                            if roles_map[ha]:
                                hm.load_state_dict(snap[ha])
                                hm.eval()
                                active_hist_models[ha] = hm
                if step % 1000 == 0 or step == config["total_steps"]:
                    print(f"steps={step} episodes={episode} epsilon={epsilon:.4f}", flush=True)
        torch.save(
            {
                "config": config,
                "steps": config["total_steps"],
                "updates": updates,
                "agents": {a: m.state_dict() for a, m in models.items()},
            },
            out / "model.pt",
        )
        return out / "model.pt"
    finally:
        env.close()


def load_policy(checkpoint, env, observations):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = resolve_config(data["config"])
    models = create_agents(env, observations, {**config, "device": "cpu"})
    if set(models) != set(data["agents"]):
        raise ValueError("Checkpoint agents do not match the training team")
    for a, model in models.items():
        model.load_state_dict(data["agents"][a])
        model.eval()
    return models, data

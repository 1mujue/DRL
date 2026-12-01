"""MAAC 训练循环：多头注意力 Critic + 离散 SAC 目标（支持异构环境）。"""

import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.distributions import Categorical

from ...environments.registry import make_env
from ...evaluation.metrics import resolved_env_kwargs
from ...experiments.runner import seed_all


def _to_python(obj):
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def mlp(n_in, n_out, hidden):
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, n_out),
    )


class MAACActor(nn.Module):
    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = mlp(obs_dim, n_actions, hidden)

    def forward(self, obs):
        return self.actor(obs)


class AttentionCritic(nn.Module):
    """支持异构维度的注意力 Critic：每个 Agent 有独立的 Encoder，再统一做 Attention。"""

    def __init__(self, agent_idx, names, obs_dims, n_acts,
                 embed_dim=64, n_heads=4, hidden=128):
        super().__init__()
        assert embed_dim % n_heads == 0, "embed_dim must be divisible by n_heads"
        self.agent_idx = agent_idx
        self.n_heads = n_heads
        self.embed_dim = embed_dim
        self.head_dim = embed_dim // n_heads
        if isinstance(names, int):
            names = list(obs_dims.keys())

        # 为每个 Agent 单独建立 Encoder
        self.encoders = nn.ModuleDict({
            a: nn.Sequential(
                nn.Linear(obs_dims[a] + n_acts[a], embed_dim), nn.Tanh(),
                nn.Linear(embed_dim, embed_dim), nn.Tanh(),
            ) for a in names
        })
        
        self.W_q = nn.Linear(embed_dim, embed_dim)
        self.W_k = nn.Linear(embed_dim, embed_dim)
        self.W_v = nn.Linear(embed_dim, embed_dim)
        self.W_o = nn.Linear(embed_dim, embed_dim)
        self.head = nn.Sequential(
            nn.Linear(2 * embed_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )

    def forward(self, obs_dict, act_dict, names):
        if isinstance(names, int):
            names = list(obs_dict.keys())
        B = next(iter(obs_dict.values())).shape[0]
        N = len(names)
        
        # 编码每个 Agent 的特征
        e_list = []
        for a in names:
            x = torch.cat([obs_dict[a], act_dict[a]], dim=-1)
            e_list.append(self.encoders[a](x))
        e = torch.stack(e_list, dim=1) # (B, N, embed_dim)

        q = self.W_q(e).view(B, N, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        k = self.W_k(e).view(B, N, self.n_heads, self.head_dim).permute(0, 2, 1, 3)
        v = self.W_v(e).view(B, N, self.n_heads, self.head_dim).permute(0, 2, 1, 3)

        q_i = q[:, :, self.agent_idx:self.agent_idx + 1, :]
        attn = torch.softmax(q_i @ k.transpose(-2, -1) / self.head_dim ** 0.5, dim=-1)
        c = (attn @ v).squeeze(-2).reshape(B, self.embed_dim)
        c = self.W_o(c)

        e_i = e[:, self.agent_idx, :]
        return self.head(torch.cat([e_i, c], dim=-1)).squeeze(-1)


def maac_update(actors, critics, target_actors, target_critics,
                opts_actor, opts_critic, batch, cfg):
    names = cfg.get("_names", list(batch["obs"].keys()))
    if isinstance(names, int):
        names = list(batch["obs"].keys())
    n_acts = cfg["_n_acts"]
    gamma = cfg["gamma"]
    tau = cfg["tau"]
    alpha = cfg["alpha"]

    obs_dict = batch["obs"]
    next_obs_dict = batch["next_obs"]
    acts_dict = batch["act"]
    rews = batch["rew"]           # (B, N_agents)
    term = batch["term"]          # (B,)

    # 当前步的所有动作 One-hot 字典
    act_oh_dict = {a: F.one_hot(acts_dict[a].long(), n_acts[a]).float() for a in names}

    stats = {}

    # ---- 1) Critic TD 更新 ----
    for i, a in enumerate(names):
        q = critics[a](obs_dict, act_oh_dict, names)
        
        with torch.no_grad():
            next_act_oh_dict = {}
            next_logps = []
            for j, b in enumerate(names):
                dist_j = Categorical(logits=target_actors[b](next_obs_dict[b]))
                a_j = dist_j.sample()
                next_act_oh_dict[b] = F.one_hot(a_j, n_acts[b]).float()
                next_logps.append(dist_j.log_prob(a_j))
            
            next_q = target_critics[a](next_obs_dict, next_act_oh_dict, names)
            # 使用该 Agent 自己的奖励计算 Target
            target_q = rews[:, i] + gamma * (1 - term) * (next_q - alpha * next_logps[i])
            
        loss_c = (q - target_q).square().mean()
        opts_critic[a].zero_grad()
        loss_c.backward()
        nn.utils.clip_grad_norm_(critics[a].parameters(), 10.0)
        opts_critic[a].step()
        stats[f"critic_loss_{a}"] = float(loss_c.detach())

    # ---- 2) Actor 更新 ----
    for i, a in enumerate(names):
        logits_i = actors[a](obs_dict[a])
        probs_i = torch.softmax(logits_i, dim=-1)
        log_probs_i = torch.log_softmax(logits_i, dim=-1)

        q_values = []
        for u in range(n_acts[a]):
            # 临时替换该 Agent 的动作
            cf_act_oh_dict = {b: act_oh_dict[b].clone() for b in names}
            cf_act_oh_dict[a] = F.one_hot(torch.full_like(acts_dict[a], u).long(), n_acts[a]).float()
            q_values.append(critics[a](obs_dict, cf_act_oh_dict, names))
        
        q_values = torch.stack(q_values, dim=-1) # (B, n_acts[a])
        loss_a = (probs_i * (alpha * log_probs_i - q_values.detach())).sum(-1).mean()
        
        opts_actor[a].zero_grad()
        loss_a.backward()
        nn.utils.clip_grad_norm_(actors[a].parameters(), 10.0)
        opts_actor[a].step()
        stats[f"actor_loss_{a}"] = float(loss_a.detach())

    # ---- 3) 软更新 ----
    with torch.no_grad():
        for a in names:
            for p, tp in zip(critics[a].parameters(), target_critics[a].parameters()):
                tp.data.mul_(1 - tau).add_(tau * p.data)
            for p, tp in zip(actors[a].parameters(), target_actors[a].parameters()):
                tp.data.mul_(1 - tau).add_(tau * p.data)

    return stats


def train(config, out):
    config = {**config, "env_kwargs": resolved_env_kwargs(config["env"], config.get("env_kwargs"))}
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    seed_all(config["seed"])
    device = torch.device(config.get("device", "cpu"))
    nonzero_reward_steps = 0
    last_reported_nonzero_reward_steps = 0

    env = make_env(config["env"], **config.get("env_kwargs", {}))
    obs, _ = env.reset(seed=config["seed"])
    names = list(env.possible_agents)
    for i, a in enumerate(names):
        env.action_space(a).seed(config["seed"] + i)

    # ---- 动态获取异构维度 ----
    obs_dims = {a: len(obs[a]) for a in names}
    n_acts = {a: int(env.action_space(a).n) for a in names}
    #n_agents = len(names)

    actor_hidden = int(config.get("actor_hidden", 64))
    critic_hidden = int(config.get("critic_hidden", 128))
    embed_dim = int(config.get("attn_embed_dim", 64))
    n_heads = int(config.get("attn_heads", 4))

    actors = {a: MAACActor(obs_dims[a], n_acts[a], actor_hidden).to(device) for a in names}
    critics = {
        a: AttentionCritic(i, names, obs_dims, n_acts, embed_dim, n_heads, critic_hidden).to(device)
        for i, a in enumerate(names)
    }
    target_actors = {a: MAACActor(obs_dims[a], n_acts[a], actor_hidden).to(device) for a in names}
    target_critics = {
        a: AttentionCritic(i, names, obs_dims, n_acts, embed_dim, n_heads, critic_hidden).to(device)
        for i, a in enumerate(names)
    }
    for a in names:
        target_actors[a].load_state_dict(actors[a].state_dict())
        target_critics[a].load_state_dict(critics[a].state_dict())

    opts_actor = {a: torch.optim.Adam(actors[a].parameters(), lr=config.get("lr_actor", 3e-4)) for a in names}
    opts_critic = {a: torch.optim.Adam(critics[a].parameters(), lr=config.get("lr_critic", 5e-4)) for a in names}

    cfg_internal = {**config, "_names": names, "_n_acts": n_acts}

    (out / "config.json").write_text(json.dumps(_to_python(config), indent=2), encoding="utf-8")

    episode, steps, ep_seed = 0, 0, config["seed"]
    returns = dict.fromkeys(names, 0.0)
    metrics = (out / "episodes.csv").open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(metrics, fieldnames=["episode", "steps"] + names)
    writer.writeheader()

    action_counts = {
        a: np.zeros(n_acts[a], dtype=np.int64)
        for a in names
    }
    random_action_counts = {
        a: np.zeros(n_acts[a], dtype=np.int64)
        for a in names
    }
    policy_action_counts = {
        a: np.zeros(n_acts[a], dtype=np.int64)
        for a in names
    }

    try:
        while steps < config["total_steps"]:
            buf = {k: [] for k in ("obs", "act", "rew", "next_obs", "term", "end")}
            horizon = min(config.get("rollout_steps", 256), config["total_steps"] - steps)
            for _ in range(horizon):
                acts = {}
                random_actions_this_step = {}
                with torch.no_grad():
                    for a in names:
                        local = torch.as_tensor(
                            obs[a], dtype=torch.float32, device=device
                        )

                        # 使用你现有的 epsilon 计算代码
                        epsilon_start = float(cfg_internal.get("epsilon_start", 0.2))
                        epsilon_final = float(cfg_internal.get("epsilon_final", 0.05))
                        epsilon_decay_steps = int(
                            cfg_internal.get("epsilon_decay_steps", 100000)
                        )
                        frac = min(1.0, steps / max(1, epsilon_decay_steps))
                        epsilon = epsilon_start + frac * (
                            epsilon_final - epsilon_start
                        )

                        if np.random.rand() < epsilon:
                            acts[a] = int(np.random.randint(0, n_acts[a]))
                            random_actions_this_step[a] = True
                        else:
                            acts[a] = int(
                                Categorical(logits=actors[a](local)).sample()
                            )
                            random_actions_this_step[a] = False

                        # 统计最终执行动作，以及动作来源
                        action_counts[a][acts[a]] += 1
                        if random_actions_this_step[a]:
                            random_action_counts[a][acts[a]] += 1
                        else:
                            policy_action_counts[a][acts[a]] += 1
                
                next_obs, rewards, terminated, truncated, _ = env.step(acts)

                if any(float(rewards[a]) != 0.0 for a in names):
                    nonzero_reward_steps += 1

                if (
                    nonzero_reward_steps != last_reported_nonzero_reward_steps
                    and (
                        nonzero_reward_steps <= 20
                        or nonzero_reward_steps % 100 == 0
                    )
                ):
                    print(
                        f"nonzero_reward_steps={nonzero_reward_steps}",
                        flush=True,
                    )
                    last_reported_nonzero_reward_steps = nonzero_reward_steps
                
                raw_rewards = {
                    a: float(rewards[a])
                    for a in names
                }

                if cfg_internal.get("shared_reward", False):
                    team_reward = sum(raw_rewards.values()) / len(names)
                    train_rewards = {
                        a: team_reward
                        for a in names
                    }
                else:
                    train_rewards = raw_rewards
                    
                end = all(terminated[a] or truncated[a] for a in names)
                term = all(terminated[a] or truncated[a] for a in names)
                
                reward_scale = cfg_internal.get("reward_scale", 10.0)

                buf["obs"].append({a: np.asarray(obs[a], dtype=np.float32) for a in names})
                buf["act"].append({a: np.int64(acts[a]) for a in names})
                # === 改变这里：为每个 Agent 存下自己的独立奖励 ===
                buf["rew"].append({a: np.float32(train_rewards[a] / reward_scale) for a in names})
                buf["next_obs"].append({a: np.asarray(next_obs[a], dtype=np.float32) for a in names})
                buf["term"].append(np.float32(term))
                buf["end"].append(np.float32(end))

                for a in names:
                    returns[a] += float(rewards[a])
                obs = next_obs
                steps += 1
                if end:
                    episode += 1
                    writer.writerow({"episode": episode, "steps": steps, **returns})
                    metrics.flush()
                    returns = dict.fromkeys(names, 0.0)
                    ep_seed += 1
                    obs, _ = env.reset(seed=ep_seed)
                    if steps >= config["total_steps"]:
                        break

            print(f"steps={steps} action_counts:", flush=True)
            for a in names:
                print(
                    f"  {a}: executed={action_counts[a].tolist()} "
                    f"random={random_action_counts[a].tolist()} "
                    f"policy={policy_action_counts[a].tolist()}",
                    flush=True,
                )
                        
            if not buf["rew"]:
                break

            batch = {
                "obs": {
                    a: torch.as_tensor(np.stack([b[a] for b in buf["obs"]]), dtype=torch.float32, device=device)
                    for a in names
                },
                "act": {
                    a: torch.tensor([b[a] for b in buf["act"]], dtype=torch.long, device=device)
                    for a in names
                },
                # === 改变这里：将独立奖励转成 (B, N_agents) 矩阵 ===
                "rew": torch.tensor([[b[a] for a in names] for b in buf["rew"]], dtype=torch.float32, device=device),
                "next_obs": {
                    a: torch.as_tensor(np.stack([b[a] for b in buf["next_obs"]]), dtype=torch.float32, device=device)
                    for a in names
                },
                "term": torch.tensor(buf["term"], dtype=torch.float32, device=device),
                "end": torch.tensor(buf["end"], dtype=torch.float32, device=device),
            }
            
            update_epochs = int(cfg_internal.get("update_epochs", 1))
            for _ in range(update_epochs):
                stats = maac_update(
                    actors, critics, target_actors, target_critics,
                    opts_actor, opts_critic, batch, cfg_internal,
                )
            
            print(f"steps={steps} episodes={episode} {stats}", flush=True)

        torch.save(
            {
                "config": _to_python(config),
                "steps": int(steps),
                "agents": {a: p.state_dict() for a, p in actors.items()},
                "critics": {a: p.state_dict() for a, p in critics.items()},
                "obs_dims": obs_dims,    # 保存字典
                "n_acts": n_acts,        # 保存字典
            },
            out / "model.pt",
        )
    finally:
        metrics.close()
        env.close()

    return out / "model.pt"


def load_policy(checkpoint, env, observations):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    names = sorted(observations.keys())
    
    # 兼容旧版本的 checkpoint
    if "obs_dims" in data:
        obs_dims = data["obs_dims"]
        n_acts = data["n_acts"]
    else:
        obs_dim = data["obs_dim"]
        n_actions = data["n_actions"]
        obs_dims = {a: obs_dim for a in names}
        n_acts = {a: n_actions for a in names}

    hidden = data["config"].get("actor_hidden", 64)
    actors = {a: MAACActor(obs_dims[a], n_acts[a], hidden) for a in names}
    for a, m in actors.items():
        m.load_state_dict(data["agents"][a])
        m.eval()
    return actors, data

"""COMA 训练循环：集中式 Critic + 反事实基线 + 分布式 Actor。"""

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

# ----------------------------- 网络 -----------------------------

def mlp(n_in, n_out, hidden):
    return nn.Sequential(
        nn.Linear(n_in, hidden), nn.Tanh(),
        nn.Linear(hidden, hidden), nn.Tanh(),
        nn.Linear(hidden, n_out),
    )

def _to_python(obj):
    """递归把 numpy 标量转成 Python 原生类型，让 weights_only=True 能加载。"""
    if isinstance(obj, dict):
        return {k: _to_python(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_python(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    return obj

class COMAActor(nn.Module):
    """暴露 .actor 属性，方便 COMAPolicy 写成与 PPOPolicy 同构的形式。"""

    def __init__(self, obs_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = mlp(obs_dim, n_actions, hidden)

    def forward(self, obs):
        return self.actor(obs)


class COMACritic(nn.Module):
    """集中式 Q(所有 obs 拼接, 所有动作 one-hot 拼接) -> (B, N_agents)。"""

    def __init__(self, total_obs_dim, total_act_dim, n_agents, hidden=128):
        super().__init__()
        in_dim = total_obs_dim + total_act_dim
        self.net = mlp(in_dim, n_agents, hidden)

    def forward(self, all_obs, all_actions_onehot):
        return self.net(torch.cat([all_obs, all_actions_onehot], dim=-1)) # (B, N_agents)


def _joint_actions_onehot(acts_dict, names, n_acts):
    """根据每个 Agent 自己的动作数进行 One-hot 并拼接。"""
    return torch.cat(
        [F.one_hot(acts_dict[a].long(), n_acts[a]).float() for a in names], dim=-1
    )


# ----------------------------- 更新 -----------------------------

def coma_update(actors, critic, target_critic, opt_actor, opt_critic, batch, cfg):
    names = cfg["_names"]
    n_acts = cfg.get("_n_acts")
    if n_acts is None:
        n_acts = {
            a: actors[a].actor[-1].out_features
            for a in names
        }
    gamma = cfg["gamma"]
    tau = cfg["tau"]
    entropy_coef = float(cfg.get("entropy_coef", 0.0))

    obs = batch["obs"]            # dict[a -> (H, obs_dim)]
    acts = batch["act"]           # dict[a -> (H,)] int64
    rews = batch["rew"]           # (H, N_agents) 每个 Agent 独立的奖励
    next_obs = batch["next_obs"]
    term = batch["term"]          # (H,) 真正终止

    all_obs = torch.cat([obs[a] for a in names], dim=-1)
    all_next_obs = torch.cat([next_obs[a] for a in names], dim=-1)
    all_act_oh = _joint_actions_onehot(acts, names, n_acts)

    # ---- 1) Critic TD 更新 ----
    q_all = critic(all_obs, all_act_oh)  # (H, N_agents)
    
    with torch.no_grad():
        next_acts = {}
        for a in names:
            logits = actors[a].actor(next_obs[a])
            next_acts[a] = torch.distributions.Categorical(logits=logits).sample()
        next_oh = _joint_actions_onehot(next_acts, names, n_acts)
        next_q_all = target_critic(all_next_obs, next_oh) # (H, N_agents)
        
        # 每个 Agent 用自己的奖励算自己的 Target Q
        target_q_all = rews + gamma * (1.0 - term.unsqueeze(-1)) * next_q_all

    critic_loss = (q_all - target_q_all).square().mean()
    opt_critic.zero_grad()
    critic_loss.backward()
    nn.utils.clip_grad_norm_(critic.parameters(), 10.0)
    opt_critic.step()

    # ---- 2) 反事实基线 ----
    with torch.no_grad():
        baselines = {}
        for i, a in enumerate(names):
            cf_qs = []
            # 根据该 Agent 自己的动作空间大小进行遍历
            for u in range(n_acts[a]):
                cf_acts = {b: acts[b] for b in names}
                cf_acts[a] = torch.full_like(acts[a], u)
                cf_oh = _joint_actions_onehot(cf_acts, names, n_acts)
                # 只取该 Agent 对应的 Q 值列
                cf_qs.append(critic(all_obs, cf_oh)[:, i]) 
            
            cf_qs = torch.stack(cf_qs, dim=-1)                 # (H, n_acts[a])
            pi_a = F.softmax(actors[a](obs[a]), dim=-1)        # (H, n_acts[a])
            baselines[a] = (pi_a * cf_qs).sum(-1)              # (H,)

    # ---- 3) Actor 更新（REINFORCE 形式的反事实优势）----
    actor_loss = 0.0
    for i, a in enumerate(names):
        logits = actors[a](obs[a])
        log_pi = F.log_softmax(logits, dim=-1).gather(
            -1, acts[a].long().unsqueeze(-1)
        ).squeeze(-1)
        
        # 提取该 Agent 对应的当前 Q 值
        q_current = q_all[:, i].detach()
        adv = (q_current - baselines[a]).detach()
        if adv.numel() > 1:
            adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
            
        entropy = -(F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1)).sum(-1)
        actor_loss = actor_loss - (log_pi * adv).mean() - entropy_coef * entropy.mean()

    # 让不同 Agent 数量下的 Actor 梯度尺度保持一致
    actor_loss = actor_loss / len(names)

    opt_actor.zero_grad()
    actor_loss.backward()
    nn.utils.clip_grad_norm_(
        [p for a in names for p in actors[a].parameters()], 10.0
    )
    opt_actor.step()

    # ---- 4) 软更新目标 Critic ----
    with torch.no_grad():
        for p, tp in zip(critic.parameters(), target_critic.parameters()):
            tp.data.mul_(1 - tau).add_(tau * p.data)

    return {
        "critic_loss": float(critic_loss.detach()),
        "actor_loss": float(actor_loss.detach()),
        "q_mean": float(q_all.mean().detach()),
    }


# ----------------------------- 主循环 -----------------------------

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
    total_obs_dim = sum(obs_dims.values())
    total_act_dim = sum(n_acts.values())

    actors = {
        a: COMAActor(obs_dims[a], n_acts[a], config.get("actor_hidden", 64)).to(device)
        for a in names
    }
    critic_hidden = config.get("critic_hidden", 128)
    critic = COMACritic(total_obs_dim, total_act_dim, len(names), critic_hidden).to(device)
    target_critic = COMACritic(total_obs_dim, total_act_dim, len(names), critic_hidden).to(device)
    target_critic.load_state_dict(critic.state_dict())

    opt_actor = torch.optim.Adam(
        [p for a in names for p in actors[a].parameters()],
        lr=config.get("lr_actor", 3e-4),
    )
    opt_critic = torch.optim.Adam(critic.parameters(), lr=config.get("lr_critic", 5e-4))

    cfg_internal = {**config, "_names": names, "_n_acts": n_acts}

    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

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
            update_epochs = int(cfg_internal.get("update_epochs", 4))
            for _ in range(update_epochs):
                stats = coma_update(
                    actors, critic, target_critic, opt_actor, opt_critic, batch, cfg_internal
                )
            print(f"steps={steps} episodes={episode} {stats}", flush=True)

        torch.save(
            {
                "config": _to_python(config),
                "steps": int(steps),
                "agents": {a: p.state_dict() for a, p in actors.items()},
                "critic": critic.state_dict(),
                "obs_dims": obs_dims,      # 保存字典
                "n_acts": n_acts,          # 保存字典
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
    
    # 兼容旧版本的 checkpoint (如果有的话)
    if "obs_dims" in data:
        obs_dims = data["obs_dims"]
        n_acts = data["n_acts"]
    else:
        obs_dim = data["obs_dim"]
        n_actions = data["n_actions"]
        obs_dims = {a: obs_dim for a in names}
        n_acts = {a: n_actions for a in names}

    hidden = data["config"].get("actor_hidden", 64)
    actors = {a: COMAActor(obs_dims[a], n_acts[a], hidden) for a in names}
    
    for a, m in actors.items():
        m.load_state_dict(data["agents"][a])
        m.eval()
    return actors, data

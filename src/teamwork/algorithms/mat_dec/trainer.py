"""On-policy PPO training for MAT-Dec's local actors and Transformer critic."""

import csv
import hashlib
import importlib.metadata
import json
import math
import random
from copy import deepcopy
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from ...algorithms.baselines import baseline_actions
from ...evaluation.metrics import resolved_env_kwargs
from ...experiments.runner import seed_all
from ..grid_feedback import (
    grid_exploration,
    grid_exploration_cost,
    grid_feedback,
    validate_grid_exploration,
    validate_grid_feedback,
)
from ..physical_actions import action_mask, mask_scores
from ..reward_shaping import OnlineRewardShaping, validate_reward_shaping
from ..spread_landmark_scorer import validate_landmark_scorer
from ..tag_action_scorer import validate_tag_action_scorer
from ..tag_evasion_model import validate_evasion_encoder
from ..tag_self_play import tag_opponent_pool
from ..tag_symmetry import tag_training_environment, validate_tag_training_symmetry
from ..training import (
    learning_teams,
    tag_episode_opponent,
    tag_first_capture,
    validate_tag_random_opponent_mix,
    validate_tag_rule_opponent,
    validate_tag_survival,
    validate_training_scope,
    with_opponent_actions,
)
from ..vdn_mat_dec.environments import make_env
from .model import create_model

REFERENCE_COMMIT = "be3ff49c8264d454c1fe2c41582aa2bfc98498c8"
_DEFAULTS = {
    "algorithm": "mat_dec",
    "seed": 0,
    "device": "cpu",
    "embedding_dim": 64,
    "num_heads": 1,
    "num_blocks": 1,
    "share_actor": False,
    "team_reward": "mean",
    "rollout_steps": 256,
    "batch_size": 64,
    "epochs": 4,
    "lr": 3e-4,
    "gamma": 0.99,
    "gae_lambda": 0.95,
    "clip": 0.2,
    "value_clip": True,
    "entropy_coef": 0.01,
    "value_coef": 0.5,
    "max_grad_norm": 0.5,
}
DEFAULTS = _DEFAULTS
_UPDATE_FIELDS = [
    "steps",
    "rollout",
    "update",
    "loss",
    "policy_loss",
    "value_loss",
    "entropy",
    "approx_kl",
    "clip_fraction",
    "grad_norm",
]


def resolve_config(config):
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary")
    config = deepcopy({**_DEFAULTS, **config})
    if config["algorithm"] != "mat_dec":
        raise ValueError("Algorithm configuration does not match MAT-Dec")
    settings = config.get("env_kwargs", {})
    if not isinstance(settings, dict) or any(not isinstance(key, str) for key in settings):
        raise TypeError("env_kwargs must be a dictionary with string keys")
    validate_training_scope(config)
    validate_tag_random_opponent_mix(config)
    validate_tag_training_symmetry(config)
    validate_evasion_encoder(config)
    validate_tag_rule_opponent(config)
    validate_reward_shaping(config)
    validate_grid_feedback(config)
    validate_grid_exploration(config)
    load_heads = config.get("warehouse_load_heads", False)
    if type(load_heads) is not bool or load_heads and config["env"] != "rware":
        raise ValueError("Warehouse load heads require RWARE")
    relative = config.get("lbf_relative_observation", False)
    if type(relative) is not bool or (relative and config["env"] != "lbf"):
        raise ValueError("LBF relative observations require a boolean option and LBF")
    validate_landmark_scorer(config)
    validate_tag_action_scorer(config)
    validate_tag_survival(config)
    for key in (
        "total_steps",
        "embedding_dim",
        "num_heads",
        "num_blocks",
        "rollout_steps",
        "batch_size",
        "epochs",
    ):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        config[key] = int(value)
    if isinstance(config["seed"], bool) or not isinstance(config["seed"], Integral):
        raise TypeError("seed must be a nonnegative integer")
    if not 0 <= config["seed"] <= 2**32 - 1:
        raise ValueError("seed must fit an unsigned 32-bit integer")
    config["seed"] = int(config["seed"])
    if "episode_seed_start" in config:
        episode_seed = config["episode_seed_start"]
        if type(episode_seed) is not int or episode_seed < 0:
            raise ValueError("episode_seed_start must be a nonnegative integer")
    if config["embedding_dim"] % config["num_heads"]:
        raise ValueError("embedding_dim must be divisible by num_heads")
    for key in ("share_actor", "value_clip"):
        if not isinstance(config[key], bool):
            raise TypeError(f"{key} must be a boolean")
    if config["team_reward"] not in {"mean", "sum"}:
        raise ValueError("team_reward must be 'mean' or 'sum'")
    local_weight = config.get("local_reward_weight", 0.0)
    if type(local_weight) not in (int, float) or not 0 <= local_weight <= 1:
        raise ValueError("local_reward_weight must be in [0, 1]")
    spread_local_credit = config["env"] == "spread" and config.get("spread_stability_bonus", 0.0)
    if local_weight and (
        config["team_reward"] != "mean" or (config["env"] != "rware" and not spread_local_credit)
    ):
        raise ValueError("local_reward_weight requires mean reward and RWARE or Spread stability")
    for key in (
        "lr",
        "gamma",
        "gae_lambda",
        "clip",
        "entropy_coef",
        "value_coef",
        "max_grad_norm",
    ):
        if isinstance(config[key], bool) or not isinstance(config[key], Real):
            raise TypeError(f"{key} must be a finite number")
        config[key] = float(config[key])
        if not math.isfinite(config[key]):
            raise ValueError(f"{key} must be finite")
    if config["lr"] <= 0 or config["max_grad_norm"] <= 0:
        raise ValueError("lr and max_grad_norm must be positive")
    if not 0 <= config["gamma"] <= 1 or not 0 <= config["gae_lambda"] <= 1:
        raise ValueError("gamma and gae_lambda must be in [0, 1]")
    if not 0 < config["clip"] < 1:
        raise ValueError("clip must be in (0, 1)")
    if config["entropy_coef"] < 0 or config["value_coef"] < 0:
        raise ValueError("Loss coefficients must be nonnegative")
    config["env_kwargs"] = resolved_env_kwargs(config["env"], settings)
    json.dumps(config, allow_nan=False)
    resolve_device(config["device"])
    return config


def resolve_device(value):
    if not isinstance(value, str):
        raise TypeError("MAT-Dec device must be cpu or an available cuda device")
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as error:
        raise ValueError("MAT-Dec device must be cpu or an available cuda device") from error
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("MAT-Dec device must be cpu or an available cuda device")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError("MAT-Dec CUDA device is not available")
    return device


def compute_gae(rewards, values, next_values, terminated, episode_end, gamma, gae_lambda):
    """Bootstrap at time limits and stop the GAE recursion at every episode boundary.

    Rewards and values have shape [time, agent]. Both boundary flags have shape [time].
    """
    advantages = torch.empty_like(values)
    trace = torch.zeros_like(values[0])
    for time in range(len(values) - 1, -1, -1):
        delta = rewards[time] + gamma * (1 - terminated[time]) * next_values[time] - values[time]
        trace = delta + gamma * gae_lambda * (1 - episode_end[time]) * trace
        advantages[time] = trace
    return advantages, advantages + values


def clipped_policy_loss(new_log_probs, old_log_probs, advantages, clip):
    """Compute the PPO loss with a separate probability ratio for each agent."""
    ratio = (new_log_probs - old_log_probs).exp()
    return -torch.minimum(ratio * advantages, ratio.clamp(1 - clip, 1 + clip) * advantages).mean()


def _optimize(model, optimizer, observations, batch, config):
    advantages, returns = compute_gae(
        batch["rewards"],
        batch["values"],
        batch["next_values"],
        batch["terminated"],
        batch["episode_end"],
        config["gamma"],
        config["gae_lambda"],
    )
    owned = batch.get("owned")
    if owned is not None:
        advantages, returns = advantages[owned], returns[owned]
        observations = {agent: local[owned] for agent, local in observations.items()}
        batch = {key: value[owned] for key, value in batch.items()}
    if not len(advantages):
        return
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-5)
    model.train()
    for _ in range(config["epochs"]):
        # Shuffle time steps, keeping teammates together so the critic can attend to them.
        order = torch.randperm(len(advantages), device=advantages.device)
        for indices in order.split(config["batch_size"]):
            current = {agent: obs[indices] for agent, obs in observations.items()}
            legal = batch.get("action_masks")
            costs = batch.get("exploration_costs")
            statistics_options = {"exploration_costs": costs[indices]} if costs is not None else {}
            log_probs, entropies = model.action_statistics(
                current,
                batch["actions"][indices],
                legal[indices] if legal is not None else None,
                **statistics_options,
            )
            old_log_probs = batch["log_probs"][indices]
            policy_loss = clipped_policy_loss(
                log_probs, old_log_probs, advantages[indices], config["clip"]
            )
            values = model.values(current)
            value_error = (values - returns[indices]).square()
            if config["value_clip"]:
                old_values = batch["values"][indices]
                clipped = old_values + (values - old_values).clamp(-config["clip"], config["clip"])
                value_error = torch.maximum(value_error, (clipped - returns[indices]).square())
            value_loss = 0.5 * value_error.mean()
            entropy = entropies.mean()
            loss = (
                policy_loss + config["value_coef"] * value_loss - config["entropy_coef"] * entropy
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite MAT-Dec PPO loss")
            optimizer.zero_grad()
            loss.backward()
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(), config["max_grad_norm"], error_if_nonfinite=True
            )
            optimizer.step()
            with torch.no_grad():
                log_ratio = log_probs - old_log_probs
                ratio = log_ratio.exp()
                statistics = {
                    "loss": float(loss),
                    "policy_loss": float(policy_loss),
                    "value_loss": float(value_loss),
                    "entropy": float(entropy),
                    "approx_kl": float(((ratio - 1) - log_ratio).mean()),
                    "clip_fraction": float(((ratio - 1).abs() > config["clip"]).float().mean()),
                    "grad_norm": float(grad_norm),
                }
            yield statistics


def _local_tensors(observations, names, device):
    # Copy before stepping because a simulator may reuse NumPy observation arrays.
    return {
        agent: torch.tensor(np.asarray(observations[agent]), dtype=torch.float32, device=device)
        for agent in names
    }


def _provenance(config, device):
    versions = {}
    for package in ("torch", "numpy", "pettingzoo", "mpe2", "lbforaging", "rware"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    directory = Path(__file__).parent
    return {
        "algorithm": "mat_dec",
        "implementation": "project MAT-Dec adaptation; local MLP actors and Transformer critic",
        "reference": "https://arxiv.org/abs/2205.14953",
        "reference_code_commit": REFERENCE_COMMIT,
        "execution_information": "own local observation only; no action conditioning",
        "critic_information": "joint local observations during training only",
        "team_reward": config["team_reward"],
        "reward_formula": f"{config['team_reward']}_i(environment_reward_i)",
        "steps_unit": "joint environment transitions",
        "device": str(device),
        "source_sha256": hashlib.sha256(
            b"".join(
                (directory / name).read_bytes()
                for name in ("model.py", "trainer.py", "algorithm.py")
            )
        ).hexdigest(),
        "packages": versions,
    }


def train(config, out):
    config = resolve_config(config)
    device = torch.device(config["device"])
    seed_all(config["seed"])
    env = make_env(config["env"], **config["env_kwargs"])
    try:
        env = tag_training_environment(env, config)
        return _train(config, Path(out), device, env)
    finally:
        env.close()


def _train(config, out, device, env):
    episode_seed = config.get("episode_seed_start", config["seed"])
    observations, _ = env.reset(seed=episode_seed)
    opponent_rng = random.Random(config["seed"] + 310_003)
    episode_opponent = tag_episode_opponent(config, opponent_rng)
    physical_mask = action_mask(env, config)
    feedback = grid_feedback(env, config)
    exploration_bias = grid_exploration(env, config)
    predator_names = (
        tuple(agent for agent, predator in env.policy_metadata["roles"].items() if predator)
        if config.get("tag_survival_training")
        else ()
    )
    rule_probability = validate_tag_rule_opponent(config)
    rule_opponent = random.random() < rule_probability
    shaping = (
        OnlineRewardShaping(env, config, observations)
        if any(
            config.get(key)
            for key in (
                "progress_bonus",
                "exploration_bonus",
                "tag_contact_bonus",
                "tag_distance_reward",
                "tag_prey_progress_bonus",
                "tag_prey_capture_penalty",
                "tag_safety_reward",
                "tag_survival_training",
                "tag_pursuit_feedback",
                "warehouse_pickup_bonus",
                "warehouse_route_bonus",
                "spread_coverage_bonus",
                "spread_full_coverage_bonus",
                "spread_distinct_choice_bonus",
                "spread_collision_penalty",
                "spread_stability_bonus",
                "warehouse_requested_drop_penalty",
            )
        )
        else None
    )
    teams = learning_teams(env, config)
    names = [agent for members in teams.values() for agent in members]
    environment_names = list(env.possible_agents)
    models = {
        team: create_model(env, observations, config, device, agents=members)
        for team, members in teams.items()
    }
    if config.get("warm_start_checkpoint"):
        checkpoint = Path(config["warm_start_checkpoint"])
        if config["env"] != "rware":
            raise ValueError("MAT-Dec warm starts require RWARE")
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        expected = config.get("warm_start_sha256")
        if expected is not None and expected != digest:
            raise ValueError("MAT-Dec warm-start checkpoint checksum differs from the config")
        pretrained, saved = load_checkpoint(checkpoint, env, observations)
        original = saved["config"]
        if (
            original["env"] != "rware"
            or resolved_env_kwargs("rware", original.get("env_kwargs")) != config["env_kwargs"]
            or original.get("physical_action_mask", False)
            != config.get("physical_action_mask", False)
            or pretrained.spec != models["all"].spec
        ):
            raise ValueError(
                "MAT-Dec warm-start checkpoint must match RWARE settings and action spaces"
            )
        models["all"].load_state_dict(pretrained.state_dict())
        config["warm_start_sha256"] = digest
    optimizers = {
        team: torch.optim.Adam(model.parameters(), lr=config["lr"])
        for team, model in models.items()
    }
    actors = {agent: model for model in models.values() for agent in model.names}
    batched_movement = config.get("spread_directional_movement") and config["share_actor"]
    pool = tag_opponent_pool(
        config, {team: dict.fromkeys(model.names, model) for team, model in models.items()}
    )
    frozen_team, frozen = None, {}
    updates_by_team = dict.fromkeys(teams, 0)
    for index, agent in enumerate(environment_names):
        env.action_space(agent).seed(config["seed"] + index)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "provenance.json").write_text(
        json.dumps({**_provenance(config, device), "training_teams": teams}, indent=2),
        encoding="utf-8",
    )
    steps, episodes, rollouts, updates = 0, 0, 0, 0
    episode_returns = dict.fromkeys(environment_names, 0.0)
    stats = None
    aggregate = np.mean if config["team_reward"] == "mean" else np.sum
    local_weight = config.get("local_reward_weight", 0.0)
    with (
        (out / "episodes.csv").open("w", newline="", encoding="utf-8") as episode_file,
        (out / "updates.csv").open("w", newline="", encoding="utf-8") as update_file,
    ):
        episode_writer = csv.DictWriter(
            episode_file, fieldnames=["episode", "steps", *environment_names]
        )
        episode_writer.writeheader()
        fields = [*_UPDATE_FIELDS, "team"] if len(teams) > 1 else _UPDATE_FIELDS
        update_writer = csv.DictWriter(update_file, fieldnames=fields)
        update_writer.writeheader()
        while steps < config["total_steps"]:
            horizon = min(config["rollout_steps"], config["total_steps"] - steps)
            observation_buffer = {agent: [] for agent in names}
            storage = {
                key: []
                for key in (
                    "actions",
                    "log_probs",
                    "values",
                    "next_values",
                    "rewards",
                    "terminated",
                    "episode_end",
                )
            }
            ownership = {team: [] for team in teams} if pool or rule_probability else {}
            if physical_mask:
                storage["action_masks"] = []
            if exploration_bias:
                storage["exploration_costs"] = []
            for model in models.values():
                model.eval()
            for _ in range(horizon):
                local = _local_tensors(observations, names, device)
                with torch.no_grad():
                    values = torch.cat([model.values(local) for model in models.values()])
                    legal = (
                        [physical_mask(observations[agent]) for agent in names]
                        if physical_mask
                        else [None] * len(names)
                    )
                    if exploration_bias:
                        exploration_costs = torch.as_tensor(
                            np.stack(
                                [
                                    grid_exploration_cost(
                                        exploration_bias, observations[a], steps, config
                                    )
                                    for a in names
                                ]
                            ),
                            device=device,
                        )
                        storage["exploration_costs"].append(exploration_costs)
                    else:
                        exploration_costs = [0.0] * len(names)
                    if batched_movement:
                        distribution = Categorical(logits=models["all"].shared_logits(local))
                        action_tensor = distribution.sample()
                        log_probs = distribution.log_prob(action_tensor)
                    else:
                        distributions = [
                            Categorical(
                                logits=mask_scores(
                                    frozen.get(agent, actors[agent]).local_logits(
                                        agent, local[agent]
                                    )
                                    - cost,
                                    mask,
                                )
                            )
                            for agent, mask, cost in zip(
                                names, legal, exploration_costs, strict=True
                            )
                        ]
                        if physical_mask:
                            storage["action_masks"].append(
                                torch.as_tensor(np.stack(legal), device=device)
                            )
                        action_tensor = torch.stack(
                            [distribution.sample() for distribution in distributions]
                        )
                        log_probs = torch.stack(
                            [
                                distribution.log_prob(action_tensor[index])
                                for index, distribution in enumerate(distributions)
                            ]
                        )
                actions = {agent: int(action_tensor[index]) for index, agent in enumerate(names)}
                if rule_opponent:
                    rule_actions = baseline_actions(env, observations, "rule")
                    actions.update({agent: rule_actions[agent] for agent in teams["predators"]})
                if config.get("train_opponent"):
                    actions = with_opponent_actions(
                        env, observations, actions, config, opponent=episode_opponent
                    )
                shaping_inputs = (
                    {"actions": actions}
                    if config.get("spread_distinct_choice_bonus")
                    or config.get("tag_pursuit_feedback")
                    else {}
                )
                next_observations, rewards, terminated, truncated, _ = env.step(actions)
                endings = [terminated[agent] or truncated[agent] for agent in environment_names]
                end = all(endings)
                if (any(endings) and not end) or (
                    not end and set(env.agents) != set(environment_names)
                ):
                    raise ValueError("MAT-Dec requires a fixed population with joint episode ends")
                captured = tag_first_capture(config, rewards, predator_names)
                if captured:
                    end = True
                    terminated = dict.fromkeys(environment_names, True)
                if not set(names).issubset(next_observations):
                    raise ValueError(
                        "MAT-Dec requires final observations, including at time limits"
                    )
                terminal = end and any(terminated[agent] for agent in names)
                with torch.no_grad():
                    if terminal:
                        next_values = torch.zeros_like(values)
                    else:
                        following = _local_tensors(next_observations, names, device)
                        next_values = torch.cat(
                            [model.values(following) for model in models.values()]
                        )
                learning_rewards = (
                    shaping.rewards(rewards, next_observations, terminated, **shaping_inputs)
                    if shaping
                    else rewards
                )
                if feedback:
                    learning_rewards = feedback.shape(
                        learning_rewards,
                        observations,
                        next_observations,
                        actions,
                    )
                reward_values = []
                for members in teams.values():
                    individual = [float(learning_rewards[agent]) for agent in members]
                    reward = float(aggregate(individual))
                    reward_values.extend(
                        (1 - local_weight) * reward + local_weight * value for value in individual
                    )
                for agent in names:
                    observation_buffer[agent].append(local[agent])
                for agent in environment_names:
                    episode_returns[agent] += float(rewards[agent])
                for key, value in (
                    ("actions", action_tensor),
                    ("log_probs", log_probs),
                    ("values", values),
                    ("next_values", next_values),
                    ("rewards", reward_values),
                    ("terminated", float(terminal)),
                    ("episode_end", float(end)),
                ):
                    storage[key].append(value)
                for team, owned in ownership.items():
                    owned.append(
                        team != frozen_team and not (rule_opponent and team == "predators")
                    )
                observations = next_observations
                steps += 1
                if end:
                    episodes += 1
                    episode_writer.writerow(
                        {"episode": episodes, "steps": steps, **episode_returns}
                    )
                    episode_file.flush()
                    episode_returns = dict.fromkeys(environment_names, 0.0)
                    episode_seed += 1
                    if steps < config["total_steps"]:
                        observations, _ = env.reset(seed=episode_seed)
                        episode_opponent = tag_episode_opponent(config, opponent_rng)
                        if pool:
                            frozen_team, frozen = pool.episode(steps)
                        if rule_probability:
                            rule_opponent = random.random() < rule_probability
                        if shaping:
                            shaping.reset(observations)
                        if feedback:
                            feedback.reset()
            batch = {
                key: torch.stack(values)
                if isinstance(values[0], torch.Tensor)
                else torch.tensor(values, dtype=torch.float32, device=device)
                for key, values in storage.items()
            }
            joint_observations = {
                agent: torch.stack(values) for agent, values in observation_buffer.items()
            }
            rollouts += 1
            start = 0
            for team, model in models.items():
                stop = start + len(model.names)
                team_batch = {
                    key: value[:, start:stop] if value.ndim >= 2 else value
                    for key, value in batch.items()
                }
                if ownership:
                    team_batch["owned"] = torch.as_tensor(ownership[team], device=device)
                team_observations = {agent: joint_observations[agent] for agent in model.names}
                for stats in _optimize(
                    model, optimizers[team], team_observations, team_batch, config
                ):
                    updates += 1
                    updates_by_team[team] += 1
                    row = {"steps": steps, "rollout": rollouts, "update": updates, **stats}
                    if len(teams) > 1:
                        row["team"] = team
                    update_writer.writerow(row)
                start = stop
            update_file.flush()
            print(
                f"steps={steps} algorithm=mat_dec episodes={episodes} rollouts={rollouts} "
                f"updates={updates} loss={stats['loss']:.6f}",
                flush=True,
            )
    summary = {
        "steps": steps,
        "episodes": episodes,
        "rollouts": rollouts,
        "updates": updates,
        "updates_by_team": updates_by_team,
        "team_reward": config["team_reward"],
        "last_update": stats,
    }
    (out / "mat_dec_training.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if "all" in models:
        model = models["all"]
        spec, weights = model.spec, model.state_dict()
    else:
        spec = {"agents": names, "teams": {team: model.spec for team, model in models.items()}}
        weights = {team: model.state_dict() for team, model in models.items()}
    torch.save(
        {
            "config": config,
            "steps": steps,
            "updates": updates,
            "updates_by_team": updates_by_team,
            "rollouts": rollouts,
            "spec": spec,
            "model": weights,
        },
        out / "model.pt",
    )
    return out / "model.pt"


def load_checkpoint(checkpoint, env, observations):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = resolve_config({**data["config"], "device": "cpu"})
    if config["env"] == "tag":
        teams = learning_teams(env, config)
        models = {
            team: create_model(env, observations, config, agents=members).eval()
            for team, members in teams.items()
        }
        spec = {
            "agents": [agent for members in teams.values() for agent in members],
            "teams": {team: model.spec for team, model in models.items()},
        }
        if spec != data["spec"]:
            raise ValueError("MAT-Dec checkpoint teams or spaces do not match the environment")
        for team, model in models.items():
            model.load_state_dict(data["model"][team])
        return models, data
    model = create_model(env, observations, config).eval()
    if model.spec != data["spec"]:
        raise ValueError("MAT-Dec checkpoint spaces or agent order do not match the environment")
    model.load_state_dict(data["model"])
    return model, data

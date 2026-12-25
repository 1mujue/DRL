"""Train a VDN policy for each team using local observations.

Each team has its own replay buffer and reward. Training sums the action
values of agents on the same team. During execution, each agent selects
its action using only its own observation.
"""

import csv
import hashlib
import importlib.metadata
import json
import math
import random
from collections import deque
from copy import deepcopy
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import torch
from gymnasium.spaces import Box, Discrete
from torch import nn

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
from ..lbf_observation import LBFRelativeObservations
from ..physical_actions import action_mask, mask_scores
from ..reward_shaping import OnlineRewardShaping, validate_reward_shaping
from ..spread_landmark_scorer import LandmarkScorer, validate_landmark_scorer
from ..tag_action_scorer import TagActionScorer, TagPursuitScorer, validate_tag_action_scorer
from ..tag_evasion_model import TagDirectionalPolicy, TagEvasionEncoder, validate_evasion_encoder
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

_DEFAULTS = {
    "algorithm": "vdn",
    "seed": 0,
    "device": "cpu",
    "hidden_size": 64,
    "team_reward": "mean",
    "batch_size": 64,
    "warmup_steps": 256,
    "replay_capacity": 50_000,
    "update_frequency": 1,
    "target_update_frequency": 500,
    "log_frequency": 1_000,
    "lr": 3e-4,
    "gamma": 0.99,
    "epsilon_start": 1.0,
    "epsilon_end": 0.05,
    "epsilon_decay_steps": 50_000,
    "double_q": False,
    "n_step": 1,
    "positive_samples": 0,
    "exploration_hold_steps": 1,
    "share_q_network": False,
    "warehouse_local_td_weight": 0.0,
    "warehouse_load_heads": False,
}
DEFAULTS = _DEFAULTS


def _mlp(n_in, n_out, hidden_size):
    return nn.Sequential(
        nn.Linear(n_in, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, hidden_size),
        nn.ReLU(),
        nn.Linear(hidden_size, n_out),
    )


class WarehouseUtility(nn.Module):
    """Learn separate action advantages for the three observable load states."""

    def __init__(self, observation_size, action_count, hidden_size, height, width, sensor_range):
        super().__init__()
        self.action_count = action_count
        self.request_index = 8 + 7 * ((2 * sensor_range + 1) ** 2 // 2) + 6
        self.register_buffer("position_scale", torch.tensor([width - 1, height - 1]))
        self.values = _mlp(observation_size, 3 * action_count, hidden_size)

    def forward(self, observations):
        carrying = observations[..., 2] > 0.5
        requested = observations[..., self.request_index] > 0.5
        state = carrying.long() * (1 + requested.long())
        normalized = torch.cat(
            (observations[..., :2] / self.position_scale, observations[..., 2:]), dim=-1
        )
        values = self.values(normalized).unflatten(-1, (3, self.action_count))
        index = state[..., None, None].expand(*state.shape, 1, self.action_count)
        return values.gather(-2, index).squeeze(-2)


@dataclass
class Transition:
    observations: dict[str, np.ndarray]
    actions: dict[str, int]
    reward: float
    next_observations: dict[str, np.ndarray]
    terminated: bool
    horizon: int = 1
    positive: bool = False
    next_masks: dict[str, np.ndarray] | None = None
    local_rewards: tuple[float, ...] | None = None


class ReplayBuffer:
    def __init__(self, capacity, seed, positive_samples=0):
        if capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self.data = []
        self.position = 0
        self.random = random.Random(seed)
        self.positive = deque(maxlen=min(capacity, 4096))
        self.positive_samples = positive_samples

    def add(self, transition):
        if self.positive_samples and transition.positive:
            self.positive.append(transition)
        if len(self.data) < self.capacity:
            self.data.append(transition)
        else:
            self.data[self.position] = transition
        self.position = (self.position + 1) % self.capacity

    def sample(self, size):
        count = min(self.positive_samples, len(self.positive))
        positive = self.random.sample(list(self.positive), count) if count else []
        return self.random.sample(self.data, size - count) + positive

    def __len__(self):
        return len(self.data)


def create_q_networks(
    env,
    observations,
    device="cpu",
    hidden_size=64,
    agents=None,
    *,
    landmark_scorer=False,
    share_q_network=False,
    warehouse_load_heads=False,
    tag_action_scorer=False,
    prey_extended_motion=False,
    spread_landmark_context=False,
    tag_prey_pressure_features=False,
    lbf_relative_observation=False,
    spread_landmark_motion=False,
    tag_pursuit_scorer=False,
    tag_evasion_encoder=False,
    tag_directional_policy=False,
):
    """Build the local utility networks for the active agents."""
    networks = {}
    selected_agents = list(env.possible_agents if agents is None else agents)
    if (
        not selected_agents
        or len(set(selected_agents)) != len(selected_agents)
        or not set(selected_agents).issubset(env.possible_agents)
    ):
        raise ValueError("VDN agents must be a nonempty subset of the environment")
    for agent in selected_agents:
        space, observation_space = env.action_space(agent), env.observation_space(agent)
        if not isinstance(space, Discrete) or space.start != 0:
            raise ValueError("VDN requires zero-based discrete action spaces")
        if not isinstance(observation_space, Box) or len(observation_space.shape) != 1:
            raise ValueError("VDN requires one-dimensional vector observations")
        observation = np.asarray(observations[agent], dtype=np.float32)
        if observation.shape != observation_space.shape or not np.isfinite(observation).all():
            raise ValueError(f"Invalid VDN observation for {agent}")
        if share_q_network and networks:
            first = selected_agents[0]
            if (
                env.observation_space(first).shape != observation_space.shape
                or env.action_space(first).n != space.n
            ):
                raise ValueError("Shared utilities require identical observation and action sizes")
            networks[agent] = networks[first]
            continue
        if landmark_scorer:
            inputs = (
                LandmarkScorer.context_feature_count
                if spread_landmark_context
                else LandmarkScorer.feature_count
            )
            if spread_landmark_motion:
                inputs = LandmarkScorer.motion_feature_count
            scorer = _mlp(inputs, 1, hidden_size)
            network = LandmarkScorer(
                int(space.n),
                scorer,
                context=spread_landmark_context,
                motion=spread_landmark_motion,
            )
        elif tag_directional_policy:
            network = TagDirectionalPolicy(len(observation), hidden_size)
        elif tag_evasion_encoder:
            encoder = TagEvasionEncoder(env.policy_metadata["landmark_count"], len(observation))
            network = nn.Sequential(encoder, _mlp(encoder.output_size, int(space.n), hidden_size))
        elif tag_pursuit_scorer:
            network = TagPursuitScorer(
                _mlp(TagPursuitScorer.input_size, 1, hidden_size),
                env.policy_metadata["landmark_count"],
            )
        elif tag_action_scorer and not env.policy_metadata["roles"][agent]:
            size = (
                TagActionScorer.extended_input_size
                if prey_extended_motion
                else TagActionScorer.input_size
            )
            if tag_prey_pressure_features:
                size = TagActionScorer.pressure_input_size
            network = TagActionScorer(
                _mlp(size, 1, hidden_size),
                extended=prey_extended_motion,
                pressure=tag_prey_pressure_features,
                predator_count=len(env.possible_agents) - 1,
            )
        elif warehouse_load_heads:
            simulator = env.base.unwrapped
            if not simulator.fast_obs or simulator.msg_bits or simulator.normalised_coordinates:
                raise ValueError("Warehouse load heads require the standard local vector")
            network = WarehouseUtility(
                len(observation),
                int(space.n),
                hidden_size,
                *simulator.grid_size,
                simulator.sensor_range,
            )
        else:
            network = _mlp(len(observation), int(space.n), hidden_size)
        if lbf_relative_observation:
            if observation.size < 9 or env.base.unwrapped.field_size != (8, 8):
                raise ValueError(
                    "LBF relative observations require the 8x8 two-agent one-food vector"
                )
            network = nn.Sequential(LBFRelativeObservations(), network)
        networks[agent] = network.to(device)
    return networks


def _resolve_config(config):
    if not isinstance(config, dict):
        raise TypeError("config must be a dictionary")
    config = deepcopy({**_DEFAULTS, **config})
    if config["algorithm"] != "vdn":
        raise ValueError("Algorithm configuration does not match VDN")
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
    validate_landmark_scorer(config)
    validate_tag_action_scorer(config)
    validate_tag_survival(config)
    for key in (
        "total_steps",
        "hidden_size",
        "batch_size",
        "replay_capacity",
        "update_frequency",
        "target_update_frequency",
        "log_frequency",
        "epsilon_decay_steps",
        "n_step",
        "exploration_hold_steps",
    ):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{key} must be a positive integer")
        config[key] = int(value)
    if type(config["share_q_network"]) is not bool:
        raise ValueError("share_q_network must be boolean")
    relative_observation = config.get("lbf_relative_observation", False)
    if type(relative_observation) is not bool or (relative_observation and config["env"] != "lbf"):
        raise ValueError("LBF relative observations require a boolean option and LBF")
    if config["share_q_network"] and not (
        config.get("landmark_scorer", False)
        or config.get("spread_directional_movement")
        or config["env"] in {"rware", "lbf"}
        or (config["env"] == "tag" and config.get("train_team") == "predators")
    ):
        raise ValueError(
            "Shared utilities require the Spread scorer, RWARE, LBF, or single-team Tag pursuers"
        )
    if type(config["warehouse_load_heads"]) is not bool:
        raise ValueError("warehouse_load_heads must be boolean")
    if config["warehouse_load_heads"] and config["env"] != "rware":
        raise ValueError("warehouse_load_heads requires RWARE")
    local_td_weight = config["warehouse_local_td_weight"]
    if type(local_td_weight) not in (int, float) or not 0 <= local_td_weight <= 1:
        raise ValueError("warehouse_local_td_weight must be in [0, 1]")
    if local_td_weight and (
        config["env"] != "rware"
        or not config["share_q_network"]
        or config.get("env_kwargs", {}).get("reward_type", "INDIVIDUAL") != "INDIVIDUAL"
    ):
        raise ValueError(
            "Warehouse local TD requires shared utilities and individual simulator rewards"
        )
    if config["exploration_hold_steps"] > 1 and not config.get("landmark_scorer", False):
        raise ValueError("Sustained exploration requires the Spread scorer")
    for key in ("seed", "warmup_steps", "positive_samples"):
        value = config[key]
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{key} must be a nonnegative integer")
        config[key] = int(value)
    if "episode_seed_start" in config:
        episode_seed = config["episode_seed_start"]
        if type(episode_seed) is not int or episode_seed < 0:
            raise ValueError("episode_seed_start must be a nonnegative integer")
    if config["seed"] > 2**32 - 1:
        raise ValueError("seed must fit an unsigned 32-bit integer")
    if not isinstance(config["double_q"], bool):
        raise TypeError("double_q must be a boolean")
    if config["positive_samples"] >= config["batch_size"]:
        raise ValueError("positive_samples must leave room for uniform samples")
    if config["replay_capacity"] < config["batch_size"]:
        raise ValueError("replay_capacity must be >= batch_size")
    if config["team_reward"] not in {"mean", "sum"}:
        raise ValueError("team_reward must be 'mean' or 'sum'")
    for key in ("lr", "gamma", "epsilon_start", "epsilon_end"):
        if isinstance(config[key], bool) or not isinstance(config[key], Real):
            raise TypeError(f"{key} must be a finite number")
        value = float(config[key])
        if not math.isfinite(value):
            raise ValueError(f"{key} must be finite")
        config[key] = value
    if config["lr"] <= 0 or not 0 <= config["gamma"] <= 1:
        raise ValueError("lr must be positive and gamma must be in [0, 1]")
    if not 0 <= config["epsilon_end"] <= config["epsilon_start"] <= 1:
        raise ValueError("Require 0 <= epsilon_end <= epsilon_start <= 1")
    config["env_kwargs"] = resolved_env_kwargs(config["env"], settings)
    json.dumps(config, allow_nan=False)
    resolve_device(config["device"])
    return config


def resolve_device(value):
    if not isinstance(value, str):
        raise TypeError("VDN device must be cpu or an available cuda device")
    try:
        device = torch.device(value)
    except (TypeError, RuntimeError) as error:
        raise ValueError("VDN device must be cpu or an available cuda device") from error
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("VDN device must be cpu or an available cuda device")
    if device.type == "cuda" and (
        not torch.cuda.is_available()
        or (device.index is not None and device.index >= torch.cuda.device_count())
    ):
        raise ValueError("VDN CUDA device is not available")
    return device


def _team_reward(rewards, agents, mode):
    values = [float(rewards[agent]) for agent in agents]
    if mode == "mean":
        return float(np.mean(values))
    if mode == "sum":
        return float(np.sum(values))
    raise ValueError("team_reward must be 'mean' or 'sum'")


def _epsilon(config, step):
    start = float(config.get("epsilon_start", 1.0))
    end = float(config.get("epsilon_end", 0.05))
    decay = int(config.get("epsilon_decay_steps", 50_000))
    return max(end, start - (start - end) * step / decay)


def _shared_utilities(network, target, batch, names, device, double_q):
    states = np.stack([[item.observations[agent] for agent in names] for item in batch])
    next_states = np.stack([[item.next_observations[agent] for agent in names] for item in batch])
    actions = torch.tensor(
        [[item.actions[agent] for agent in names] for item in batch],
        dtype=torch.int64,
        device=device,
    )
    observations = torch.as_tensor(states, dtype=torch.float32, device=device)
    following = torch.as_tensor(next_states, dtype=torch.float32, device=device)
    utilities = network(observations).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
    masks = (
        None
        if batch[0].next_masks is None
        else np.stack([[item.next_masks[agent] for agent in names] for item in batch])
    )
    with torch.no_grad():
        next_scores = mask_scores(target(following), masks)
        if double_q:
            best = mask_scores(network(following), masks).argmax(dim=-1, keepdim=True)
            next_utilities = next_scores.gather(-1, best).squeeze(-1)
        else:
            next_utilities = next_scores.max(dim=-1).values
    return utilities, next_utilities


def _optimize(
    networks,
    targets,
    optimizer,
    batch,
    names,
    gamma,
    device,
    *,
    double_q=False,
    share_q_network=False,
    local_td_weight=0.0,
):
    rewards = torch.tensor([item.reward for item in batch], dtype=torch.float32, device=device)
    terminated = torch.tensor(
        [item.terminated for item in batch], dtype=torch.float32, device=device
    )
    if share_q_network:
        utilities, next_utilities = _shared_utilities(
            networks[names[0]], targets[names[0]], batch, names, device, double_q
        )
        joint_q = utilities.sum(dim=-1)
        joint_target = next_utilities.sum(dim=-1)
    else:
        joint_q = torch.zeros(len(batch), dtype=torch.float32, device=device)
        joint_target = torch.zeros(len(batch), dtype=torch.float32, device=device)
        for agent in names:
            observations = torch.as_tensor(
                np.stack([item.observations[agent] for item in batch]),
                dtype=torch.float32,
                device=device,
            )
            next_observations = torch.as_tensor(
                np.stack([item.next_observations[agent] for item in batch]),
                dtype=torch.float32,
                device=device,
            )
            actions = torch.tensor(
                [item.actions[agent] for item in batch], dtype=torch.int64, device=device
            )
            joint_q = joint_q + networks[agent](observations).gather(1, actions[:, None]).squeeze(1)
            with torch.no_grad():
                masks = [item.next_masks for item in batch]
                legal = np.stack([mask[agent] for mask in masks]) if masks[0] is not None else None
                next_values = mask_scores(targets[agent](next_observations), legal)
                if double_q:
                    online = mask_scores(networks[agent](next_observations), legal)
                    best = online.argmax(dim=1, keepdim=True)
                    next_values = next_values.gather(1, best).squeeze(1)
                else:
                    next_values = next_values.max(dim=1).values
                joint_target = joint_target + next_values
    discounts = torch.tensor([gamma**item.horizon for item in batch], device=device)
    bootstrap = discounts * (1.0 - terminated)
    expected = rewards + bootstrap * joint_target
    loss = nn.functional.smooth_l1_loss(joint_q, expected)
    if local_td_weight:
        local_rewards = torch.tensor(
            [item.local_rewards for item in batch], dtype=torch.float32, device=device
        )
        individual_targets = local_rewards + bootstrap.unsqueeze(-1) * next_utilities
        loss = loss + local_td_weight * nn.functional.smooth_l1_loss(utilities, individual_targets)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite VDN loss")
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(
        [p for group in optimizer.param_groups for p in group["params"]],
        10.0,
        error_if_nonfinite=True,
    )
    optimizer.step()
    return float(loss.detach().cpu())


def _add_transition(replay, pending, transition, n_step, gamma, boundary):
    if n_step == 1:
        replay.add(transition)
        return
    pending.append(transition)
    while pending and (boundary or len(pending) >= n_step):
        first, last = pending[0], pending[-1]
        local_rewards = None
        if first.local_rewards is not None:
            local_rewards = tuple(
                sum(gamma**i * reward for i, reward in enumerate(agent_rewards))
                for agent_rewards in zip(*(item.local_rewards for item in pending), strict=True)
            )
        replay.add(
            Transition(
                first.observations,
                first.actions,
                sum(gamma**i * item.reward for i, item in enumerate(pending)),
                last.next_observations,
                last.terminated,
                len(pending),
                any(item.positive for item in pending),
                last.next_masks,
                local_rewards,
            )
        )
        pending.popleft()


def _package_versions():
    versions = {}
    for package in ("torch", "numpy", "pettingzoo", "mpe2", "lbforaging", "rware"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def train(config, out):
    """Train VDN and return ``out/model.pt``."""
    config = _resolve_config(config)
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
    names = list(env.possible_agents)
    if not names or set(env.agents) != set(names):
        raise ValueError("VDN requires a fixed, nonempty agent population")
    teams = learning_teams(env, config)
    learning_names = [agent for members in teams.values() for agent in members]
    networks = create_q_networks(
        env,
        observations,
        device,
        config["hidden_size"],
        learning_names,
        landmark_scorer=config.get("landmark_scorer", False),
        spread_landmark_context=config.get("spread_landmark_context", False),
        spread_landmark_motion=config.get("env_kwargs", {}).get("landmark_motion_context", False),
        share_q_network=config.get("share_q_network", False),
        warehouse_load_heads=config.get("warehouse_load_heads", False),
        tag_action_scorer=config.get("tag_action_scorer", False),
        tag_pursuit_scorer=config.get("tag_pursuit_scorer", False),
        tag_evasion_encoder=config.get("tag_evasion_encoder", False),
        tag_directional_policy=(
            config.get("tag_directional_policy") or config.get("spread_directional_movement")
        ),
        prey_extended_motion=config.get("env_kwargs", {}).get("prey_extended_motion", False),
        tag_prey_pressure_features=config.get("tag_prey_pressure_features", False),
        lbf_relative_observation=config.get("lbf_relative_observation", False),
    )
    targets = create_q_networks(
        env,
        observations,
        device,
        config["hidden_size"],
        learning_names,
        landmark_scorer=config.get("landmark_scorer", False),
        spread_landmark_context=config.get("spread_landmark_context", False),
        spread_landmark_motion=config.get("env_kwargs", {}).get("landmark_motion_context", False),
        share_q_network=config.get("share_q_network", False),
        warehouse_load_heads=config.get("warehouse_load_heads", False),
        tag_action_scorer=config.get("tag_action_scorer", False),
        tag_pursuit_scorer=config.get("tag_pursuit_scorer", False),
        tag_evasion_encoder=config.get("tag_evasion_encoder", False),
        tag_directional_policy=(
            config.get("tag_directional_policy") or config.get("spread_directional_movement")
        ),
        prey_extended_motion=config.get("env_kwargs", {}).get("prey_extended_motion", False),
        tag_prey_pressure_features=config.get("tag_prey_pressure_features", False),
        lbf_relative_observation=config.get("lbf_relative_observation", False),
    )
    for index, agent in enumerate(names):
        env.action_space(agent).seed(config["seed"] + index)
    for agent in learning_names:
        targets[agent].load_state_dict(networks[agent].state_dict())
        targets[agent].eval().requires_grad_(False)
    team_networks = {
        team: {agent: networks[agent] for agent in members} for team, members in teams.items()
    }
    optimizers = {
        team: torch.optim.Adam(
            [
                parameter
                for network in dict.fromkeys(group.values())
                for parameter in network.parameters()
            ],
            lr=config["lr"],
        )
        for team, group in team_networks.items()
    }
    replays = {
        team: ReplayBuffer(
            config["replay_capacity"], config["seed"] + index, config["positive_samples"]
        )
        for index, team in enumerate(teams)
    }
    pool = tag_opponent_pool(config, team_networks)
    frozen_team, frozen = None, {}
    pending = {team: deque() for team in teams}
    updates_by_team = dict.fromkeys(teams, 0)
    batch_size = config["batch_size"]
    loss_sum, updates, last_loss = 0.0, 0, None
    episode, steps = 0, 0
    held_exploration = {}
    local_td_weight = config["warehouse_local_td_weight"]
    returns = dict.fromkeys(names, 0.0)
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "provenance.json").write_text(
        json.dumps(
            {
                "algorithm": "vdn",
                "implementation": (
                    "project feedforward VDN; shared per-agent utility weights"
                    if config["share_q_network"]
                    else "project feedforward VDN; separate per-agent networks"
                ),
                "reference": "https://arxiv.org/abs/1706.05296",
                "team_reward": config["team_reward"],
                "training_teams": teams,
                "reward_formula": f"{config['team_reward']}_i(environment_reward_i)",
                "steps_unit": "joint environment transitions",
                "device": str(device),
                "source_sha256": hashlib.sha256(
                    Path(__file__).read_bytes()
                    + Path(__file__).with_name("algorithm.py").read_bytes()
                ).hexdigest(),
                "packages": _package_versions(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    with (
        (out / "episodes.csv").open("w", newline="", encoding="utf-8") as episodes_file,
        (out / "updates.csv").open("w", newline="", encoding="utf-8") as updates_file,
    ):
        writer = csv.DictWriter(episodes_file, fieldnames=["episode", "steps"] + names)
        writer.writeheader()
        update_fields = ["steps", "update", "loss", "epsilon"]
        if len(teams) > 1:
            update_fields.append("team")
        update_writer = csv.DictWriter(updates_file, fieldnames=update_fields)
        update_writer.writeheader()
        while steps < config["total_steps"]:
            actions = {}
            epsilon = _epsilon(config, steps)
            # Copy observations before step() because the simulator may reuse the same arrays.
            previous = {a: np.asarray(observations[a], dtype=np.float32).copy() for a in names}
            if config.get("spread_directional_movement") and config["share_q_network"]:
                greedy = []
                for agent in learning_names:
                    if random.random() < epsilon:
                        actions[agent] = int(env.action_space(agent).sample())
                    else:
                        greedy.append(agent)
                if greedy:
                    inputs = torch.as_tensor(np.stack([previous[a] for a in greedy]), device=device)
                    with torch.no_grad():
                        scores = networks[greedy[0]](inputs).argmax(dim=-1).tolist()
                    actions.update(zip(greedy, scores, strict=True))
            else:
                with torch.no_grad():
                    for agent in learning_names:
                        legal = physical_mask(previous[agent]) if physical_mask else None
                        hold_until, held_action = held_exploration.get(agent, (0, None))
                        if steps < hold_until:
                            actions[agent] = held_action
                        elif agent not in frozen and random.random() < epsilon:
                            space = env.action_space(agent)
                            if exploration_bias:
                                costs = grid_exploration_cost(
                                    exploration_bias, previous[agent], steps, config
                                )
                                actions[agent] = random.choices(
                                    range(space.n), weights=np.exp(-costs)
                                )[0]
                            else:
                                actions[agent] = int(
                                    space.sample()
                                    if legal is None
                                    else space.sample(mask=legal.astype(np.int8))
                                )
                            if config["exploration_hold_steps"] > 1:
                                held_exploration[agent] = (
                                    steps + config["exploration_hold_steps"],
                                    actions[agent],
                                )
                        else:
                            values = frozen.get(agent, networks[agent])(
                                torch.as_tensor(
                                    observations[agent], dtype=torch.float32, device=device
                                )
                            )
                            actions[agent] = int(mask_scores(values, legal).argmax().item())
            if rule_opponent:
                rule_actions = baseline_actions(env, observations, "rule")
                actions.update({agent: rule_actions[agent] for agent in teams["predators"]})
            if config.get("train_opponent"):
                actions = with_opponent_actions(
                    env, observations, actions, config, opponent=episode_opponent
                )
            shaping_inputs = (
                {"actions": actions}
                if config.get("spread_distinct_choice_bonus") or config.get("tag_pursuit_feedback")
                else {}
            )
            next_observations, rewards, terminated, truncated, _ = env.step(actions)
            endings = [terminated[agent] or truncated[agent] for agent in names]
            episode_end = all(endings)
            if (any(endings) and not episode_end) or (
                not episode_end and set(env.agents) != set(names)
            ):
                raise ValueError("VDN requires agents to remain active until a joint episode end")
            captured = tag_first_capture(config, rewards, predator_names)
            if captured:
                episode_end = True
                terminated = dict.fromkeys(names, True)
            if not set(names).issubset(next_observations):
                raise ValueError("VDN requires final observations, including at time limits")
            following = {
                a: np.asarray(next_observations[a], dtype=np.float32).copy() for a in names
            }
            learning_rewards = (
                shaping.rewards(rewards, following, terminated, **shaping_inputs)
                if shaping
                else rewards
            )
            if feedback:
                learning_rewards = feedback.shape(learning_rewards, previous, following, actions)
            for team, members in teams.items():
                if team == frozen_team or (rule_opponent and team == "predators"):
                    continue
                transition = Transition(
                    {agent: previous[agent] for agent in members},
                    {agent: actions[agent] for agent in members},
                    _team_reward(learning_rewards, members, config["team_reward"]),
                    {agent: following[agent] for agent in members},
                    episode_end and any(terminated[agent] for agent in members),
                    positive=bool(config["positive_samples"])
                    and any(rewards[a] > 0 for a in members),
                    next_masks=(
                        {a: physical_mask(following[a]) for a in members} if physical_mask else None
                    ),
                    local_rewards=(
                        tuple(
                            float(learning_rewards[a])
                            / (len(members) if config["team_reward"] == "mean" else 1)
                            for a in members
                        )
                        if local_td_weight
                        else None
                    ),
                )
                _add_transition(
                    replays[team],
                    pending[team],
                    transition,
                    config["n_step"],
                    config["gamma"],
                    episode_end or steps + 1 == config["total_steps"],
                )
            for agent in names:
                returns[agent] += float(rewards[agent])
            observations = next_observations
            steps += 1
            if steps >= config["warmup_steps"] and steps % config["update_frequency"] == 0:
                for team, members in teams.items():
                    if (
                        team == frozen_team
                        or (rule_opponent and team == "predators")
                        or len(replays[team]) < batch_size
                    ):
                        continue
                    last_loss = _optimize(
                        team_networks[team],
                        targets,
                        optimizers[team],
                        replays[team].sample(batch_size),
                        members,
                        config["gamma"],
                        device,
                        double_q=config["double_q"],
                        share_q_network=config["share_q_network"],
                        local_td_weight=local_td_weight,
                    )
                    updates += 1
                    updates_by_team[team] += 1
                    loss_sum += last_loss
                    row = {"steps": steps, "update": updates, "loss": last_loss, "epsilon": epsilon}
                    if len(teams) > 1:
                        row["team"] = team
                    update_writer.writerow(row)
            if steps % config["target_update_frequency"] == 0:
                for agent in learning_names:
                    targets[agent].load_state_dict(networks[agent].state_dict())
            if episode_end:
                episode += 1
                writer.writerow({"episode": episode, "steps": steps, **returns})
                episodes_file.flush()
                returns = dict.fromkeys(names, 0.0)
                episode_seed += 1
                if steps < config["total_steps"]:
                    observations, _ = env.reset(seed=episode_seed)
                    episode_opponent = tag_episode_opponent(config, opponent_rng)
                    held_exploration.clear()
                    if pool:
                        frozen_team, frozen = pool.episode(steps)
                    if rule_probability:
                        rule_opponent = random.random() < rule_probability
                    if shaping:
                        shaping.reset(observations)
                    if feedback:
                        feedback.reset()
            if steps % config["log_frequency"] == 0 or steps == config["total_steps"]:
                updates_file.flush()
                print(
                    f"steps={steps} algorithm=vdn episodes={episode} updates={updates} "
                    f"epsilon={epsilon:.3f} loss={last_loss}",
                    flush=True,
                )
        summary = {
            "steps": steps,
            "episodes": episode,
            "updates": updates,
            "updates_by_team": updates_by_team,
            "mean_loss": loss_sum / updates if updates else None,
            "last_loss": last_loss,
            "team_reward": config["team_reward"],
        }
        (out / "vdn_training.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        torch.save(
            {
                "config": config,
                "steps": steps,
                "loss": summary["mean_loss"],
                "updates": updates,
                "updates_by_team": updates_by_team,
                "agents": {agent: networks[agent].state_dict() for agent in learning_names},
            },
            out / "model.pt",
        )
    return out / "model.pt"


def load_checkpoint(checkpoint, env, observations):
    data = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if data["config"].get("algorithm") != "vdn":
        raise ValueError("Checkpoint does not contain a VDN model")
    config = data["config"]
    validate_training_scope(config)
    names = [agent for members in learning_teams(env, config).values() for agent in members]
    if set(data["agents"]) != set(names):
        raise ValueError("VDN checkpoint agents do not match the environment")
    networks = create_q_networks(
        env,
        observations,
        "cpu",
        config.get("hidden_size", 64),
        agents=names,
        landmark_scorer=config.get("landmark_scorer", False),
        spread_landmark_context=config.get("spread_landmark_context", False),
        spread_landmark_motion=config.get("env_kwargs", {}).get("landmark_motion_context", False),
        share_q_network=config.get("share_q_network", False),
        warehouse_load_heads=config.get("warehouse_load_heads", False),
        tag_action_scorer=config.get("tag_action_scorer", False),
        tag_pursuit_scorer=config.get("tag_pursuit_scorer", False),
        tag_evasion_encoder=config.get("tag_evasion_encoder", False),
        tag_directional_policy=(
            config.get("tag_directional_policy") or config.get("spread_directional_movement")
        ),
        prey_extended_motion=config.get("env_kwargs", {}).get("prey_extended_motion", False),
        tag_prey_pressure_features=config.get("tag_prey_pressure_features", False),
        lbf_relative_observation=config.get("lbf_relative_observation", False),
    )
    for agent, network in networks.items():
        network.load_state_dict(data["agents"][agent])
        network.eval()
    return networks, data


__all__ = ["ReplayBuffer", "create_q_networks", "load_checkpoint", "train"]

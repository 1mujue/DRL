"""Project implementation of the MAT decentralized-actor architecture.

The official MAT ``dec_actor=True`` branch uses local MLP actors, while an
unmasked Transformer encoder estimates training values from joint observations.
The critic is never on the execution path. This module uses standard PyTorch
layers rather than importing another repository's training framework.
"""

import math

import numpy as np
import torch
from gymnasium.spaces import Box, Discrete
from torch import nn
from torch.distributions import Categorical

from ..lbf_observation import LBFRelativeObservations
from ..spread_landmark_scorer import LandmarkScorer
from ..tag_action_scorer import TagActionScorer, TagPursuitScorer
from ..tag_evasion_model import TagDirectionalPolicy, TagEvasionEncoder


def _linear(inputs, outputs, gain=0.01):
    layer = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(layer.weight, gain)
    nn.init.zeros_(layer.bias)
    return layer


def _actor(observation_size, actions, width):
    return nn.Sequential(
        nn.LayerNorm(observation_size),
        _linear(observation_size, width, math.sqrt(2)),
        nn.GELU(),
        nn.LayerNorm(width),
        _linear(width, width, math.sqrt(2)),
        nn.GELU(),
        nn.LayerNorm(width),
        _linear(width, actions),
    )


def environment_spec(env, observations, agents=None):
    """Read spaces and local observations only; never read hidden state."""
    possible_agents = list(env.possible_agents)
    if (
        not possible_agents
        or len(set(possible_agents)) != len(possible_agents)
        or set(env.agents) != set(possible_agents)
    ):
        raise ValueError("MAT-Dec requires a fixed, nonempty agent population")
    names = possible_agents if agents is None else list(agents)
    if not names or len(set(names)) != len(names) or not set(names).issubset(possible_agents):
        raise ValueError("MAT-Dec agents must be a nonempty subset of the environment")
    sizes, actions = [], []
    for agent in names:
        observation_space, action_space = env.observation_space(agent), env.action_space(agent)
        if not isinstance(observation_space, Box) or len(observation_space.shape) != 1:
            raise ValueError("MAT-Dec requires one-dimensional vector observations")
        if not isinstance(action_space, Discrete) or action_space.start != 0:
            raise ValueError("MAT-Dec requires zero-based discrete action spaces")
        observation = np.asarray(observations[agent], dtype=np.float32)
        if observation.size == 0 or observation.shape != observation_space.shape:
            raise ValueError(f"Invalid MAT-Dec observation shape for {agent}")
        if not np.isfinite(observation).all():
            raise ValueError(f"Nonfinite MAT-Dec observation for {agent}")
        sizes.append(int(observation.size))
        actions.append(int(action_space.n))
    return {"agents": names, "observation_sizes": sizes, "action_counts": actions}


class EncoderBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        # Zero dropout keeps rollout and PPO likelihood evaluation consistent.
        self.attention = nn.MultiheadAttention(width, heads, dropout=0.0, batch_first=True)
        nn.init.orthogonal_(self.attention.in_proj_weight, gain=0.01)
        nn.init.zeros_(self.attention.in_proj_bias)
        nn.init.orthogonal_(self.attention.out_proj.weight, gain=0.01)
        nn.init.zeros_(self.attention.out_proj.bias)
        self.norm_attention = nn.LayerNorm(width)
        self.norm_feedforward = nn.LayerNorm(width)
        self.feedforward = nn.Sequential(
            _linear(width, width, math.sqrt(2)), nn.GELU(), _linear(width, width)
        )

    def forward(self, tokens):
        attended, _ = self.attention(tokens, tokens, tokens, need_weights=False)
        tokens = self.norm_attention(tokens + attended)
        return self.norm_feedforward(tokens + self.feedforward(tokens))


class TransformerCritic(nn.Module):
    def __init__(self, sizes, width, heads, blocks):
        super().__init__()
        # Match the shared observation embedding for homogeneous MAT tasks;
        # separate projections also support the project's heterogeneous spaces.
        self.shared_projection = len(set(sizes)) == 1
        self.projections = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(size), _linear(size, width, math.sqrt(2)), nn.GELU())
            for size in (sizes[:1] if self.shared_projection else sizes)
        )
        self.input_norm = nn.LayerNorm(width)
        self.blocks = nn.Sequential(*(EncoderBlock(width, heads) for _ in range(blocks)))
        self.value_head = nn.Sequential(
            _linear(width, width, math.sqrt(2)),
            nn.GELU(),
            nn.LayerNorm(width),
            _linear(width, 1),
        )

    def forward(self, observations):
        tokens = torch.stack(
            [
                self.projections[0 if self.shared_projection else i](obs)
                for i, obs in enumerate(observations)
            ],
            dim=-2,
        )
        return self.value_head(self.blocks(self.input_norm(tokens))).squeeze(-1)


class _MATDecCritic(TransformerCritic):
    """Batch shared projections for discrete agents while keeping the continuous critic intact."""

    def forward(self, observations):
        if self.shared_projection:
            tokens = self.projections[0](torch.stack(observations, dim=-2))
        else:
            tokens = torch.stack(
                [
                    projection(obs)
                    for projection, obs in zip(self.projections, observations, strict=True)
                ],
                dim=-2,
            )
        return self.value_head(self.blocks(self.input_norm(tokens))).squeeze(-1)


class WarehousePhaseActor(nn.Module):
    """Learn local scores for unloaded, in-delivery and post-delivery states."""

    def __init__(self, size, actions, width, grid_size, sensor_range):
        super().__init__()
        self.actions = actions
        self.request_index = 8 + 7 * ((2 * sensor_range + 1) ** 2 // 2) + 6
        height, columns = grid_size
        self.register_buffer("scale", torch.tensor([columns - 1, height - 1]))
        self.scorer = _actor(size, 3 * actions, width)

    def forward(self, observation):
        carrying = observation[..., 2] > 0.5
        requested = observation[..., self.request_index] > 0.5
        phase = carrying.long() * (1 + requested.long())
        scaled = torch.cat((observation[..., :2] / self.scale, observation[..., 2:]), dim=-1)
        logits = self.scorer(scaled).unflatten(-1, (3, self.actions))
        index = phase[..., None, None].expand(*phase.shape, 1, self.actions)
        return logits.gather(-2, index).squeeze(-2)


class MATDecModel(nn.Module):
    def __init__(
        self,
        spec,
        embedding_dim=64,
        num_heads=1,
        num_blocks=1,
        share_actor=False,
        *,
        landmark_scorer=False,
        tag_action_scorer=False,
        prey_extended_motion=False,
        spread_landmark_context=False,
        spread_landmark_motion=False,
        lbf_relative_observation=False,
        tag_pursuit_landmarks=0,
        warehouse_layout=None,
        evasion_landmarks=0,
        directional_policy=False,
    ):
        super().__init__()
        if embedding_dim < 1 or num_heads < 1 or embedding_dim % num_heads:
            raise ValueError("embedding_dim must be positive and divisible by num_heads")
        if num_blocks < 1:
            raise ValueError("num_blocks must be positive")
        self.spec = spec
        self.names = tuple(spec["agents"])
        self.indices = {agent: i for i, agent in enumerate(self.names)}
        sizes, counts = spec["observation_sizes"], spec["action_counts"]
        if not self.names or len(sizes) != len(self.names) or len(counts) != len(self.names):
            raise ValueError("Invalid MAT-Dec model spaces")
        if share_actor and (len(set(sizes)) != 1 or len(set(counts)) != 1):
            raise ValueError("share_actor requires identical observation and action spaces")
        self.share_actor = share_actor
        self.batch_directional = directional_policy and share_actor and len(self.names) > 1
        actor_spaces = list(zip(sizes, counts))
        if share_actor:
            actor_spaces = actor_spaces[:1]
        actors = []
        for size, count in actor_spaces:
            if landmark_scorer:
                inputs = (
                    LandmarkScorer.context_feature_count
                    if spread_landmark_context
                    else LandmarkScorer.feature_count
                )
                if spread_landmark_motion:
                    inputs = LandmarkScorer.motion_feature_count
                actor = LandmarkScorer(
                    count,
                    _actor(inputs, 1, embedding_dim),
                    context=spread_landmark_context,
                    motion=spread_landmark_motion,
                )
            elif directional_policy:
                actor = TagDirectionalPolicy(size, embedding_dim)
            elif evasion_landmarks:
                encoder = TagEvasionEncoder(evasion_landmarks, size)
                actor = nn.Sequential(encoder, _actor(encoder.output_size, count, embedding_dim))
            elif tag_pursuit_landmarks:
                actor = TagPursuitScorer(
                    _actor(TagPursuitScorer.input_size, 1, embedding_dim),
                    tag_pursuit_landmarks,
                )
            elif tag_action_scorer:
                inputs = (
                    TagActionScorer.extended_input_size
                    if prey_extended_motion
                    else TagActionScorer.input_size
                )
                actor = TagActionScorer(
                    _actor(inputs, 1, embedding_dim), extended=prey_extended_motion
                )
            elif warehouse_layout:
                actor = WarehousePhaseActor(size, count, embedding_dim, *warehouse_layout)
            else:
                actor = _actor(size, count, embedding_dim)
            if lbf_relative_observation:
                actor = nn.Sequential(LBFRelativeObservations(), actor)
            actors.append(actor)
        self.actors = nn.ModuleList(actors)
        self.critic = _MATDecCritic(sizes, embedding_dim, num_heads, num_blocks)

    def local_logits(self, agent, observation):
        index = self.indices[agent]
        return self.actors[0 if self.share_actor else index](observation)

    def values(self, observations):
        return self.critic([observations[agent] for agent in self.names])

    def shared_logits(self, observations):
        return self.actors[0](torch.stack([observations[a] for a in self.names], dim=-2))

    def action_statistics(
        self, observations, actions, action_masks=None, *, exploration_costs=None
    ):
        if self.batch_directional:
            logits = self.shared_logits(observations)
            if exploration_costs is not None:
                logits = logits - exploration_costs
            if action_masks is not None:
                logits = logits.masked_fill(~action_masks, -torch.inf)
            distribution = Categorical(logits=logits)
            return distribution.log_prob(actions), distribution.entropy()
        log_probs, entropies = [], []
        for index, agent in enumerate(self.names):
            logits = self.local_logits(agent, observations[agent])
            if exploration_costs is not None:
                logits = logits - exploration_costs[..., index, :]
            if action_masks is not None:
                logits = logits.masked_fill(~action_masks[..., index, :], -torch.inf)
            distribution = Categorical(logits=logits)
            log_probs.append(distribution.log_prob(actions[..., index]))
            entropies.append(distribution.entropy())
        return torch.stack(log_probs, dim=-1), torch.stack(entropies, dim=-1)


def create_model(env, observations, config, device="cpu", agents=None):
    spec = environment_spec(env, observations, agents)
    lbf_relative = config.get("lbf_relative_observation", False)
    if lbf_relative and (
        env.base.unwrapped.field_size != (8, 8)
        or min(spec["observation_sizes"]) < 9
        or env.base.unwrapped.max_num_food != 1
        or env.base.unwrapped._grid_observation
    ):
        raise ValueError("LBF relative observations require the 8x8 one-food vector")

    tag_action_scorer = config.get("tag_action_scorer", False) and all(
        not env.policy_metadata["roles"][agent] for agent in spec["agents"]
    )
    warehouse_layout = None
    if config.get("warehouse_load_heads"):
        sim = env.base.unwrapped
        if not sim.fast_obs or sim.msg_bits or sim.normalised_coordinates:
            raise ValueError("Warehouse load heads require the standard local observation layout")
        warehouse_layout = (sim.grid_size, sim.sensor_range)
    return MATDecModel(
        spec,
        embedding_dim=config.get("embedding_dim", 64),
        num_heads=config.get("num_heads", 1),
        num_blocks=config.get("num_blocks", 1),
        warehouse_layout=warehouse_layout,
        share_actor=config.get("share_actor", False),
        lbf_relative_observation=lbf_relative,
        landmark_scorer=config.get("landmark_scorer", False),
        spread_landmark_context=config.get("spread_landmark_context", False),
        spread_landmark_motion=config.get("env_kwargs", {}).get("landmark_motion_context", False),
        tag_action_scorer=tag_action_scorer,
        directional_policy=(
            config.get("tag_directional_policy") or config.get("spread_directional_movement")
        ),
        evasion_landmarks=(
            env.policy_metadata["landmark_count"] if config.get("tag_evasion_encoder") else 0
        ),
        tag_pursuit_landmarks=(
            env.policy_metadata["landmark_count"] if config.get("tag_pursuit_scorer") else 0
        ),
        prey_extended_motion=config.get("env_kwargs", {}).get("prey_extended_motion", False),
    ).to(device)

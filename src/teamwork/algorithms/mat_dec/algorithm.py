"""MAT-Dec adapter for the project's Algorithm / Policy API."""

import torch
from torch.distributions import Categorical

from ..base import Algorithm, Policy
from ..physical_actions import action_mask, mask_scores
from .trainer import load_checkpoint, train


class MATDecPolicy(Policy):
    def __init__(self, model, allowed_agents=None, physical_mask=None):
        self.model = model
        models = model.values() if isinstance(model, dict) else (model,)
        self.actors = {
            agent: team_model.eval() for team_model in models for agent in team_model.names
        }
        self.allowed_agents = set(allowed_agents or self.actors)
        self.physical_mask = physical_mask

    def local_action_scores(self, agent, observation):
        return self.actors[agent].local_logits(agent, observation)

    def act(self, observations, deterministic=True):
        """No critic call, joint observation tensor, or previous-agent action."""
        if not isinstance(observations, dict):
            raise TypeError("MAT-Dec observations must map agent IDs to local vectors")
        unknown_agents = set(observations) - self.allowed_agents
        if unknown_agents:
            raise ValueError(f"Unknown MAT-Dec agents: {sorted(unknown_agents)}")
        local_observations = {}
        for agent, observation in observations.items():
            model = self.actors.get(agent)
            if model is None:
                continue
            parameter = next(model.parameters())
            try:
                local = torch.as_tensor(observation, dtype=parameter.dtype, device=parameter.device)
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"Invalid MAT-Dec policy observation for {agent}") from error
            index = model.indices[agent]
            if (
                local.shape != (model.spec["observation_sizes"][index],)
                or not torch.isfinite(local).all()
            ):
                raise ValueError(f"Invalid MAT-Dec policy observation for {agent}")
            local_observations[agent] = local
        actions = {}
        with torch.no_grad():
            for agent, local in local_observations.items():
                legal = self.physical_mask(observations[agent]) if self.physical_mask else None
                logits = mask_scores(self.local_action_scores(agent, local), legal)
                action = logits.argmax() if deterministic else Categorical(logits=logits).sample()
                actions[agent] = int(action.item())
        return actions


class MATDecAlgorithm(Algorithm):
    name = "mat_dec"

    def train(self, config, out):
        if config.get("algorithm") != self.name:
            raise ValueError("Algorithm configuration does not match MAT-Dec")
        return train(config, out)

    def load_policy(self, checkpoint, env, observations):
        model, data = load_checkpoint(checkpoint, env, observations)
        return MATDecPolicy(
            model,
            allowed_agents=env.possible_agents,
            physical_mask=action_mask(env, data["config"]),
        )

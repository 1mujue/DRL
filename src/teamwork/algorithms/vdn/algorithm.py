"""Train VDN and load decentralized policies for discrete action spaces."""

import torch

from ..base import Algorithm, Policy
from ..physical_actions import action_mask, mask_scores
from .trainer import load_checkpoint, train


class VDNPolicy(Policy):
    """Select each agent's action from its own observation."""

    def __init__(self, networks, allowed_agents=None, physical_mask=None, observation_shapes=None):
        self.networks = networks
        self.allowed_agents = set(allowed_agents or networks)
        self.physical_mask = physical_mask
        self.observation_shapes = observation_shapes or {
            agent: (next(network.parameters()).shape[1],) for agent, network in networks.items()
        }

    def act(self, observations, deterministic=True):
        """Choose greedily by default. In stochastic mode, explore with probability 0.05."""
        if not isinstance(observations, dict):
            raise TypeError("VDN observations must map agent IDs to local vectors")
        unknown_agents = set(observations) - self.allowed_agents
        if unknown_agents:
            raise ValueError(f"Unknown VDN agents: {sorted(unknown_agents)}")
        local_observations = {}
        for agent, observation in observations.items():
            if agent not in self.networks:
                continue
            parameter = next(self.networks[agent].parameters())
            try:
                local = torch.as_tensor(observation, dtype=parameter.dtype, device=parameter.device)
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(f"Invalid VDN observation for {agent}") from error
            if local.shape != self.observation_shapes[agent] or not torch.isfinite(local).all():
                raise ValueError(f"Invalid VDN observation for {agent}")
            local_observations[agent] = local
        actions = {}
        with torch.no_grad():
            for agent, observation in local_observations.items():
                legal = self.physical_mask(observations[agent]) if self.physical_mask else None
                q_values = mask_scores(self.networks[agent](observation), legal)
                if not deterministic and torch.rand(()).item() < 0.05:
                    choices = torch.isfinite(q_values).nonzero().flatten()
                    action = choices[torch.randint(choices.numel(), ())].item()
                else:
                    action = q_values.argmax().item()
                actions[agent] = int(action)
        return actions


class VDNAlgorithm(Algorithm):
    """Learn a joint action value for each team from its agents' local utilities."""

    name = "vdn"

    def train(self, config, out):
        if config.get("algorithm") != self.name:
            raise ValueError("Algorithm configuration does not match VDN")
        return train(config, out)

    def load_policy(self, checkpoint, env, observations):
        networks, data = load_checkpoint(checkpoint, env, observations)
        return VDNPolicy(
            networks,
            allowed_agents=env.possible_agents,
            physical_mask=action_mask(env, data["config"]),
            observation_shapes={agent: env.observation_space(agent).shape for agent in networks},
        )


__all__ = ["VDNAlgorithm", "VDNPolicy"]

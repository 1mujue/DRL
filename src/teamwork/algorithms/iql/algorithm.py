"""IQL 公共算法接口与只访问局部观测的执行策略。"""

import torch

from ..action_mask import local_valid_action_mask
from ..base import Algorithm, Policy
from . import trainer


class IQLPolicy(Policy):
    def __init__(self, models, epsilon, *, mask_env=None, mask_env_kwargs=None):
        self.models = models
        self.epsilon = epsilon
        self.mask_env = mask_env
        self.mask_env_kwargs = mask_env_kwargs

    def act(self, observations, deterministic=True):
        actions = {}
        with torch.no_grad():
            for agent, model in self.models.items():
                obs_t = torch.as_tensor(observations[agent], dtype=torch.float32)
                values = model(obs_t)
                explore = not deterministic and torch.rand(()).item() < self.epsilon
                if explore:
                    if self.mask_env is not None:
                        mask = local_valid_action_mask(
                            self.mask_env, obs_t, values.numel(), self.mask_env_kwargs
                        )
                        actions[agent] = int(torch.multinomial(mask.float(), num_samples=1).item())
                    else:
                        actions[agent] = int(torch.randint(values.numel(), ()).item())
                else:
                    actions[agent] = int(values.argmax().item())
        return actions


class IQLAlgorithm(Algorithm):
    def train(self, config, out):
        return trainer.train(config, out)

    def load_policy(self, checkpoint, env, observations):
        models, data = trainer.load_policy(checkpoint, env, observations)
        cfg = data["config"]
        mask_env = cfg["env"] if cfg.get("local_action_mask", False) else None
        return IQLPolicy(
            models,
            cfg["eval_epsilon"],
            mask_env=mask_env,
            mask_env_kwargs=cfg.get("env_kwargs") if mask_env else None,
        )

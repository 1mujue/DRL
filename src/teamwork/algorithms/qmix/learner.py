"""QMIX 的离策略 TD 更新：联合回放、Double Q、目标网络与有效步掩码。"""

from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .networks import LocalQController, QMixer


def unroll(controller, observations, actions, *, return_history=False):
    """Project replay inputs in a batch and preserve the GRU's temporal ordering."""
    batch_size, time_size, n_agents, _ = observations.shape
    previous = None
    if controller.use_last_action:
        previous = observations.new_zeros(batch_size, time_size, n_agents, controller.max_actions)
        if time_size > 1:
            previous[:, 1:] = F.one_hot(actions[:, : time_size - 1], controller.max_actions).to(
                observations.dtype
            )
    if not controller.use_rnn:
        values, history = controller(
            observations.flatten(0, 1),
            None if previous is None else previous.flatten(0, 1),
            controller.initial_hidden(batch_size * time_size),
        )
        values = values.reshape(batch_size, time_size, n_agents, controller.max_actions)
        if return_history:
            return values, history.reshape(batch_size, time_size, n_agents, controller.hidden_size)
        return values

    inputs = controller.encode_observations(
        observations.transpose(0, 1), None if previous is None else previous.transpose(0, 1)
    ).flatten(1, 2)
    hidden = controller.initial_hidden(batch_size).flatten(0, 1)
    histories = []
    for features in inputs.unbind(dim=0):
        hidden = controller.core(features, hidden)
        histories.append(hidden)
    history = torch.cat(histories, dim=0)
    values = controller.output_layer(history)
    values = values.reshape(time_size, batch_size, n_agents, controller.max_actions).transpose(0, 1)
    if return_history:
        history = history.reshape(time_size, batch_size, n_agents, controller.hidden_size)
        return values, history.transpose(0, 1)
    return values


def td_targets(rewards, terminated, next_values, gamma):
    # truncated 不关闭 bootstrap：回放保留截断时的末观测与完整历史。
    return rewards + gamma * (1.0 - terminated) * next_values


def masked_td_loss(predictions, targets, filled):
    """只对实际采集的转移取均值，padding 不影响梯度或统计分母。"""
    valid = filled.bool()
    if not valid.any():
        raise ValueError("A value decomposition batch must contain valid transitions")
    errors = predictions[valid] - targets[valid]
    if not torch.isfinite(errors).all():
        raise FloatingPointError("Nonfinite team TD error")
    return errors.square().mean()


class ValueDecompositionLearner:
    """Shared controller, target networks and optimizer for the team Q learners."""

    extra_metrics = ()

    def __init__(self, spec, config, device):
        self.config = config
        self.controller = LocalQController(spec, config).to(device)
        self.mixer = self.build_mixer(spec, config).to(device)
        self.target_controller = deepcopy(self.controller).requires_grad_(False).eval()
        self.target_mixer = deepcopy(self.mixer).requires_grad_(False).eval()
        self.parameters = list(self.controller.parameters()) + list(self.mixer.parameters())
        self.optimizer = torch.optim.RMSprop(
            self.parameters,
            lr=config["lr"],
            alpha=config["rmsprop_alpha"],
            eps=config["optimizer_eps"],
        )
        self.updates = 0

    def sync_targets(self):
        self.target_controller.load_state_dict(self.controller.state_dict())
        self.target_mixer.load_state_dict(self.mixer.state_dict())

    def imitate_episode(self, episode, device, weight, *, teacher_actions=None, noop_weight=1.0):
        observations = torch.as_tensor(
            np.asarray(episode["observations"]), dtype=torch.float32, device=device
        )[None]
        actions = torch.as_tensor(np.asarray(episode["actions"]), dtype=torch.long, device=device)[
            None
        ]
        values = unroll(self.controller, observations, actions)[:, :-1]
        valid = self.controller.available_action_mask()
        logits = values.masked_fill(~valid, -torch.inf)
        labels = (
            actions
            if teacher_actions is None
            else torch.as_tensor(np.asarray(teacher_actions), dtype=torch.long, device=device)
        )
        weights = None
        if noop_weight != 1.0:
            weights = logits.new_ones(self.controller.max_actions)
            weights[0] = noop_weight
        loss = F.cross_entropy(logits.flatten(0, -2), labels.flatten(), weight=weights)
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite demonstration loss")
        self.optimizer.zero_grad()
        (weight * loss).backward()
        nn.utils.clip_grad_norm_(
            self.controller.parameters(), self.config["max_grad_norm"], error_if_nonfinite=True
        )
        self.optimizer.step()
        return float(loss.detach())

    def add_spread_counterfactual_loss(self, loss, local_values, batch):
        weight = self.config.get("spread_counterfactual_weight", 0.0)
        if weight:
            from ..value_decomposition.spread.coverage import counterfactual_goal_loss

            return loss + weight * counterfactual_goal_loss(local_values, batch)
        return loss

    def optimize(self, loss, total, targets, filled, **extra_metrics):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite team Q loss")
        self.optimizer.zero_grad()
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.parameters, self.config["max_grad_norm"])
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Nonfinite team Q gradient")
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config["target_update_interval"] == 0:
            self.sync_targets()
        valid = filled.bool()
        return {
            "loss": float(loss.detach()),
            "grad_norm": float(grad_norm),
            "td_error_abs": float((total.detach()[valid] - targets[valid]).abs().mean()),
            "q_total_mean": float(total.detach()[valid].mean()),
            "target_mean": float(targets[valid].mean()),
            "valid_transitions": int(valid.sum()),
            **extra_metrics,
        }


class QMIXLearner(ValueDecompositionLearner):
    def build_mixer(self, spec, config):
        return QMixer(
            len(spec.agents), spec.state_size, config["mixing_size"], config["hypernet_size"]
        )

    def train_batch(self, batch):
        all_values = unroll(self.controller, batch["observations"], batch["actions"])
        chosen = all_values[:, :-1].gather(-1, batch["actions"].unsqueeze(-1)).squeeze(-1)
        total = self.mixer(chosen, batch["states"][:, :-1])
        with torch.no_grad():
            target_values = unroll(self.target_controller, batch["observations"], batch["actions"])[
                :, 1:
            ]
            availability = batch.get("available_actions")
            next_available = availability[:, 1:] if availability is not None else None
            selection = all_values[:, 1:].detach() if self.config["double_q"] else target_values
            greedy = self.controller.greedy_actions(selection, next_available)
            next_local = target_values.gather(-1, greedy.unsqueeze(-1)).squeeze(-1)
            next_total = self.target_mixer(next_local, batch["states"][:, 1:])
            targets = td_targets(
                batch["rewards"], batch["terminated"], next_total, self.config["gamma"]
            )
        loss = masked_td_loss(total, targets, batch["filled"])
        return self.optimize(loss, total, targets, batch["filled"])

"""Optional online reward shaping from observations and static scene geometry."""

import math
from collections import Counter, deque

import numpy as np


def validate_reward_shaping(config):
    for key in (
        "progress_bonus",
        "exploration_bonus",
        "tag_contact_bonus",
        "tag_distance_reward",
        "tag_boundary_weight",
        "tag_prey_progress_bonus",
        "tag_prey_distance_cap",
        "tag_prey_boundary_weight",
        "tag_prey_capture_penalty",
        "warehouse_pickup_bonus",
        "warehouse_route_bonus",
        "spread_coverage_bonus",
        "spread_full_coverage_bonus",
        "spread_distinct_choice_bonus",
        "spread_collision_penalty",
        "spread_stability_bonus",
        "warehouse_requested_drop_penalty",
        "tag_safety_reward",
        "tag_pursuit_feedback",
    ):
        value = config.get(key, 0.0)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative")
    if any(
        config.get(key)
        for key in (
            "spread_coverage_bonus",
            "spread_full_coverage_bonus",
            "spread_stability_bonus",
        )
    ) and (
        config["env"] != "spread"
        or config.get("env_kwargs", {}).get("num_landmark_neighbors") is not None
    ):
        raise ValueError("Spread coverage rewards require all landmarks in the observations")
    if config.get("spread_distinct_choice_bonus") and (
        config["env"] != "spread" or config.get("env_kwargs", {}).get("action_mode") != "landmark"
    ):
        raise ValueError("Spread distinct-choice rewards require landmark actions")
    if config.get("spread_collision_penalty") and config["env"] != "spread":
        raise ValueError("Spread collision rewards require Spread")
    if config.get("progress_bonus") and config["env"] not in {"tag", "lbf", "rware"}:
        raise ValueError("progress_bonus supports Tag, LBF, and RWARE")
    if config.get("exploration_bonus") and config["env"] not in {"lbf", "rware"}:
        raise ValueError("exploration_bonus supports LBF and RWARE")
    if (
        any(
            config.get(key)
            for key in (
                "tag_contact_bonus",
                "tag_distance_reward",
                "tag_boundary_weight",
                "tag_prey_progress_bonus",
                "tag_prey_distance_cap",
                "tag_prey_boundary_weight",
                "tag_prey_capture_penalty",
                "tag_safety_reward",
            )
        )
        and config["env"] != "tag"
    ):
        raise ValueError("Tag contact and distance rewards require Tag")
    if config.get("tag_pursuit_feedback"):
        settings = config.get("env_kwargs", {})
        if (
            config["env"] != "tag"
            or config.get("train_team") != "predators"
            or settings.get("action_mode", "movement") != "movement"
            or settings.get("num_good", 1) != 1
            or settings.get("num_adversaries", 3) < 2
            or settings.get("num_obstacles", 2) < 1
            or settings.get("curriculum", False)
            or settings.get("num_agent_neighbors") is not None
            or settings.get("num_landmark_neighbors") is not None
            or config.get("tag_pursuit_scorer")
            or config.get("tag_action_scorer")
        ):
            raise ValueError("Tag pursuit feedback requires raw full-view pursuit observations")
    if "tag_boundary_weight" in config and not config.get("tag_contact_bonus"):
        raise ValueError("tag_boundary_weight requires a positive tag_contact_bonus")
    if config.get("tag_prey_progress_bonus") and not config.get("tag_prey_distance_cap", 1.3) > 0:
        raise ValueError("tag_prey_distance_cap must be positive")
    if (
        config.get("warehouse_pickup_bonus")
        or config.get("warehouse_route_bonus")
        or config.get("warehouse_requested_drop_penalty")
    ) and config["env"] != "rware":
        raise ValueError("Warehouse pickup and route rewards require RWARE")


class OnlineRewardShaping:
    """Shape the learning reward while preserving raw returns and environment metrics."""

    def __init__(self, env, config, observations):
        self.name = config["env"]
        self.progress = config.get("progress_bonus", 0.0)
        self.exploration = config.get("exploration_bonus", 0.0)
        self.contact_bonus = config.get("tag_contact_bonus", 0.0)
        self.boundary_weight = config.get("tag_boundary_weight", 0.5)
        self.distance_reward = config.get("tag_distance_reward", 0.0)
        self.safety_reward = config.get("tag_safety_reward", 0.0)
        self.prey_progress = config.get("tag_prey_progress_bonus", 0.0)
        self.prey_distance_cap = config.get("tag_prey_distance_cap", 1.3)
        self.prey_boundary_weight = config.get("tag_prey_boundary_weight", 3.0)
        self.prey_capture_penalty = config.get("tag_prey_capture_penalty", 0.0)
        self.pickup_bonus = config.get("warehouse_pickup_bonus", 0.0)
        self.route_bonus = config.get("warehouse_route_bonus", 0.0)
        self.requested_drop_penalty = config.get("warehouse_requested_drop_penalty", 0.0)
        self.warehouse_transport = (
            self.pickup_bonus or self.route_bonus or self.requested_drop_penalty
        )
        self.spread_coverage_bonus = config.get("spread_coverage_bonus", 0.0)
        self.spread_full_bonus = config.get("spread_full_coverage_bonus", 0.0)
        self.spread_choice_bonus = config.get("spread_distinct_choice_bonus", 0.0)
        self.spread_collision_penalty = config.get("spread_collision_penalty", 0.0)
        if self.spread_collision_penalty:
            radii = env.task_snapshot()["sizes"]
            self.spread_contact_distances = radii[:, None] + radii
            self.spread_contact_indices = np.triu_indices(len(radii), k=1)
        self.spread_stability_bonus = config.get("spread_stability_bonus", 0.0)
        if self.spread_coverage_bonus or self.spread_full_bonus or self.spread_stability_bonus:
            self.landmarks_end = 4 + 2 * env.policy_metadata["landmark_count"]
        self.survival_training = config.get("tag_survival_training", False)
        self.gamma = config["gamma"]
        self.agents = tuple(observations)
        if self.name == "tag":
            metadata = env.policy_metadata
            self.roles = metadata["roles"]
            self.predators = tuple(agent for agent in self.agents if self.roles[agent])
            if self.safety_reward and (
                len(self.predators) + 1 != len(self.agents) or not self.predators
            ):
                raise ValueError("Tag safety rewards require one prey and at least one pursuer")
            self.other_agents_start = 4 + 2 * metadata["landmark_count"]
            expected = {
                agent: self.other_agents_start
                + 2 * (len(self.agents) - 1)
                + 2 * sum(not self.roles[other] for other in self.agents if agent != other)
                for agent in self.agents
            }
            if config.get("env_kwargs", {}).get("prey_motion_features"):
                from .vdn_mat_dec.environments.motion_features import PreyMotionFeatures

                extended = config["env_kwargs"].get("prey_extended_motion", False)
                count = (
                    PreyMotionFeatures.extended_feature_count
                    if extended
                    else PreyMotionFeatures.feature_count
                )
                expected = {
                    agent: size + (0 if self.roles[agent] else count)
                    for agent, size in expected.items()
                }
            if any(observations[agent].shape != (size,) for agent, size in expected.items()):
                raise ValueError("Tag progress requires full local observation vectors")
        elif self.name == "lbf":
            base = env.base.unwrapped
            if (
                base.max_num_food != 1
                or base.sight < max(base.field_size)
                or not all(
                    obs.shape == env.observation_space(agent).shape and obs.size >= 9
                    for agent, obs in observations.items()
                )
            ):
                raise ValueError("LBF shaping requires full-view one-food vector observations")
        elif self.name == "rware":
            base = env.base.unwrapped
            if not base.fast_obs or base.msg_bits or base.normalised_coordinates:
                raise ValueError("RWARE shaping requires default unnormalized vector observations")
            self.range = base.sensor_range
            self.side = self.range * 2 + 1
            self.central_request_index = 8 + 7 * (self.range * self.side + self.range) + 6
            # Delivery cells are fixed public map geometry, not requested-shelf locations.
            self.stations = tuple(base.goals)
        self.pursuit_feedback = None
        if config.get("tag_pursuit_feedback"):
            from .tag_pursuit_feedback import TagPursuitFeedback

            self.pursuit_feedback = TagPursuitFeedback(
                self.predators,
                self.other_agents_start,
                config["tag_pursuit_feedback"],
                config["total_steps"],
            )
        self.reset(observations)

    def _potential(self, agent, observation):
        if self.name == "lbf":
            food = observation[:2]
            if observation[2] <= 0:
                return 0.0
            distance = np.abs(food - observation[3:5]).sum()
            return -float(max(0.0, distance - 1.0))
        if self.name == "tag":
            others = [other for other in self.agents if other != agent]
            positions = observation[
                self.other_agents_start : self.other_agents_start + 2 * len(others)
            ].reshape(-1, 2)
            distance = min(
                float(np.linalg.norm(position))
                for other, position in zip(others, positions, strict=True)
                if self.roles[other] != self.roles[agent]
            )
            if self.roles[agent]:
                return -min(distance, 3.0)
            boundary = float(np.maximum(np.abs(observation[2:4]) - 0.78, 0).sum())
            return min(distance, self.prey_distance_cap) - self.prey_boundary_weight * boundary

        x, y = observation[:2]
        sensors = observation[8 : 8 + self.side**2 * 7]
        requests = sensors.reshape(self.side, self.side, 7)[:, :, 6]
        carrying_requested = observation[2] and requests[self.range, self.range]
        if carrying_requested:
            distance = min(abs(x - gx) + abs(y - gy) for gx, gy in self.stations)
            return 2.0 + 1.0 / (1.0 + float(distance) * 0.2)
        if observation[2]:
            return -1.0
        visible = np.argwhere(requests > 0)
        if not len(visible):
            return 0.0
        distance = np.abs(visible - self.range).sum(axis=1).min()
        return 1.0 / (1.0 + float(distance))

    def _prey_safety_cost(self, observation):
        positions = observation[
            self.other_agents_start : self.other_agents_start + 2 * len(self.predators)
        ].reshape(-1, 2)
        distances = np.linalg.norm(positions, axis=-1)
        pressure = np.maximum(1.0 - distances / 0.65, 0.0).max()
        bound = np.maximum(np.abs(observation[2:4]) - 0.82, 0.0).sum()
        return float(pressure**2 + 2.5 * bound)

    def _visit(self, agent, observation):
        if self.name == "lbf":
            key = tuple(observation[3:5])
        else:
            key = tuple(observation[:3]) + (int(observation[3:7].argmax()),)
        counter = self.visits[agent]
        counter[key] += 1
        return counter[key]

    def reset(self, observations):
        if self.pursuit_feedback is not None:
            self.pursuit_feedback.reset(observations)
        self.spread_previous_coverage = None
        self.spread_coverage_history = deque(maxlen=4)
        self.spread_holder_history = deque(maxlen=4)
        self.potentials = (
            {agent: self._potential(agent, obs) for agent, obs in observations.items()}
            if self.progress or self.prey_progress
            else {}
        )
        self.visits = {agent: Counter() for agent in self.agents}
        self.contacted = False
        self.previous_carrying = (
            {agent: bool(obs[2]) for agent, obs in observations.items()}
            if self.warehouse_transport
            else {}
        )
        self.previous_requested_load = (
            {
                agent: bool(obs[2] and obs[self.central_request_index])
                for agent, obs in observations.items()
            }
            if self.requested_drop_penalty
            else {}
        )
        self.rewarded_pickups = set()
        self.best_station_distance = dict.fromkeys(self.agents, None)
        if self.exploration:
            for agent, obs in observations.items():
                self._visit(agent, obs)

    def _credit_transport(self, agent, observation, requested_load, rewards):
        if not requested_load:
            # A cancelled delivery keeps its record. A completed delivery starts a new one.
            if rewards[agent] >= 1.0:
                self.best_station_distance[agent] = None
            return
        x, y = observation[:2]
        distance = min(abs(x - gx) + abs(y - gy) for gx, gy in self.stations)
        best = self.best_station_distance[agent]
        if best is None or distance < best:
            if best is not None:
                rewards[agent] += self.route_bonus * (best - distance)
            self.best_station_distance[agent] = distance

    def _spread_stability_rewards(self, rewards, distances, bonus):
        covers = distances < 0.1
        self.spread_coverage_history.append(covers.any(axis=0))
        self.spread_holder_history.append(covers)
        stable = np.logical_and.reduce(self.spread_coverage_history)
        share = len(self.spread_coverage_history) / self.spread_coverage_history.maxlen
        bonus += self.spread_stability_bonus * share * (stable.mean() + 0.35 * stable.all())

        # A holder earns credit for continuing to cover a landmark it actually
        # serves on its own. Nearby landmarks may share the same holder.
        holders = np.logical_and.reduce(self.spread_holder_history)
        unique = holders & (covers.sum(axis=0) == 1)
        local_credit = 0.55 * self.spread_stability_bonus * share * unique.sum(axis=1)
        return {
            agent: rewards[agent] + bonus + float(credit)
            for agent, credit in zip(self.agents, local_credit, strict=True)
        }

    def rewards(self, rewards, observations, terminated, actions=None):
        if self.spread_collision_penalty:
            positions = np.stack([observations[agent][2:4] for agent in self.agents])
            distances = np.linalg.norm(positions[:, None] - positions, axis=-1)
            contacts = distances < self.spread_contact_distances
            cost = float(np.count_nonzero(contacts[self.spread_contact_indices]))
            rewards = {
                agent: value - self.spread_collision_penalty * cost
                for agent, value in rewards.items()
            }
        if self.spread_choice_bonus:
            if actions is None:
                raise ValueError("Spread distinct-choice rewards require the executed actions")
            diversity = len(set(actions.values())) / len(self.agents)
            rewards = {
                agent: value + self.spread_choice_bonus * diversity
                for agent, value in rewards.items()
            }
        if self.spread_coverage_bonus or self.spread_full_bonus or self.spread_stability_bonus:
            agent_distances = np.linalg.norm(
                np.stack(
                    [observations[agent][4 : self.landmarks_end] for agent in self.agents]
                ).reshape(len(self.agents), -1, 2),
                axis=-1,
            )
            distances = agent_distances.min(axis=0)
            # Smooth credit at the 0.1 evaluation radius. Every landmark contributes
            # once, even when several agents reach it.
            coverage = np.exp(-np.square(distances / 0.15)).mean()
            bonus = self.spread_coverage_bonus * float(coverage)
            if self.spread_full_bonus:
                # Reward the least-covered landmarks and consecutive physical coverage.
                smooth = np.exp(-np.square(distances / 0.24))
                covered = distances < 0.1
                held = (
                    covered
                    if self.spread_previous_coverage is None
                    else (covered & self.spread_previous_coverage)
                )
                bonus += self.spread_full_bonus * (
                    float(np.sort(smooth)[:2].mean())
                    + 0.35 * float(held.mean())
                    + 0.75 * float(held.all())
                )
                self.spread_previous_coverage = covered
            if self.spread_stability_bonus:
                return self._spread_stability_rewards(rewards, agent_distances, bonus)
            return {agent: reward + bonus for agent, reward in rewards.items()}
        shaped = dict(rewards)
        prey_capture_event = self.prey_capture_penalty and any(
            rewards[agent] > 0 for agent in self.agents if self.roles.get(agent, False)
        )
        if prey_capture_event:
            for agent in self.agents:
                if not self.roles[agent]:
                    shaped[agent] -= self.prey_capture_penalty
        if self.contact_bonus:
            hit = any(rewards[agent] > 0 for agent in self.agents if self.roles[agent])
            first_hit = hit and not self.contacted
            self.contacted |= hit
            for agent, obs in observations.items():
                shaped[agent] = rewards[agent] * 0.1
                shaped[agent] += self.contact_bonus * first_hit * (1 if self.roles[agent] else -1)
                if not self.roles[agent]:
                    boundary = float(np.maximum(np.abs(obs[2:4]) - 0.8, 0).sum())
                    shaped[agent] -= min(boundary, 1.0) * self.boundary_weight
        captured = self.survival_training and any(rewards[a] > 0 for a in self.predators)
        for agent, obs in observations.items():
            if self.survival_training and not self.roles[agent]:
                shaped[agent] = -5.0 if captured else 0.2
                boundary = np.maximum(np.abs(obs[2:4]) - 0.85, 0.0).sum()
                shaped[agent] -= 3.0 * float(boundary)
            if self.safety_reward and not self.roles[agent]:
                shaped[agent] -= self.safety_reward * self._prey_safety_cost(obs)
            if self.distance_reward:
                shaped[agent] += self.distance_reward * self._potential(agent, obs)
            if self.warehouse_transport:
                carrying = bool(obs[2])
                central_request = bool(obs[self.central_request_index])
                pickup = tuple(obs[:2])
                if (
                    carrying
                    and not self.previous_carrying[agent]
                    and central_request
                    and pickup not in self.rewarded_pickups
                ):
                    shaped[agent] += self.pickup_bonus
                    self.rewarded_pickups.add(pickup)
                if self.route_bonus:
                    self._credit_transport(agent, obs, carrying and bool(central_request), shaped)
                if self.requested_drop_penalty:
                    if self.previous_requested_load[agent] and not carrying and central_request:
                        shaped[agent] -= self.requested_drop_penalty
                    self.previous_requested_load[agent] = carrying and central_request
                self.previous_carrying[agent] = carrying
            progress = self.progress
            if self.name == "tag" and not self.roles[agent]:
                progress = self.prey_progress or self.progress
            if progress:
                potential = 0.0 if terminated[agent] else self._potential(agent, obs)
                shaped[agent] += progress * (self.gamma * potential - self.potentials[agent])
                self.potentials[agent] = potential
            if self.exploration and not terminated[agent]:
                shaped[agent] += self.exploration / math.sqrt(self._visit(agent, obs))
        if self.pursuit_feedback is not None:
            self.pursuit_feedback.apply(shaped, observations, actions)
        return shaped

"""Tag self-play for value decomposition, with separate learners for the two teams."""

import csv
import json
from dataclasses import asdict, replace

import numpy as np
import torch

from ..base import Policy
from ..baselines.mpe import cardinal_action
from ..baselines.tag.policy import tag_actions
from ..qmix.algorithm import TAG_FORMAT, QMIXPolicy, resolve_device
from ..qmix.networks import LocalQController, pack_observations
from ..qmix.replay import EpisodeReplay
from .tag_evasion.coach import EvasionCoach
from .tag_evasion.safety import bounded_clearance, predictive_boundary_actions
from .tag_evasion.symmetry import coach_example


def team_specs(env):
    full = env.describe()
    roles = env.policy_metadata["roles"]
    specs = {}
    for team, predator in (("predators", True), ("prey", False)):
        members = [i for i, agent in enumerate(full.agents) if bool(roles[agent]) == predator]
        if not members:
            raise ValueError("Tag self-play requires both teams")
        specs[team] = replace(
            full,
            agents=tuple(full.agents[i] for i in members),
            observation_sizes=tuple(full.observation_sizes[i] for i in members),
            action_counts=tuple(full.action_counts[i] for i in members),
        )
    return specs


def boundary_actions(observations, spec):
    mask = np.ones((len(spec.agents), max(spec.action_counts)), dtype=bool)
    for i, agent in enumerate(spec.agents):
        velocity, position = observations[agent][:2], observations[agent][2:4]
        projected = position + 0.18 * velocity
        if np.abs(projected).max() >= 0.8:
            mask[i] = False
            mask[i, cardinal_action(-projected)] = True
    return mask


class TagJointPolicy(Policy):
    def __init__(self, policies, boundary_guard=False, guard_mode="inward"):
        self.policies = policies
        self.boundary_guard = boundary_guard
        self.boundary_mask = (
            predictive_boundary_actions if guard_mode == "predictive" else boundary_actions
        )

    def reset(self):
        for policy in self.policies.values():
            policy.reset()

    def act(self, observations, deterministic=True):
        actions = {}
        for team, policy in self.policies.items():
            spec = policy.controller.spec
            local = {a: observations[a] for a in spec.agents}
            mask = (
                self.boundary_mask(local, spec) if self.boundary_guard and team == "prey" else None
            )
            epsilon = 0.0 if deterministic else policy.evaluation_epsilon
            actions.update(policy.sample_actions(local, epsilon, np.random, available_actions=mask))
        return actions


def load_joint_policy(data, env, device):
    from ...environments.base import EnvironmentSpec

    policies = {}
    specs = team_specs(env) if env is not None else None
    trained_team = data["config"].get("train_team", "all")
    expected = {"predators", "prey"} if trained_team == "all" else {trained_team}
    if data["teams"].keys() != expected:
        raise ValueError("Tag checkpoint teams must match the training scope")
    for team, saved in data["teams"].items():
        s = saved["spec"]
        spec = EnvironmentSpec(
            tuple(s["agents"]),
            tuple(s["observation_sizes"]),
            tuple(s["action_counts"]),
            s["state_size"],
        )
        if specs is not None and spec != specs[team]:
            raise ValueError("Tag checkpoint team spaces do not match the environment")
        controller = LocalQController(spec, data["config"]).to(resolve_device(device))
        controller.load_state_dict(saved["controller"])
        controller.eval()
        policies[team] = QMIXPolicy(controller, data["config"]["evaluation_epsilon"])
    return TagJointPolicy(
        policies,
        data["config"].get("tag_prey_boundary_guard", False),
        data["config"].get("tag_prey_guard_mode", "inward"),
    )


def team_potential(env):
    snapshot = env.task_snapshot()
    positions, predators = snapshot["positions"], snapshot["predators"]
    distance = np.linalg.norm(
        positions[predators, None, :] - positions[None, ~predators, :], axis=-1
    )
    # Use several pursuers' distances, so one close pursuer does not exhaust the signal.
    return {
        "predators": -float(distance.min(axis=1).mean()),
        "prey": float(distance.min(axis=0).mean()),
    }


def train_tag(env, obs, out, config, learner_factory, device, implementation):
    from ..qmix.trainer import aggregate_reward, environment_state, epsilon_at, training_contract

    full = env.describe()
    specs = team_specs(env)
    qmix_tag = config["algorithm"] == "qmix"
    train_team = config.get("train_team", "all")
    # Use the same initialization order for matched seeds in joint and one-sided training.
    learners = {team: learner_factory(spec, config, device) for team, spec in specs.items()}
    if train_team != "all":
        learners = {train_team: learners[train_team]}
    trained_specs = {team: specs[team] for team in learners}
    policies = {
        team: QMIXPolicy(learner.controller, config["evaluation_epsilon"])
        for team, learner in learners.items()
    }
    boundary_guard = config.get("tag_prey_boundary_guard", False)
    guard_mode = config.get("tag_prey_guard_mode", "inward")
    boundary_mask = predictive_boundary_actions if guard_mode == "predictive" else boundary_actions
    safety_weight = config.get("tag_prey_safety_weight", 0.0)
    prey_coach_weight = config.get("tag_prey_coach_weight", 0.0)
    predator_coach_weight = config.get("tag_predator_coach_weight", 0.0)
    coach_updates = config.get("tag_coach_updates", 1)
    coach_symmetry = config.get("tag_coach_symmetry", False)
    demo_every = config.get("tag_prey_demo_every", 0)
    replay = {
        team: EpisodeReplay(
            spec,
            config["replay_capacity"],
            config["seed"] + (2 * i if qmix_tag else i) + 1,
            use_action_availability=boundary_guard and team == "prey",
        )
        for i, (team, spec) in enumerate(specs.items())
        if team in learners
    }
    rng = np.random.default_rng(config["seed"])
    # Keep the PR's independent exploration and replay streams for QMIX checkpoints.
    team_rng = (
        {team: np.random.default_rng(config["seed"] + 2 * i) for i, team in enumerate(specs)}
        if qmix_tag
        else dict.fromkeys(specs, rng)
    )
    opponent_rng = np.random.default_rng([config["seed"], 786])
    rule_probability = config.get("tag_rule_predator_probability", 0.0)
    for i, agent in enumerate(full.agents):
        env.action_space(agent).seed(config["seed"] + i)
    steps = episodes = 0
    weight = config.get("tag_progress_weight", 0.0)
    contract = {
        **training_contract(config, implementation),
        "reward_scope": (
            "separate_tag_teams"
            if qmix_tag
            else ("separate_predator_and_prey_teams" if train_team == "all" else train_team)
        ),
        "train_team": train_team,
        "opponent_training": (
            "fixed_rule"
            if train_team != "all"
            else (
                "self_play_with_rule_predator_episodes"
                if rule_probability
                else "simultaneous_self_play"
            )
        ),
        "tag_progress_weight": weight,
        "tag_prey_boundary_guard": boundary_guard,
        "tag_rule_predator_probability": rule_probability,
        "tag_prey_guard_mode": guard_mode,
        "tag_prey_safety_weight": safety_weight,
        "tag_prey_coach_weight": prey_coach_weight,
        "tag_predator_coach_weight": predator_coach_weight,
        "tag_prey_demo_every": demo_every,
        "tag_coach_updates": coach_updates,
        "tag_coach_symmetry": coach_symmetry,
    }

    def save(path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".pt.tmp")
        update_counts = {team: learner.updates for team, learner in learners.items()}
        torch.save(
            {
                "format": TAG_FORMAT if qmix_tag else f"teamwork.{config['algorithm']}.v1",
                "config": config,
                "steps": steps,
                "updates": sum(update_counts.values()) if qmix_tag else update_counts,
                "spec": asdict(full),
                "teams": {
                    team: {
                        "spec": asdict(specs[team]),
                        "controller": learner.controller.state_dict(),
                        "mixer": learner.mixer.state_dict(),
                        **({"updates": learner.updates} if qmix_tag else {}),
                    }
                    for team, learner in learners.items()
                },
                "training_contract": contract,
                "resume_supported": False,
            },
            temporary,
        )
        temporary.replace(path)

    (out / "training_contract.json").write_text(json.dumps(contract, indent=2), encoding="utf-8")
    with (
        (out / "episodes.csv").open("w", newline="", encoding="utf-8") as episode_file,
        (out / "updates.csv").open("w", newline="", encoding="utf-8") as update_file,
    ):
        results = csv.writer(episode_file)
        results.writerow(("episode", "steps", *full.agents))
        fields = [
            "team",
            "update",
            "steps",
            "loss",
            "grad_norm",
            "td_error_abs",
            "q_total_mean",
            "target_mean",
            "valid_transitions",
            *next(iter(learners.values())).extra_metrics,
        ]
        if qmix_tag:
            fields[3:3] = ["episodes", "epsilon", "replay_episodes"]
        if prey_coach_weight or predator_coach_weight:
            fields.append("coach_loss")
        updates = csv.DictWriter(update_file, fieldnames=fields)
        updates.writeheader()
        while steps < config["total_steps"]:
            for policy in policies.values():
                policy.reset()
            rule_predators = bool(rule_probability and opponent_rng.random() < rule_probability)
            active_specs = {"prey": specs["prey"]} if rule_predators else trained_specs
            fixed_agents = tuple(
                agent
                for team, spec in specs.items()
                if team not in active_specs
                for agent in spec.agents
            )
            start_state = environment_state(env, full)
            trajectories = {}
            returns = dict.fromkeys(full.agents, 0.0)
            for team, spec in active_specs.items():
                trajectories[team] = {
                    "states": [start_state],
                    "observations": [pack_observations({a: obs[a] for a in spec.agents}, spec)],
                    "actions": [],
                    "rewards": [],
                    "terminated": [],
                    "truncated": [],
                }
            if boundary_guard and "prey" in active_specs:
                trajectories["prey"]["available_actions"] = [boundary_mask(obs, specs["prey"])]
            potential = team_potential(env) if weight else None
            demo = bool(demo_every and episodes % demo_every == 0)
            prey_agent = specs["prey"].agents[0]
            coach = (
                EvasionCoach(env, horizon=10, beam_width=12) if prey_coach_weight or demo else None
            )
            labels = {team: [] for team in active_specs}
            while steps < config["total_steps"]:
                rule = tag_actions(env, obs) if fixed_agents or predator_coach_weight else {}
                actions = {agent: rule[agent] for agent in fixed_agents}
                epsilon = epsilon_at(steps, config)
                for team, spec in active_specs.items():
                    local = {a: obs[a] for a in spec.agents}
                    avail = trajectories[team].get("available_actions")
                    mask = avail[-1] if avail is not None else None
                    actions.update(
                        policies[team].sample_actions(
                            local, epsilon, team_rng[team], available_actions=mask
                        )
                    )
                if coach is not None:
                    availability = trajectories["prey"].get("available_actions")
                    allowed = availability[-1][0] if availability is not None else None
                    # Label live states as well as teacher rollouts. Sparse labels save planner calls.
                    label = coach.choose(allowed) if demo or len(labels["prey"]) % 2 == 0 else -100
                    labels["prey"].append([label])
                    if demo:
                        actions[prey_agent] = label
                if predator_coach_weight and "predators" in active_specs:
                    labels["predators"].append([rule[a] for a in specs["predators"].agents])
                obs, rewards, terminated, truncated, _ = env.step(actions)
                agents = set(full.agents)
                if set(terminated) != agents or set(truncated) != agents:
                    raise ValueError("Tag requires fixed-population termination dictionaries")
                if len(set(terminated.values())) != 1 or len(set(truncated.values())) != 1:
                    raise ValueError("Tag requires synchronous team episode endings")
                steps += 1
                terminal = all(terminated.values())
                time_limit = all(truncated.values())
                cutoff = steps == config["total_steps"]
                if not (terminal or time_limit) and set(env.agents) != agents:
                    raise ValueError("Tag agent population changed during collection")
                if set(rewards) != agents or (not terminal and set(obs) != agents):
                    raise ValueError("Tag rewards and observations must cover the fixed population")
                next_state = (
                    np.zeros(full.state_size, np.float32)
                    if terminal
                    else environment_state(env, full)
                )
                next_potential = team_potential(env) if weight and not terminal else None
                for team, spec in active_specs.items():
                    trajectory = trajectories[team]
                    local_rewards = {a: rewards[a] for a in spec.agents}
                    reward = aggregate_reward(
                        local_rewards, spec.agents, config["reward_aggregation"]
                    )
                    if team == "prey" and safety_weight:
                        reward += safety_weight * bounded_clearance(env.task_snapshot())
                    elif potential is not None:
                        following = next_potential[team] if next_potential is not None else 0.0
                        reward += weight * (config["gamma"] * following - potential[team])
                    next_obs = (
                        np.zeros_like(trajectory["observations"][0])
                        if terminal
                        else pack_observations({a: obs[a] for a in spec.agents}, spec)
                    )
                    trajectory["states"].append(next_state)
                    trajectory["observations"].append(next_obs)
                    trajectory["actions"].append([actions[a] for a in spec.agents])
                    trajectory["rewards"].append(reward)
                    if "available_actions" in trajectory:
                        previous = trajectory["available_actions"][-1]
                        availability = (
                            np.ones_like(previous) if terminal else boundary_mask(obs, spec)
                        )
                        trajectory["available_actions"].append(availability)
                    trajectory["terminated"].append(float(terminal))
                    trajectory["truncated"].append(float((time_limit or cutoff) and not terminal))
                potential = next_potential
                for agent in returns:
                    returns[agent] += rewards[agent]
                if terminal or time_limit or cutoff:
                    if terminal or time_limit:
                        episodes += 1
                        results.writerow((episodes, steps, *(returns[a] for a in full.agents)))
                        episode_file.flush()
                    for team, trajectory in trajectories.items():
                        buffer = replay[team]
                        learner = learners[team]
                        buffer.add({key: np.asarray(values) for key, values in trajectory.items()})
                        coach_weight = (
                            prey_coach_weight if team == "prey" else predator_coach_weight
                        )
                        coach_loss = None
                        if coach_weight and labels[team]:
                            for update in range(coach_updates):
                                example, targets = (
                                    coach_example(trajectory, labels[team], update)
                                    if coach_symmetry
                                    else (trajectory, labels[team])
                                )
                                coach_loss = learner.imitate_episode(
                                    example, device, coach_weight, teacher_actions=targets
                                )
                        if len(buffer) >= max(
                            config["batch_size"], config["learning_starts_episodes"]
                        ):
                            for _ in range(config["updates_per_episode"]):
                                metrics = learner.train_batch(
                                    buffer.sample(config["batch_size"], device)
                                )
                                if qmix_tag:
                                    metrics.update(
                                        episodes=episodes,
                                        epsilon=epsilon,
                                        replay_episodes=len(buffer),
                                    )
                                if coach_loss is not None:
                                    metrics["coach_loss"] = coach_loss
                                updates.writerow(
                                    {
                                        "team": team,
                                        "update": learner.updates,
                                        "steps": steps,
                                        **metrics,
                                    }
                                )
                    update_file.flush()
                if config["checkpoint_interval"] and steps % config["checkpoint_interval"] == 0:
                    save(out / "checkpoints" / f"step_{steps:09d}.pt")
                if terminal or time_limit or cutoff:
                    if qmix_tag:
                        update_counts = {
                            team: learner.updates for team, learner in learners.items()
                        }
                        replay_size = len(next(iter(replay.values())))
                        print(
                            f"steps={steps} episodes={episodes} updates={update_counts} "
                            f"replay={replay_size} epsilon={epsilon:.4f}",
                            flush=True,
                        )
                    if not cutoff:
                        obs, _ = env.reset(seed=config["seed"] + episodes)
                    break
    checkpoint = out / "model.pt"
    save(checkpoint)
    return checkpoint

from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from teamwork.algorithms.physical_actions import PhysicalActionMask, mask_scores
from teamwork.algorithms.tag_self_play import tag_opponent_pool
from teamwork.algorithms.vdn.trainer import ReplayBuffer, Transition, _add_transition
from teamwork.algorithms.vdn_mat_dec.environments import make_env
from teamwork.algorithms.vdn_mat_dec.environments.grid import warehouse_direction_action


@pytest.mark.parametrize("terminal", [False, True])
def test_n_step_flush_preserves_final_observation_and_timeout(terminal):
    replay = ReplayBuffer(8, 0, positive_samples=1)
    pending = deque()
    actions = {"agent": 0}
    observations = [{"agent": np.array([i])} for i in range(4)]
    masks = {"agent": np.array([True, False])}
    for i, reward in enumerate([1, 2, 4]):
        transition = Transition(
            observations[i],
            actions,
            reward,
            observations[i + 1],
            terminal and i == 2,
            positive=i == 2,
            next_masks=masks if i == 2 else None,
        )
        _add_transition(replay, pending, transition, 3, 0.5, boundary=i == 2)

    assert not pending
    assert [item.reward for item in replay.data] == [3, 4, 4]
    assert [item.horizon for item in replay.data] == [3, 2, 1]
    for item in replay.data:
        assert item.next_observations is observations[-1]
        assert item.next_masks is masks
        assert item.terminated == terminal
        assert item.positive


def test_lbf_mask_matches_simulator_rules():
    pytest.importorskip("lbforaging")
    env = make_env("lbf", sight=8)
    rng = np.random.default_rng(2)
    try:
        mask = PhysicalActionMask(env, "lbf")
        simulator = env.base.unwrapped
        for seed in range(5):
            obs, _ = env.reset(seed=seed)
            for _ in range(20):
                if not env.agents:
                    break
                actions = {}
                for agent, player in zip(env.agents, simulator.players, strict=True):
                    allowed = np.flatnonzero(mask(obs[agent]))
                    assert set(allowed) == {a.value for a in simulator._valid_actions[player]}
                    actions[agent] = int(rng.choice(allowed))
                obs, *_ = env.step(actions)
    finally:
        env.close()


def test_rware_compass_matches_native_rotation():
    warehouse = pytest.importorskip("rware.warehouse")
    up, down, left, right = warehouse.Direction
    clockwise = [up, right, down, left]
    for current in clockwise:
        observation = np.zeros(8)
        observation[current.value + 3] = 1
        robot = warehouse.Agent(0, 0, current, 0)
        for desired in clockwise:
            robot.req_action = warehouse.Action(
                warehouse_direction_action(observation, desired.value + 1)
            )
            delta = (clockwise.index(desired) - clockwise.index(current)) % 4
            if delta == 0:
                assert robot.req_action == warehouse.Action.FORWARD
            else:
                expected = clockwise[(clockwise.index(current) - 1) % 4] if delta == 2 else desired
                assert robot.req_direction() == expected


def test_rware_masks_ignore_request_bits_and_station_features():
    simulator = SimpleNamespace(
        fast_obs=True, msg_bits=0, normalised_coordinates=False, sensor_range=1, grid_size=(11, 10)
    )
    env = SimpleNamespace(base=SimpleNamespace(unwrapped=simulator), action_mode="compass")
    mask = PhysicalActionMask(env, "rware")
    observation = np.zeros(8 + 9 * 7 + 4)
    observation[3] = 1
    assert mask(observation).tolist() == [True, False, True, True, True, False]
    observation[14:71:7] = 1
    observation[71:] = 1
    assert mask(observation).tolist() == [True, False, True, True, True, False]


def test_masked_categorical_has_finite_gradients():
    scores = torch.randn(2, 4, requires_grad=True)
    distribution = torch.distributions.Categorical(
        logits=mask_scores(scores, np.array([True, False, True, False]))
    )
    actions = torch.tensor([0, 2])
    (distribution.entropy().mean() + distribution.log_prob(actions).mean()).backward()
    assert torch.isfinite(scores.grad).all()
    assert torch.equal(scores.grad[:, [1, 3]], torch.zeros(2, 2))


def test_tag_history_freezes_independent_policy_parameters():
    first = torch.nn.Linear(2, 1)
    second = torch.nn.Linear(2, 1)
    config = {
        "env": "tag",
        "seed": 1,
        "opponent_pool_size": 2,
        "opponent_snapshot_interval": 10,
        "opponent_pool_probability": 0.9,
    }
    models = {"predators": {"a": first, "b": first}, "prey": {"c": second}}
    pool = tag_opponent_pool(config, models)
    assert pool.episode(0) == (None, {})
    team, snapshot = pool.episode(10)
    model = next(iter(models[team].values()))
    frozen = next(iter(snapshot.values()))
    assert frozen is not model
    assert not frozen.training
    assert all(not parameter.requires_grad for parameter in frozen.parameters())
    weight = frozen.weight.detach().clone()
    with torch.no_grad():
        model.weight.add_(1)
    torch.testing.assert_close(frozen.weight, weight)


def test_warehouse_transport_milestones_cannot_be_farmed_by_reversing():
    from teamwork.algorithms.reward_shaping import OnlineRewardShaping

    simulator = SimpleNamespace(
        fast_obs=True, msg_bits=0, normalised_coordinates=False, sensor_range=1, goals=[(4, 10)]
    )
    env = SimpleNamespace(base=SimpleNamespace(unwrapped=simulator))
    agent = "agent_0"

    def observation(y, carrying=False, requested=True):
        local = np.zeros(71)
        local[:3] = (4, y, carrying)
        local[42] = requested  # Center sensor's request flag.
        return {agent: local}

    config = {
        "env": "rware",
        "gamma": 0.99,
        "warehouse_pickup_bonus": 0.3,
        "warehouse_route_bonus": 0.15,
    }
    shaping = OnlineRewardShaping(env, config, observation(5))
    ended = {agent: False}

    def learn(y, carrying, requested=True, raw=0):
        rewards = {agent: raw}
        shaped = shaping.rewards(rewards, observation(y, carrying, requested), ended)
        assert rewards[agent] == raw
        return shaped[agent]

    assert learn(5, True) == pytest.approx(0.3)
    assert learn(6, True) == pytest.approx(0.15)
    assert learn(5, True) == 0
    assert learn(5, False) == 0
    assert learn(5, True) == 0
    assert learn(6, True) == 0
    assert learn(7, True) == pytest.approx(0.15)
    assert learn(10, True, requested=False, raw=1) == 1
    assert shaping.best_station_distance[agent] is None


def test_tag_prey_only_progress_shapes_only_prey_rewards():
    from teamwork.algorithms.reward_shaping import OnlineRewardShaping

    env = make_env("tag", num_good=1, num_adversaries=3, num_obstacles=2, max_cycles=5)
    try:
        observations, _ = env.reset(seed=4)
        roles = env.policy_metadata["roles"]
        prey = next(agent for agent in env.possible_agents if not roles[agent])
        local = {
            agent: np.asarray(value, dtype=np.float32).copy()
            for agent, value in observations.items()
        }
        local[prey][2:4] = 0
        start = 4 + 2 * env.policy_metadata["landmark_count"]
        local[prey][start : start + 6] = np.tile([0.5, 0.5], 3)
        shaping = OnlineRewardShaping(
            env,
            {
                "env": "tag",
                "gamma": 0.99,
                "tag_prey_progress_bonus": 2.0,
                "tag_prey_distance_cap": 2.0,
                "tag_prey_boundary_weight": 4.0,
            },
            local,
        )
        raw = dict.fromkeys(env.possible_agents, 1.0)
        shaped = shaping.rewards(raw, local, dict.fromkeys(env.possible_agents, False))
        assert shaped[prey] < raw[prey]
        for agent in env.possible_agents:
            if roles[agent]:
                assert shaped[agent] == raw[agent]
    finally:
        env.close()


def test_tag_contact_penalty_uses_actual_pursuer_reward_only():
    from teamwork.algorithms.reward_shaping import OnlineRewardShaping

    env = make_env("tag", num_good=1, num_adversaries=3, num_obstacles=2, max_cycles=5)
    try:
        observations, _ = env.reset(seed=5)
        roles = env.policy_metadata["roles"]
        config = {
            "env": "tag",
            "gamma": 0.99,
            "tag_prey_capture_penalty": 4.0,
        }
        shaping = OnlineRewardShaping(env, config, observations)
        prey = next(agent for agent in env.possible_agents if not roles[agent])
        predator = next(agent for agent in env.possible_agents if roles[agent])
        raw = dict.fromkeys(env.possible_agents, 0.0)
        raw[predator] = 10.0
        shaped = shaping.rewards(raw, observations, dict.fromkeys(env.possible_agents, False))
        assert raw[prey] == 0
        assert shaped[prey] == -4
        assert shaped[predator] == 10
    finally:
        env.close()


def test_tag_velocity_controller_uses_only_local_velocity():
    from teamwork.algorithms.vdn_mat_dec.environments.tag_controller import TagVelocityController

    controller = TagVelocityController(target_speed=0.8)
    observation = np.zeros(18, dtype=np.float32)
    # Choices 1–4 preserve native Tag's cardinal motor-action numbering.
    assert controller.motor_action(observation, 1) == 1
    assert controller.motor_action(observation, 2) == 2
    assert controller.motor_action(observation, 3) == 3
    assert controller.motor_action(observation, 4) == 4
    observation[:2] = (0.0, 1.0)
    assert controller.motor_action(observation, 0) == 3
    # The same choice and own velocity give the same motor command regardless
    # of relative positions or role slots.
    observation[4:] = 100
    assert controller.motor_action(observation, 0) == 3


def test_tag_velocity_environment_has_independent_desired_motion_actions():
    env = make_env(
        "tag",
        action_mode="velocity",
        num_good=1,
        num_adversaries=3,
        num_obstacles=2,
        max_cycles=3,
    )
    try:
        env.reset(seed=2)
        assert env.policy_metadata["action_mode"] == "velocity"
        assert all(env.action_space(agent).n == 9 for agent in env.possible_agents)
        roles = env.policy_metadata["roles"]
        speeds = {agent: env.controllers[agent].target_speed for agent in env.possible_agents}
        assert all(
            speeds[agent] == (0.9 if roles[agent] else 1.15) for agent in env.possible_agents
        )
        for _ in range(3):
            actions = {agent: 0 for agent in env.agents}
            env.step(actions)
        assert not env.agents
    finally:
        env.close()


@pytest.mark.parametrize("algorithm", ["vdn", "mat_dec"])
def test_tag_rule_pursuer_curriculum_keeps_both_teams_learning(algorithm, tmp_path, monkeypatch):
    from teamwork.algorithms.baselines import baseline_actions
    from teamwork.algorithms.names import canonical_algorithm_name

    if algorithm == "vdn":
        from teamwork.algorithms.vdn import trainer

        options = {
            "batch_size": 4,
            "warmup_steps": 4,
            "replay_capacity": 32,
            "target_update_frequency": 2,
        }
    else:
        from teamwork.algorithms.mat_dec import trainer

        options = {
            "embedding_dim": 16,
            "num_heads": 2,
            "rollout_steps": 8,
            "batch_size": 4,
            "epochs": 1,
        }

    env = make_env(
        "tag",
        num_good=1,
        num_adversaries=3,
        num_obstacles=2,
        max_cycles=2,
    )
    calls = []
    original = baseline_actions

    def record_rule_actions(environment, observations, policy="random"):
        if policy == "rule":
            calls.append(1)
        return original(environment, observations, policy)

    monkeypatch.setattr(trainer, "make_env", lambda *args, **kwargs: env)
    monkeypatch.setattr(trainer, "baseline_actions", record_rule_actions)
    output = tmp_path / algorithm
    config = {
        "algorithm": canonical_algorithm_name(algorithm),
        "env": "tag",
        "seed": 17,
        "total_steps": 100,
        "env_kwargs": {
            "num_good": 1,
            "num_adversaries": 3,
            "num_obstacles": 2,
            "max_cycles": 2,
        },
        "tag_rule_opponent_probability": 0.7,
        **options,
    }
    try:
        trainer.train(config, output)
    finally:
        env.close()

    checkpoint = torch.load(output / "model.pt", weights_only=True)
    assert checkpoint["updates_by_team"]["predators"] > 0
    assert checkpoint["updates_by_team"]["prey"] > 0
    assert calls


@pytest.mark.parametrize("algorithm", ["vdn", "mat_dec"])
def test_tag_rule_curriculum_validates_probability_and_scope(algorithm):
    from teamwork.algorithms.names import canonical_algorithm_name

    module = (
        "teamwork.algorithms.vdn.trainer"
        if algorithm == "vdn"
        else "teamwork.algorithms.mat_dec.trainer"
    )
    import importlib

    trainer = importlib.import_module(module)
    base = {
        "algorithm": canonical_algorithm_name(algorithm),
        "env": "tag",
        "seed": 1,
        "total_steps": 8,
    }
    resolve = trainer._resolve_config if algorithm == "vdn" else trainer.resolve_config
    with pytest.raises(ValueError, match="probability"):
        resolve({**base, "tag_rule_opponent_probability": 1.0})
    with pytest.raises(ValueError, match="only for Tag"):
        resolve(
            {
                **base,
                "env": "spread",
                "tag_rule_opponent_probability": 0.5,
            }
        )

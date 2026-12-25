from types import SimpleNamespace

import numpy as np

from teamwork.algorithms.vdn_mat_dec.baselines.lbf.policy import lbf_actions
from teamwork.algorithms.vdn_mat_dec.baselines.rware import WarehouseRulePolicy
from teamwork.algorithms.vdn_mat_dec.environments import make_env


def test_lbf_rule_loads_adjacent_food_and_moves_toward_shared_food():
    env = make_env(
        "lbf",
        id="Foraging-8x8-2p-1f-coop-v3",
        sight=8,
        max_episode_steps=50,
    )
    try:
        observations, _ = env.reset(seed=10)
        for obs in observations.values():
            obs[0:3] = (2, 2, 3)
        observations["agent_0"][3:9] = (2, 1, 1, 5, 5, 2)
        observations["agent_1"][3:9] = (5, 5, 2, 2, 1, 1)
        actions = lbf_actions(env, observations)
        assert actions == {"agent_0": 5, "agent_1": 1}
    finally:
        env.close()


def make_rware_observation(position, *, carrying=False, requested=False):
    observation = np.zeros(71, dtype=np.float32)
    observation[:3] = (*position, float(carrying))
    observation[3] = 1
    center = 8 + 4 * 7
    observation[center] = 1
    if requested:
        observation[center + 5 : center + 7] = 1
    return observation


def make_rware_rule_policy():
    layout = np.ones((5, 5), dtype=bool)
    layout[2, 2] = False
    simulator = SimpleNamespace(
        fast_obs=True,
        normalised_coordinates=False,
        highways=layout,
        goals=[(4, 2)],
        sensor_range=1,
        msg_bits=0,
    )
    env = SimpleNamespace(
        base=SimpleNamespace(unwrapped=simulator),
        action_mode="relative",
        possible_agents=("agent_0", "agent_1"),
    )
    return WarehouseRulePolicy(env)


def test_rware_rule_picks_a_requested_shelf_seen_under_the_robot():
    policy = make_rware_rule_policy()
    observations = {
        "agent_0": make_rware_observation((2, 2), requested=True),
        "agent_1": make_rware_observation((1, 2)),
    }
    assert policy.act(observations)["agent_0"] == 4


def test_rware_rule_returns_a_delivered_shelf_to_storage():
    policy = make_rware_rule_policy()
    observations = {
        "agent_0": make_rware_observation((4, 2), carrying=True),
        "agent_1": make_rware_observation((1, 2)),
    }
    policy.pickup_cells["agent_0"] = (2, 2)
    assert policy.act(observations)["agent_0"] == 2


def test_rware_rule_routes_a_carried_shelf_along_the_public_aisle():
    policy = make_rware_rule_policy()
    observations = {
        "agent_0": make_rware_observation((2, 2), carrying=True, requested=True),
        "agent_1": make_rware_observation((1, 2)),
    }
    assert policy.act(observations)["agent_0"] == 3

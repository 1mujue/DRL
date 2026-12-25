"""Check that Tag's pursuit hint shapes only the executed training transition."""

import numpy as np
import pytest

from teamwork.algorithms.reward_shaping import validate_reward_shaping
from teamwork.algorithms.tag_pursuit_feedback import TagPursuitFeedback
from teamwork.algorithms.tag_symmetry import MODES, transform_observation
from teamwork.algorithms.vdn_mat_dec.environments.motion_features import PreyMotionFeatures

AGENT = "adversary_0"
VIEW = np.array(
    [
        0,
        0,
        0,
        0,  # own velocity and position
        -0.8,
        -0.8,
        -0.8,
        0.8,  # landmarks
        -0.6,
        0.6,
        -0.6,
        -0.6,  # teammates
        0.65,
        0,
        0,
        0,  # prey relative position and velocity
    ],
    dtype=np.float32,
)


def apply(feedback, view, action, displacement):
    following = view.copy()
    following[2:4] += displacement
    rewards = {AGENT: 1.0, "agent_0": 2.0}
    actions = {AGENT: action}
    feedback.apply(rewards, {AGENT: following}, actions)
    assert rewards["agent_0"] == 2.0
    assert actions == {AGENT: action}
    return rewards[AGENT]


def test_hint_rewards_selected_approach_and_penalizes_failed_movement():
    feedback = TagPursuitFeedback((AGENT,), 8, weight=0.45, total_steps=100)
    feedback.reset({AGENT: VIEW})
    approach = apply(feedback, VIEW, 2, [0.04, 0])
    feedback.reset({AGENT: VIEW})
    stalled = apply(feedback, VIEW, 2, [0, 0])
    feedback.reset({AGENT: VIEW})
    retreats = apply(feedback, VIEW, 1, [-0.04, 0])
    assert approach > stalled > 1.0 > retreats


def test_hint_rotates_consistently_and_fades_across_episode_resets():
    feedback = TagPursuitFeedback((AGENT,), 8, weight=0.45, total_steps=3)
    rotation = MODES["rotate"][2]
    rotated = transform_observation(VIEW, 16, rotation, None)
    motors = PreyMotionFeatures.motors
    action = np.argmin(np.linalg.norm(motors - motors[2] @ rotation.T, axis=-1))
    feedback.reset({AGENT: rotated})
    rotated_reward = apply(feedback, rotated, action, np.array([0.04, 0]) @ rotation.T)
    control = TagPursuitFeedback((AGENT,), 8, weight=0.45, total_steps=3)
    control.reset({AGENT: VIEW})
    assert rotated_reward == pytest.approx(apply(control, VIEW, 2, [0.04, 0]))
    feedback.reset({AGENT: VIEW})
    assert 1.0 < apply(feedback, VIEW, 2, [0.04, 0]) < rotated_reward
    feedback.reset({AGENT: VIEW})
    assert apply(feedback, VIEW, 2, [0.04, 0]) == 1.0


def test_raw_observation_feedback_configuration():
    config = {"env": "tag", "train_team": "predators", "tag_pursuit_feedback": 0.45}
    validate_reward_shaping(config)
    with pytest.raises(ValueError, match="raw full-view pursuit observations"):
        validate_reward_shaping({**config, "tag_pursuit_scorer": True})
    with pytest.raises(ValueError, match="finite and nonnegative"):
        validate_reward_shaping({**config, "tag_pursuit_feedback": -0.45})

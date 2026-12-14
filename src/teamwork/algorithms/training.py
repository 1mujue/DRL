"""训练阵营校验、队伍选择与固定对手动作。"""

import math

from .baselines import baseline_actions
from .names import CENTRALIZED_PPO, canonical_algorithm_name

JOINT_TAG_ALGORITHMS = frozenset({"vdn", "mat_dec"})
FIXED_OPPONENT_ALGORITHMS = frozenset({"ippo", "iql", CENTRALIZED_PPO}) | JOINT_TAG_ALGORITHMS
TAG_TEAM_Q_ALGORITHMS = frozenset({"qtran", "qplex"})


def validate_training_scope(config, *, require_fixed_opponent=False):
    """在启动训练前检查所选算法是否实现请求中的阵营模式。"""
    team = config.get("train_team", "all")
    opponent = config.get("train_opponent")
    joint_training = team == "all" and opponent is None
    if config["env"] != "tag":
        if not joint_training:
            raise ValueError("Fixed-opponent training is supported only for Tag")
        return
    if joint_training and not require_fixed_opponent:
        return
    algorithm = canonical_algorithm_name(config["algorithm"])
    team_q = algorithm in TAG_TEAM_Q_ALGORITHMS and config.get("tag_self_play") is True
    if algorithm not in FIXED_OPPONENT_ALGORITHMS and not team_q:
        raise ValueError(
            f"{algorithm} does not support fixed-opponent Tag training. "
            "Choose a cooperative environment or a supported algorithm."
        )
    if team_q and opponent != "rule":
        raise ValueError("Team Q fixed-opponent Tag training requires train_opponent rule")
    if team not in ("predators", "prey") or opponent not in ("rule", "random"):
        raise ValueError(
            "Fixed-opponent training requires Tag, train_team predators/prey "
            "and train_opponent random/rule"
        )


def training_agents(env, config):
    validate_training_scope(config)
    team = config.get("train_team", "all")
    if team == "all":
        return list(env.possible_agents)
    roles = env.policy_metadata["roles"]
    return [a for a in env.possible_agents if roles[a] == (team == "predators")]


def learning_teams(env, config):
    """Keep learning objectives separate for the two opposing Tag roles."""
    names = list(env.possible_agents)
    if config["env"] != "tag":
        return {"all": names}
    roles = env.policy_metadata["roles"]
    teams = {
        "predators": [agent for agent in names if roles[agent]],
        "prey": [agent for agent in names if not roles[agent]],
    }
    if not all(teams.values()):
        raise ValueError("Tag requires both predators and prey")
    team = config.get("train_team", "all")
    return teams if team == "all" else {team: teams[team]}


def with_opponent_actions(env, observations, actions, config, *, opponent=None):
    opponent = opponent or config.get("train_opponent")
    if opponent:
        return {**baseline_actions(env, observations, opponent), **actions}
    return actions


def validate_tag_random_opponent_mix(config):
    probability = config.get("tag_random_opponent_probability", 0.0)
    if (
        type(probability) not in (int, float)
        or not math.isfinite(probability)
        or not 0 <= probability < 1
    ):
        raise ValueError("tag_random_opponent_probability must be finite and in [0, 1)")
    if probability and (
        config["env"] != "tag"
        or config.get("train_opponent") != "rule"
        or config.get("train_team") not in ("predators", "prey")
        or canonical_algorithm_name(config["algorithm"]) not in JOINT_TAG_ALGORITHMS
    ):
        raise ValueError("The random-opponent mix requires single-team VDN or MAT-Dec Tag training")


def tag_episode_opponent(config, rng):
    probability = config.get("tag_random_opponent_probability", 0.0)
    return "random" if probability and rng.random() < probability else config.get("train_opponent")


def validate_tag_rule_opponent(config):
    """Validate a joint-training curriculum that occasionally uses rule pursuers."""
    probability = config.get("tag_rule_opponent_probability", 0.0)
    if (
        isinstance(probability, bool)
        or not isinstance(probability, (int, float))
        or not math.isfinite(probability)
        or not 0 <= probability < 1
    ):
        raise ValueError("tag_rule_opponent_probability must be finite and in [0, 1)")
    if probability:
        if config["env"] != "tag":
            raise ValueError("Rule-pursuer curriculum is supported only for Tag")
        if config.get("train_team", "all") != "all" or config.get("train_opponent"):
            raise ValueError("Rule-pursuer curriculum requires joint Tag training")
        if config.get("opponent_pool_size", 0):
            raise ValueError("Choose either rule-pursuer episodes or historical opponents")
    return float(probability)


def tag_first_capture(config, rewards, predators):
    """End survival training at the first native contact, as scored by this Tag task."""
    return config.get("tag_survival_training", False) and any(
        rewards[agent] > 0 for agent in predators
    )


def validate_tag_survival(config):
    enabled = config.get("tag_survival_training", False)
    if type(enabled) is not bool:
        raise ValueError("tag_survival_training must be boolean")
    if enabled and (config["env"] != "tag" or config.get("env_kwargs", {}).get("num_good", 1) != 1):
        raise ValueError("Tag survival training requires exactly one prey")

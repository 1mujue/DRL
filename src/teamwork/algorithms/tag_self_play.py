"""Sample frozen opponents from earlier reinforcement-learning policies."""

from collections import deque
from copy import deepcopy
from random import Random


def tag_opponent_pool(config, policies):
    size = config.get("opponent_pool_size", 0)
    if type(size) is not int or size < 0:
        raise ValueError("opponent_pool_size must be a nonnegative integer")
    if size == 0:
        return None
    if config["env"] != "tag" or config.get("train_team", "all") != "all":
        raise ValueError("Historical opponents require dual-team Tag training")
    return TagOpponentPool(config, policies)


class TagOpponentPool:
    def __init__(self, config, policies):
        self.interval = config.get("opponent_snapshot_interval", 4000)
        self.probability = config.get("opponent_pool_probability", 0.5)
        if type(self.interval) is not int or self.interval < 1:
            raise ValueError("opponent_snapshot_interval must be a positive integer")
        if type(self.probability) not in (int, float) or not 0 < self.probability < 1:
            raise ValueError("opponent_pool_probability must be strictly between 0 and 1")
        self.policies = policies
        self.history = deque(maxlen=config["opponent_pool_size"])
        self.rng = Random(config["seed"])
        self.last_snapshot = 0

    def episode(self, steps):
        if steps - self.last_snapshot >= self.interval:
            snapshot = deepcopy(self.policies)
            for group in snapshot.values():
                for model in group.values():
                    model.eval().requires_grad_(False)
            self.history.append(snapshot)
            self.last_snapshot = steps
        if self.history and self.rng.random() < self.probability:
            team = self.rng.choice(tuple(self.policies))
            return team, self.rng.choice(self.history)[team]
        return None, {}

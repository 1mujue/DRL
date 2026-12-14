"""SDK 请求合同；在创建任务前拒绝无效参数。"""

import json
import math
from dataclasses import asdict, dataclass, field, fields

import torch

from ..algorithms.training import (
    FIXED_OPPONENT_ALGORITHMS,
    JOINT_TAG_ALGORITHMS,
    validate_training_scope,
)
from ..environments.registry import available_environments, make_env
from ..evaluation.metrics import resolved_env_kwargs
from .catalog import ALGORITHMS, INTEGER_PARAMETERS, NONNEGATIVE_PARAMETERS
from .errors import invalid


def positive_integer(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise invalid(name, f"{name} must be an integer >= {minimum}")
    return value


def seed_value(value):
    positive_integer(value, "seed", 0)
    if value > 2**32 - 1:
        raise invalid("seed", "seed must fit an unsigned 32-bit integer")
    return value


def boolean(value, name):
    if type(value) is not bool:
        raise invalid(name, f"{name} must be a boolean")
    return value


def json_object(value, name):
    if not isinstance(value, dict) or any(not isinstance(k, str) for k in value):
        raise invalid(name, f"{name} must be an object with string keys")
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as exc:
        raise invalid(name, f"{name} must contain finite JSON values") from exc


class Request:
    @classmethod
    def from_dict(cls, value):
        value = json_object(value, "request")
        unknown = set(value) - {item.name for item in fields(cls)}
        if unknown:
            raise invalid("request", f"Unknown fields: {sorted(unknown)}")
        try:
            return cls(**value)
        except TypeError as exc:
            raise invalid("request", str(exc)) from exc

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class TrainingRequest(Request):
    algorithm: str
    env: str = "spread"
    steps: int = 100000
    seed: int = 0
    device: str = "cpu"
    parameters: dict = field(default_factory=dict)
    env_kwargs: dict = field(default_factory=dict)
    team: str = "all"
    opponent: str | None = None

    def config(self):
        if not isinstance(self.algorithm, str) or self.algorithm not in ALGORITHMS:
            raise invalid("algorithm", f"Choose an SDK algorithm from {tuple(ALGORITHMS)}")
        if not isinstance(self.env, str) or self.env not in available_environments(
            action_kind="discrete"
        ):
            raise invalid("env", f"Unknown environment: {self.env!r}")
        positive_integer(self.steps, "steps")
        seed_value(self.seed)
        if self.device not in ("cpu", "cuda"):
            raise invalid("device", "Choose cpu or cuda")
        if self.device == "cuda" and not torch.cuda.is_available():
            raise invalid("device", "CUDA is not available on this host")
        scope = {
            "algorithm": self.algorithm,
            "env": self.env,
            "train_team": self.team,
            "train_opponent": self.opponent,
        }
        try:
            validate_training_scope(
                scope, require_fixed_opponent=self.algorithm not in JOINT_TAG_ALGORITHMS
            )
        except ValueError as exc:
            unsupported_tag = self.env == "tag" and self.algorithm not in FIXED_OPPONENT_ALGORITHMS
            raise invalid("env" if unsupported_tag else "team", str(exc)) from exc
        parameters = json_object(self.parameters, "parameters")
        defaults = ALGORITHMS[self.algorithm]["defaults"]
        unknown = set(parameters) - (set(defaults) - {"device"})
        if unknown:
            raise invalid("parameters", f"Unknown algorithm parameters: {sorted(unknown)}")
        parameters = {**defaults, **parameters}
        for name, value in parameters.items():
            if name == "device":
                continue
            if name in INTEGER_PARAMETERS[self.algorithm]:
                positive_integer(
                    value,
                    name,
                    0 if name in {"learning_starts", "warmup_steps", "positive_samples"} else 1,
                )
                continue
            if type(value) not in (int, float) or not math.isfinite(value):
                raise invalid(name, f"{name} must be a finite number")
            if name in ("gamma", "gae_lambda", "epsilon_start", "epsilon_end", "eval_epsilon"):
                if not 0 <= value <= 1:
                    raise invalid(name, f"{name} must be in [0, 1]")
            elif name in NONNEGATIVE_PARAMETERS.get(self.algorithm, set()):
                if value < 0:
                    raise invalid(name, f"{name} must be nonnegative")
            elif value <= 0:
                raise invalid(name, f"{name} must be positive")
        if self.algorithm == "iql":
            if parameters["batch_size"] > parameters["buffer_size"]:
                raise invalid("batch_size", "batch_size must not exceed buffer_size")
            if parameters["epsilon_end"] > parameters["epsilon_start"]:
                raise invalid("epsilon_end", "epsilon_end must not exceed epsilon_start")
        elif self.algorithm == "vdn":
            if parameters["positive_samples"] >= parameters["batch_size"]:
                raise invalid("positive_samples", "Leave room for uniform replay samples")
            if parameters["batch_size"] > parameters["replay_capacity"]:
                raise invalid("batch_size", "batch_size must not exceed replay_capacity")
            if parameters["epsilon_end"] > parameters["epsilon_start"]:
                raise invalid("epsilon_end", "epsilon_end must not exceed epsilon_start")
        elif self.algorithm == "mat_dec":
            if not 0 < parameters["clip"] < 1:
                raise invalid("clip", "clip must be in (0, 1)")
            if parameters["embedding_dim"] % parameters["num_heads"]:
                raise invalid("embedding_dim", "embedding_dim must be divisible by num_heads")
        settings = resolved_env_kwargs(self.env, json_object(self.env_kwargs, "env_kwargs"))
        return {
            **parameters,
            **scope,
            "total_steps": self.steps,
            "seed": self.seed,
            "device": self.device,
            "env_kwargs": settings,
        }

    def validate(self):
        config = self.config()
        env = None
        try:
            env = make_env(self.env, **config["env_kwargs"])
            env.reset(seed=self.seed)
            spec = asdict(env.describe())
        except Exception as exc:
            raise invalid("env_kwargs", f"Environment initialization failed: {exc}") from exc
        finally:
            if env is not None:
                env.close()
        return config, spec


@dataclass(frozen=True)
class EvaluationRequest(Request):
    episodes: int = 10
    seed: int = 10000

    def validate(self):
        positive_integer(self.episodes, "episodes")
        seed_value(self.seed)
        return self

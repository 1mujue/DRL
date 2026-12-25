"""Evaluate a VDN or MAT-Dec checkpoint or a control policy on a scenario."""

import argparse
from pathlib import Path

import torch
import yaml

from teamwork.algorithms.vdn_mat_dec.evaluation import evaluate
from teamwork.evaluation.evaluator import save_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--config", type=Path, help="Use the environment settings in this YAML file."
    )
    source.add_argument(
        "--checkpoint", type=Path, help="Use a locally trained VDN or MAT-Dec model."
    )
    parser.add_argument("--policy", choices=("random", "rule"))
    parser.add_argument("--team", choices=("all", "predators", "prey"))
    opponent = parser.add_mutually_exclusive_group()
    opponent.add_argument("--opponent", choices=("rule", "random"))
    opponent.add_argument("--opponent-checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument("--record-trace", action="store_true")
    parser.add_argument("--gif", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.checkpoint:
        if args.policy:
            parser.error("Use --policy with --config only.")
        config = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["config"]
    else:
        config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    result = evaluate(
        config["env"],
        env_kwargs=config.get("env_kwargs"),
        checkpoint=args.checkpoint,
        policy=args.policy or "random",
        episodes=args.episodes,
        seed=args.seed,
        team=args.team or config.get("train_team", "all"),
        opponent=args.opponent or config.get("train_opponent"),
        opponent_checkpoint=args.opponent_checkpoint,
        record_trace=args.record_trace,
        gif=args.gif,
    )
    save_result(result, args.out)
    print(args.out)


if __name__ == "__main__":
    main()

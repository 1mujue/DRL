"""Train both sides of Tag with VDN and MAT-Dec, then evaluate them on the same seeds."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stderr, redirect_stdout
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

import torch
import yaml

from teamwork.algorithms.vdn_mat_dec.evaluation import evaluate
from teamwork.evaluation.compare import compare_results
from teamwork.evaluation.evaluator import save_result
from teamwork.evaluation.plots import plot_comparison, plot_training_curve
from teamwork.experiments.runner import run_training

ROOT = Path(__file__).resolve().parents[1]
ALGORITHMS = ("vdn", "mat_dec")
MATCHUPS = (*product(("predators", "prey"), ("rule", "random")), ("all", None))
METRICS = ("capture_success", "prey_outside_rate", "predator_return", "prey_return")


def matchup_name(team, opponent):
    return f"{team}-vs-{opponent}" if opponent else "joint"


def check_checkpoint(path, config):
    data = torch.load(path, map_location="cpu", weights_only=True)
    if any(data["config"].get(key) != value for key, value in config.items()):
        raise ValueError(f"Checkpoint configuration differs: {path}")
    updates = data["updates_by_team"]
    if (
        data["steps"] != config["total_steps"]
        or set(updates) != {"predators", "prey"}
        or not all(updates.values())
    ):
        raise ValueError(f"Incomplete joint training: {path}")


def evaluate_match(output, evaluation, team, opponent, **policy):
    result = evaluate("tag", team=team, opponent=opponent, **evaluation, **policy)
    save_result(result, output)
    return result


def run_model(config, output, evaluation):
    torch.set_num_threads(1)
    name = f"{config['algorithm']}-seed{config['seed']}"
    training = output / "training" / name
    checkpoint = training / "model.pt"
    with (
        (output / "logs" / f"{name}.log").open("a", encoding="utf-8") as log,
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        if not checkpoint.is_file():
            with TemporaryDirectory(dir=training.parent, prefix=f".{name}-") as temporary:
                staged = Path(temporary) / "training"
                check_checkpoint(run_training(config, staged), config)
                staged.rename(training)
        check_checkpoint(checkpoint, config)
        for team, opponent in MATCHUPS:
            path = output / "evals" / matchup_name(team, opponent) / f"{name}.json"
            gif = training / "replay.gif" if team == "all" and config["seed"] == 0 else None
            evaluate_match(path, evaluation, team, opponent, checkpoint=checkpoint, gif=gif)
        if config["seed"] == 0:
            plot_training_curve(training / "episodes.csv", training / "training_curve.png")
    return name


def summary_rows(output, configs, evaluation):
    for team, opponent in MATCHUPS:
        name = matchup_name(team, opponent)
        directory = output / "evals" / name
        paths = [directory / f"{cfg['algorithm']}-seed{cfg['seed']}.json" for cfg in configs]
        if opponent:
            for policy in ("rule", "random"):
                path = directory / f"{policy}.json"
                evaluate_match(path, evaluation, team, opponent, policy=policy)
                paths.append(path)
        for metric in METRICS:
            if opponent:
                result = compare_results(paths, metric)
                save_result(result, output / "comparisons" / name / f"{metric}.json")
                if metric in ("capture_success", "prey_outside_rate"):
                    plot_comparison(result, output / "comparisons" / name / f"{metric}.png")
                groups = result["algorithms"]
            else:
                # Both sides use the same checkpoint. Report these matches separately by algorithm.
                groups = {}
                for algorithm in ALGORITHMS:
                    values = [
                        json.loads(path.read_text(encoding="utf-8"))["summary"][metric]["mean"]
                        for path in paths
                        if path.name.startswith(f"{algorithm}-")
                    ]
                    groups[algorithm] = {
                        "mean": mean(values),
                        "std_across_training_seeds": stdev(values) if len(values) > 1 else None,
                        "n_models": len(values),
                    }
            for algorithm, item in groups.items():
                yield {
                    "matchup": name,
                    "algorithm": algorithm,
                    "metric": metric,
                    "mean": item["mean"],
                    "std_across_training_seeds": item["std_across_training_seeds"],
                    "n_models": item["n_models"] if algorithm in ALGORITHMS else 0,
                    "episodes_per_policy": evaluation["episodes"],
                }


def main():
    plan_path = ROOT / "configs/experiments/vdn_mat_dec_baseline.yaml"
    plan = yaml.safe_load(plan_path.read_text(encoding="utf-8"))
    settings = plan["scenarios"]["tag"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory for models and results. Reuse it only with the same experiment plan.",
    )
    parser.add_argument(
        "--workers", type=int, default=1, help="Maximum number of concurrent trials (default: 1)."
    )
    parser.add_argument("--steps", type=int, help="Joint steps per training run (minimum: 256).")
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=settings["training_seeds"],
        help="Training seeds for both algorithms.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=plan["evaluation"]["episodes"],
        help="Evaluation episodes per model and matchup.",
    )
    parser.add_argument(
        "--eval-seed",
        type=int,
        default=settings["evaluation"]["seed"],
        help="First evaluation seed, shared across matchups.",
    )
    args = parser.parse_args()
    if min(args.workers, args.episodes) < 1 or (args.steps is not None and args.steps < 256):
        parser.error("Use at least 1 for --workers and --episodes, and at least 256 for --steps.")
    if len(args.seeds) != len(set(args.seeds)) or any(
        not 0 <= seed < 2**32 - 1 for seed in args.seeds
    ):
        parser.error("Choose distinct training seeds from 0 through 2**32 - 2.")
    if not 0 <= args.eval_seed or args.eval_seed + args.episodes > 2**32:
        parser.error(
            "Choose --eval-seed and --episodes so all evaluation seeds fall between 0 and 2**32 - 1."
        )

    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    torch.set_num_threads(1)
    configs = []
    for algorithm in ALGORITHMS:
        path = ROOT / "configs" / "algorithms" / algorithm / "tag.yaml"
        config = yaml.safe_load(path.read_text(encoding="utf-8"))
        if args.steps is not None:
            config["total_steps"] = args.steps
        configs.extend({**config, "seed": seed} for seed in args.seeds)

    evaluation = {"episodes": args.episodes, "seed": args.eval_seed, "deterministic": True}
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for directory in ("training", "logs"):
        (output / directory).mkdir(exist_ok=True)
    sources = sorted((ROOT / "src/teamwork").rglob("*.py")) + [Path(__file__).resolve()]
    plan = {
        "training": configs,
        "evaluation": evaluation,
        "matchups": [matchup_name(team, opponent) for team, opponent in MATCHUPS],
        "torch": torch.__version__,
        "source_sha256": {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sources
        },
    }
    plan_path = output / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text(encoding="utf-8")) != plan:
        parser.error("The saved plan differs from this run. Choose a new directory with --out.")
    save_result(plan, plan_path)

    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        pending = [pool.submit(run_model, config, output, evaluation) for config in configs]
        for index, future in enumerate(as_completed(pending), start=1):
            print(f"Completed {index}/{len(pending)}: {future.result()}", flush=True)
    rows = list(summary_rows(output, configs, evaluation))
    save_result(rows, output / "summary.json")
    with (output / "summary.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Complete: {output}", flush=True)


if __name__ == "__main__":
    main()

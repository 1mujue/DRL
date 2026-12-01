"""Train and evaluate VDN and MAT-Dec on the five coursework scenarios."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import yaml

from teamwork.evaluation.compare import compare_results, compare_tag_evaders
from teamwork.evaluation.evaluator import evaluate, save_result
from teamwork.evaluation.plots import plot_comparison
from teamwork.experiments.runner import run_training

PLAN = Path(__file__).resolve().parents[1] / "configs/experiments/vdn_mat_dec.yaml"
OPTIMIZATION = PLAN.with_name("vdn_mat_dec_optimization.yaml")


def train_and_evaluate(config, *, output, evaluation):
    name = f"{config['algorithm']}-seed{config['seed']}"
    checkpoint = run_training(config, output / "training" / name)
    env = config["env"]
    matchups = (
        (("all", None), ("predators", "rule"), ("predators", "random"))
        if env == "tag"
        else (("all", None),)
    )
    paths = []
    for team, opponent in matchups:
        result = evaluate(env, checkpoint=checkpoint, team=team, opponent=opponent, **evaluation)
        suffix = f"-vs-{opponent or 'learned'}" if env == "tag" else ""
        path = output / "evals" / f"{name}{suffix}.json"
        save_result(result, path)
        paths.append(path)
    return paths


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return number


def main():
    plan = yaml.safe_load(PLAN.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["all", *plan["scenarios"]])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--variant", choices=["baseline", "candidate"], default="baseline")
    parser.add_argument("--workers", type=positive_int, default=1)
    parser.add_argument("--steps", type=positive_int)
    parser.add_argument("--episodes", type=positive_int)
    parser.add_argument("--seeds", type=int, nargs="+", default=plan["training_seeds"])
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("use distinct training seeds between 0 and 2**32 - 1")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    presets = [
        yaml.safe_load((PLAN.parent / preset).read_text(encoding="utf-8"))
        for preset in plan["algorithms"].values()
    ]
    evaluation = {**plan["evaluation"], "episodes": args.episodes or plan["evaluation"]["episodes"]}
    overrides = (
        yaml.safe_load(OPTIMIZATION.read_text(encoding="utf-8"))["overrides"]
        if args.variant == "candidate"
        else {}
    )
    scenarios = plan["scenarios"] if args.scenario == "all" else (args.scenario,)
    args.out.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for scenario in scenarios:
            settings = plan["scenarios"][scenario]
            output = args.out / scenario
            configs = [
                {
                    **preset,
                    "env": settings["env"],
                    "env_kwargs": settings.get("env_kwargs", {}),
                    "total_steps": args.steps or settings["total_steps"],
                    "seed": seed,
                    **overrides.get(scenario, {}).get(preset["algorithm"], {}),
                }
                for preset in presets
                for seed in args.seeds
            ]
            save_result(
                {
                    "scenario": scenario,
                    "variant": args.variant,
                    "training": configs,
                    "evaluation": evaluation,
                },
                output / "experiment.json",
            )
            job = partial(train_and_evaluate, output=output, evaluation=evaluation)
            paths = [path for batch in pool.map(job, configs) for path in batch]
            for policy in settings.get("baselines", ()):
                result = evaluate(
                    settings["env"],
                    policy=policy,
                    env_kwargs=settings.get("env_kwargs"),
                    **evaluation,
                )
                path = output / "evals" / f"{policy}.json"
                save_result(result, path)
                paths.append(path)
            compare = compare_tag_evaders if scenario == "tag" else compare_results
            for metric in settings["metrics"]:
                result = compare(paths, metric)
                save_result(result, output / f"{metric}.json")
                plot_comparison(result, output / f"{metric}.png")
            print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()

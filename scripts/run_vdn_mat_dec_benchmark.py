"""Train and evaluate VDN and MAT-Dec in one scenario or all five."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import yaml

from teamwork.algorithms.vdn_mat_dec.evaluation import evaluate
from teamwork.evaluation.compare import compare_results
from teamwork.evaluation.evaluator import save_result
from teamwork.evaluation.plots import plot_comparison
from teamwork.experiments.runner import run_training
from teamwork.experiments.vdn_mat_dec_outputs import artifact_stem, create_run_directory

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "configs" / "experiments"
BASELINE_PLAN = CONFIG_DIR / "vdn_mat_dec_baseline.yaml"
FINAL_PLAN = CONFIG_DIR / "vdn_mat_dec_final.yaml"


def run_baseline_trial(config, *, output, evaluation):
    algorithm = config["algorithm"]
    seed = config["seed"]
    name = artifact_stem(algorithm, seed)
    checkpoint = run_training(config, output / "training" / name)
    env = config["env"]
    matchups = (
        (
            ("all", None),
            ("predators", "rule"),
            ("predators", "random"),
            ("prey", "rule"),
            ("prey", "random"),
        )
        if env == "tag"
        else (("all", None),)
    )
    paths = []
    for team, opponent in matchups:
        result = evaluate(env, checkpoint=checkpoint, team=team, opponent=opponent, **evaluation)
        matchup = (opponent or "learned") if env == "tag" else None
        filename = artifact_stem(algorithm, seed, team=team, opponent=matchup)
        path = output / "evals" / f"{filename}.json"
        save_result(result, path)
        paths.append((team, opponent, path))
    return paths


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("use a positive integer")
    return number


def main():
    plan = yaml.safe_load(BASELINE_PLAN.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "scenario", choices=["all", *plan["scenarios"]], help="Choose one scenario or run all five."
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Create a new output directory (default: a timestamped folder under runs/vdn-mat-dec/).",
    )
    parser.add_argument(
        "--variant",
        choices=["baseline", "final"],
        default="baseline",
        help="Use the baseline configuration (default) or the archived final experiment.",
    )
    parser.add_argument(
        "--workers",
        type=positive_int,
        default=1,
        help="Maximum number of concurrent trials (default: 1).",
    )
    parser.add_argument(
        "--steps",
        type=positive_int,
        help="Override the number of joint environment steps per training run.",
    )
    parser.add_argument(
        "--episodes", type=positive_int, help="Number of evaluation episodes per model and matchup."
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        help="Training seeds to run or load. Defaults to the seeds in each scenario plan.",
    )
    parser.add_argument(
        "--archive",
        type=Path,
        help="Path to the extracted vdn-mat-dec-final directory. Required for --variant final.",
    )
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="Evaluate the archived final models without training. Omit --steps.",
    )
    args = parser.parse_args()
    if args.seeds is not None and (
        len(args.seeds) != len(set(args.seeds)) or any(not 0 <= seed < 2**32 for seed in args.seeds)
    ):
        parser.error("Choose distinct training seeds from 0 through 2**32 - 1.")

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    scenarios = plan["scenarios"] if args.scenario == "all" else (args.scenario,)
    if args.variant == "final":
        from teamwork.experiments.vdn_mat_dec import run_final

        if args.archive is None:
            parser.error(
                "For --variant final, point --archive to the extracted vdn-mat-dec-final directory."
            )
        if args.evaluate_only and args.steps is not None:
            parser.error(
                "Remove --steps to evaluate existing models, or omit --evaluate-only to train."
            )
        run_final(args, FINAL_PLAN, plan, scenarios)
        return
    if args.archive is not None or args.evaluate_only:
        parser.error("--archive and --evaluate-only require --variant final")

    presets = [
        yaml.safe_load((CONFIG_DIR / preset).read_text(encoding="utf-8"))
        for preset in plan["algorithms"].values()
    ]
    run_directory = create_run_directory(ROOT, "baseline", args.out)
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        for scenario in scenarios:
            settings = plan["scenarios"][scenario]
            seeds = args.seeds or settings.get("training_seeds", plan["training_seeds"])
            evaluation = {**plan["evaluation"], **settings["evaluation"]}
            if args.episodes is not None:
                evaluation["episodes"] = args.episodes
            output = run_directory / scenario
            configs = [
                {
                    **preset,
                    "env": settings["env"],
                    "env_kwargs": settings.get("env_kwargs", {}),
                    "total_steps": args.steps or settings["total_steps"],
                    "seed": seed,
                }
                for preset in presets
                for seed in seeds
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
            job = partial(run_baseline_trial, output=output, evaluation=evaluation)
            matches = [item for batch in pool.map(job, configs) for item in batch]
            paths = [path for team, _, path in matches if team != "prey"]
            if scenario == "tag":
                for opponent in ("rule", "random"):
                    prey_paths = [
                        path for team, opp, path in matches if team == "prey" and opp == opponent
                    ]
                    directory = output / "summaries" / f"prey-vs-{opponent}"
                    for metric in settings["metrics"]:
                        result = compare_results(prey_paths, metric)
                        save_result(result, directory / f"{metric}.json")
                        plot_comparison(result, directory / f"{metric}.png")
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
            compare = compare_results
            if scenario == "tag":
                from teamwork.experiments.tag_comparison import compare_tag_evaders

                compare = compare_tag_evaders
            for metric in settings["metrics"]:
                result = compare(paths, metric)
                save_result(result, output / f"{metric}.json")
                plot_comparison(result, output / f"{metric}.png")
            print(f"Results: {output}", flush=True)


if __name__ == "__main__":
    main()

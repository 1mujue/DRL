"""Run each final VDN or MAT-Dec configuration with its archived source code."""

import hashlib
import json
import os
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

from teamwork.evaluation.compare import compare_results
from teamwork.evaluation.evaluator import save_result
from teamwork.evaluation.plots import plot_comparison

ROOT = Path(__file__).resolve().parents[3]
SUMMARY = ROOT / "docs/experiments/vdn_mat_dec/final-summary.json"


def archive_file(archive, relative):
    path = (archive / relative).resolve()
    if not path.is_relative_to(archive):
        raise ValueError(f"File is outside the experiment archive: {relative}")
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run_final(args, plan_path, baseline_plan, scenarios):
    from teamwork.experiments.vdn_mat_dec_outputs import (
        RUNS_DIRECTORY,
        artifact_stem,
        create_run_directory,
    )

    archive = args.archive.resolve()
    plans = yaml.safe_load(plan_path.read_text(encoding="utf-8"))["scenarios"]
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))["scenes"]
    requested_output = args.out if args.out is not None else ROOT / RUNS_DIRECTORY
    if requested_output.resolve().is_relative_to(archive):
        raise ValueError("Experiment output must be outside the archive")
    jobs = []
    experiments = {}
    evaluations = defaultdict(list)
    for scenario in scenarios:
        experiments[scenario] = []
        for trial in plans[scenario]["runs"]:
            preset = yaml.safe_load(
                (plan_path.parent / trial["config"]).read_text(encoding="utf-8")
            )
            algorithm = preset["algorithm"]
            team = preset.get("train_team", "all")
            group = f"{scenario}/{algorithm}/{team}"
            # Training seeds select models. Each model has its own starting environment seed.
            starts = trial["episode_seed_starts"]
            seeds = sorted(starts) if args.seeds is None else args.seeds
            unknown_seeds = set(seeds) - starts.keys()
            if unknown_seeds:
                raise ValueError(
                    f"Unknown training seeds for {group}: {sorted(unknown_seeds)}. "
                    f"Choose from {sorted(starts)}."
                )
            snapshot = trial["source_snapshot"]
            source = archive_file(archive, f"{snapshot}/campaign.py").parent
            archive_file(archive, f"{snapshot}/src/teamwork/cli.py")
            reports = {model["seed"]: model for model in summary[scenario][group]["models"]}
            evaluation = {**trial["evaluation"]}
            if args.episodes is not None:
                evaluation["episodes"] = args.episodes
            if evaluation["episodes"] > trial["evaluation"]["episodes"]:
                raise ValueError(
                    "Reduce --episodes to stay within the evaluation range in the final plan."
                )
            for seed in seeds:
                config = {**preset, "seed": seed, "episode_seed_start": starts[seed]}
                if args.steps is not None:
                    config["total_steps"] = args.steps
                suffix = f"-{team}" if team != "all" else ""
                name = artifact_stem(algorithm, seed, team=team)
                opponents = [None] if team == "all" else ["rule", "random"]
                eval_dir = Path(scenario) / "evals"
                matchups = []
                for opponent in opponents:
                    label = f"{algorithm}{suffix}-vs-{opponent}" if opponent else algorithm
                    stem = artifact_stem(algorithm, seed, team=team, opponent=opponent)
                    path = eval_dir / f"{stem}.json"
                    matchups.append({"opponent": opponent, "path": str(path)})
                    evaluations[scenario, label].append(path)
                job = {
                    "config": config,
                    "evaluation": evaluation,
                    "name": name,
                    "scenario": scenario,
                    "source": str(source),
                    "matchups": matchups,
                }
                if args.evaluate_only:
                    row = reports[seed]
                    job.update(
                        checkpoint=str(archive_file(archive, row["checkpoint"])),
                        sha256=row["sha256"],
                    )
                jobs.append(job)
                experiments[scenario].append(
                    {"training": config, "evaluation": evaluation, "source_snapshot": snapshot}
                )

    output = create_run_directory(ROOT, "final", args.out).resolve()
    for scenario, trials in experiments.items():
        save_result(
            {"scenario": scenario, "variant": "final", "trials": trials},
            output / scenario / "experiment.json",
        )

    # Each subprocess imports the source snapshot used by its training preset.
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(partial(run_trial, output=output), jobs))
    for (scenario, matchup), paths in evaluations.items():
        metrics = baseline_plan["scenarios"][scenario]["metrics"]
        folder = output / scenario / "summaries" / matchup
        for metric in metrics:
            result = compare_results([output / path for path in paths], metric)
            save_result(result, folder / f"{metric}.json")
            plot_comparison(result, folder / f"{metric}.png")
    print(f"Results: {output}", flush=True)


def run_trial(job, *, output):
    source = Path(job["source"])
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(map(str, (source / "src", source))),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }
    subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), json.dumps({**job, "output": str(output)})],
        cwd=source,
        env=env,
        check=True,
    )


def worker(job):
    from functools import partial
    from importlib import import_module
    from unittest.mock import patch

    from teamwork.evaluation.evaluator import evaluate, save_result
    from teamwork.experiments.runner import run_training

    config = job["config"]
    output = Path(job["output"])
    name = job["name"]
    if "checkpoint" in job:
        checkpoint = Path(job["checkpoint"])
        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != job["sha256"]:
                raise ValueError(f"Checkpoint SHA-256 differs: {checkpoint}")
    else:
        from campaign import training_env

        trainer = import_module(f"teamwork.algorithms.{config['algorithm']}.trainer")
        with patch.object(trainer, "make_env", partial(training_env, config)):
            checkpoint = run_training(config, output / job["scenario"] / "training" / name)

    for matchup in job["matchups"]:
        result = evaluate(
            config["env"],
            checkpoint=checkpoint,
            team=config.get("train_team", "all"),
            opponent=matchup["opponent"],
            deterministic=True,
            **job["evaluation"],
        )
        save_result(result, output / matchup["path"])


if __name__ == "__main__":
    worker(json.loads(sys.argv[1]))

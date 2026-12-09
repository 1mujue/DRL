"""Run the four-scenario QTRAN/QPLEX experiment with a shared training budget."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev

import yaml

REPO = Path(__file__).resolve().parents[1]
DEFAULT_STUDY = REPO / "configs/experiments/qtran_qplex_500k.yaml"
METRICS = {
    "rware": ("deliveries", "delivery_episode_fraction"),
    "tag/predators": ("capture_success",),
    "tag/prey": ("safe_escape_fraction", "prey_outside_rate"),
    "lbf": ("food_collected_fraction", "success"),
    "spread": ("final_coverage", "success", "final_mean_landmark_distance"),
}


def write_json(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def environment_for(source):
    return {
        **os.environ,
        "PYTHONPATH": str(source),
        "PYTHONUNBUFFERED": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
    }


def cli(args, env, log):
    with log.open("w", encoding="utf-8") as handle:
        subprocess.run(
            [sys.executable, "-m", "teamwork.cli", *args],
            cwd=REPO,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=True,
        )


def initialize(config_path, out):
    study = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    jobs = []
    training = study["training"]
    for scenario, recipes in study["scenarios"].items():
        for algorithm, recipe in recipes.items():
            config = yaml.safe_load((REPO / recipe).read_text(encoding="utf-8"))
            if config["env"] != scenario or config["algorithm"] != algorithm:
                raise ValueError(f"Recipe does not match {scenario}/{algorithm}: {recipe}")
            for seed in training["seeds"]:
                jobs.append({
                    "scenario": scenario,
                    "algorithm": algorithm,
                    "seed": seed,
                    "recipe": recipe,
                    "config": {
                        **config,
                        "seed": seed,
                        "total_steps": training["steps"],
                        "checkpoint_interval": training["checkpoint_interval"],
                    },
                })
    study["jobs"] = jobs
    out.mkdir(parents=True, exist_ok=False)
    source = out / "source"
    shutil.copytree(
        REPO / "src/teamwork", source / "teamwork",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    write_json(out / "study.json", study)
    cli(["doctor"], environment_for(source), out / "system.json")
    return study


def evaluate(model, team, folder, study, env):
    evaluation = study["evaluation"]
    path = folder / ("evaluation.json" if team == "all" else f"evaluation-{team}.json")
    if not path.is_file():
        pending = path.with_suffix(".pending.json")
        options = [] if team == "all" else ["--team", team, "--opponent", "rule"]
        cli(
            [
                "evaluate", "--checkpoint", str(model), "--episodes", str(evaluation["episodes"]),
                "--seed", str(evaluation["seed"]), "--out", str(pending), *options,
            ],
            env,
            path.with_suffix(".log"),
        )
        pending.replace(path)
    result = json.loads(path.read_text(encoding="utf-8"))
    expected = list(range(evaluation["seed"], evaluation["seed"] + evaluation["episodes"]))
    if (
        result["training_steps"] != study["training"]["steps"]
        or [row["seed"] for row in result["episodes"]] != expected
        or result["model_sha256"] != hashlib.sha256(model.read_bytes()).hexdigest()
    ):
        raise ValueError(f"Evaluation provenance mismatch: {path}")
    return result


def run(job, study, out):
    scenario, algorithm, seed = (job[k] for k in ("scenario", "algorithm", "seed"))
    folder = out / scenario / algorithm / f"seed_{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    status = folder / "status.json"
    config = folder / "input.json"
    write_json(config, job["config"])
    env = environment_for(out / "source")
    training = folder / "train"
    model = training / "model.pt"
    try:
        if not model.is_file():
            if training.exists():
                attempts = folder / "attempts"
                attempts.mkdir(exist_ok=True)
                previous = attempts / f"attempt_{len(list(attempts.iterdir())):02d}"
                training.rename(previous)
                log = folder / "train.log"
                if log.is_file():
                    log.rename(previous / "train.log")
            write_json(status, {"stage": "training"})
            cli(["train", "--config", str(config), "--out", str(training)], env, folder / "train.log")
        write_json(status, {"stage": "evaluating"})
        teams = ("predators", "prey") if scenario == "tag" else ("all",)
        rows = []
        for team in teams:
            result = evaluate(model, team, folder, study, env)
            if (result["algorithm"], result["training_seed"], result["env"]) != (algorithm, seed, scenario):
                raise ValueError(f"Evaluation belongs to another job: {folder}")
            key = scenario if team == "all" else f"{scenario}/{team}"
            metrics = {k: v["mean"] for k, v in result["summary"].items()}
            episodes = [episode["metrics"] for episode in result["episodes"]]
            if scenario == "rware":
                metrics["delivery_episode_fraction"] = mean(x["deliveries"] > 0 for x in episodes)
            if key == "tag/prey":
                metrics["safe_escape_fraction"] = mean(
                    x["capture_success"] == 0 and x["prey_outside_rate"] == 0 for x in episodes
                )
            rows.extend(
                {
                    "scenario": key,
                    "algorithm": algorithm,
                    "seed": seed,
                    "metric": metric,
                    "value": metrics[metric],
                    "benchmark_id": result["benchmark_id"],
                }
                for metric in METRICS[key]
            )
        write_json(status, {"stage": "complete"})
        return rows
    except Exception as error:
        write_json(status, {"stage": "failed", "error": str(error)})
        raise


def summarize(rows, out):
    groups = {}
    benchmarks = {}
    for row in rows:
        key = (row["scenario"], row["algorithm"], row["metric"])
        groups.setdefault(key, []).append(row["value"])
        benchmarks.setdefault(row["scenario"], set()).add(row["benchmark_id"])
    if any(len(ids) != 1 for ids in benchmarks.values()):
        raise ValueError("Inconsistent evaluation benchmark within a scenario")
    summary = []
    for (scenario, algorithm, metric), values in sorted(groups.items()):
        summary.append({
            "scenario": scenario, "algorithm": algorithm, "metric": metric,
            "training_seeds": len(values), "mean": mean(values),
            "sample_std": stdev(values) if len(values) > 1 else None,
        })
    for file, content in (("per-seed.csv", rows), ("summary.csv", summary)):
        with (out / file).open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(content[0]))
            writer.writeheader()
            writer.writerows(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_STUDY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    out = args.out.resolve()
    study = (
        json.loads((out / "study.json").read_text(encoding="utf-8"))
        if args.resume else initialize(args.config.resolve(), out)
    )
    rows = []
    failures = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run, job, study, out): job for job in study["jobs"]}
        for future in as_completed(pending):
            job = pending[future]
            label = f'{job["scenario"]}/{job["algorithm"]}/seed_{job["seed"]}'
            try:
                rows.extend(future.result())
                print(f"Complete {label}", flush=True)
            except (OSError, subprocess.SubprocessError, KeyError, ValueError, RuntimeError) as error:
                failures += 1
                print(f"Failed {label}: {error}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f"{failures} jobs failed. Check their logs before using --resume.")
    summarize(rows, out)


if __name__ == "__main__":
    main()

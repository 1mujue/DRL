"""Evaluate single-change candidates against their seed-matched baselines."""

import argparse
import csv
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import product
from multiprocessing import get_context
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
import yaml
from run_vdn_mat_dec_benchmark import positive_int

from teamwork.evaluation.evaluator import evaluate, save_result
from teamwork.evaluation.plots import plot_comparison

EXPERIMENTS = Path(__file__).resolve().parents[1] / "configs/experiments"
ALGORITHMS = ("vdn", "mat_dec")
TAG_MATCHES = ("joint", "rule", "random", "pursuers_fixed_evader", "evader_fixed_pursuers")
PARAMETERS = yaml.safe_load(
    (EXPERIMENTS / "vdn_mat_dec_optimization.yaml").read_text(encoding="utf-8")
)
BENCHMARK = yaml.safe_load((EXPERIMENTS / "vdn_mat_dec.yaml").read_text(encoding="utf-8"))


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def model_path(root, scene, algorithm, seed):
    name = Path("training") / f"{algorithm}-seed{seed}" / "model.pt"
    path = root / scene / name
    if path.is_file():
        return path
    # The server's original baseline used a separate benchmark invocation per scene.
    legacy = root / scene / scene / name
    return legacy if legacy.is_file() else path


def evaluate_one(case, *, baseline, candidate, output, settings_by_split, steps):
    scene, split, mode, matchup, variant, algorithm, seed = case
    checkpoint = model_path(
        baseline if variant == "baseline" else candidate, scene, algorithm, seed
    )
    fixed = model_path(baseline, scene, algorithm, seed)
    settings = settings_by_split[split]
    team, opponent, opponent_checkpoint = "all", None, None
    if matchup in ("rule", "random"):
        team, opponent = "predators", matchup
    elif matchup == "pursuers_fixed_evader":
        team, opponent_checkpoint = "predators", fixed
    elif matchup == "evader_fixed_pursuers":
        team, opponent_checkpoint = "prey", fixed
    environment = BENCHMARK["scenarios"][scene]["env"]
    folder = output / "evaluations" / scene / split / mode / matchup / variant
    path = folder / f"{algorithm}-seed{seed}.json"
    model_hash = digest(checkpoint)
    opponent_hash = digest(fixed) if opponent_checkpoint else None
    episodes = list(range(settings["seed"], settings["seed"] + settings["episodes"]))
    result = evaluate(
        environment,
        checkpoint=checkpoint,
        team=team,
        opponent=opponent,
        opponent_checkpoint=opponent_checkpoint,
        deterministic=mode == "greedy",
        **settings,
    )
    assert result["model_sha256"] == model_hash
    assert result["benchmark"].get("opponent_model_sha256") == opponent_hash
    assert result["training_steps"] == steps
    assert result["training_seed"] == seed and result["algorithm"] == algorithm
    assert result["training_initialization"]["method"] == "from_scratch"
    assert [episode["seed"] for episode in result["episodes"]] == episodes
    save_result(result, path)
    return case, path


def verify_configs(scene, roots, seeds, steps):
    for algorithm, seed in product(ALGORITHMS, seeds):
        baseline = torch.load(
            model_path(roots["baseline"], scene, algorithm, seed),
            weights_only=True,
            map_location="cpu",
        )
        candidate = torch.load(
            model_path(roots["candidate"], scene, algorithm, seed),
            weights_only=True,
            map_location="cpu",
        )
        expected = PARAMETERS["overrides"][scene][algorithm]
        config = (
            {"double_q": False, "n_step": 1, **baseline["config"]}
            if algorithm == "vdn"
            else baseline["config"]
        )
        assert {**config, **expected} == candidate["config"], (scene, algorithm, seed)
        assert baseline["steps"] == candidate["steps"] == steps
        assert candidate["updates"] > 0
        if scene == "tag":
            assert set(candidate["team_updates"]) == {"predators", "prey"}
            assert min(candidate["team_updates"].values()) > 0


def values(scores, seeds):
    return {
        "mean": mean(scores),
        "std_across_training_seeds": stdev(scores) if len(scores) > 1 else None,
        "training_seeds": seeds,
        "n_models": len(scores),
        "per_model_means": scores,
    }


def summarize_scene(scene, evaluations, output, seeds):
    summaries = {}
    metrics = list(BENCHMARK["scenarios"][scene]["metrics"])
    if scene.startswith("spread"):
        metrics.extend(("ever_success", "collision_pairs_per_step"))
    for split, mode, matchup in dict.fromkeys(key[1:4] for key in evaluations):
        pairs = {}
        for algorithm in ALGORITHMS:
            pairs[algorithm] = []
            for seed in seeds:
                before, after = (
                    read(evaluations[scene, split, mode, matchup, variant, algorithm, seed])
                    for variant in ("baseline", "candidate")
                )
                assert before["benchmark_id"] == after["benchmark_id"], (scene, matchup, seed)
                assert before["training_conditions"] == after["training_conditions"]
                pairs[algorithm].append((before, after))
        for metric in metrics:
            key = f"{split}/{mode}/{matchup}/{metric}"
            groups = {}
            paired = {}
            for algorithm, results in pairs.items():
                before = [left["summary"][metric]["mean"] for left, _ in results]
                after = [right["summary"][metric]["mean"] for _, right in results]
                groups[f"{algorithm} baseline"] = values(before, seeds)
                groups[f"{algorithm} candidate"] = values(after, seeds)
                paired[algorithm] = values(
                    [new - old for old, new in zip(before, after, strict=True)], seeds
                )
            summary = {
                "env": scene,
                "metric": {"name": metric},
                "algorithms": groups,
                "delta": paired,
            }
            summaries[key] = summary
            if split == "holdout" and mode == "greedy":
                plot_comparison(summary, output / "figures" / scene / f"{matchup}-{metric}.png")
    return summaries


def training_diagnostics(scene, roots, seeds):
    diagnostics = {}
    for algorithm, variant, seed in product(ALGORITHMS, roots, seeds):
        path = model_path(roots[variant], scene, algorithm, seed).with_name("episodes.csv")
        with path.open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        positive = [
            int(row["steps"])
            for row in rows
            if sum(float(value) for key, value in row.items() if key not in ("episode", "steps"))
            > 0
        ]
        diagnostics.setdefault(algorithm, {}).setdefault(variant, {})[str(seed)] = {
            "episodes": len(rows),
            "positive_episodes": len(positive),
            "first_positive_step": positive[0] if positive else None,
        }
    return diagnostics


def spread_trajectories(roots, output, seeds, holdout):
    scene = "spread6"
    traces = {}
    settings = {**holdout, "episodes": min(holdout["episodes"], 3)}
    for variant, seed in product(roots, seeds):
        path = model_path(roots[variant], scene, "vdn", seed)
        result = evaluate("spread", checkpoint=path, record_trace=True, **settings)
        label = f"{variant}-vdn-seed{seed}"
        save_result(result, output / "diagnostics" / scene / f"{label}.json")
        traces[label] = []
        for episode in result["episodes"]:
            samples = episode["trace"]["samples"]
            positions = np.asarray([row["positions"] for row in samples])
            landmarks = np.asarray(samples[0]["landmarks"])
            midpoint = landmarks.mean(axis=0)
            radius = np.linalg.norm(positions - midpoint, axis=-1)
            traces[label].append(
                {
                    "seed": episode["seed"],
                    "mean_agent_radius_start": float(radius[0].mean()),
                    "mean_agent_radius_end": float(radius[-1].mean()),
                    "max_agent_radius_end": float(radius[-1].max()),
                    "final_landmark_distance": episode["metrics"]["final_mean_landmark_distance"],
                }
            )
    return traces


def run_scene(scene, args):
    roots = {"baseline": args.baseline, "candidate": args.candidate}
    seeds = args.seeds
    steps = args.steps or BENCHMARK["scenarios"][scene]["total_steps"]
    settings = {
        name: {**PARAMETERS[name], "episodes": args.episodes or PARAMETERS[name]["episodes"]}
        for name in ("selection", "holdout")
    }
    verify_configs(scene, roots, seeds, steps)
    base_mode = ("greedy",)
    tag = scene == "tag"
    cases = []
    for split in ("selection", "holdout"):
        modes = (
            (*base_mode, "sampled")
            if split == "holdout" and scene in ("lbf", "rware")
            else base_mode
        )
        matches = TAG_MATCHES if tag else ("task",)
        for mode, matchup, variant, algorithm, seed in product(
            modes,
            matches,
            ("baseline", "candidate"),
            ALGORITHMS,
            seeds,
        ):
            cases.append((scene, split, mode, matchup, variant, algorithm, seed))
    evaluate_case = partial(
        evaluate_one, **roots, output=args.out, settings_by_split=settings, steps=steps
    )
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
        evaluations = dict(pool.map(evaluate_case, cases))
    result = {
        "scene": scene,
        "overrides": PARAMETERS["overrides"][scene],
        "training_steps": steps,
        "evaluation_files": len(evaluations),
        "comparisons": summarize_scene(scene, evaluations, args.out, seeds),
    }
    if scene in ("lbf", "rware"):
        result["training_diagnostics"] = training_diagnostics(scene, roots, seeds)
    if scene == "spread6":
        result["trajectories"] = spread_trajectories(roots, args.out, seeds, settings["holdout"])
    save_result(result, args.out / "summaries" / f"{scene}.json")
    print(f"{scene}: {len(evaluations)} evaluations completed", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", choices=["all", *BENCHMARK["scenarios"]])
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=positive_int, default=4)
    parser.add_argument("--steps", type=positive_int)
    parser.add_argument("--episodes", type=positive_int)
    parser.add_argument("--seeds", nargs="+", type=int, default=BENCHMARK["training_seeds"])
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("use distinct training seeds between 0 and 2**32 - 1")
    if any(
        args.out.resolve().is_relative_to(root.resolve())
        for root in (args.baseline, args.candidate)
    ):
        parser.error("the comparison directory must be outside both training directories")
    args.out.mkdir(parents=True, exist_ok=False)
    for key, value in (
        ("SDL_VIDEODRIVER", "dummy"),
        ("SDL_AUDIODRIVER", "dummy"),
        ("OMP_NUM_THREADS", "1"),
        ("MKL_NUM_THREADS", "1"),
    ):
        os.environ.setdefault(key, value)
    scenes = BENCHMARK["scenarios"] if args.scenario == "all" else (args.scenario,)
    for scene in scenes:
        run_scene(scene, args)


if __name__ == "__main__":
    main()

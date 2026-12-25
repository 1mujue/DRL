"""Replay an archived VDN or MAT-Dec model using its original training code."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from teamwork.experiments.vdn_mat_dec import SUMMARY, archive_file
from teamwork.experiments.vdn_mat_dec_outputs import (
    RUNS_DIRECTORY,
    artifact_stem,
    create_run_directory,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "runs" / "vdn-mat-dec-final"
SCENES = ("spread3", "spread6", "lbf", "rware", "tag")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=DEFAULT_ARCHIVE,
        help="Path to the extracted archive (default: runs/vdn-mat-dec-final).",
    )
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--algorithm", choices=("vdn", "mat_dec"), required=True)
    parser.add_argument(
        "--training-seed",
        type=int,
        default=0,
        help="Select the model trained with this seed (default: 0).",
    )
    parser.add_argument(
        "--team",
        choices=("predators", "prey"),
        help="Tag only: choose which side the model controls.",
    )
    parser.add_argument(
        "--opponent",
        choices=("rule", "random"),
        help="Tag only: choose the policy for the other side.",
    )
    parser.add_argument(
        "--episodes", type=int, default=1, help="Number of episodes to replay (default: 1)."
    )
    parser.add_argument(
        "--seed",
        type=int,
        help="First evaluation seed. Later episodes use consecutive seeds.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        help="Write evaluation results to this JSON file (default: a new run under runs/vdn-mat-dec/).",
    )
    parser.add_argument(
        "--gif",
        nargs="?",
        const=True,
        type=Path,
        help="Save a replay GIF, optionally at the specified path.",
    )
    parser.add_argument(
        "--plot",
        nargs="?",
        const=True,
        type=Path,
        help="Plot the training curve from the archived run.",
    )
    args = parser.parse_args()

    is_tag = args.scene == "tag"
    if (is_tag and not (args.team and args.opponent)) or (
        not is_tag and (args.team or args.opponent)
    ):
        parser.error("Tag requires --team and --opponent. Omit them for the other scenes.")
    if args.episodes < 1:
        parser.error("--episodes must be positive")

    archive = args.archive.resolve()
    group_name = f"{args.scene}/{args.algorithm}/{args.team or 'all'}"
    try:
        summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
        group = summary["scenes"][args.scene][group_name]
        opening = group["evaluation_seed"]
        snapshot = group["source_snapshot"]
        models = {item["seed"]: item for item in group["models"]}
        if args.training_seed not in models:
            parser.error(
                f"No model for --training-seed {args.training_seed} in {group_name}. "
                f"Choose from {sorted(models)}."
            )
        model = models[args.training_seed]
        checkpoint = archive_file(archive, model["checkpoint"])
        source = archive_file(archive, f"{snapshot}/src/teamwork/cli.py").parents[1]
        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != model["sha256"]:
                raise ValueError(
                    f"Checkpoint SHA-256 does not match the model manifest: {checkpoint}"
                )
    except (KeyError, OSError, ValueError) as error:
        parser.error(f"Could not load the archived model or its source files: {error}")

    seed = opening if args.seed is None else args.seed
    if seed < 0 or seed + args.episodes > 2**32:
        parser.error("Evaluation seeds must fit in an unsigned 32-bit integer")
    if args.seed is None and args.episodes > group["episodes_per_model"]:
        parser.error(
            "This run exceeds the archived evaluation range. Set --seed or reduce --episodes."
        )

    explicit_outputs = [
        path.resolve() for path in (args.out, args.gif, args.plot) if isinstance(path, Path)
    ]
    if args.out is None:
        explicit_outputs.append((ROOT / RUNS_DIRECTORY).resolve())
    if any(path.is_relative_to(archive) for path in explicit_outputs):
        parser.error("Save replay files outside the model archive.")

    if args.out is None:
        stem = artifact_stem(
            args.algorithm, args.training_seed, team=args.team or "all", opponent=args.opponent
        )
        directory = create_run_directory(ROOT, "replay")
        args.out = directory / args.scene / f"{stem}.json"
    if args.gif is True:
        args.gif = args.out.with_suffix(".gif")
    if args.plot is True:
        args.plot = args.out.with_name(f"{args.out.stem}-training.png")
    outputs = [path.resolve() for path in (args.out, args.gif, args.plot) if path is not None]
    if len(outputs) != len(set(outputs)):
        parser.error("Choose a distinct path for each output")

    env = {
        **os.environ,
        "PYTHONPATH": str(source),
        "PYTHONDONTWRITEBYTECODE": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MPLBACKEND": "Agg",
    }
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    env.setdefault("SDL_AUDIODRIVER", "dummy")
    cli = [sys.executable, "-m", "teamwork.cli"]
    command = [
        *cli,
        "evaluate",
        "--checkpoint",
        str(checkpoint),
        "--episodes",
        str(args.episodes),
        "--seed",
        str(seed),
        "--out",
        str(args.out),
    ]
    if is_tag:
        command.extend(("--team", args.team, "--opponent", args.opponent))
    if args.gif:
        command.extend(("--gif", str(args.gif)))
    subprocess.run(command, env=env, check=True)
    print(f"Evaluation: {args.out}", flush=True)
    if args.plot:
        subprocess.run(
            [
                *cli,
                "plot",
                "--csv",
                str(checkpoint.with_name("episodes.csv")),
                "--out",
                str(args.plot),
            ],
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()

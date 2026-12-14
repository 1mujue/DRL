"""Replay a frozen VDN or MAT-Dec model with its original training code."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath

from teamwork.experiments.vdn_mat_dec_outputs import (
    RUNS_DIRECTORY,
    artifact_stem,
    create_run_directory,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = ROOT / "runs" / "vdn-mat-dec-final"
SCENES = ("spread3", "spread6", "lbf", "rware", "tag")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archive_path(archive, recorded_path):
    # Archive manifests store absolute Linux paths rooted at runs/<campaign>.
    parts = PurePosixPath(recorded_path).parts
    try:
        runs_index = len(parts) - 1 - parts[::-1].index("runs")
    except ValueError as error:
        raise ValueError(f"Unexpected path in archive: {recorded_path}") from error
    resolved = archive.joinpath(*parts[runs_index + 2 :]).resolve()
    if not resolved.is_relative_to(archive):
        raise ValueError(f"Archive path points outside the campaign: {recorded_path}")
    return resolved


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--algorithm", choices=("vdn", "mat_dec"), required=True)
    parser.add_argument("--training-seed", type=int, default=0)
    parser.add_argument("--team", choices=("predators", "prey"))
    parser.add_argument("--opponent", choices=("rule", "random"))
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--seed", type=int, help="Evaluation seed (default: archived holdout start)"
    )
    parser.add_argument(
        "--out", type=Path, help="Evaluation JSON (default: a dated run in runs/vdn-mat-dec/)"
    )
    parser.add_argument("--gif", nargs="?", const=True, type=Path, help="Save a replay GIF")
    parser.add_argument(
        "--plot", nargs="?", const=True, type=Path, help="Save the archived training curve"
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
        progress = read_json(archive / "results" / args.scene / "progress.json")
        selection = read_json(archive_path(archive, progress["selection"]))
        group = selection[args.algorithm if args.scene == "spread6" else group_name]
        models = {item["seed"]: item for item in group["models"]}
        if args.training_seed not in models:
            parser.error(f"Available training seeds: {', '.join(map(str, sorted(models)))}")
        model = models[args.training_seed]
        checkpoint = archive_path(archive, model["checkpoint"])
        source = archive_path(archive, group["source"]) / "src"
        if not (source / "teamwork" / "cli.py").is_file():
            raise ValueError(f"Training code snapshot is missing: {source}")
        with checkpoint.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != model["sha256"]:
                raise ValueError(f"Checkpoint differs from the frozen manifest: {checkpoint}")
        opening = (
            progress["evaluation_openings"][group_name]
            if is_tag
            else progress["evaluation_opening"]
        )
    except (KeyError, OSError, ValueError) as error:
        parser.error(f"Cannot resolve the archived experiment: {error}")

    seed = opening if args.seed is None else args.seed
    if seed < 0 or seed + args.episodes > 2**32:
        parser.error("Evaluation seeds must fit in an unsigned 32-bit integer")
    if args.seed is None and args.episodes > 200:
        parser.error("The archived holdout has 200 episodes. Specify --seed for a new evaluation.")

    explicit_outputs = [
        path.resolve() for path in (args.out, args.gif, args.plot) if isinstance(path, Path)
    ]
    if args.out is None:
        explicit_outputs.append((ROOT / RUNS_DIRECTORY).resolve())
    if any(path.is_relative_to(archive) for path in explicit_outputs):
        parser.error("Choose output paths outside the frozen archive")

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

"""Output naming for the VDN and MAT-Dec experiments."""

from datetime import UTC, datetime
from itertools import count
from pathlib import Path

RUNS_DIRECTORY = Path("runs/vdn-mat-dec")


def artifact_stem(algorithm, seed, *, team="all", opponent=None):
    parts = [algorithm]
    if team != "all":
        parts.append(team)
    parts.append(f"seed{seed}")
    if opponent is not None:
        parts.extend(("vs", opponent))
    return "-".join(parts)


def create_run_directory(project, variant, output=None):
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        return output

    runs = project / RUNS_DIRECTORY
    runs.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    name = f"{variant}-{timestamp}"
    for attempt in count(1):
        path = runs / (name if attempt == 1 else f"{name}-{attempt:02d}")
        try:
            path.mkdir()
        except FileExistsError:
            continue
        return path

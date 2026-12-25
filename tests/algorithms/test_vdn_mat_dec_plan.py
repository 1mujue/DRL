"""Check both five-scene plans against the current evaluated models."""

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
CONFIGS = ROOT / "configs/experiments"
DOCS = ROOT / "docs/experiments/vdn_mat_dec"


def test_paired_vdn_mat_dec_plans():
    baseline = yaml.safe_load((CONFIGS / "vdn_mat_dec_baseline.yaml").read_text("utf-8"))
    final = yaml.safe_load((CONFIGS / "vdn_mat_dec_final.yaml").read_text("utf-8"))
    summary = json.loads((DOCS / "final-summary.json").read_text("utf-8"))
    reference = json.loads((DOCS / "baseline-summary.json").read_text("utf-8"))
    assert reference["scenes"] == summary["paired_baselines"]
    assert reference["rule_controls"] == summary["rule_controls"]
    assert baseline["scenarios"].keys() == final["scenarios"].keys() == summary["scenes"].keys()
    for scene, settings in baseline["scenarios"].items():
        seeds = settings.get("training_seeds", baseline["training_seeds"])
        evaluation = {**baseline["evaluation"], **settings["evaluation"]}
        assert len(seeds) == len(set(seeds)), f"Duplicate training seed in {scene}"
        assert evaluation["episodes"] == 200
        planned = set()
        for trial in final["scenarios"][scene]["runs"]:
            preset = yaml.safe_load((CONFIGS / trial["config"]).read_text("utf-8"))
            assert preset["total_steps"] == settings["total_steps"]
            assert trial["evaluation"] == evaluation
            assert sorted(trial["episode_seed_starts"]) == seeds
            team = preset.get("train_team", "all")
            key = f"{scene}/{preset['algorithm']}/{team}"
            planned.add(key)
            after = summary["scenes"][scene][key]
            assert after["source_snapshot"] == trial["source_snapshot"]
            for group in (reference["scenes"][scene][key], after):
                assert group["training_steps"] == settings["total_steps"]
                assert group["episodes_per_model"] == evaluation["episodes"]
                assert group["evaluation_seed"] == evaluation["seed"]
                assert [model["seed"] for model in group["models"]] == seeds
                # Replay selects one checkpoint per training seed within each group.
                checkpoints = [model["checkpoint"] for model in group["models"]]
                assert len(set(checkpoints)) == len(seeds), key
                assert set(group["metrics"]) == ({"rule", "random"} if scene == "tag" else {"all"})
        assert planned == summary["scenes"][scene].keys() == reference["scenes"][scene].keys()

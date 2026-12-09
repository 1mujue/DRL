"""Reproducible multi-seed ablation and cross-environment study for IPPO and IQL.

Covers:
1. LBF cooperative foraging (100k steps, seeds 0..2, 4-stage ablation for IPPO & IQL).
2. RWARE robotic warehouse (200k steps, seeds 0..2, 4-stage ablation for IPPO & IQL).
3. Tag pursuit-evasion with prey training (200k steps, seeds 0..2):
   - Joint training (3 predators + 1 prey all trained simultaneously) evaluated for
     prey vs rule/random predators, predators vs rule prey, and joint play.
   - Dedicated prey training against rule predators vs random/rule prey baselines.
4. Spread 3-agent benchmark (500k steps, seeds 0..2, eval seeds 50000..50099).
5. Spread 6-agent / 6-landmark benchmark (500k steps, seeds 0..2, eval seeds 50000..50099).
"""

import argparse
import contextlib
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from teamwork.evaluation.compare import compare_results
from teamwork.evaluation.evaluator import evaluate, save_result
from teamwork.evaluation.plots import plot_comparison, plot_training_curve
from teamwork.experiments.runner import run_training


def build_suites():
    lbf_kw = {"id": "Foraging-8x8-2p-1f-coop-v3"}
    rware_kw = {"id": "rware-tiny-2ag-v2"}
    tag_kw = {"num_good": 1, "num_adversaries": 3, "num_obstacles": 2, "max_cycles": 50}
    s3_kw = {"N": 3, "local_ratio": 0.5, "max_cycles": 50}
    s6_kw = {"N": 6, "local_ratio": 0.5, "max_cycles": 50}

    return {
        "lbf": {
            "env": "lbf",
            "env_kwargs": lbf_kw,
            "steps": 100000,
            "eval_seed": 10000,
            "episodes": 100,
            "baselines": ["random"],
            "primary_metric": "success",
            "compare_variants": ("ippo_3_opt", "iql_3_opt"),
            "variants": {
                "ippo_0_base": {"algorithm": "ippo"},
                "ippo_1_share_norm": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 512,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "entropy_coef": 0.02,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                },
                "ippo_2_sil": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 512,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "entropy_coef": 0.02,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                    "sil_coef": 1.0,
                    "sil_updates": 16,
                    "intrinsic_reward_coef": 0.002,
                },
                "ippo_3_opt": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 512,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "entropy_coef": 0.02,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                    "sil_coef": 1.0,
                    "sil_updates": 16,
                    "intrinsic_reward_coef": 0.002,
                    "local_action_mask": True,
                },
                "iql_0_base": {"algorithm": "iql"},
                "iql_1_ddqn": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "learning_starts": 500,
                    "epsilon_decay_steps": 30000,
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                },
                "iql_2_nstep_pos": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "learning_starts": 500,
                    "epsilon_decay_steps": 30000,
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "n_step": 5,
                    "positive_replay_fraction": 0.35,
                },
                "iql_3_opt": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "learning_starts": 500,
                    "epsilon_decay_steps": 30000,
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "n_step": 5,
                    "positive_replay_fraction": 0.35,
                    "local_action_mask": True,
                },
            },
        },
        "rware": {
            "env": "rware",
            "env_kwargs": rware_kw,
            "steps": 200000,
            "eval_seed": 10000,
            "episodes": 100,
            "baselines": ["random"],
            "primary_metric": "deliveries_per_100_steps",
            "compare_variants": ("ippo_3_opt", "iql_3_opt"),
            "variants": {
                "ippo_0_base": {"algorithm": "ippo"},
                "ippo_1_share_norm": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 500,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "gamma": 0.995,
                    "gae_lambda": 0.98,
                    "entropy_coef": 0.03,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                },
                "ippo_2_sil": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 500,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "gamma": 0.995,
                    "gae_lambda": 0.98,
                    "entropy_coef": 0.02,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                    "sil_coef": 1.0,
                    "sil_updates": 16,
                    "intrinsic_reward_coef": 0.002,
                },
                "ippo_3_opt": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 500,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "gamma": 0.995,
                    "gae_lambda": 0.98,
                    "entropy_coef": 0.02,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                    "sil_coef": 1.0,
                    "sil_updates": 16,
                    "intrinsic_reward_coef": 0.002,
                    "local_action_mask": True,
                },
                "iql_0_base": {"algorithm": "iql"},
                "iql_1_ddqn": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "gamma": 0.995,
                    "buffer_size": 80000,
                    "target_update_interval": 250,
                    "epsilon_decay_steps": 80000,
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                },
                "iql_2_nstep_pos": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "gamma": 0.995,
                    "buffer_size": 80000,
                    "target_update_interval": 250,
                    "epsilon_decay_steps": 80000,
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "n_step": 10,
                    "positive_replay_fraction": 0.4,
                },
                "iql_3_opt": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "gamma": 0.995,
                    "buffer_size": 80000,
                    "target_update_interval": 250,
                    "epsilon_decay_steps": 60000,
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "n_step": 10,
                    "positive_replay_fraction": 0.4,
                    "intrinsic_reward_coef": 0.005,
                    "local_action_mask": False,
                },
                "iql_4_phys_mask": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "gamma": 0.995,
                    "buffer_size": 80000,
                    "target_update_interval": 250,
                    "epsilon_decay_steps": 60000,
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "n_step": 10,
                    "positive_replay_fraction": 0.4,
                    "intrinsic_reward_coef": 0.005,
                    "local_action_mask": True,
                },
            },
        },
        "tag": {
            "env": "tag",
            "env_kwargs": tag_kw,
            "steps": 200000,
            "eval_seed": 10000,
            "episodes": 100,
            "baselines": ["random", "rule"],
            "primary_metric": "prey_return",
            "compare_variants": ("ippo_joint_2_opt", "iql_joint_2_opt"),
            "variants": {
                # 1) Joint training (3 predators + 1 prey all participate in training)
                "ippo_joint_0_base": {"algorithm": "ippo", "train_team": "all"},
                "ippo_joint_1_share": {
                    "algorithm": "ippo",
                    "train_team": "all",
                    "share_policy": True,
                },
                "ippo_joint_2_opt": {
                    "algorithm": "ippo",
                    "train_team": "all",
                    "hidden_size": 128,
                    "rollout_steps": 512,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "share_policy": True,
                    "obs_norm": False,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                    "huber_value_loss": True,
                    "self_play_history_prob": 0.35,
                },
                "iql_joint_0_base": {"algorithm": "iql", "train_team": "all"},
                "iql_joint_1_ddqn": {
                    "algorithm": "iql",
                    "train_team": "all",
                    "share_policy": True,
                    "layer_norm": True,
                    "double_q": True,
                    "dueling": True,
                },
                "iql_joint_2_opt": {
                    "algorithm": "iql",
                    "train_team": "all",
                    "hidden_size": 128,
                    "buffer_size": 25000,
                    "batch_size": 128,
                    "epsilon_end": 0.02,
                    "epsilon_decay_steps": 60000,
                    "share_policy": True,
                    "obs_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "lr_decay": True,
                    "polyak_tau": 0.005,
                    "self_play_history_prob": 0.35,
                },
                # 2) Dedicated prey training against fixed rule predators
                "ippo_prey_0_base": {
                    "algorithm": "ippo",
                    "train_team": "prey",
                    "train_opponent": "rule",
                },
                "ippo_prey_2_opt": {
                    "algorithm": "ippo",
                    "train_team": "prey",
                    "train_opponent": "rule",
                    "hidden_size": 128,
                    "rollout_steps": 256,
                    "batch_size": 64,
                    "epochs": 8,
                    "lr": 0.0005,
                    "entropy_coef": 0.005,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                    "huber_value_loss": True,
                },
                "iql_prey_0_base": {
                    "algorithm": "iql",
                    "train_team": "prey",
                    "train_opponent": "rule",
                },
                "iql_prey_2_opt": {
                    "algorithm": "iql",
                    "train_team": "prey",
                    "train_opponent": "rule",
                    "hidden_size": 64,
                    "buffer_size": 30000,
                    "batch_size": 64,
                    "epsilon_end": 0.02,
                    "epsilon_decay_steps": 50000,
                    "double_q": True,
                    "dueling": True,
                    "polyak_tau": 0.005,
                },
            },
        },
        "spread_3p": {
            "env": "spread",
            "env_kwargs": s3_kw,
            "steps": 500000,
            "eval_seed": 50000,
            "episodes": 100,
            "baselines": ["random", "rule"],
            "primary_metric": "final_coverage",
            "compare_variants": ("ippo_2_opt", "iql_3_opt"),
            "variants": {
                "ippo_0_base": {"algorithm": "ippo"},
                "ippo_1_share": {"algorithm": "ippo", "share_policy": True},
                "ippo_2_opt": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 512,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                },
                "iql_0_base": {"algorithm": "iql"},
                "iql_1_share_ln": {
                    "algorithm": "iql",
                    "share_policy": True,
                    "layer_norm": True,
                },
                "iql_2_ddqn_norm": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "obs_norm": True,
                    "double_q": True,
                    "dueling": True,
                },
                "iql_3_opt": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "buffer_size": 20000,
                    "batch_size": 128,
                    "epsilon_end": 0.01,
                    "epsilon_decay_steps": 150000,
                    "share_policy": False,
                    "obs_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "lr_decay": True,
                    "polyak_tau": 0.005,
                },
            },
        },
        "spread_6p": {
            "env": "spread",
            "env_kwargs": s6_kw,
            "steps": 500000,
            "eval_seed": 50000,
            "episodes": 100,
            "baselines": ["random", "rule"],
            "primary_metric": "final_coverage",
            "compare_variants": ("ippo_2_opt", "iql_3_opt"),
            "variants": {
                "ippo_0_base": {"algorithm": "ippo"},
                "ippo_1_share": {"algorithm": "ippo", "share_policy": True},
                "ippo_2_opt": {
                    "algorithm": "ippo",
                    "hidden_size": 128,
                    "rollout_steps": 512,
                    "batch_size": 128,
                    "lr": 0.0005,
                    "share_policy": True,
                    "obs_norm": True,
                    "value_norm": True,
                    "orthogonal_init": True,
                    "lr_decay": True,
                },
                "iql_0_base": {"algorithm": "iql"},
                "iql_1_share_ln": {
                    "algorithm": "iql",
                    "share_policy": True,
                    "layer_norm": True,
                },
                "iql_2_ddqn_norm": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "obs_norm": True,
                    "double_q": True,
                    "dueling": True,
                },
                "iql_3_opt": {
                    "algorithm": "iql",
                    "hidden_size": 128,
                    "buffer_size": 20000,
                    "batch_size": 128,
                    "epsilon_end": 0.01,
                    "epsilon_decay_steps": 150000,
                    "share_policy": False,
                    "obs_norm": True,
                    "double_q": True,
                    "dueling": True,
                    "lr_decay": True,
                    "polyak_tau": 0.005,
                },
            },
        },
    }


def _run_job(job):
    suite_name, variant, seed, cfg, eval_spec, base_dir = job
    run_dir = Path(base_dir) / suite_name / "models" / variant / f"seed_{seed}"
    ckpt = run_dir / "model.pt"
    started = time.perf_counter()
    if not ckpt.is_file():
        with contextlib.redirect_stdout(io.StringIO()):
            ckpt = run_training(cfg, run_dir)
    if (run_dir / "episodes.csv").is_file() and not (run_dir / "training_curve.png").is_file():
        with contextlib.suppress(Exception):
            plot_training_curve(run_dir / "episodes.csv", run_dir / "training_curve.png")

    eval_paths = {}
    env_name = eval_spec["env"]
    episodes = eval_spec["episodes"]
    eval_seed = eval_spec["eval_seed"]
    env_kwargs = eval_spec["env_kwargs"]

    if env_name == "tag":
        trained_team = cfg.get("train_team", "all")
        if trained_team == "all":
            modes = [
                ("prey_vs_rule", {"team": "prey", "opponent": "rule"}),
                ("prey_vs_random", {"team": "prey", "opponent": "random"}),
                ("predators_vs_rule", {"team": "predators", "opponent": "rule"}),
                ("predators_vs_random", {"team": "predators", "opponent": "random"}),
                ("joint_self", {"team": "all", "opponent": None}),
            ]
        else:
            modes = [
                (
                    f"{trained_team}_vs_{cfg['train_opponent']}",
                    {"team": trained_team, "opponent": cfg["train_opponent"]},
                )
            ]
        for mode_name, mode_kw in modes:
            ep_out = Path(base_dir) / suite_name / "evals" / mode_name / f"{variant}-s{seed}.json"
            if not ep_out.is_file():
                res = evaluate(
                    env_name,
                    checkpoint=ckpt,
                    episodes=episodes,
                    seed=eval_seed,
                    env_kwargs=env_kwargs,
                    **mode_kw,
                )
                save_result(res, ep_out)
            eval_paths[mode_name] = str(ep_out)
    else:
        ep_out = Path(base_dir) / suite_name / "evals" / f"{variant}-s{seed}.json"
        if not ep_out.is_file():
            res = evaluate(
                env_name,
                checkpoint=ckpt,
                episodes=episodes,
                seed=eval_seed,
                env_kwargs=env_kwargs,
            )
            save_result(res, ep_out)
        eval_paths["default"] = str(ep_out)

    elapsed = time.perf_counter() - started
    return suite_name, variant, seed, str(ckpt), eval_paths, round(elapsed, 2)


def _aggregate_variant(eval_files: list[Path]) -> dict:
    loaded = [json.loads(p.read_text(encoding="utf-8")) for p in eval_files]
    metrics = loaded[0]["summary"].keys()
    agg = {}
    for m in metrics:
        vals = [r["summary"][m]["mean"] for r in loaded if r["summary"][m]["mean"] is not None]
        if not vals:
            agg[m] = {"mean": None, "std": None, "per_seed": []}
        else:
            agg[m] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "per_seed": [round(float(v), 5) for v in vals],
            }
    return agg


def _plot_ablation(
    title: str, metric_label: str, items: list[tuple[str, float, float]], out_path: Path
):
    labels = [x[0] for x in items]
    means = [x[1] for x in items]
    stds = [x[2] for x in items]
    colors = []
    for lbl in labels:
        low = lbl.lower()
        if "ippo" in low:
            colors.append("#2563eb")
        elif "iql" in low:
            colors.append("#0d9488")
        else:
            colors.append("#64748b")

    fig, ax = plt.subplots(figsize=(9.5, 4.6), dpi=160)
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.88, width=0.62)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9)
    ax.set_ylabel(metric_label, fontsize=10)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    for bar, val in zip(bars, means):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + (max(means) - min(0.0, min(means))) * 0.02,
            f"{val:.3f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def summarize_suite(suite_name: str, spec: dict, seeds: list[int], base_dir: Path) -> dict:
    sdir = base_dir / suite_name
    env_name = spec["env"]
    env_kwargs = spec["env_kwargs"]
    episodes = spec["episodes"]
    eval_seed = spec["eval_seed"]

    if env_name != "tag":
        baseline_evals = {}
        for pol in spec["baselines"]:
            b_out = sdir / "evals" / f"{pol}.json"
            if not b_out.is_file():
                res = evaluate(
                    env_name, policy=pol, episodes=episodes, seed=eval_seed, env_kwargs=env_kwargs
                )
                save_result(res, b_out)
            baseline_evals[pol] = b_out

        ablation = {}
        for pol, p_file in baseline_evals.items():
            ablation[pol] = _aggregate_variant([p_file])
        for variant in spec["variants"]:
            v_files = [sdir / "evals" / f"{variant}-s{s}.json" for s in seeds]
            ablation[variant] = _aggregate_variant(v_files)

        # Official compare_results on final optimized IPPO & IQL + baselines
        cmp_paths = [str(p) for p in baseline_evals.values()]
        for v in spec["compare_variants"]:
            cmp_paths.extend(str(sdir / "evals" / f"{v}-s{s}.json") for s in seeds)
        primary = spec["primary_metric"]
        cmp_obj = compare_results(cmp_paths, primary)
        save_result(cmp_obj, sdir / f"compare_{primary}.json")
        plot_comparison(cmp_obj, sdir / f"compare_{primary}.png")

        items = [(k, ablation[k][primary]["mean"], ablation[k][primary]["std"]) for k in ablation]
        _plot_ablation(
            f"{suite_name}: Ablation & Baselines ({primary})",
            primary,
            items,
            sdir / f"ablation_{primary}.png",
        )

        if env_name == "spread":
            for v in spec["compare_variants"]:
                gif_path = sdir / "gifs" / f"{v}_seed0.gif"
                if not gif_path.is_file():
                    ckpt = sdir / "models" / v / "seed_0" / "model.pt"
                    evaluate(
                        env_name,
                        checkpoint=ckpt,
                        episodes=1,
                        seed=eval_seed,
                        env_kwargs=env_kwargs,
                        gif=gif_path,
                    )
        save_result(ablation, sdir / "ablation_summary.json")
        return ablation

    # Tag specialized multi-mode summaries
    tag_summary = {}
    for mode_name, team, opp in [
        ("prey_vs_rule", "prey", "rule"),
        ("prey_vs_random", "prey", "random"),
        ("predators_vs_rule", "predators", "rule"),
        ("predators_vs_random", "predators", "random"),
    ]:
        mdir = sdir / "evals" / mode_name
        mdir.mkdir(parents=True, exist_ok=True)
        b_files = {}
        for pol in ("random", "rule"):
            b_out = mdir / f"{pol}.json"
            if not b_out.is_file():
                res = evaluate(
                    "tag",
                    policy=pol,
                    episodes=episodes,
                    seed=eval_seed,
                    env_kwargs=env_kwargs,
                    team=team,
                    opponent=opp,
                )
                save_result(res, b_out)
            b_files[pol] = b_out

        mode_agg = {pol: _aggregate_variant([bf]) for pol, bf in b_files.items()}
        for variant in spec["variants"]:
            cand = [mdir / f"{variant}-s{s}.json" for s in seeds]
            if all(p.is_file() for p in cand):
                mode_agg[variant] = _aggregate_variant(cand)
        tag_summary[mode_name] = mode_agg

    # Joint self-play evaluation summary
    jdir = sdir / "evals" / "joint_self"
    tag_summary["joint_self"] = {
        variant: _aggregate_variant([jdir / f"{variant}-s{s}.json" for s in seeds])
        for variant in spec["variants"]
        if variant.startswith(("ippo_joint", "iql_joint"))
    }

    # Official compare_results:
    # 1) Jointly trained prey vs random/rule prey against rule predators
    joint_prey_paths = [
        str(sdir / "evals" / "prey_vs_rule" / "random.json"),
        str(sdir / "evals" / "prey_vs_rule" / "rule.json"),
        *(str(sdir / "evals" / "prey_vs_rule" / f"ippo_joint_2_opt-s{s}.json") for s in seeds),
        *(str(sdir / "evals" / "prey_vs_rule" / f"iql_joint_2_opt-s{s}.json") for s in seeds),
    ]
    for metric_name in ("prey_return", "capture_success"):
        cmp_joint = compare_results(joint_prey_paths, metric_name)
        save_result(cmp_joint, sdir / f"compare_joint_prey_{metric_name}.json")
        plot_comparison(cmp_joint, sdir / f"compare_joint_prey_{metric_name}.png")

    # 2) Dedicated trained prey vs random/rule prey against rule predators
    ded_prey_paths = [
        str(sdir / "evals" / "prey_vs_rule" / "random.json"),
        str(sdir / "evals" / "prey_vs_rule" / "rule.json"),
        *(str(sdir / "evals" / "prey_vs_rule" / f"ippo_prey_2_opt-s{s}.json") for s in seeds),
        *(str(sdir / "evals" / "prey_vs_rule" / f"iql_prey_2_opt-s{s}.json") for s in seeds),
    ]
    for metric_name in ("prey_return", "capture_success"):
        cmp_ded = compare_results(ded_prey_paths, metric_name)
        save_result(cmp_ded, sdir / f"compare_dedicated_prey_{metric_name}.json")
        plot_comparison(cmp_ded, sdir / f"compare_dedicated_prey_{metric_name}.png")

    prey_items = [
        (
            k,
            tag_summary["prey_vs_rule"][k]["prey_return"]["mean"],
            tag_summary["prey_vs_rule"][k]["prey_return"]["std"],
        )
        for k in tag_summary["prey_vs_rule"]
    ]
    _plot_ablation(
        "Tag Prey Evaluation vs Rule Predators (prey_return, higher is better)",
        "prey_return",
        prey_items,
        sdir / "ablation_prey_return.png",
    )

    for v in ("ippo_joint_2_opt", "iql_joint_2_opt"):
        gif_path = sdir / "gifs" / f"{v}_seed0.gif"
        if not gif_path.is_file():
            ckpt = sdir / "models" / v / "seed_0" / "model.pt"
            evaluate(
                "tag",
                checkpoint=ckpt,
                episodes=1,
                seed=eval_seed,
                env_kwargs=env_kwargs,
                gif=gif_path,
            )

    save_result(tag_summary, sdir / "ablation_summary.json")
    return tag_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/ippo_iql_study_20261201"))
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--suites",
        nargs="+",
        choices=["lbf", "rware", "tag", "spread_3p", "spread_6p"],
        default=["lbf", "rware", "tag", "spread_3p", "spread_6p"],
    )
    args = parser.parse_args()

    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("SDL_AUDIODRIVER", "dummy")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    suites = build_suites()
    args.out.mkdir(parents=True, exist_ok=True)

    for s_name in args.suites:
        spec = suites[s_name]
        jobs = []
        for variant, v_cfg in spec["variants"].items():
            for seed in args.seeds:
                full_cfg = {
                    "env": spec["env"],
                    "env_kwargs": spec["env_kwargs"],
                    "total_steps": spec["steps"],
                    "seed": seed,
                    "device": "cpu",
                    **v_cfg,
                }
                eval_spec = {
                    "env": spec["env"],
                    "env_kwargs": spec["env_kwargs"],
                    "episodes": spec["episodes"],
                    "eval_seed": spec["eval_seed"],
                }
                jobs.append((s_name, variant, seed, full_cfg, eval_spec, str(args.out)))

        print(
            f"=== Running suite {s_name} ({len(jobs)} models, steps={spec['steps']}) ===",
            flush=True,
        )
        t0 = time.perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=get_context("spawn")) as pool:
            futures = [pool.submit(_run_job, job) for job in jobs]
            for done_count, fut in enumerate(as_completed(futures), start=1):
                _, variant, seed, _, _, sec = fut.result()
                print(
                    f"  [{s_name} {done_count}/{len(jobs)}] {variant} seed={seed} finished in {sec}s",
                    flush=True,
                )
        summarize_suite(s_name, spec, args.seeds, args.out)
        print(f"=== Suite {s_name} summarized in {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()

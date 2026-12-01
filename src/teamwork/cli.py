import argparse
import importlib.metadata
import json
import platform
from pathlib import Path

import torch
import yaml

from .algorithms.baselines import SCRIPTED_HANDOVER_POLICY, SCRIPTED_LIFT_POLICIES
from .algorithms.names import canonical_algorithm_name
from .algorithms.registry import available_algorithms
from .environments.registry import available_environments
from .evaluation.compare import compare_results, compare_tag_evaders
from .evaluation.evaluator import evaluate, save_result
from .evaluation.metrics import protocol_description, resolved_env_kwargs
from .evaluation.plots import (
    plot_comparison,
    plot_handover_trace,
    plot_lift_trace,
    plot_training_curve,
)
from .evaluation.robotics.two_arm_lift.timing import LIFT_TIMING_MODES
from .experiments.runner import run_training


def main():
    parser = argparse.ArgumentParser(description="MARL coursework command line")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor")
    met = sub.add_parser("metrics", help="查看一个场景的固定指标定义")
    met.add_argument("--env", choices=available_environments(), required=True)
    comp = sub.add_parser("compare", help="检查可比性并按独立训练种子汇总结果")
    comp.add_argument("results", nargs="+")
    comp.add_argument("--metric", required=True)
    comp.add_argument("--out", required=True)
    comp.add_argument("--plot")
    comp.add_argument(
        "--tag-evaders",
        action="store_true",
        help="Compare learned, rule and random evaders with matched Tag pursuers",
    )
    tr = sub.add_parser("train")
    tr.add_argument("--config", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--steps", type=int)
    tr.add_argument("--seed", type=int)
    tr.add_argument("--device", choices=["cpu", "cuda"])
    tr.add_argument("--algorithm", type=canonical_algorithm_name, choices=available_algorithms())
    tr.add_argument("--env", choices=available_environments())
    tr.add_argument("--team", choices=["all", "predators", "prey"])
    tr.add_argument("--opponent", choices=["random", "rule"])
    ev = sub.add_parser("evaluate")
    ev.add_argument("--env", choices=available_environments(), default="spread")
    ev.add_argument(
        "--policy",
        choices=["random", "rule", *SCRIPTED_LIFT_POLICIES, SCRIPTED_HANDOVER_POLICY],
        default="random",
    )
    ev.add_argument("--checkpoint")
    ev.add_argument("--config", help="Use the same environment settings as a training YAML")
    ev.add_argument("--episodes", type=int, default=10)
    ev.add_argument("--seed", type=int, default=10000)
    ev.add_argument("--out", default="runs/evaluation.json")
    ev.add_argument("--gif")
    ev.add_argument(
        "--pot-mass-scale", type=float, help="Override pot mass only for TwoArmLift evaluation"
    )
    ev.add_argument(
        "--record-trace",
        action="store_true",
        help="Include per-step Spread or robotic task facts in JSON",
    )
    ev.add_argument("--lift-timing", choices=LIFT_TIMING_MODES)
    ev.add_argument("--gripper-delay-steps", type=int, default=0)
    ev.add_argument("--delayed-arm", choices=("arm_0", "arm_1"), default="arm_1")
    ev.add_argument("--team", choices=["all", "predators", "prey"], default="all")
    opponents = ev.add_mutually_exclusive_group()
    opponents.add_argument("--opponent", choices=["random", "rule"])
    opponents.add_argument("--opponent-checkpoint", help="Use a learned Tag opponent")
    plot = sub.add_parser("plot")
    plot.add_argument("--csv", required=True)
    plot.add_argument("--out", required=True)
    for task in ("lift", "handover"):
        trace_plot = sub.add_parser(
            f"plot-{task}-trace", help=f"Plot one recorded robotic {task} episode"
        )
        trace_plot.add_argument("--evaluation", required=True)
        trace_plot.add_argument("--seed", type=int)
        trace_plot.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "metrics":
        print(json.dumps(protocol_description(args.env), ensure_ascii=False, indent=2))
    elif args.command == "compare":
        compare = compare_tag_evaders if args.tag_evaders else compare_results
        result = compare(args.results, args.metric)
        save_result(result, args.out)
        if args.plot:
            plot_comparison(result, args.plot)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    elif args.command == "doctor":
        versions = {}
        for package in (
            "mpe2",
            "pettingzoo",
            "gymnasium",
            "torch",
            "numpy",
            "lbforaging",
            "rware",
            "robosuite",
            "mujoco",
        ):
            try:
                versions[package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                versions[package] = None
        gpu = torch.cuda.is_available()
        report = {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "packages": versions,
            "cuda_available": gpu,
            "torch_cuda": torch.version.cuda,
        }
        if gpu:
            report["gpu"] = torch.cuda.get_device_name(0)
            # A successful availability check alone does not prove kernel compatibility.
            report["cuda_matmul"] = float(
                (torch.ones(2, 2, device="cuda") @ torch.ones(2, 2, device="cuda")).sum().item()
            )
        print(json.dumps(report, ensure_ascii=False, indent=2))
    elif args.command == "train":
        config_path = Path(args.config)
        config_text = config_path.read_text(encoding="utf-8")
        # SDK 把训练请求写成 JSON；用 yaml 解析会把 1e-05 这类指数写法误判成字符串。
        config = (
            json.loads(config_text)
            if config_path.suffix == ".json"
            else yaml.safe_load(config_text)
        )
        if args.env and args.env != config["env"]:
            # 换场景时不能把原场景的 N、障碍物等参数一起带过去。
            config["env"] = args.env
            config["env_kwargs"] = resolved_env_kwargs(args.env)
        if args.algorithm:
            config["algorithm"] = args.algorithm
        for key, value in (
            ("total_steps", args.steps),
            ("seed", args.seed),
            ("device", args.device),
            ("train_team", args.team),
            ("train_opponent", args.opponent),
        ):
            if value is not None:
                config[key] = value
        if config["total_steps"] < 1:
            parser.error("total_steps must be positive")
        print(run_training(config, args.out))
    elif args.command == "evaluate":
        env_name, env_kwargs = args.env, {}
        if args.config:
            config = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
            env_name, env_kwargs = config["env"], config.get("env_kwargs", {})
        if args.checkpoint:
            config = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["config"]
            if args.config and (
                env_name != config["env"]
                or resolved_env_kwargs(env_name, env_kwargs)
                != resolved_env_kwargs(env_name, config.get("env_kwargs"))
            ):
                parser.error("Evaluation config does not match checkpoint environment")
            env_name, env_kwargs = config["env"], config.get("env_kwargs", {})
        result = evaluate(
            env_name,
            args.policy,
            args.episodes,
            args.seed,
            args.checkpoint,
            env_kwargs,
            args.gif,
            args.opponent,
            args.team,
            pot_mass_scale=args.pot_mass_scale,
            opponent_checkpoint=args.opponent_checkpoint,
            record_trace=args.record_trace,
            lift_timing=args.lift_timing,
            gripper_delay_steps=args.gripper_delay_steps,
            delayed_arm=args.delayed_arm,
        )
        save_result(result, args.out)
        print(json.dumps({k: v for k, v in result.items() if k != "episodes"}, indent=2))
    elif args.command == "plot":
        plot_training_curve(args.csv, args.out)
    elif args.command == "plot-lift-trace":
        plot_lift_trace(args.evaluation, args.out, seed=args.seed)
    elif args.command == "plot-handover-trace":
        plot_handover_trace(args.evaluation, args.out, seed=args.seed)


if __name__ == "__main__":
    main()

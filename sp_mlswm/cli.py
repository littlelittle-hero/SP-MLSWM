"""命令行入口：``python -m sp_mlswm [stages...]``。

示例::

    python -m sp_mlswm all                       # 完整流水线（默认）
    python -m sp_mlswm all --quick               # 小规模冒烟
    python -m sp_mlswm main rq3 rq4              # 只跑指定阶段
    python -m sp_mlswm report                    # 只用已有 runs/*.json 重建报告
    python -m sp_mlswm main --episodes 60 --seeds 42 --epochs 4 --device cpu
"""

from __future__ import annotations

import argparse
import json

from .config import PACKAGE_DIR, QUICK_OVERRIDES, load_config
from .experiments import pipeline
from .report import write_report

_STAGE_CHOICES = list(pipeline.RUNNERS) + ["all", "report"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sp_mlswm",
        description="SP-MLSWM：五链路共享—私有建模 + RQ1–RQ6 统一实验流水线",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "阶段：main / bigru / baselines / ensemble / rq3 / rq4 / rq5 / rq6 / report / all\n"
            "产物：<runs>/summary.json、<runs>/report.md、<runs>/checkpoints/*.pt"
        ),
    )
    parser.add_argument("stages", nargs="*", choices=_STAGE_CHOICES, default=[], help="要运行的阶段（默认 all）")
    parser.add_argument("--quick", action="store_true", help="小规模快速验证（保留全部代码路径）")
    parser.add_argument("--episodes", type=int, help="每个场景的 episode 数")
    parser.add_argument("--seeds", type=str, help="逗号分隔的随机种子，例如 42,43")
    parser.add_argument("--epochs", type=int, help="主训练最大轮数")
    parser.add_argument("--device", type=str, help="auto / cpu / cuda:0")
    parser.add_argument("--grid-step", type=int, help="集成权重网格步数（越大越细）")
    parser.add_argument("--split-seed", type=int, help="数据划分种子（默认 2049）")
    parser.add_argument("--runs", type=str, help="产物根目录（默认 <repo>/runs）")
    parser.add_argument("--config", type=str, help="自定义配置 JSON")
    parser.add_argument(
        "--optimized",
        action="store_true",
        help="使用 configs/optimized.json（hidden 64 / 24 轮；等价于 --config 该文件）",
    )
    return parser


def _overrides(args: argparse.Namespace) -> dict:
    overrides = json.loads(json.dumps(QUICK_OVERRIDES)) if args.quick else {}
    if args.episodes is not None:
        overrides.setdefault("data", {})["episodes_per_scenario"] = int(args.episodes)
    if args.seeds:
        overrides.setdefault("training", {})["seeds"] = [int(value) for value in args.seeds.split(",") if value]
    if args.epochs is not None:
        overrides.setdefault("training", {})["epochs"] = int(args.epochs)
    if args.device:
        overrides.setdefault("training", {})["device"] = args.device
    if args.grid_step is not None:
        overrides.setdefault("experiments", {}).setdefault("ensemble", {})["grid_step"] = int(args.grid_step)
    if args.split_seed is not None:
        overrides.setdefault("data", {}).setdefault("split", {})["seed"] = int(args.split_seed)
    return overrides


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config_path = args.config
    if args.optimized and not config_path:
        config_path = str(PACKAGE_DIR / "configs" / "optimized.json")
    config = load_config(config_path, runs=args.runs, overrides=_overrides(args))
    stages = list(args.stages) or ["all"]

    if "all" in stages:
        pipeline.run_all(config)
        return 0

    training_stages = [stage for stage in stages if stage != "report"]
    results = pipeline.run_stages(config, training_stages) if training_stages else {}
    if "report" in stages:
        # 报告需要全部阶段的 JSON（可能刚由上面的阶段写出），统一从磁盘读回。
        results = pipeline.load_results(config)
        write_report(config, results)
        print(
            json.dumps(
                {
                    "summary": str(config.path("summary.json")),
                    "report": str(config.path("report.md")),
                },
                indent=2,
            )
        )
        return 0

    printable = {}
    for stage, result in results.items():
        if stage == "compare":
            printable[stage] = {
                "comparison": str(config.path("comparison.json")),
                "markdown": str(config.path("comparison.md")),
            }
        else:
            printable[stage] = result.get("summary", result)
    print(json.dumps(printable, indent=2, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

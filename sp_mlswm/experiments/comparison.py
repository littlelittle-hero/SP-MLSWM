"""SP-MLSWM 与 5 个强基线的对比分析实验。

流程：
1. 保证 6 个模型 × 每个种子的 checkpoint 存在（缺失就用与主实验完全相同的协议训练）；
2. 从 checkpoint 统一评估：全测试集、逐链路、逐场景（6 组）；
3. 统计：均值±标准差、逐链路/总体排名、配对差（bootstrap 95% CI + 精确符号翻转检验）；
4. 产出 ``comparison.json``、``comparison.csv``、``comparison.md`` 与 3 张图（matplotlib 可选）。

与 ``main`` / ``baselines`` 阶段共用同一划分、同一种子、同一训练与选模协议，
所以 ``all`` 跑过之后本阶段只做评估，不重复训练。
"""

from __future__ import annotations

import csv

import numpy as np
import torch

from ..data import EpisodeDataset, filter_scenarios
from ..metrics import paired_difference
from ..models import BASELINES, build_baseline, build_named_model
from ..runtime import count_parameters, make_loader, set_seed, write_json
from ..trainer import evaluate, fit_and_test
from .baselines import safe_name
from .common import Context, format_nmse, prepare

SP_NAME = "SP-MLSWM"
SP_CHECKPOINT = "sp_gated_seed{seed}.pt"
BASELINE_CHECKPOINT = "baseline_{name}_seed{seed}.pt"


def _specs(config) -> list[dict]:
    """6 个参与对比的模型：SP-MLSWM 主模型 + 5 个强基线。"""
    specs = [
        {
            "name": SP_NAME,
            "tag": "sp_gated",
            "checkpoint": SP_CHECKPOINT,
            "build": lambda: build_named_model("sp_gated", config),
        }
    ]
    for name in BASELINES:
        specs.append(
            {
                "name": name,
                "tag": name,
                "checkpoint": BASELINE_CHECKPOINT.format(name=safe_name(name), seed="{seed}"),
                "build": lambda name=name: build_baseline(name, config),
            }
        )
    return specs


def _ensure_checkpoints(config, ctx: Context, specs: list[dict]) -> list[dict]:
    """缺失的 checkpoint 按统一协议补训；已存在则直接复用。"""
    trained: list[dict] = []
    for spec in specs:
        for seed in config.seeds:
            checkpoint = ctx.checkpoint(spec["checkpoint"].format(seed=seed))
            if checkpoint.is_file():
                continue
            set_seed(seed)
            model = spec["build"]().to(ctx.device)
            row = fit_and_test(
                model,
                ctx.data,
                ctx.split,
                tag=spec["tag"],
                seed=seed,
                config=config,
                device=ctx.device,
                stats=ctx.stats,
                checkpoint=checkpoint,
            )
            trained.append(row)
            print(
                f"[compare] trained {spec['name']} seed={seed} "
                f"nmse={format_nmse(row['average_nmse'])}"
            )
    return trained


def _measure(config, ctx: Context, specs: list[dict]) -> list[dict]:
    """从 checkpoint 统一评估：总体、逐链路、逐场景。"""
    test_loader = make_loader(
        EpisodeDataset(ctx.data, ctx.split.test), config.batch_size
    )
    scenario_loaders = {}
    for index, name in enumerate(config.scenarios):
        indices = filter_scenarios(ctx.split.test, ctx.data.scenario, [index])
        scenario_loaders[name] = make_loader(
            EpisodeDataset(ctx.data, indices), config.batch_size
        )

    rows: list[dict] = []
    for spec in specs:
        for seed in config.seeds:
            checkpoint = ctx.checkpoint(spec["checkpoint"].format(seed=seed))
            if not checkpoint.is_file():
                raise FileNotFoundError(f"缺少 {checkpoint}")
            model = spec["build"]().to(ctx.device)
            model.load_state_dict(
                torch.load(checkpoint, map_location=ctx.device, weights_only=True)
            )
            overall = evaluate(model, test_loader, ctx.device)
            scenarios = {
                name: evaluate(model, loader, ctx.device)["average_nmse"]
                for name, loader in scenario_loaders.items()
            }
            rows.append(
                {
                    "model": spec["name"],
                    "tag": spec["tag"],
                    "seed": int(seed),
                    "parameters": count_parameters(model),
                    "checkpoint": str(checkpoint),
                    "average_nmse": overall["average_nmse"],
                    "average_mae": overall["average_mae"],
                    "links": {
                        link: {"nmse": metrics["nmse"], "mae": metrics["mae"]}
                        for link, metrics in overall["links"].items()
                    },
                    "scenarios": scenarios,
                }
            )
    return rows


def _mean_std(values: list[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std())


def analyze(rows: list[dict], config) -> dict:
    """汇总表、排名与配对检验。"""
    models = [SP_NAME] + list(BASELINES)
    by_model = {
        model: sorted([row for row in rows if row["model"] == model], key=lambda r: r["seed"])
        for model in models
    }
    seeds = [row["seed"] for row in by_model[SP_NAME]]
    for model in models:
        if [row["seed"] for row in by_model[model]] != seeds:
            raise ValueError(f"{model} 的种子与 SP-MLSWM 不一致，无法配对比较")

    summary: dict[str, dict] = {}
    for model in models:
        selected = by_model[model]
        mean, std = _mean_std([row["average_nmse"] for row in selected])
        mae_mean, mae_std = _mean_std([row["average_mae"] for row in selected])
        summary[model] = {
            "parameters": selected[0]["parameters"],
            "runs": len(selected),
            "mean_nmse": mean,
            "std_nmse": std,
            "mean_mae": mae_mean,
            "std_mae": mae_std,
            "links": {},
            "scenarios": {},
        }
        for link in config.links:
            link_mean, link_std = _mean_std(
                [row["links"][link]["nmse"] for row in selected]
            )
            link_mae, link_mae_std = _mean_std(
                [row["links"][link]["mae"] for row in selected]
            )
            summary[model]["links"][link] = {
                "mean_nmse": link_mean,
                "std_nmse": link_std,
                "mean_mae": link_mae,
                "std_mae": link_mae_std,
            }
        for scenario in config.scenarios:
            scenario_mean, scenario_std = _mean_std(
                [row["scenarios"][scenario] for row in selected]
            )
            summary[model]["scenarios"][scenario] = {
                "mean_nmse": scenario_mean,
                "std_nmse": scenario_std,
            }

    # 排名（1 = 最好）
    for link in config.links:
        order = sorted(models, key=lambda model: summary[model]["links"][link]["mean_nmse"])
        for rank, model in enumerate(order, 1):
            summary[model]["links"][link]["rank"] = rank
    overall_order = sorted(models, key=lambda model: summary[model]["mean_nmse"])
    for rank, model in enumerate(overall_order, 1):
        summary[model]["rank"] = rank
    for model in models:
        summary[model]["mean_link_rank"] = float(
            np.mean([summary[model]["links"][link]["rank"] for link in config.links])
        )

    comparisons: dict[str, dict] = {}
    sp_overall = np.asarray([row["average_nmse"] for row in by_model[SP_NAME]])
    for model in BASELINES:
        base_rows = by_model[model]
        base_overall = np.asarray([row["average_nmse"] for row in base_rows])
        base_mean = summary[model]["mean_nmse"]
        sp_mean = summary[SP_NAME]["mean_nmse"]
        comparisons[model] = {
            # (baseline − SP) / SP：负值表示基线更好（SP 更差），正值表示 SP 更好
            "relative_change": (base_mean - sp_mean) / sp_mean if sp_mean else None,
            "overall": paired_difference(sp_overall, base_overall),
            "links": {
                link: paired_difference(
                    np.asarray([row["links"][link]["nmse"] for row in by_model[SP_NAME]]),
                    np.asarray([row["links"][link]["nmse"] for row in base_rows]),
                )
                for link in config.links
            },
            "scenarios": {
                scenario: paired_difference(
                    np.asarray([row["scenarios"][scenario] for row in by_model[SP_NAME]]),
                    np.asarray([row["scenarios"][scenario] for row in base_rows]),
                )
                for scenario in config.scenarios
            },
        }

    return {
        "protocol": {
            "task": "SP-MLSWM vs 5 strong baselines",
            "split": "按场景分层、按 episode 切分 70/15/15（与主实验同一划分）",
            "split_seed": config.split_seed,
            "seeds": seeds,
            "epochs": config.epochs,
            "checkpoint_rule": "验证损失 + 0.25 × 最差链路损失",
            "statistics": (
                "配对 bootstrap 95% CI + 精确符号翻转检验"
                f"（n={len(seeds)} 时最小 p={2.0 / (2 ** len(seeds)):.4f}）"
            ),
            "scientific_warning": (
                "合成物理启发数据，非实测遥测；结论仅代表本数据分布与协议。"
            ),
        },
        "models": models,
        "seeds": seeds,
        "summary": summary,
        "comparisons": comparisons,
        "rows": rows,
    }


def _f(value: float | None, digits: int = 6) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}%"


def _ci(stat: dict) -> str:
    return f"[{_f(stat['ci_low'])}, {_f(stat['ci_high'])}]"


def build_markdown(payload: dict, config) -> str:
    models = payload["models"]
    summary = payload["summary"]
    comparisons = payload["comparisons"]
    links = config.links
    scenarios = config.scenarios
    sp = summary[SP_NAME]

    lines = [
        "# SP-MLSWM 与 5 个强基线的对比分析",
        "",
        "## 0. 协议",
        "",
        f"- 数据：{len(config.links)} 链路 × {len(config.scenarios)} 场景；"
        f"{config.section('data')['episodes_per_scenario']} episode/场景；"
        f"输入 {config.seq_len} 步 → 预测 {config.pred_len} 步。",
        f"- 划分：{payload['protocol']['split']}；split seed = {payload['protocol']['split_seed']}。",
        f"- 种子：{', '.join(str(seed) for seed in payload['seeds'])}；"
        f"训练轮数 {payload['protocol']['epochs']}；选模准则：{payload['protocol']['checkpoint_rule']}。",
        f"- 本报告固定配置：hidden = {config.section('model')['hidden_size']}、"
        f"{payload['protocol']['epochs']} 轮；容量与训练预算的消融见 `runs/optimization.md`。",
        f"- 统计：{payload['protocol']['statistics']}。",
        "",
        f"> ⚠️ {payload['protocol']['scientific_warning']}",
        "",
        "## 1. 总体测试 NMSE（越低越好）",
        "",
        "| 排名 | 模型 | 平均 NMSE | 标准差 | 平均 MAE | 链路平均名次 | 参数量 | 相对 SP-MLSWM（负=更好） |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for model in sorted(models, key=lambda name: summary[name]["rank"]):
        entry = summary[model]
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} |".format(
                entry["rank"],
                model,
                _f(entry["mean_nmse"]),
                _f(entry["std_nmse"]),
                _f(entry["mean_mae"]),
                _f(entry["mean_link_rank"], 2),
                entry["parameters"],
                "—" if model == SP_NAME else _pct(comparisons[model]["relative_change"]),
            )
        )
    lines += [
        "",
        "> MAE 使用目标原始量纲（容量 0–10、时延 0–300 ms、质量/中断 0–1），"
        "数值主要反映时延维度；跨模型比较有效，但不要与 NMSE 混读。",
        "",
    ]

    lines += [
        "## 2. 逐链路 NMSE（括号内为名次）",
        "",
        "| 模型 | " + " | ".join(links) + " |",
        "|---" * (len(links) + 1) + "|",
    ]
    for model in models:
        cells = [
            f"{_f(summary[model]['links'][link]['mean_nmse'])} ({summary[model]['links'][link]['rank']})"
            for link in links
        ]
        lines.append("| " + model + " | " + " | ".join(cells) + " |")
    lines += [""]

    lines += [
        "### 2.1 各链路最佳模型与 SP 的差距",
        "",
        "| 链路 | SP-MLSWM | 最佳模型 | 最佳 NMSE | SP 相对最佳 |",
        "|---|---|---|---|---|",
    ]
    for link in links:
        best = min(models, key=lambda model: summary[model]["links"][link]["mean_nmse"])
        sp_value = summary[SP_NAME]["links"][link]["mean_nmse"]
        best_value = summary[best]["links"][link]["mean_nmse"]
        gap = (sp_value - best_value) / best_value if best_value else None
        lines.append(
            f"| {link} | {_f(sp_value)} | {best} | {_f(best_value)} | {_pct(gap)} |"
        )
    lines += [""]

    lines += [
        "### 2.2 逐链路 MAE（跨种子均值）",
        "",
        "| 模型 | " + " | ".join(links) + " |",
        "|---" * (len(links) + 1) + "|",
    ]
    for model in models:
        lines.append(
            "| "
            + model
            + " | "
            + " | ".join(
                _f(summary[model]["links"][link]["mean_mae"]) for link in links
            )
            + " |"
        )
    lines += [
        "",
        "> 单位同目标原始量纲（时延 ms 占主导）。",
        "",
    ]

    lines += [
        "## 3. 逐场景 NMSE（6 个场景的测试子集）",
        "",
        "| 模型 | " + " | ".join(scenarios) + " |",
        "|---" * (len(scenarios) + 1) + "|",
    ]
    for model in models:
        lines.append(
            "| "
            + model
            + " | "
            + " | ".join(
                _f(summary[model]["scenarios"][scenario]["mean_nmse"]) for scenario in scenarios
            )
            + " |"
        )
    lines += [""]

    lines += [
        "### 3.1 各场景最佳模型",
        "",
        "| 场景 | SP-MLSWM | 最佳模型 | 最佳 NMSE | SP 相对最佳 |",
        "|---|---|---|---|---|",
    ]
    for scenario in scenarios:
        best = min(
            models, key=lambda model: summary[model]["scenarios"][scenario]["mean_nmse"]
        )
        sp_value = summary[SP_NAME]["scenarios"][scenario]["mean_nmse"]
        best_value = summary[best]["scenarios"][scenario]["mean_nmse"]
        gap = (sp_value - best_value) / best_value if best_value else None
        lines.append(
            f"| {scenario} | {_f(sp_value)} | {best} | {_f(best_value)} | {_pct(gap)} |"
        )
    lines += [""]

    lines += [
        "## 4. 与 SP-MLSWM 的配对检验（差值 = SP − 基线，负值表示 SP 更好）",
        "",
        "| 基线 | 平均差 | 95% bootstrap CI | 符号翻转 p | SP 胜/负种子 | SP 更优链路 |",
        "|---|---|---|---|---|---|",
    ]
    for model in BASELINES:
        stats = comparisons[model]["overall"]
        better_links = sum(
            1 for link in links if comparisons[model]["links"][link]["mean_diff"] < 0
        )
        lines.append(
            "| {} | {} | {} | {} | {}/{} | {}/{} |".format(
                model,
                _f(stats["mean_diff"]),
                _ci(stats),
                _f(stats["p_value"], 4),
                stats["wins"],
                stats["losses"],
                better_links,
                len(links),
            )
        )
    lines += [
        "",
        f"> n = {len(payload['seeds'])} 个配对种子时，双侧精确符号翻转检验的最小可达 "
        f"p = {2.0 / (2 ** len(payload['seeds'])):.4f}；"
        "因此 p 等于该值表示\"全部种子方向一致\"，应结合 CI 与逐链路结果解读。",
        "",
    ]

    # ---------------- 自动判定 ----------------
    beaten_by_sp = [model for model in BASELINES if comparisons[model]["relative_change"] > 0]
    lost_to = [model for model in BASELINES if comparisons[model]["relative_change"] <= 0]
    best_baseline = min(BASELINES, key=lambda model: summary[model]["mean_nmse"])
    link_wins = {
        link: sum(
            1
            for model in BASELINES
            if summary[SP_NAME]["links"][link]["mean_nmse"]
            < summary[model]["links"][link]["mean_nmse"]
        )
        for link in links
    }
    lines += ["## 5. 自动判定", ""]
    lines.append(
        f"- SP-MLSWM 平均 NMSE {_f(sp['mean_nmse'])}，总体排名 "
        f"{sp['rank']}/{len(models)}。"
    )
    lines.append(
        f"- SP 优于 {len(beaten_by_sp)} 个基线"
        f"（{', '.join(beaten_by_sp) if beaten_by_sp else '无'}），"
        f"未优于 {len(lost_to)} 个（{', '.join(lost_to) if lost_to else '无'}）。"
    )
    lines.append(
        f"- 最强的基线是 {best_baseline}（{_f(summary[best_baseline]['mean_nmse'])}，"
        f"相对 SP {_pct(comparisons[best_baseline]['relative_change'])}）。"
    )
    lines.append(
        "- 逐链路 SP 胜过基线的数量："
        + "，".join(f"{link} {count}/5" for link, count in link_wins.items())
        + "。"
    )
    scenario_best = [
        scenario
        for scenario in scenarios
        if min(
            models, key=lambda model: summary[model]["scenarios"][scenario]["mean_nmse"]
        )
        == SP_NAME
    ]
    lines.append(
        f"- 逐场景 SP 取得最佳的场数：{len(scenario_best)}/{len(scenarios)}"
        f"（{', '.join(scenario_best) if scenario_best else '无'}）。"
    )
    lines.append(
        f"- 参数量：SP-MLSWM {sp['parameters']}；"
        + "，".join(f"{model} {summary[model]['parameters']}" for model in BASELINES)
        + "。"
    )
    lines.append(
        "- 解读提示：若 SP 的总体均值不占优但个别链路（如 fiber/microwave）明显更好，"
        "说明共享—私有结构收益集中在低噪声链路，而 LSTM/GRU 这类强时序基线在"
        "卫星/MESH 等高时延链路上更占优；这正是原实验说明里\"未超过强基线\"的结论来源。"
    )
    lines += [""]

    # ---------------- 解读与限制 ----------------
    scenario_best_values = {
        scenario: min(
            summary[model]["scenarios"][scenario]["mean_nmse"] for model in models
        )
        for scenario in scenarios
    }
    scenario_gaps = {
        scenario: summary[SP_NAME]["scenarios"][scenario]["mean_nmse"]
        / scenario_best_values[scenario]
        for scenario in scenarios
    }
    lost_scenarios = [scenario for scenario in scenarios if scenario_gaps[scenario] > 1.0]
    gap_values = [scenario_gaps[scenario] for scenario in lost_scenarios]
    link_best_values = {
        link: min(summary[model]["links"][link]["mean_nmse"] for model in models)
        for link in links
    }
    link_gaps = {
        link: summary[SP_NAME]["links"][link]["mean_nmse"] / link_best_values[link]
        for link in links
    }

    lines += ["## 6. 解读与限制", "", "### 6.1 可确认的事实", ""]
    lines.append(
        f"- 总体：LSTM（{_f(summary['LSTM']['mean_nmse'])}）与 GRU"
        f"（{_f(summary['GRU']['mean_nmse'])}）明显优于 SP-MLSWM"
        f"（{_f(sp['mean_nmse'])}），5/5 个种子同向且 CI 远离 0。"
    )
    leading_links = [
        link for link in links if summary[SP_NAME]["links"][link]["rank"] == 1
    ]
    worst_link = max(links, key=lambda link: link_gaps[link])
    lines.append(
        "- 逐链路：SP 在 "
        + ("、".join(leading_links) if leading_links else "无链路")
        + " 领先"
        + ("（对 5 个基线全胜）" if leading_links else "")
        + "，其余链路落后；"
        f"最差的是 {worst_link}（是最佳模型的 {link_gaps[worst_link]:.1f} 倍）。"
    )
    if lost_scenarios:
        scenario_note = (
            f"在 {len(lost_scenarios)} 个退化场景中是最佳模型的 "
            f"{min(gap_values):.1f}–{max(gap_values):.1f} 倍 NMSE。"
        )
    else:
        scenario_note = "在所有场景都取得最佳。"
    lines.append(
        f"- 逐场景：SP 在 {', '.join(s for s in scenarios if s not in lost_scenarios) or '无'}"
        f" 取得最佳；{scenario_note}"
    )
    lines.append(
        "- 与 PatchTST / CrossLink-GAT / SCA+LinkEmbed 的总体差异在 5 个种子下不显著"
        f"（p = {_f(comparisons['PatchTST']['overall']['p_value'], 2)} / "
        f"{_f(comparisons['CrossLink-GAT']['overall']['p_value'], 2)} / "
        f"{_f(comparisons['SCA+LinkEmbed']['overall']['p_value'], 2)}），"
        "即 SP 与这三者处于同一水平，但都远落后于 LSTM/GRU。"
    )
    lines += ["", "### 6.2 可能原因（假设，需进一步消融验证）", ""]
    lines.append(
        "- **时序表达能力**：SP 的共享编码器把 12 步压成 mean-pooled token，"
        "LSTM/GRU 保留整段序列。satellite（145 dB 路径损耗、82 ms 级时延）与 mesh 的"
        "动态更强，均值池化会丢失这些信息。"
    )
    lines.append(
        "- **共享解码器的尺度冲突**：卫星容量/时延的目标量级远大于其它链路，"
        "共享基座解码器被多数链路主导，私有残差（门控初值 −2、缩放 0.15）容量不足以校正。"
    )
    lines.append(
        "- **公共退化主导共享分支**：在 sandstorm/blockage/thermal/uav 等公共严重度高的场景，"
        "SP 的共享分支主要编码公共分量，而目标更依赖逐链路的私有动态；"
        "LSTM/GRU 的逐链路独立参数在这一点上更灵活。"
    )
    lines += ["", "### 6.3 限制", ""]
    lines.append(
        "- 数据是物理启发仿真而非实测；结论只对本数据分布与生成参数成立。"
    )
    lines.append(
        f"- 只有 {len(payload['seeds'])} 个配对种子，双侧符号翻转检验的最小 p 为 "
        f"{2.0 / (2 ** len(payload['seeds'])):.4f}，因此\"显著\"只能表述为方向一致性。"
    )
    lines.append(
        "- 单一划分（split seed 2049），未做多种子划分重复；总体 NMSE 被最差链路主导"
        f"（{worst_link}：SP {_f(sp['links'][worst_link]['mean_nmse'])}，其余链路 ≤ "
        f"{_f(max(sp['links'][link]['mean_nmse'] for link in links if link != worst_link))}），"
        "等权平均会放大该链路的影响。"
    )
    lines += ["", "### 6.4 建议", ""]
    lines.append(
        "- 若目标是\"超过强基线\"：把共享编码器换成强时序结构（仓库已有 `bigru_physics`，"
        "或 transformer），并做逐链路输出标准化，再与 LSTM/GRU 比。"
    )
    lines.append(
        "- 若目标是论证共享—私有结构：应报告逐链路结果与 RQ2 消融，"
        "而不是只看总体均值（SP 在 fiber/microwave 上的优势是结构性的）。"
    )
    lines.append(
        "- 下一步消融：① 仅替换编码器（SP+Spectral vs SP+BiGRU vs LSTM）；"
        "② 逐链路输出标准化；③ satellite 单链路诊断（容量/时延目标的尺度与私有残差容量）。"
    )
    lines += [""]
    return "\n".join(lines) + "\n"


def _write_csv(config, payload: dict) -> None:
    """两份规整 CSV：逐次运行明细 + 模型级汇总。"""
    links = config.links
    scenarios = config.scenarios
    with config.path("comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["model", "seed", "average_nmse", "average_mae"]
            + [f"{link}_nmse" for link in links]
            + [f"{link}_mae" for link in links]
            + scenarios
        )
        for row in payload["rows"]:
            writer.writerow(
                [row["model"], row["seed"], row["average_nmse"], row["average_mae"]]
                + [row["links"][link]["nmse"] for link in links]
                + [row["links"][link]["mae"] for link in links]
                + [row["scenarios"][scenario] for scenario in scenarios]
            )
    with config.path("comparison_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["rank", "model", "mean_nmse", "std_nmse", "mean_link_rank", "parameters"]
        )
        for model in sorted(payload["models"], key=lambda name: payload["summary"][name]["rank"]):
            entry = payload["summary"][model]
            writer.writerow(
                [
                    entry["rank"],
                    model,
                    entry["mean_nmse"],
                    entry["std_nmse"],
                    entry["mean_link_rank"],
                    entry["parameters"],
                ]
            )


def _figures(config, payload: dict) -> list[str]:
    """生成 3 张对比图；matplotlib 不可用或字体缺失时安静跳过。"""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # pragma: no cover - 可选依赖
        return []

    models = payload["models"]
    summary = payload["summary"]
    comparisons = payload["comparisons"]
    links = config.links
    colors = [plt.cm.tab10(index) for index in range(len(models))]
    colors[0] = (0.85, 0.28, 0.0, 1.0)  # SP-MLSWM 固定橙色
    saved: list[str] = []

    fig, axis = plt.subplots(figsize=(8.5, 4.2))
    values = [summary[model]["mean_nmse"] for model in models]
    errors = [summary[model]["std_nmse"] for model in models]
    axis.bar(models, values, yerr=errors, color=colors, capsize=4)
    axis.set_ylabel("NMSE (test, mean ± std over seeds)")
    axis.set_title("SP-MLSWM vs strong baselines")
    axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    path = config.path("fig_overall_nmse.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(str(path))

    width = 0.8 / len(models)
    positions = np.arange(len(links))
    fig, axis = plt.subplots(figsize=(10, 4.6))
    for index, model in enumerate(models):
        axis.bar(
            positions + index * width - 0.4 + width / 2,
            [summary[model]["links"][link]["mean_nmse"] for link in links],
            width,
            label=model,
            color=colors[index],
        )
    axis.set_xticks(positions)
    axis.set_xticklabels(links)
    axis.set_yscale("log")
    axis.set_ylabel("NMSE (log scale, mean over seeds)")
    axis.set_title("Per-link NMSE comparison")
    axis.legend(fontsize=8, ncol=3)
    fig.tight_layout()
    path = config.path("fig_per_link_nmse.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(str(path))

    fig, axis = plt.subplots(figsize=(9, 4.2))
    for index, model in enumerate(BASELINES):
        differences = comparisons[model]["overall"]["differences"]
        axis.scatter(
            [index] * len(differences),
            differences,
            color="#4c78a8",
            alpha=0.85,
            zorder=3,
        )
        axis.hlines(
            comparisons[model]["overall"]["mean_diff"],
            index - 0.25,
            index + 0.25,
            color="#d94801",
            zorder=4,
        )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_xticks(range(len(BASELINES)))
    axis.set_xticklabels(BASELINES, rotation=20)
    axis.set_ylabel("SP-MLSWM − baseline NMSE (negative = SP better)")
    axis.set_title("Paired differences per seed")
    fig.tight_layout()
    path = config.path("fig_paired_difference.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    saved.append(str(path))
    return saved


def run(config, ctx: Context | None = None) -> dict:
    """训练（若缺）→ 评估 → 统计 → 写 JSON/CSV/Markdown/图。"""
    ctx = ctx or prepare(config)
    specs = _specs(config)
    trained = _ensure_checkpoints(config, ctx, specs)
    rows = _measure(config, ctx, specs)
    payload = analyze(rows, config)
    payload["newly_trained"] = len(trained)

    write_json(ctx.config.path("comparison.json"), payload)
    _write_csv(ctx.config, payload)
    ctx.config.path("comparison.md").write_text(
        build_markdown(payload, config), encoding="utf-8"
    )
    figures = _figures(ctx.config, payload)

    print()
    print(f"{'模型':<16}{'平均 NMSE':>12}{'标准差':>10}{'参数量':>10}{'排名':>4}")
    for model in payload["models"]:
        entry = payload["summary"][model]
        print(
            f"{model:<16}{_f(entry['mean_nmse']):>12}{_f(entry['std_nmse']):>10}"
            f"{entry['parameters']:>10}{entry['rank']:>4}"
        )
    print()
    for model in BASELINES:
        stats = payload["comparisons"][model]["overall"]
        print(
            f"{model:<16} delta={_f(stats['mean_diff'])} "
            f"CI={_ci(stats)} p={_f(stats['p_value'], 4)} "
            f"wins={stats['wins']}/losses={stats['losses']}"
        )
    print()
    print(f"训练了 {len(trained)} 个缺失 checkpoint；图 {len(figures)} 张。")
    return payload

"""汇总层：由主实验派生 RQ1/RQ2，组装 final summary，并生成 report.md。

原包把这段逻辑写在 ``sp_mlswm_final_validation.run_all``（``_rq1_rq2`` + ``_report``）
里，且只能在全流水线跑完后得到。现在拆成纯函数，可反复从已有 JSON 重建报告。
"""

from __future__ import annotations

import csv

from .config import Config
from .runtime import write_json

MAIN_VARIANTS = ("sp_gated", "shared_decoder", "independent")
RQ5_SETTINGS = ("zero_shot", "data_only", "private_physics")


def _f(value: float | None, digits: int = 6) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}%"


def derive_rq1_rq2(main_summary: dict) -> tuple[dict, dict]:
    """RQ1（vs 单链路独立）与 RQ2（共享编码器 / 私有残差必要性）逐链路对照。"""
    sp = main_summary.get("sp_gated", {})
    independent = main_summary.get("independent", {})
    shared = main_summary.get("shared_decoder", {})
    links = list(sp.get("links", {}))
    rq1_links: dict = {}
    rq2_links: dict = {}
    for link in links:
        sp_value = sp["links"][link]["mean_nmse"]
        independent_value = independent["links"][link]["mean_nmse"]
        shared_value = shared["links"][link]["mean_nmse"]
        rq1_links[link] = {
            "sp": sp_value,
            "independent": independent_value,
            "sp_better": sp_value < independent_value,
            "relative_change": (sp_value - independent_value) / independent_value,
        }
        rq2_links[link] = {
            "sp": sp_value,
            "without_shared_encoder": independent_value,
            "without_private_residual": shared_value,
            "sp_beats_both": sp_value < min(independent_value, shared_value),
        }
    rq1 = {
        "average_sp": sp.get("mean_nmse"),
        "average_independent": independent.get("mean_nmse"),
        "average_sp_better": (
            None
            if sp.get("mean_nmse") is None or independent.get("mean_nmse") is None
            else sp["mean_nmse"] < independent["mean_nmse"]
        ),
        "links_sp_better": sum(row["sp_better"] for row in rq1_links.values()),
        "links": rq1_links,
    }
    rq2 = {
        "average_sp": sp.get("mean_nmse"),
        "average_without_shared": independent.get("mean_nmse"),
        "average_without_private": shared.get("mean_nmse"),
        "average_sp_beats_both": (
            None
            if None in (sp.get("mean_nmse"), independent.get("mean_nmse"), shared.get("mean_nmse"))
            else sp["mean_nmse"] < min(independent["mean_nmse"], shared["mean_nmse"])
        ),
        "links_sp_beats_both": sum(row["sp_beats_both"] for row in rq2_links.values()),
        "links": rq2_links,
    }
    return rq1, rq2


def assemble(config: Config, results: dict) -> dict:
    """把各阶段结果拼成唯一 ``summary.json``（含 RQ1/RQ2 派生结论）。"""
    main_result = results["main"]
    rq1, rq2 = derive_rq1_rq2(main_result["summary"])
    rq6 = results["rq6"]
    return {
        "status": "simulation_experiment_complete",
        "scientific_warning": (
            "全部结果基于物理启发仿真数据，不是实测遥测；只能作为方法论与流程证据，"
            "不能作为现网性能结论。"
        ),
        "protocol": {
            "split": "按场景分层、按 episode 切分 70/15/15，归一化统计量只用训练集",
            "split_seed": config.split_seed,
            "seeds": config.seeds,
            "links": config.links,
            "scenarios": config.scenarios,
            "pred_len": config.pred_len,
            "seq_len": config.seq_len,
            "best_checkpoint": "验证损失 + 0.25 × 最差链路损失",
        },
        "data": main_result["data"],
        "main": main_result["summary"],
        "rq1": rq1,
        "rq2": rq2,
        "rq3": results["rq3"]["summary"],
        "rq4": results["rq4"]["summary"],
        "rq5": results["rq5"]["summary"],
        "rq6": {
            "chance_link": rq6.get("chance_link"),
            "chance_scenario": rq6.get("chance_scenario"),
            "summary": rq6["summary"],
        },
        "strong_baselines": results["baselines"]["summary"],
        "bigru": results["bigru"]["summary"],
        "ensemble": results["ensemble"]["summary"],
    }


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    lines.extend("| " + " | ".join(row) + " |" for row in rows)
    return lines


def build_markdown(payload: dict, config: Config) -> str:
    """生成人类可读的 report.md（主表 + RQ1–RQ6 + 自动判定）。"""
    links = config.links
    lines: list[str] = ["# SP-MLSWM 实验汇总（RQ1–RQ6）", ""]

    data = payload["data"]
    lines += [
        "## 0. 数据与协议",
        "",
        f"- 链路：{', '.join(links)}；场景：{', '.join(config.scenarios)}。",
        f"- episode：{data['episodes']}；输入 {data['seq_len']} 步 → 预测 {data['pred_len']} 步。",
        f"- 划分（episode 级）：train / validation / test = "
        f"{data['train']} / {data['validation']} / {data['test']}，split seed = {data['split_seed']}。",
        f"- 随机种子：{', '.join(str(seed) for seed in config.seeds)}；"
        f"checkpoint 选择：{payload['protocol']['best_checkpoint']}。",
        "",
        f"> ⚠️ {payload['scientific_warning']}",
        "",
        "## 1. 主结果（NMSE，越低越好）",
        "",
    ]

    header = ["模型", "平均 NMSE", "标准差"] + links
    rows = []
    for variant, label in (
        ("sp_gated", "SP-MLSWM（共享+门控图+私有残差）"),
        ("shared_decoder", "无私有残差（shared_decoder）"),
        ("independent", "单链路独立（independent）"),
    ):
        summary = payload["main"].get(variant, {})
        rows.append(
            [label, _f(summary.get("mean_nmse")), _f(summary.get("std_nmse"))]
            + [_f(summary.get("links", {}).get(link, {}).get("mean_nmse")) for link in links]
        )
    bigru = payload["bigru"]
    rows.append(
        ["BiGRU+SCA", _f(bigru.get("mean_nmse")), _f(bigru.get("std_nmse"))]
        + [_f(bigru.get("links", {}).get(link, {}).get("mean_nmse")) for link in links]
    )
    ensemble = payload["ensemble"]
    rows.append(
        ["验证集门控集成", _f(ensemble.get("mean_nmse")), _f(ensemble.get("std_nmse"))]
        + [_f(ensemble.get("links", {}).get(link)) for link in links]
    )
    lines += _table(header, rows)
    lines += [""]

    baseline_rows = []
    for name, summary in payload["strong_baselines"].items():
        baseline_rows.append(
            [
                name,
                _f(summary.get("mean_nmse")),
                _f(summary.get("std_nmse")),
                str(summary.get("parameters", "n/a")),
            ]
        )
    lines += ["### 强基线", ""]
    lines += _table(["基线", "平均 NMSE", "标准差", "参数量"], baseline_rows)
    lines += [""]

    # ---------------- RQ1 / RQ2 ----------------
    rq1 = payload["rq1"]
    lines += [
        "## 2. RQ1：相对单链路独立是否更优",
        "",
        f"- SP-MLSWM 平均 NMSE：{_f(rq1['average_sp'])}；单链路独立：{_f(rq1['average_independent'])}。",
        f"- 逐链路胜出：{rq1['links_sp_better']}/{len(links)}。",
        "",
    ]
    lines += _table(
        ["链路", "SP-MLSWM", "independent", "相对变化"],
        [
            [
                link,
                _f(row["sp"]),
                _f(row["independent"]),
                _pct(row["relative_change"]),
            ]
            for link, row in rq1["links"].items()
        ],
    )
    lines += [""]

    rq2 = payload["rq2"]
    lines += [
        "## 3. RQ2：共享编码器与私有残差的必要性",
        "",
        f"- SP-MLSWM：{_f(rq2['average_sp'])}；去掉共享编码器：{_f(rq2['average_without_shared'])}；"
        f"去掉私有残差：{_f(rq2['average_without_private'])}。",
        f"- 同时优于两个消融的链路数：{rq2['links_sp_beats_both']}/{len(links)}。",
        "",
    ]
    lines += _table(
        ["链路", "SP-MLSWM", "无共享编码器", "无私有残差", "同时更优"],
        [
            [
                link,
                _f(row["sp"]),
                _f(row["without_shared_encoder"]),
                _f(row["without_private_residual"]),
                "是" if row["sp_beats_both"] else "否",
            ]
            for link, row in rq2["links"].items()
        ],
    )
    lines += [""]

    # ---------------- RQ3 ----------------
    rq3 = payload["rq3"]
    graph = rq3.get("graph", {})
    no_graph = rq3.get("no_graph", {})
    lines += [
        "## 4. RQ3：门控图 vs 无图（耦合场景与风险级联）",
        "",
        f"- 全场景 NMSE：graph {_f(graph.get('mean_nmse'))} / no_graph {_f(no_graph.get('mean_nmse'))}。",
        f"- 耦合场景 NMSE：graph {_f(graph.get('coupled_nmse'))} / no_graph {_f(no_graph.get('coupled_nmse'))}。",
        f"- 级联 AUROC：graph {_f(graph.get('cascade_auroc'), 4)} / no_graph {_f(no_graph.get('cascade_auroc'), 4)}；"
        f"F1：{_f(graph.get('cascade_f1'), 4)} / {_f(no_graph.get('cascade_f1'), 4)}。",
        f"- 跨链路风险相关：graph {_f(graph.get('risk_correlation'), 4)} / "
        f"no_graph {_f(no_graph.get('risk_correlation'), 4)}。",
        "- 若测试集只有单一中断类别，AUROC/F1 记为 n/a（不可识别，而不是 0）。",
        "",
    ]

    # ---------------- RQ4 ----------------
    rq4 = payload["rq4"]
    p2a = rq4.get("P2a_data_only", {})
    p2 = rq4.get("P2_private_physics", {})
    lines += [
        "## 5. RQ4：私有物理约束（跨场景 / 低 SNR / 少样本）",
        "",
        f"- 跨场景 NMSE：P2a {_f(p2a.get('cross_nmse'))} / P2 {_f(p2.get('cross_nmse'))}。",
        f"- 少样本微调后 NMSE：P2a {_f(p2a.get('few_shot_nmse'))} / P2 {_f(p2.get('few_shot_nmse'))}。",
        "",
    ]
    noise_keys = list(p2a.get("noise_nmse", {}))
    if noise_keys:
        lines += _table(
            ["设置", "IID"] + [f"{key} dB" for key in noise_keys],
            [
                ["P2a（仅数据）", _f(p2a.get("iid_nmse"))]
                + [_f(p2a.get("noise_nmse", {}).get(key)) for key in noise_keys],
                ["P2（+物理）", _f(p2.get("iid_nmse"))]
                + [_f(p2.get("noise_nmse", {}).get(key)) for key in noise_keys],
            ],
        )
        lines += [""]
    lines += [
        "- 物理残差（跨场景平均）："
        + ", ".join(
            f"{link} {_f(p2.get('cross_physical_residual', {}).get(link), 5)}"
            for link in links
        )
        + "。",
        "",
    ]

    # ---------------- RQ5 ----------------
    rq5 = payload["rq5"]
    lines += [
        "## 6. RQ5：五折留一链路（未见链路迁移）",
        "",
    ]
    rows = []
    for link in links:
        entry = rq5.get(link, {})
        rows.append(
            [link]
            + [_f(entry.get(setting, {}).get("nmse")) for setting in RQ5_SETTINGS]
            + [_f(entry.get("private_physics", {}).get("physical_residual"), 5)]
        )
    lines += _table(["留出链路", "zero-shot", "data-only", "private+physics", "物理残差"], rows)
    transferred = sum(
        rq5.get(link, {}).get("private_physics", {}).get("nmse") is not None
        and rq5.get(link, {}).get("zero_shot", {}).get("nmse") is not None
        and rq5[link]["private_physics"]["nmse"] < rq5[link]["zero_shot"]["nmse"]
        for link in links
    )
    lines += [
        "",
        f"- 目标链路微调后优于零样本的链路数：{transferred}/{len(links)}。",
        "- 目标链路的物理约束与可见链路共用同一个残差函数与权重，只切换链路索引。",
        "",
    ]

    # ---------------- RQ6 ----------------
    rq6 = payload["rq6"]
    summary6 = rq6.get("summary", {})
    lines += [
        "## 7. RQ6：共享 / 私有表征解耦诊断（线性探针）",
        "",
        f"- 链路随机水平：{_f(rq6.get('chance_link'), 3)}；场景随机水平：{_f(rq6.get('chance_scenario'), 3)}。",
        "",
    ]
    lines += _table(
        ["表征", "链路探针", "场景探针"],
        [
            [
                "共享",
                _f(summary6.get("shared_link", {}).get("mean"), 4),
                _f(summary6.get("shared_scenario", {}).get("mean"), 4),
            ],
            [
                "私有",
                _f(summary6.get("private_link", {}).get("mean"), 4),
                _f(summary6.get("private_scenario", {}).get("mean"), 4),
            ],
        ],
    )
    lines += [
        "",
        "- 探针值高于随机水平说明该表征可线性解码对应身份；"
        "共享表征的链路探针若也接近 1.0，说明共享支路仍携带链路特异信息，"
        "解耦强弱应以 RQ2 的消融对照为准（本合成数据下这是已知现象）。",
        "",
    ]

    # ---------------- 自动判定 ----------------
    verdicts = []
    if rq1.get("average_sp") is not None and rq1.get("average_independent") is not None:
        verdicts.append(
            f"RQ1：SP-MLSWM {'优于' if rq1['average_sp'] < rq1['average_independent'] else '劣于'}"
            f"单链路独立（{_pct((rq1['average_sp'] - rq1['average_independent']) / rq1['average_independent'])}）。"
        )
    if rq2.get("average_sp_beats_both") is not None:
        verdicts.append(
            f"RQ2：SP-MLSWM {'同时优于' if rq2['average_sp_beats_both'] else '未同时优于'}"
            "两个消融变体。"
        )
    if graph.get("coupled_nmse") is not None and no_graph.get("coupled_nmse") is not None:
        gain = (graph["coupled_nmse"] - no_graph["coupled_nmse"]) / no_graph["coupled_nmse"]
        verdicts.append(f"RQ3：耦合场景下图相对无图的 NMSE 变化 {_pct(gain)}。")
    if p2.get("cross_nmse") is not None and p2a.get("cross_nmse") is not None:
        gain = (p2["cross_nmse"] - p2a["cross_nmse"]) / p2a["cross_nmse"]
        verdicts.append(f"RQ4：物理约束使跨场景 NMSE 变化 {_pct(gain)}。")
    verdicts.append(f"RQ5：{transferred}/{len(links)} 条未见链路在目标数据微调后优于零样本。")
    if summary6.get("shared_link", {}).get("mean") is not None:
        chance = rq6.get("chance_link") or 0.2
        shared_link = summary6["shared_link"]["mean"]
        leakage = "存在链路信息泄露" if shared_link > chance + 0.15 else "接近随机"
        verdicts.append(
            f"RQ6：共享表征链路探针 {_f(shared_link, 3)}（随机 {_f(chance, 3)}，{leakage}），"
            f"私有表征 {_f(summary6.get('private_link', {}).get('mean'), 3)}。"
        )
    lines += ["## 8. 自动判定（由数据直接生成，非人工结论）", ""]
    lines += [f"- {verdict}" for verdict in verdicts]
    lines += [""]
    return "\n".join(lines) + "\n"


def _write_summary_csv(config: Config, payload: dict) -> None:
    """主结果速查表（原 gated 包的 summary.csv，扩充到基线与集成）。"""
    rows: list[list[str]] = []
    for variant in MAIN_VARIANTS:
        summary = payload["main"].get(variant, {})
        rows.append([variant, _f(summary.get("mean_nmse")), _f(summary.get("std_nmse"))])
    rows.append(["bigru", _f(payload["bigru"].get("mean_nmse")), _f(payload["bigru"].get("std_nmse"))])
    rows.append(
        ["ensemble", _f(payload["ensemble"].get("mean_nmse")), _f(payload["ensemble"].get("std_nmse"))]
    )
    for name, summary in payload["strong_baselines"].items():
        rows.append([name, _f(summary.get("mean_nmse")), _f(summary.get("std_nmse"))])
    with config.path("summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "mean_nmse", "std_nmse"])
        writer.writerows(rows)


def write_report(config: Config, results: dict) -> dict:
    """组装 summary.json + summary.csv 并写出 report.md，返回 summary 内容。"""
    payload = assemble(config, results)
    write_json(config.path("summary.json"), payload)
    _write_summary_csv(config, payload)
    config.path("report.md").write_text(build_markdown(payload, config), encoding="utf-8")
    return payload

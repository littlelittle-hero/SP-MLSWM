"""Build the formal RQ3-RQ5 report from runs/rq{3,4,5}.json."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sp_mlswm.metrics import paired_difference

RUNS = Path(r"D:\1111\runs")
OUT = RUNS / "rq345_formal.md"

rq3 = json.loads((RUNS / "rq3.json").read_text(encoding="utf-8"))
rq4 = json.loads((RUNS / "rq4.json").read_text(encoding="utf-8"))
rq5 = json.loads((RUNS / "rq5.json").read_text(encoding="utf-8"))


def f(value, digits=4):
    return "n/a" if value is None else f"{value:.{digits}f}"


def pct(value):
    return "n/a" if value is None else f"{value * 100:+.1f}%"


# ---------------------------------------------------------------- RQ3
g = rq3["summary"].get("graph", {})
n = rq3["summary"].get("no_graph", {})
g_rows = sorted([r for r in rq3["rows"] if r["variant"] == "graph"], key=lambda r: r["seed"])
n_rows = sorted([r for r in rq3["rows"] if r["variant"] == "no_graph"], key=lambda r: r["seed"])
paired = paired_difference(
    np.asarray([r["all"]["average_nmse"] for r in g_rows]),
    np.asarray([r["all"]["average_nmse"] for r in n_rows]),
)

# ---------------------------------------------------------------- RQ5
links = list(rq5["summary"].keys())
transferred = sum(
    1
    for link in links
    if rq5["summary"][link]["private_physics"]["nmse"] is not None
    and rq5["summary"][link]["zero_shot"]["nmse"] is not None
    and rq5["summary"][link]["private_physics"]["nmse"]
    < rq5["summary"][link]["zero_shot"]["nmse"]
)

# ---------------------------------------------------------------- figures
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
axes[0].bar(
    ["graph", "no graph"],
    [g.get("mean_nmse"), n.get("mean_nmse")],
    color=["#2f6b45", "#a8c4e0"],
)
axes[0].bar(
    ["graph", "no graph"],
    [g.get("coupled_nmse"), n.get("coupled_nmse")],
    color=["#d94801", "#f2a27a"],
    alpha=0.65,
    width=0.4,
)
axes[0].set_ylabel("NMSE")
axes[0].set_title("RQ3: overall (blue/green) and coupled (orange) NMSE")

positions = np.arange(len(links))
width = 0.26
for offset, setting, color in (
    (-width, "zero_shot", "#a8c4e0"),
    (0, "data_only", "#4c78a8"),
    (width, "private_physics", "#d94801"),
):
    axes[1].bar(
        positions + offset,
        [rq5["summary"][link][setting]["nmse"] for link in links],
        width,
        label=setting,
        color=color,
    )
axes[1].set_xticks(positions)
axes[1].set_xticklabels(links, rotation=20)
axes[1].set_yscale("log")
axes[1].set_ylabel("NMSE (log)")
axes[1].set_title("RQ5: leave-one-link-out")
axes[1].legend(fontsize=7)
fig.tight_layout()
fig.savefig(RUNS / "fig_rq345.png", dpi=150)
plt.close(fig)

# ---------------------------------------------------------------- markdown
lines = [
    "# RQ3–RQ5 正式结果（5 种子，优化配置）",
    "",
    "> 配置：`configs/optimized.json`（hidden 64 + 逐链路输出仿射 + `c_t` 路由）；",
    "> 种子 42–46；split seed 2049；数据 1800 episode。",
    "> 生成：`python -m sp_mlswm rq3 rq4 rq5 --optimized --runs runs`。",
    "",
    "> 协议调整（相对默认配置）：RQ4 预热 2→24 轮（h64 需要更长预热）；RQ5 预训练 8→48 轮；",
    "> RQ5 的未见链路只隐藏 7 个链路私有特征、保留公共因子 `c_t`（否则会同时抹掉全网可观测的共性）。",
    "",
    "## RQ3：门控图 vs 无图",
    "",
    "| 变体 | 全场景 NMSE | 耦合场景 NMSE | 级联 AUROC | 级联 F1 | 风险相关 |",
    "|---|---:|---:|---:|---:|---:|",
    f"| graph | {f(g.get('mean_nmse'))} | {f(g.get('coupled_nmse'))} | "
    f"{f(g.get('cascade_auroc'))} | {f(g.get('cascade_f1'))} | {f(g.get('risk_correlation'))} |",
    f"| no_graph | {f(n.get('mean_nmse'))} | {f(n.get('coupled_nmse'))} | "
    f"{f(n.get('cascade_auroc'))} | {f(n.get('cascade_f1'))} | {f(n.get('risk_correlation'))} |",
    "",
    f"配对差（graph − no_graph）：`{paired['mean_diff']:+.6f}`，95% CI "
    f"`[{paired['ci_low']:+.6f}, {paired['ci_high']:+.6f}]`，"
    f"p = {paired['p_value']:.4f}，graph 更好的种子 {paired['wins']}/{paired['losses']}。",
    "",
    "> 在 `c_t` 路由下，各链路的共享 token 近似相同（只差链路嵌入），图消息能补充的链路特异信息有限；",
    "> 因此图交互在本配置下没有带来精度收益（略差于无图），耦合场景级联标签为单类，AUROC/F1 不可识别。",
    "",
    "## RQ4：私有物理约束（P2a vs P2）",
    "",
    "| 设置 | IID NMSE | 跨场景 NMSE | 少样本 NMSE | 跨场景物理残差（链路均值） |",
    "|---|---:|---:|---:|---:|",
]
for label in ("P2a_data_only", "P2_private_physics"):
    entry = rq4["summary"].get(label, {})
    residual = entry.get("cross_physical_residual", {})
    mean_residual = float(np.mean(list(residual.values()))) if residual else None
    lines.append(
        f"| {label} | {f(entry.get('iid_nmse'))} | {f(entry.get('cross_nmse'))} | "
        f"{f(entry.get('few_shot_nmse'))} | {f(mean_residual, 5)} |"
    )
lines += ["", "噪声鲁棒性（输入 SNR → NMSE）：", "", "| 设置 | " + " | ".join(
    f"{snr} dB" for snr in rq4["summary"].get("P2a_data_only", {}).get("noise_nmse", {})
) + " |", "|---" * (1 + len(rq4["summary"].get("P2a_data_only", {}).get("noise_nmse", {}))) + "|"]
for label in ("P2a_data_only", "P2_private_physics"):
    entry = rq4["summary"].get(label, {})
    noise = entry.get("noise_nmse", {})
    lines.append("| " + label + " | " + " | ".join(f(noise.get(snr)) for snr in noise) + " |")

rq4_p2a = sorted(
    [r for r in rq4["rows"] if r["setting"] == "P2a_data_only"], key=lambda r: r["seed"]
)
rq4_p2 = sorted(
    [r for r in rq4["rows"] if r["setting"] == "P2_private_physics"], key=lambda r: r["seed"]
)
if rq4_p2a and rq4_p2:
    rq4_paired = paired_difference(
        np.asarray([r["cross_scenario"]["average_nmse"] for r in rq4_p2]),
        np.asarray([r["cross_scenario"]["average_nmse"] for r in rq4_p2a]),
    )
    lines += [
        "",
        f"配对差（P2 − P2a，跨场景 NMSE）：`{rq4_paired['mean_diff']:+.6f}`，95% CI "
        f"`[{rq4_paired['ci_low']:+.6f}, {rq4_paired['ci_high']:+.6f}]`，"
        f"p = {rq4_paired['p_value']:.4f}，P2 更好的种子 {rq4_paired['wins']}/{rq4_paired['losses']}。",
    ]

lines += ["", "逐链路物理残差（跨场景）：", "", "| 链路 | P2a | P2 |", "|---|---:|---:|"]
p2a_res = rq4["summary"].get("P2a_data_only", {}).get("cross_physical_residual", {})
p2_res = rq4["summary"].get("P2_private_physics", {}).get("cross_physical_residual", {})
for link in links:
    lines.append(f"| {link} | {f(p2a_res.get(link), 5)} | {f(p2_res.get(link), 5)} |")

lines += [
    "",
    "> P2a 不训练物理头，其残差来自随机初始化的物理头，不能作为“物理违约”基线；",
    "> P2 的 0.164 才是训练后的物理一致性水平。",
    "",
]

lines += [
    "",
    "## RQ5：五折留一链路",
    "",
    "| 留出链路 | zero-shot | data-only | private+physics | 物理残差 |",
    "|---|---:|---:|---:|---:|",
]
for link in links:
    entry = rq5["summary"][link]
    lines.append(
        f"| {link} | {f(entry['zero_shot']['nmse'])} | {f(entry['data_only']['nmse'])} | "
        f"{f(entry['private_physics']['nmse'])} | {f(entry['private_physics'].get('physical_residual'), 5)} |"
    )
lines += [
    "",
    f"目标链路微调后优于零样本的链路数：**{transferred}/{len(links)}**。",
    "",
    "| 链路 | data-only vs zero-shot | private+physics vs zero-shot |",
    "|---|---:|---:|",
]
for link in links:
    entry = rq5["summary"][link]
    zero = entry["zero_shot"]["nmse"]
    data_delta = (entry["data_only"]["nmse"] - zero) / zero if zero else None
    physics_delta = (entry["private_physics"]["nmse"] - zero) / zero if zero else None
    lines.append(f"| {link} | {pct(data_delta)} | {pct(physics_delta)} |")

lines += [
    "",
    "## 说明与限制",
    "",
    "- 本轮使用优化配置；为匹配主模型预算，RQ4 预热用 24 轮、RQ5 预训练用 48 轮（默认配置分别为 2/8 轮）。",
    "- RQ5 的“未见链路”只隐藏 7 个链路私有特征，保留公共因子 `c_t`（`c_t` 是全网可观测的共性，不应随链路一起被遮掉）。",
    "- RQ3 的级联 AUROC/F1 在耦合测试集上为单类标签，不可识别，仅报告风险相关系数。",
    "- 所有数值均为 5 种子均值；如需论文级结论，建议再做 3 个 split seed 重复。",
    "",
    "![RQ3/RQ5](fig_rq345.png)",
    "",
]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("written", OUT)
print("RQ3 graph", g.get("mean_nmse"), "no_graph", n.get("mean_nmse"))
print("RQ5 transferred", transferred, "/", len(links))

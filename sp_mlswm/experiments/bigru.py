"""BiGRU+SCA 强时序版本（私有物理头 + 低权重物理约束）。

原包 ``sp_mlswm_bigru.train``；差异仅在复用统一训练引擎与统一划分。
输出 ``runs/bigru.json`` 与 ``runs/checkpoints/bigru_seed{seed}.pt``。
"""

from __future__ import annotations

from ..models import build_named_model
from ..runtime import set_seed
from ..trainer import fit_and_test
from .common import Context, aggregate, format_nmse, mean_physical_residual, prepare


def run(config, ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    scale = float(config.section("physics")["bigru_weight"])
    weights = ctx.physics_weights(scale)
    rows: list[dict] = []
    for seed in config.seeds:
        set_seed(seed)
        model = build_named_model("bigru_physics", config).to(ctx.device)
        row = fit_and_test(
            model,
            ctx.data,
            ctx.split,
            tag="bigru_physics",
            seed=seed,
            config=config,
            device=ctx.device,
            stats=ctx.stats,
            weights=weights,
            worst_link_weight=0.0,  # 原 BiGRU 实验按纯验证损失选 checkpoint
            checkpoint=ctx.checkpoint(f"bigru_seed{seed}.pt"),
        )
        rows.append(row)
        print(f"[bigru] seed={seed} nmse={format_nmse(row['average_nmse'])}")
    summary = aggregate(rows, config.links)
    if rows:
        summary["parameters"] = rows[0]["parameters"]
        summary["mean_physical_residual"] = mean_physical_residual(rows, config.links)
    payload = {"summary": summary, "rows": rows}
    ctx.save("bigru.json", payload)
    return payload

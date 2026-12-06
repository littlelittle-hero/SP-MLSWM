"""RQ1 / RQ2 主实验：三个模型变体 × 多个种子。

- independent：每链路独立编码器 + 独立解码器（= Single-Link Independent）
- shared_decoder：共享编码器 + 图 + 共享解码器（无私有残差）
- sp_gated：共享编码器 + 逐链路门控图 + 共享基座 + 私有门控残差（完整模型）

输出 ``runs/main.json`` 与 ``runs/checkpoints/{variant}_seed{seed}.pt``。
"""

from __future__ import annotations

from ..models import build_named_model
from ..runtime import set_seed
from ..trainer import fit_and_test
from .common import Context, aggregate, format_nmse, prepare

VARIANTS = ("independent", "shared_decoder", "sp_gated")


def run(config, ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    rows: list[dict] = []
    for variant in VARIANTS:
        for seed in config.seeds:
            set_seed(seed)
            model = build_named_model(variant, config).to(ctx.device)
            row = fit_and_test(
                model,
                ctx.data,
                ctx.split,
                tag=variant,
                seed=seed,
                config=config,
                device=ctx.device,
                stats=ctx.stats,
                checkpoint=ctx.checkpoint(f"{variant}_seed{seed}.pt"),
            )
            rows.append(row)
            print(f"[main] variant={variant} seed={seed} nmse={format_nmse(row['average_nmse'])}")
    summary = {variant: aggregate([r for r in rows if r["tag"] == variant], config.links) for variant in VARIANTS}
    payload = {"data": ctx.data_summary(), "summary": summary, "rows": rows}
    ctx.save("main.json", payload)
    return payload

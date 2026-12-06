"""五个强基线实验（与主实验共用同一划分、同一种子、同一早停准则）。

输出 ``runs/baselines.json`` 与 ``runs/checkpoints/baseline_{name}_seed{seed}.pt``。
"""

from __future__ import annotations

from ..models import BASELINES, build_baseline
from ..runtime import set_seed
from ..trainer import fit_and_test
from .common import Context, aggregate, format_nmse, prepare


def safe_name(name: str) -> str:
    return name.replace("+", "_").replace("-", "_")


def run(config, ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    rows: list[dict] = []
    for name in BASELINES:
        for seed in config.seeds:
            set_seed(seed)
            model = build_baseline(name, config).to(ctx.device)
            row = fit_and_test(
                model,
                ctx.data,
                ctx.split,
                tag=name,
                seed=seed,
                config=config,
                device=ctx.device,
                stats=ctx.stats,
                checkpoint=ctx.checkpoint(f"baseline_{safe_name(name)}_seed{seed}.pt"),
            )
            rows.append(row)
            print(f"[baseline] name={name} seed={seed} nmse={format_nmse(row['average_nmse'])}")
    summary = {}
    for name in BASELINES:
        selected = [row for row in rows if row["tag"] == name]
        summary[name] = aggregate(selected, config.links)
        if selected:
            summary[name]["parameters"] = selected[0]["parameters"]
    payload = {"summary": summary, "rows": rows}
    ctx.save("baselines.json", payload)
    return payload

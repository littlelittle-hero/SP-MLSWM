"""RQ3：逐链路门控图 vs 无图（耦合场景与风险级联）。

原包 ``sp_mlswm_rq34.rq3``。差异：统一划分，且"无图"通过
``build_model(graph=False)`` 构造，不再运行时篡改 ``ModuleList``。
"""

from __future__ import annotations

import numpy as np

from ..data import EpisodeDataset
from ..metrics import cascade_metrics, optional_mean
from ..models import build_model
from ..runtime import make_loader, set_seed
from ..trainer import evaluate, train
from .common import Context, format_nmse, prepare

VARIANTS = ("graph", "no_graph")


def run(config, ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    coupled_scenario = int(config.section("experiments")["rq3"]["coupled_scenario"])
    scenario = ctx.data.scenario.numpy()
    coupled_indices = ctx.split.test[scenario[ctx.split.test] == coupled_scenario]
    test_loader = make_loader(EpisodeDataset(ctx.data, ctx.split.test), config.batch_size)
    coupled_loader = make_loader(EpisodeDataset(ctx.data, coupled_indices), config.batch_size)

    rows: list[dict] = []
    for variant in VARIANTS:
        for seed in config.seeds:
            set_seed(seed)
            model = build_model(config, variant="sp_gated", graph=(variant == "graph")).to(ctx.device)
            train_loader = make_loader(
                EpisodeDataset(ctx.data, ctx.split.train), config.batch_size, shuffle=True, seed=seed
            )
            validation_loader = make_loader(
                EpisodeDataset(ctx.data, ctx.split.validation), config.batch_size
            )
            train(
                model,
                train_loader,
                validation_loader,
                device=ctx.device,
                stats=ctx.stats,
                epochs=config.epochs,
                patience=config.patience,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
            )
            all_metrics = evaluate(model, test_loader, ctx.device)
            coupled_metrics = evaluate(model, coupled_loader, ctx.device)
            cascade = (
                cascade_metrics(model, coupled_loader, ctx.device)
                if len(coupled_indices) > 0
                else {"auroc": None, "f1": None, "mean_cross_link_risk_correlation": None}
            )
            rows.append(
                {
                    "variant": variant,
                    "seed": int(seed),
                    "all": all_metrics,
                    "coupled": coupled_metrics,
                    "cascade": cascade,
                }
            )
            print(f"[rq3] variant={variant} seed={seed} nmse={format_nmse(all_metrics['average_nmse'])}")

    summary = {}
    for variant in VARIANTS:
        selected = [row for row in rows if row["variant"] == variant]
        if not selected:
            continue
        summary[variant] = {
            "mean_nmse": float(np.mean([row["all"]["average_nmse"] for row in selected])),
            "coupled_nmse": float(np.mean([row["coupled"]["average_nmse"] for row in selected])),
            "cascade_auroc": optional_mean([row["cascade"]["auroc"] for row in selected]),
            "cascade_f1": optional_mean([row["cascade"]["f1"] for row in selected]),
            "risk_correlation": optional_mean(
                [row["cascade"]["mean_cross_link_risk_correlation"] for row in selected]
            ),
        }
    payload = {"coupled_scenario": coupled_scenario, "summary": summary, "rows": rows}
    ctx.save("rq3.json", payload)
    return payload

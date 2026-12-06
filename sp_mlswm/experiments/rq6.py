"""RQ6：共享 / 私有表征的链路探针与场景探针（解耦诊断）。

用主实验的 ``sp_gated`` checkpoint 提取 ``shared_representation`` 与
``private_representation``，各训练一个线性分类器，报告"从该表征能否读出
链路身份 / 场景身份"。

注意：探针好坏是**测量结果**，不是设计假设。若共享表征的链路探针也远高于
随机水平（当前合成数据下确实如此），说明共享支路仍携带链路特异信息；
"是否需要私有残差"的证据应以 RQ2 的对照实验为准。

原包 ``sp_mlswm_final_validation.rq6``。
"""

from __future__ import annotations

import numpy as np
import torch

from ..data import EpisodeDataset
from ..metrics import representation_probes
from ..models import build_model
from ..runtime import make_loader, move
from .common import Context, prepare

PROBES = ("shared_link", "private_link", "shared_scenario", "private_scenario")


def run(config, ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    spec = config.section("experiments")["rq6"]
    loader = make_loader(EpisodeDataset(ctx.data, ctx.split.test), config.batch_size)
    rows: list[dict] = []

    for seed in config.seeds:
        model = build_model(config, variant="sp_gated").to(ctx.device)
        checkpoint = ctx.checkpoint(f"sp_gated_seed{seed}.pt")
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"缺少 {checkpoint}；请先运行 main 阶段生成 sp_gated checkpoint"
            )
        model.load_state_dict(torch.load(checkpoint, map_location=ctx.device, weights_only=True))
        model.eval()
        shared, private, scenarios = [], [], []
        with torch.no_grad():
            for batch in loader:
                batch = move(batch, ctx.device)
                output = model(batch)
                shared.append(output["shared_representation"].cpu())
                private.append(output["private_representation"].cpu())
                scenarios.append(batch["scenario"].cpu())
        metrics = representation_probes(
            torch.cat(shared),
            torch.cat(private),
            torch.cat(scenarios),
            config.links,
            seeds=[int(value) for value in spec["probe_seeds"]],
            steps=int(spec["probe_steps"]),
            split=float(spec["probe_split"]),
        )
        rows.append({"seed": int(seed), **metrics})

    summary = {
        name: {
            "mean": float(np.mean([row[name] for row in rows])),
            "std": float(np.std([row[name] for row in rows])),
        }
        for name in PROBES
    }
    payload = {"chance_link": 1.0 / len(config.links), "chance_scenario": 1.0 / len(config.scenarios), "summary": summary, "rows": rows}
    ctx.save("rq6.json", payload)
    return payload

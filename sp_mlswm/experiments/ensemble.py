"""验证集门控集成：BiGRU+SCA / LSTM / GRU / CrossLink-GAT 按链路加权融合。

原包 ``sp_mlswm_bigru.ensemble``。保持不变，只复用统一训练/预测工具。
输出 ``runs/ensemble.json``（依赖 ``bigru`` 与 ``baselines`` 两个阶段的 checkpoint）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ..data import EpisodeDataset
from ..metrics import best_simplex_weights, simplex_weights
from ..models import build_baseline, build_named_model
from ..runtime import make_loader, move, set_seed
from .baselines import safe_name
from .common import Context, format_nmse, prepare

MEMBERS = ("BiGRU+SCA", "LSTM", "GRU", "CrossLink-GAT")


def _build(name: str, config):
    if name == "BiGRU+SCA":
        return build_named_model("bigru_physics", config)
    return build_baseline(name, config)


def _checkpoint(ctx: Context, name: str, seed: int) -> Path:
    if name == "BiGRU+SCA":
        return ctx.checkpoint(f"bigru_seed{seed}.pt")
    return ctx.checkpoint(f"baseline_{safe_name(name)}_seed{seed}.pt")


def _predict(model, loader: DataLoader, device: torch.device) -> np.ndarray:
    model.eval()
    predictions = []
    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            output = model(batch)
            predictions.append(
                torch.stack(
                    [output["links"][link]["mean"] for link in output["links"]], dim=1
                ).cpu()
            )
    return torch.cat(predictions).numpy()


def run(config, ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    step = int(config.section("experiments")["ensemble"]["grid_step"])
    candidates = simplex_weights(len(MEMBERS), step)
    validation_loader = make_loader(
        EpisodeDataset(ctx.data, ctx.split.validation), config.batch_size
    )
    test_loader = make_loader(EpisodeDataset(ctx.data, ctx.split.test), config.batch_size)
    validation_targets = ctx.data.targets[torch.from_numpy(ctx.split.validation)].numpy()
    test_targets = ctx.data.targets[torch.from_numpy(ctx.split.test)].numpy()
    links = config.links

    rows = []
    for seed in config.seeds:
        set_seed(seed)
        validation_predictions = []
        test_predictions = []
        for name in MEMBERS:
            checkpoint = _checkpoint(ctx, name, seed)
            if not checkpoint.is_file():
                raise FileNotFoundError(
                    f"缺少 {checkpoint}；请先运行 main + bigru + baselines 阶段"
                )
            model = _build(name, config).to(ctx.device)
            model.load_state_dict(
                torch.load(checkpoint, map_location=ctx.device, weights_only=True)
            )
            validation_predictions.append(_predict(model, validation_loader, ctx.device))
            test_predictions.append(_predict(model, test_loader, ctx.device))

        validation_predictions = np.stack(validation_predictions, axis=-1)
        test_predictions = np.stack(test_predictions, axis=-1)
        link_weights = {}
        link_nmse = []
        for link_index, link in enumerate(links):
            weights, _ = best_simplex_weights(
                validation_predictions[:, link_index],
                validation_targets[:, link_index],
                candidates,
            )
            fused = np.sum(test_predictions[:, link_index] * weights, axis=-1)
            target = test_targets[:, link_index]
            nmse = float(np.sum((fused - target) ** 2) / max(np.sum(target ** 2), 1e-8))
            link_weights[link] = dict(zip(MEMBERS, weights.tolist()))
            link_nmse.append(nmse)
        rows.append(
            {
                "seed": int(seed),
                "average_nmse": float(np.mean(link_nmse)),
                "link_nmse": dict(zip(links, link_nmse)),
                "weights": link_weights,
            }
        )
        print(f"[ensemble] seed={seed} nmse={format_nmse(rows[-1]['average_nmse'])}")

    summary = {
        "mean_nmse": float(np.mean([row["average_nmse"] for row in rows])),
        "std_nmse": float(np.std([row["average_nmse"] for row in rows])),
        "grid_step": step,
        "links": {
            link: float(np.mean([row["link_nmse"][link] for row in rows])) for link in links
        },
        "mean_weights": {
            link: {
                name: float(np.mean([row["weights"][link][name] for row in rows]))
                for name in MEMBERS
            }
            for link in links
        },
    }
    payload = {"summary": summary, "rows": rows}
    ctx.save("ensemble.json", payload)
    return payload

"""实验公共层：一次准备数据/划分/统计量，供所有阶段共享。

原包的每个子实验都重新 ``generate_data`` + ``split_indices``（且各自用不同
split seed）。现在由 ``prepare`` 统一生成一次，并按统一划分分发。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ..config import Config
from ..data import ExperimentData, Split, build_dataset, split_indices, target_stats
from ..losses import physics_weights
from ..runtime import resolve_device, write_json


@dataclass
class Context:
    config: Config
    device: torch.device
    data: ExperimentData
    split: Split
    stats: tuple[torch.Tensor, torch.Tensor]

    def checkpoint(self, name: str) -> Path:
        return self.config.path("checkpoints", name)

    def physics_weights(self, scale: float | None = None) -> dict[str, float]:
        return physics_weights(self.config, scale)

    def save(self, name: str, payload) -> Path:
        return write_json(self.config.path(name), payload)

    def data_summary(self) -> dict:
        return {
            "episodes": len(self.data),
            "links": self.config.links,
            "scenarios": self.config.scenarios,
            "seq_len": self.config.seq_len,
            "pred_len": self.config.pred_len,
            **self.split.counts(),
            "split_seed": self.config.split_seed,
        }


def prepare(config: Config) -> Context:
    """生成数据、划分、训练集统计量与设备；整条流水线只调用一次。"""
    device = resolve_device(config)
    data = build_dataset(config)
    split = split_indices(data, config)
    stats = target_stats(data, split.train, device)
    return Context(config=config, device=device, data=data, split=split, stats=stats)


def format_nmse(value: float | None) -> str:
    return f"{value:.6f}" if value is not None else "n/a"


def safe_mean(values: list[float | None]) -> float | None:
    """忽略 None / NaN 的均值（小样本快速模式下可能没有可用样本）。"""
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def aggregate(rows: list[dict], links: list[str]) -> dict:
    """把同一模型/设置的多次运行汇总成 mean±std（含逐链路与图门控）。"""
    if not rows:
        return {}
    values = np.asarray([row["average_nmse"] for row in rows], dtype=float)
    result: dict = {
        "runs": len(rows),
        "mean_nmse": float(values.mean()),
        "std_nmse": float(values.std()),
        "links": {},
    }
    for link in links:
        per_link = np.asarray(
            [row["links"][link]["nmse"] for row in rows if link in row.get("links", {})],
            dtype=float,
        )
        if per_link.size:
            result["links"][link] = {
                "mean_nmse": float(per_link.mean()),
                "std_nmse": float(per_link.std()),
            }
    gates = [row["graph_gate_means"] for row in rows if row.get("graph_gate_means")]
    if gates:
        stacked = np.asarray(gates, dtype=float)  # (runs, links, layers)
        result["graph_gate_means"] = {
            link: stacked[:, index, :].mean(axis=0).tolist()
            for index, link in enumerate(links)
        }
    return result


def mean_physical_residual(rows: list[dict], links: list[str]) -> float | None:
    values = [
        float(row["links"][link]["physical_residual"])
        for row in rows
        for link in links
        if link in row.get("links", {}) and row["links"][link].get("physical_residual") is not None
    ]
    return float(np.mean(values)) if values else None

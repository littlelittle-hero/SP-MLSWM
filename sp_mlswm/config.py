"""统一配置层。

原包存在两套配置对象（``gated_graph.Config`` 与 ``physics_gated.PhysicsConfig``）
和两套 JSON（``gated_graph.json`` + ``physics.json``），彼此靠 ``PhysicsConfig.base``
嵌套。这里合并为一份 JSON，并支持命令行覆盖（seeds / epochs / episodes / device 等）。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PACKAGE_DIR.parent
DEFAULT_CONFIG_PATH = PACKAGE_DIR / "configs" / "default.json"


def deep_merge(base: dict[str, Any], updates: Mapping[str, Any]) -> dict[str, Any]:
    """递归合并：updates 中的 dict 与 base 中同名 dict 合并，其余直接覆盖。"""
    merged = dict(base)
    for key, value in updates.items():
        current = merged.get(key)
        if isinstance(value, Mapping) and isinstance(current, Mapping):
            merged[key] = deep_merge(dict(current), value)
        else:
            merged[key] = value
    return merged


@dataclass(frozen=True)
class Config:
    """不可变配置视图；``runs`` 为所有产物（checkpoint / json / report）的根目录。"""

    raw: dict[str, Any]
    runs: Path

    # ---------- 结构 ----------
    @property
    def links(self) -> list[str]:
        return list(self.raw["links"])

    @property
    def scenarios(self) -> list[str]:
        return list(self.raw["scenarios"])

    # ---------- 常用超参 ----------
    @property
    def seq_len(self) -> int:
        return int(self.raw["data"]["seq_len"])

    @property
    def pred_len(self) -> int:
        return int(self.raw["data"]["pred_len"])

    @property
    def batch_size(self) -> int:
        return int(self.raw["training"]["batch_size"])

    @property
    def seeds(self) -> list[int]:
        return [int(seed) for seed in self.raw["training"]["seeds"]]

    @property
    def epochs(self) -> int:
        return int(self.raw["training"]["epochs"])

    @property
    def patience(self) -> int:
        return int(self.raw["training"]["patience"])

    @property
    def learning_rate(self) -> float:
        return float(self.raw["training"]["learning_rate"])

    @property
    def weight_decay(self) -> float:
        return float(self.raw["training"]["weight_decay"])

    @property
    def device(self) -> str:
        return str(self.raw["training"]["device"])

    @property
    def split_seed(self) -> int:
        return int(self.raw["data"]["split"]["seed"])

    # ---------- 访问 ----------
    def section(self, name: str) -> dict[str, Any]:
        return dict(self.raw[name])

    def path(self, *parts: str) -> Path:
        return self.runs.joinpath(*parts)

    def with_sections(self, **sections: Mapping[str, Any]) -> "Config":
        return Config(raw=deep_merge(self.raw, sections), runs=self.runs)


def load_config(
    path: str | Path | None = None,
    *,
    runs: str | Path | None = None,
    overrides: Mapping[str, Any] | None = None,
) -> Config:
    """读取 JSON 配置；``overrides`` 用于命令行覆盖，``runs`` 覆盖产物根目录。"""
    config_path = Path(path).expanduser() if path is not None else DEFAULT_CONFIG_PATH
    payload = json.loads(config_path.read_text(encoding="utf-8"))
    if overrides:
        payload = deep_merge(payload, overrides)
    if runs is not None:
        runs_path = Path(runs).expanduser()
        runs_path = runs_path if runs_path.is_absolute() else (Path.cwd() / runs_path)
    else:
        runs_setting = payload.get("paths", {}).get("runs", "runs")
        runs_path = Path(runs_setting).expanduser()
        runs_path = runs_path if runs_path.is_absolute() else (PROJECT_DIR / runs_path)
    return Config(raw=payload, runs=runs_path.resolve())


# 冒烟模式：把规模压到可在 1 分钟内跑完，但保留全部阶段与代码路径。
QUICK_OVERRIDES: dict[str, Any] = {
    "data": {"episodes_per_scenario": 20},
    "training": {"seeds": [42], "epochs": 2, "patience": 1},
    "physics": {"warmup_epochs": 1, "private_epochs": 2, "patience": 1},
    "experiments": {
        "rq4": {"adapt_epochs": 1, "adapt_patience": 1},
        "rq5": {"epochs": 2, "adapt_epochs": 1, "adapt_patience": 1},
        "rq6": {"probe_steps": 40},
        "ensemble": {"grid_step": 4},
    },
}

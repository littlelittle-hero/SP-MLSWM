"""运行期小工具：随机种子、设备、batch 迁移、DataLoader、JSON 落盘。

原包在 6 个模块里各自重复定义了 ``set_seed`` / ``resolve_device`` / ``move``，
这里收敛为唯一实现。
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .config import Config


def set_seed(seed: int) -> None:
    """固定随机性；顺带打开 cuDNN 确定性。

    BiGRU 的 cuDNN 反向默认使用原子累加，同一进程内两次 backward 的梯度都能差
    1e-7，训练 12 轮后 NMSE 可漂移 1e-2。开启确定性后同种子可复现。
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(config: Config) -> torch.device:
    setting = config.device
    if setting == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    return torch.device(setting)


def move(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    """递归把 batch 中的张量搬到 device（物理观测量是嵌套 dict）。"""
    moved: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, dict):
            moved[key] = {name: item.to(device) for name, item in value.items()}
        elif torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def make_loader(
    dataset: Dataset,
    batch_size: int,
    *,
    shuffle: bool = False,
    seed: int | None = None,
) -> DataLoader:
    generator = None
    if shuffle:
        generator = torch.Generator().manual_seed(int(seed if seed is not None else 0))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
    )


def write_json(path: str | Path, payload: Any) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return output


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def count_parameters(model: torch.nn.Module) -> int:
    return int(sum(parameter.numel() for parameter in model.parameters()))

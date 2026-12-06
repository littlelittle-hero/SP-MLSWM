"""唯一训练引擎：epoch 循环、早停、checkpoint 选择、评估、冻结微调。

原包这段逻辑被复制了 7 次（gated experiment / physics experiment / bigru train /
baselines train / rq3 / rq4 / rq5），每份只在"用哪些链路、加不加物理损失、
训练哪些参数"上有差别。这里把这些差异全部参数化。
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .data import EpisodeDataset, ExperimentData, Split, target_stats
from .losses import COMPONENTS, gaussian_nll, physics_components, physics_loss
from .runtime import count_parameters, make_loader, move


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    stats: tuple[torch.Tensor, torch.Tensor],
    *,
    optimizer: torch.optim.Optimizer | None = None,
    weights: dict[str, float] | None = None,
    links: list[int] | None = None,
) -> tuple[float, list[float]]:
    """跑一个 epoch；返回（平均损失, 逐链路损失）。

    ``links`` 限定参与损失的链路（RQ5 留一链路时只用可见链路 / 只用目标链路）。
    ``weights`` 非空且模型带物理头时，叠加加权物理约束。
    """
    mean, std = stats
    training = optimizer is not None
    model.train(training)
    link_count = len(model.links)
    selected = list(range(link_count)) if links is None else list(links)
    per_link = np.zeros(link_count, dtype=np.float64)
    total = 0.0
    count = 0
    with (torch.enable_grad() if training else torch.no_grad()):
        for batch in loader:
            batch = move(batch, device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            output = model(batch)
            losses = gaussian_nll(output, batch["targets"], mean, std, selected)
            loss = losses.mean()
            aux_weight = float(getattr(model, "physics_aux_weight", 0.0))
            if aux_weight > 0:
                aux = [output["links"][link].get("physics_aux") for link in model.links]
                if all(item is not None for item in aux):
                    aux = torch.stack(aux, dim=1)
                    loss = loss + aux_weight * torch.nn.functional.mse_loss(
                        aux, batch["targets"]
                    )
            if weights is not None and getattr(model, "physics", False):
                physics = physics_loss(output, batch, weights, selected)
                if getattr(model, "physics_log_scale", None) is not None:
                    log_scale = model.physics_log_scale
                    loss = loss + torch.exp(-log_scale) * physics["total"] + log_scale
                else:
                    loss = loss + float(weights.get("_weight", 0.2)) * physics["total"]
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            batch_size = int(batch["targets"].shape[0])
            total += float(loss.detach()) * batch_size
            per_link[selected] += losses.detach().cpu().numpy() * batch_size
            count += batch_size
    return total / max(count, 1), (per_link / max(count, 1)).tolist()


def train(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    *,
    device: torch.device,
    stats: tuple[torch.Tensor, torch.Tensor],
    epochs: int,
    patience: int | None = None,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    weights: dict[str, float] | None = None,
    links: list[int] | None = None,
    worst_link_weight: float = 0.25,
    parameters: list[torch.nn.Parameter] | None = None,
    restore_best: bool = True,
) -> list[dict]:
    """带早停的训练；最佳权重按 ``验证损失 + λ·最差链路损失`` 选择。

    λ = 0 时退化为"纯验证损失"（原物理包 / BiGRU / RQ4 / RQ5 的准则）；
    主实验、基线、RQ3 用 λ = 0.25。``restore_best=False`` 用于预热阶段
    （原实现在 warmup 后直接取最后一轮权重）。
    """
    trainable = (
        parameters
        if parameters is not None
        else [parameter for parameter in model.parameters() if parameter.requires_grad]
    )
    if not trainable:
        raise ValueError("没有可训练参数（是否忘记解冻？）")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=weight_decay)
    best_score = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    stale = 0
    history: list[dict] = []
    for epoch in range(int(epochs)):
        train_loss, _ = run_epoch(
            model, train_loader, device, stats, optimizer=optimizer, weights=weights, links=links
        )
        validation_loss, per_link = run_epoch(
            model, validation_loader, device, stats, weights=weights, links=links
        )
        viewed = per_link if links is None else [per_link[index] for index in links]
        score = validation_loss + float(worst_link_weight) * max(viewed)
        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": train_loss,
                "validation_loss": validation_loss,
                "validation_score": score,
                "validation_links": per_link,
            }
        )
        if score < best_score - 1e-5:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if patience is not None and stale >= int(patience):
            break
    if restore_best and best_state is not None:
        model.load_state_dict(best_state)
    return history


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    weights: dict[str, float] | None = None,
    only: int | None = None,
) -> dict:
    """NMSE / MAE / 图门控均值 / 物理残差（模型带物理头且给出权重时）。

    ``only`` 只统计单条链路（RQ5 目标链路评估）。
    """
    model.eval()
    links = list(model.links)
    link_count = len(links)
    squared = torch.zeros(link_count, dtype=torch.float64)
    power = torch.zeros(link_count, dtype=torch.float64)
    absolute = torch.zeros(link_count, dtype=torch.float64)
    residual = {key: np.zeros(link_count, dtype=np.float64) for key in COMPONENTS}
    has_physics = bool(getattr(model, "physics", False))
    gate_accumulator: torch.Tensor | None = None
    samples = 0
    batches = 0
    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            output = model(batch)
            predictions = torch.stack(
                [output["links"][link]["mean"] for link in links], dim=1
            ).cpu()
            targets = batch["targets"].cpu()
            error = predictions - targets
            squared += error.pow(2).sum(dim=(0, 2, 3)).double()
            power += targets.pow(2).sum(dim=(0, 2, 3)).double()
            absolute += error.abs().sum(dim=(0, 2, 3)).double()
            samples += int(targets.shape[0])
            if has_physics and weights is not None:
                components = physics_components(output, batch)
                for key, value in components.items():
                    residual[key] += value.detach().cpu().double().numpy()
            gates = output.get("graph_gates")
            if torch.is_tensor(gates) and gates.numel() > 0:
                layer_means = gates.detach().cpu().mean(dim=1)  # (layers, links)
                gate_accumulator = layer_means if gate_accumulator is None else gate_accumulator + layer_means
            batches += 1

    if samples == 0:
        return {"average_nmse": None, "average_mae": None, "links": {}, "graph_gate_means": None}

    nmse = (squared / power.clamp_min(1e-8)).tolist()
    mae = (absolute / (samples * int(model.pred_len) * 4)).tolist()
    reported = list(range(link_count)) if only is None else [int(only)]

    link_metrics: dict[str, dict] = {}
    for index in reported:
        entry: dict[str, float | dict | None] = {"nmse": nmse[index], "mae": mae[index]}
        if has_physics and weights is not None and batches:
            components = {key: float(residual[key][index] / batches) for key in COMPONENTS}
            entry["physical_components"] = components
            entry["physical_residual"] = float(
                sum(float(weights[key]) * components[key] for key in COMPONENTS)
            )
        link_metrics[links[index]] = entry

    return {
        "average_nmse": float(np.mean([nmse[index] for index in reported])),
        "average_mae": float(np.mean([mae[index] for index in reported])),
        "links": link_metrics,
        "graph_gate_means": (
            (gate_accumulator / batches).transpose(0, 1).tolist()
            if gate_accumulator is not None
            else None
        ),
    }


def set_trainable(
    model: nn.Module,
    modules: list[nn.Module],
    extra_parameters: list[torch.nn.Parameter] | None = None,
) -> list[torch.nn.Parameter]:
    """冻结全部参数，只放开指定子模块（以及可选的额外参数，如逐链路校准）。"""
    for parameter in model.parameters():
        parameter.requires_grad = False
    trainable: list[torch.nn.Parameter] = []
    for module in modules:
        for parameter in module.parameters():
            parameter.requires_grad = True
            trainable.append(parameter)
    for parameter in extra_parameters or []:
        parameter.requires_grad = True
        trainable.append(parameter)
    return trainable


def fit_and_test(
    model: nn.Module,
    data: ExperimentData,
    split: Split,
    *,
    tag: str,
    seed: int,
    config,
    device: torch.device,
    stats: tuple[torch.Tensor, torch.Tensor] | None = None,
    weights: dict[str, float] | None = None,
    epochs: int | None = None,
    patience: int | None = None,
    learning_rate: float | None = None,
    weight_decay: float | None = None,
    worst_link_weight: float | None = None,
    checkpoint=None,
) -> dict:
    """标准流程：建 DataLoader → 训练 → 测试集评估 → 存 checkpoint → 汇总一行。

    主实验、基线、BiGRU 共用此函数；RQ3–RQ5 因需要额外视图，直接用
    ``train`` / ``evaluate`` 组合。
    """
    stats = stats if stats is not None else target_stats(data, split.train, device)
    train_loader = make_loader(
        EpisodeDataset(data, split.train), config.batch_size, shuffle=True, seed=seed
    )
    validation_loader = make_loader(EpisodeDataset(data, split.validation), config.batch_size)
    test_loader = make_loader(EpisodeDataset(data, split.test), config.batch_size)
    history = train(
        model,
        train_loader,
        validation_loader,
        device=device,
        stats=stats,
        epochs=config.epochs if epochs is None else int(epochs),
        patience=config.patience if patience is None else int(patience),
        learning_rate=config.learning_rate if learning_rate is None else float(learning_rate),
        weight_decay=config.weight_decay if weight_decay is None else float(weight_decay),
        weights=weights,
        worst_link_weight=(
            float(config.section("training")["worst_link_weight"])
            if worst_link_weight is None
            else float(worst_link_weight)
        ),
    )
    metrics = evaluate(model, test_loader, device, weights=weights)
    checkpoint_path = None
    if checkpoint is not None:
        checkpoint_path = str(checkpoint)
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), checkpoint)
    return {
        "tag": tag,
        "seed": int(seed),
        "parameters": count_parameters(model),
        "checkpoint": checkpoint_path,
        **metrics,
        "history": history,
    }

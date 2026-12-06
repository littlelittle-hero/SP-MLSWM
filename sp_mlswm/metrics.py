"""评估指标：级联风险 AUROC/F1、跨链路风险相关、线性探针、集成权重搜索。

原包这些函数散落在 ``rq3.py``（AUROC/F1/相关）、``rq6.py``（探针）、
``ensemble.py``（权重网格）。这里集中实现，实验脚本只负责编排。
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .runtime import move


def optional_mean(values: list[float | None]) -> float | None:
    finite = [float(value) for value in values if value is not None and np.isfinite(float(value))]
    return float(np.mean(finite)) if finite else None


def auc_f1(probabilities: torch.Tensor, labels: torch.Tensor) -> dict[str, float | None]:
    """用秩统计实现 AUROC，避免引入 sklearn；单类时返回 None。"""
    probabilities = probabilities.flatten()
    labels = labels.flatten().bool()
    positives = int(labels.sum())
    negatives = int((~labels).sum())
    if positives == 0 or negatives == 0:
        return {"auroc": None, "f1": None}
    _, ascending = torch.sort(probabilities)
    ranks = torch.empty_like(probabilities)
    ranks[ascending] = torch.arange(1, len(labels) + 1, dtype=probabilities.dtype)
    auroc = (float(ranks[labels].sum()) - positives * (positives + 1) / 2) / (positives * negatives)
    predicted = probabilities >= 0.5
    tp = int((predicted & labels).sum())
    fp = int((predicted & ~labels).sum())
    fn = int((~predicted & labels).sum())
    return {"auroc": float(auroc), "f1": 2 * tp / max(2 * tp + fp + fn, 1)}


def auprc(probabilities: torch.Tensor, labels: torch.Tensor) -> float | None:
    """平均精度（AUPRC 的阶梯积分）；单类时返回 None。"""
    probabilities = probabilities.flatten()
    labels = labels.flatten().bool()
    positives = int(labels.sum())
    if positives == 0 or positives == len(labels):
        return None
    order = torch.argsort(probabilities, descending=True)
    sorted_labels = labels[order].float()
    cumulative = torch.cumsum(sorted_labels, dim=0)
    ranks = torch.arange(1, len(labels) + 1, dtype=torch.float64)
    precision = cumulative.double() / ranks
    recall = cumulative.double() / positives
    recall_prev = torch.cat([torch.zeros(1, dtype=torch.float64), recall[:-1]])
    return float(torch.sum((recall - recall_prev) * precision))


def crps_gaussian(mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """高斯分布 CRPS 的解析式（逐元素）。"""
    sigma = torch.exp(0.5 * logvar.clamp(-8, 4)).clamp_min(1e-6)
    z = (target - mean) / sigma
    phi = torch.exp(-0.5 * z.pow(2)) / math.sqrt(2.0 * math.pi)
    cdf = 0.5 * (1.0 + torch.erf(z / math.sqrt(2.0)))
    return sigma * (z * (2.0 * cdf - 1.0) + 2.0 * phi - 1.0 / math.sqrt(math.pi))


def picp(
    mean: torch.Tensor, logvar: torch.Tensor, target: torch.Tensor, level: float = 0.90
) -> torch.Tensor:
    """预测区间覆盖率（高斯假设，level=0.9 → z=1.645）。"""
    z_value = {0.80: 1.2816, 0.90: 1.6449, 0.95: 1.9600}.get(round(level, 2), 1.6449)
    sigma = torch.exp(0.5 * logvar.clamp(-8, 4)).clamp_min(1e-6)
    return ((target - mean).abs() <= z_value * sigma).float()


@torch.no_grad()
def predictive_metrics(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    outage_threshold: float = 0.5,
) -> dict:
    """E1 全套指标：逐链路 NMSE / MAE / RMSE / PICP90 / CRPS / AUROC / AUPRC / F1。

    - NMSE、MAE、RMSE 与校准/风险指标都按链路统计后取平均；
    - 中断判定：目标 outage ≥ 0.5 为正类，预测概率为 outage 预测值本身。
    """
    model.eval()
    links = list(model.links)
    link_count = len(links)
    sse = np.zeros(link_count)
    sae = np.zeros(link_count)
    ref = np.zeros(link_count)
    elements = 0
    crps_sum = np.zeros(link_count)
    picp_sum = np.zeros(link_count)
    outage_prob: list[list[torch.Tensor]] = [[] for _ in links]
    outage_label: list[list[torch.Tensor]] = [[] for _ in links]
    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            output = model(batch)
            predictions = torch.stack(
                [output["links"][link]["mean"] for link in links], dim=1
            ).cpu()
            logvars = torch.stack(
                [output["links"][link]["log_variance"] for link in links], dim=1
            ).cpu()
            targets = batch["targets"].cpu()
            error = predictions - targets
            sse += error.pow(2).sum(dim=(0, 2, 3)).numpy()
            sae += error.abs().sum(dim=(0, 2, 3)).numpy()
            ref += targets.pow(2).sum(dim=(0, 2, 3)).numpy()
            elements += int(targets.shape[0] * targets.shape[2] * targets.shape[3])
            crps_sum += crps_gaussian(predictions, logvars, targets).sum(dim=(0, 2, 3)).numpy()
            picp_sum += picp(predictions, logvars, targets).sum(dim=(0, 2, 3)).numpy()
            for index in range(link_count):
                outage_prob[index].append(predictions[:, index, :, 2].flatten())
                outage_label[index].append(targets[:, index, :, 2].flatten())
    sample_count = max(int(elements), 1)
    details = {}
    for index, link in enumerate(links):
        probability = torch.cat(outage_prob[index])
        label = torch.cat(outage_label[index]) >= outage_threshold
        risk = auc_f1(probability, label)
        details[link] = {
            "nmse": float(sse[index] / max(ref[index], 1e-8)),
            "mae": float(sae[index] / sample_count),
            "rmse": float(math.sqrt(sse[index] / sample_count)),
            "picp90": float(picp_sum[index] / sample_count),
            "crps": float(crps_sum[index] / sample_count),
            "auroc": risk["auroc"],
            "auprc": auprc(probability, label),
            "f1": risk["f1"],
        }

    def _mean(key: str) -> float | None:
        values = [details[link][key] for link in links if details[link][key] is not None]
        return float(np.mean(values)) if values else None

    return {
        "average_nmse": _mean("nmse"),
        "average_mae": _mean("mae"),
        "average_rmse": _mean("rmse"),
        "average_picp90": _mean("picp90"),
        "average_crps": _mean("crps"),
        "average_auroc": _mean("auroc"),
        "average_auprc": _mean("auprc"),
        "average_f1": _mean("f1"),
        "links": details,
    }


def cascade_metrics(model: nn.Module, loader: DataLoader, device: torch.device) -> dict:
    """耦合场景的中断级联风险指标。

    - 级联 AUROC/F1：任一条链路的预测中断概率是否命中"任一条链路真实中断"
    - 风险相关：同一时刻跨链路预测风险与真实风险的相关系数均值
    """
    model.eval()
    probabilities: list[torch.Tensor] = []
    labels: list[torch.Tensor] = []
    correlations: list[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            output = model(batch)
            link_count = len(output["links"])
            outage_prediction = torch.stack(
                [output["links"][link]["mean"][..., 2] for link in output["links"]], dim=1
            )
            outage_target = batch["targets"][..., 2]
            probabilities.append(outage_prediction.max(dim=2).values.max(dim=1).values.cpu())
            labels.append(outage_target.max(dim=2).values.max(dim=1).values.cpu())
            for predicted, target in zip(
                outage_prediction.cpu().reshape(-1, link_count),
                outage_target.cpu().reshape(-1, link_count),
            ):
                if predicted.std() > 1e-6 and target.std() > 1e-6:
                    correlations.append(float(torch.corrcoef(torch.stack((predicted, target)))[0, 1]))
    metrics = auc_f1(torch.cat(probabilities), torch.cat(labels))
    return {
        **metrics,
        "mean_cross_link_risk_correlation": float(np.mean(correlations)) if correlations else None,
    }


def probe_accuracy(
    features: torch.Tensor,
    labels: torch.Tensor,
    classes: int,
    *,
    seed: int,
    steps: int,
    split: float,
) -> float:
    """线性探针：标准化后用全批量 Adam 训练一个线性分类器，返回测试准确率。"""
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(features.shape[0], generator=generator)
    features, labels = features[permutation], labels[permutation]
    boundary = max(1, int(split * len(features)))
    train_x, test_x = features[:boundary], features[boundary:]
    train_y, test_y = labels[:boundary], labels[boundary:]
    if len(test_x) == 0:
        test_x, test_y = train_x, train_y
    mean = train_x.mean(dim=0, keepdim=True)
    std = train_x.std(dim=0, keepdim=True).clamp_min(1e-5)
    train_x = (train_x - mean) / std
    test_x = (test_x - mean) / std
    classifier = nn.Linear(features.shape[1], classes)
    optimizer = torch.optim.Adam(classifier.parameters(), lr=0.05)
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = torch.nn.functional.cross_entropy(classifier(train_x), train_y)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        return float((classifier(test_x).argmax(1) == test_y).float().mean())


def representation_probes(
    shared: torch.Tensor,
    private: torch.Tensor,
    scenarios: torch.Tensor,
    links: list[str],
    *,
    seeds: list[int],
    steps: int,
    split: float,
) -> dict[str, float]:
    """共享/私有表征对链路与场景的可分性（RQ6 解耦诊断）。

    期望模式：共享表征几乎不含链路信息（接近 1/len(links)），
    私有表征在链路分类上显著高于随机，场景信息主要在共享表征中。
    """
    samples = shared.shape[0]
    link_labels = torch.arange(len(links)).repeat(samples)
    scenario_labels = scenarios.unsqueeze(1).expand(-1, len(links)).reshape(-1)
    scenario_classes = int(scenarios.max().item()) + 1
    shared_flat = shared.reshape(-1, shared.shape[-1])
    private_flat = private.reshape(-1, private.shape[-1])
    values: dict[str, float] = {}
    for name, features, labels, classes in (
        ("shared_link", shared_flat, link_labels, len(links)),
        ("private_link", private_flat, link_labels, len(links)),
        ("shared_scenario", shared_flat, scenario_labels, scenario_classes),
        ("private_scenario", private_flat, scenario_labels, scenario_classes),
    ):
        accuracy = [
            probe_accuracy(features, labels, classes, seed=seed, steps=steps, split=split)
            for seed in seeds
        ]
        values[name] = float(np.mean(accuracy))
        values[name + "_std"] = float(np.std(accuracy))
    return values


def simplex_weights(models: int, step: int) -> list[np.ndarray]:
    """生成和为 1 的权重网格（步长 1/step）。"""
    candidates = []
    for values in itertools.product(range(step + 1), repeat=models):
        if sum(values) == step:
            candidates.append(np.asarray(values, dtype=np.float64) / step)
    return candidates


def best_simplex_weights(
    predictions: np.ndarray,
    target: np.ndarray,
    candidates: list[np.ndarray],
) -> tuple[np.ndarray, float]:
    """在验证集上按 MSE 挑选单链路最优集成权重。

    ``predictions`` 形状 (N, H, 4, M)，``target`` 形状 (N, H, 4)。
    """
    best_loss = float("inf")
    best = None
    for weight in candidates:
        fused = np.sum(predictions * weight, axis=-1)
        loss = float(np.mean((fused - target) ** 2))
        if loss < best_loss:
            best_loss, best = loss, weight
    if best is None:
        raise ValueError("没有可用的集成权重候选")
    return best, best_loss


def paired_difference(
    treatment: np.ndarray,
    control: np.ndarray,
    *,
    resamples: int = 10000,
    seed: int = 0,
) -> dict:
    """配对差异统计：``treatment − control``（负值表示 treatment 更好）。

    返回：
    - ``mean_diff``：跨种子平均差；
    - ``ci_low`` / ``ci_high``：均值差的 95% 百分位 bootstrap 区间；
    - ``p_value``：精确符号翻转置换检验（n ≤ 12 时穷举全部 2^n 种翻转，
      n = 5 时最小可达 p = 0.0625）；
    - ``wins`` / ``losses``：treatment 更优 / 更差的种子数；
    - ``differences``：逐种子差值，便于作图与复核。
    """
    diff = np.asarray(treatment, dtype=np.float64) - np.asarray(control, dtype=np.float64)
    if diff.ndim != 1:
        raise ValueError("配对差异需要一维数组（每个种子一个值）")
    count = int(diff.size)
    if count == 0:
        raise ValueError("没有可配对的种子")
    observed = float(diff.mean())
    absolute = np.abs(diff)
    rng = np.random.default_rng(seed)
    if count <= 12:
        signs = np.array(list(itertools.product((1.0, -1.0), repeat=count)))
    else:
        signs = rng.choice((-1.0, 1.0), size=(resamples, count))
    permuted = (signs * absolute).mean(axis=1)
    p_value = float(np.mean(np.abs(permuted) >= abs(observed) - 1e-15))
    bootstrap = diff[rng.integers(0, count, size=(resamples, count))].mean(axis=1)
    return {
        "mean_diff": observed,
        "ci_low": float(np.percentile(bootstrap, 2.5)),
        "ci_high": float(np.percentile(bootstrap, 97.5)),
        "p_value": p_value,
        "wins": int((diff < 0).sum()),
        "losses": int((diff > 0).sum()),
        "seeds": count,
        "differences": diff.tolist(),
    }

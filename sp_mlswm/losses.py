"""损失函数：Gaussian NLL 与私有物理约束。

原包同一组物理公式被写了三遍（物理包 ``physics_loss``、RQ5 ``_physics_terms``、
物理包 ``evaluate`` 里的残差重算）。这里收敛为一组“逐链路分量”函数，
训练损失与评估残差都从它派生，保证公式只有一处。
"""

from __future__ import annotations

import torch

# 物理分量固定顺序（与权重表、报告字段一致）
COMPONENTS = ("supervision", "capacity", "path", "queue", "range")

# 物理观测量与归一化尺度（把量纲差异压到同一数量级）
FIELD_SCALES = (
    ("snr_db", 50.0),
    ("path_loss_db", 250.0),
    ("queue_backlog", 500.0),
    ("service_rate", 200.0),
    ("packet_loss", 1.0),
)


def gaussian_nll(
    output: dict,
    targets: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    links: list[int] | None = None,
) -> torch.Tensor:
    """逐链路归一化高斯负对数似然，返回形状 (n_selected,)。

    先把目标与预测都标准化，方差同步缩放（log_var − 2·log std），
    因此各链路 NMSE 量级差异不会主导总损失。
    """
    names = list(output["links"])
    indexes = range(len(names)) if links is None else list(links)
    losses = []
    for index in indexes:
        name = names[index]
        target = (targets[:, index] - mean[index]) / std[index]
        predicted = (output["links"][name]["mean"] - mean[index]) / std[index]
        logvar = output["links"][name]["log_variance"] - 2.0 * torch.log(std[index])
        variance = torch.exp(logvar).clamp(min=1e-6)
        losses.append(0.5 * (logvar + (target - predicted).pow(2) / variance).mean())
    if not losses:
        raise ValueError("gaussian_nll 至少需要一条链路")
    return torch.stack(losses)


def _future(field: torch.Tensor, link: int, pred_len: int) -> torch.Tensor:
    return field[:, link, -pred_len:]


def physics_components(
    output: dict,
    batch: dict,
    indexes: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """逐链路物理残差，返回 ``{分量: (n_selected,)}``。

    五个分量：
    supervision  物理观测量监督误差（归一化 MSE）
    capacity     香农容量一致性（预测容量不得超过可达速率）
    path         路径损耗一致性（SNR = Tx − PL − Noise）
    queue        队列递推一致性（Q_t = relu(Q_{t−1} − 服务 + 到达)）
    range        丢包率值域约束 ([0,1])
    """
    names = list(output["links"])
    if not names or "physics" not in output["links"][names[0]]:
        raise ValueError("模型未输出物理头（physics=True 才能计算物理残差）")
    pred_len = output["links"][names[0]]["mean"].shape[1]
    selected = range(len(names)) if indexes is None else list(indexes)
    parts: dict[str, list[torch.Tensor]] = {key: [] for key in COMPONENTS}

    for index in selected:
        name = names[index]
        predicted = output["links"][name]["physics"]["mean"]
        observed = torch.stack(
            [_future(batch["physics"][field], index, pred_len) / scale for field, scale in FIELD_SCALES],
            dim=-1,
        )
        # 逐分量用标量除法（与原始实现同式）：CUDA 上"除以标量"与"除以广播张量"
        # 的舍入路径不同，混用会让同一种子的结果漂移 ~1e-2 NMSE。
        normalized = torch.stack(
            [predicted[..., position] / scale for position, (_, scale) in enumerate(FIELD_SCALES)],
            dim=-1,
        )
        parts["supervision"].append((normalized - observed).pow(2).mean())

        shannon = torch.log2(
            1 + torch.pow(10.0, predicted[..., 0].clamp(-50.0, 100.0) / 10.0)
        ).clamp(max=10)
        parts["capacity"].append(
            torch.relu(output["links"][name]["mean"][..., 1] - shannon).mean()
        )

        tx_power = _future(batch["physics"]["tx_power_dbm"], index, pred_len)
        noise = _future(batch["physics"]["noise_floor_dbm"], index, pred_len)
        expected_snr = tx_power - predicted[..., 1] - noise
        parts["path"].append(((predicted[..., 0] - expected_snr).abs() / 50.0).mean())

        queue = batch["physics"]["queue_backlog"][:, index]
        expected_queue = torch.relu(
            queue[:, -pred_len - 1 : -1]
            - _future(batch["physics"]["service_rate"], index, pred_len)
            + _future(batch["physics"]["arrival_rate"], index, pred_len)
        )
        parts["queue"].append(((predicted[..., 2] - expected_queue).abs() / 500.0).mean())

        parts["range"].append(
            torch.relu(predicted[..., 4] - 1).mean() + torch.relu(-predicted[..., 4]).mean()
        )

    return {key: torch.stack(values) for key, values in parts.items()}


def physics_loss(
    output: dict,
    batch: dict,
    weights: dict[str, float],
    links: list[int] | None = None,
) -> dict[str, torch.Tensor]:
    """加权物理损失；返回各分量均值与 ``total``。"""
    components = physics_components(output, batch, links)
    means = {key: value.mean() for key, value in components.items()}
    means["total"] = sum(weights[key] * means[key] for key in COMPONENTS)
    return means


def physics_weights(config, scale: float | None = None) -> dict[str, float]:
    """从配置取物理权重表；``scale`` 覆盖总损失系数（BiGRU 版用 0.02）。"""
    settings = config.section("physics")
    weights = {key: float(value) for key, value in settings["weights"].items()}
    weights["_weight"] = float(settings["weight"] if scale is None else scale)
    return weights

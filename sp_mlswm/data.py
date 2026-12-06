"""数据层：五链路物理启发仿真 + 物理观测量 + episode 划分 + 三种测试视图。

原包把数据拆成两套：
``sp_mlswm_gated_graph.data``（基础信号 + DataBundle + EpisodeDataset + split）
和 ``sp_mlswm_physics_gated.data``（在基础包之上再算 12 个物理量，另建
PhysicsBundle / PhysicsEpisodeDataset / PhysicsConfig）。
两者其实是同一批 episode 的两层视图，这里合并为单一 ``ExperimentData``：
基础信号与物理观测量一次生成、一起携带，训练时按需取用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import Dataset

from .config import Config

# ---------------------------------------------------------------------------
# 链路物理常数（五条链路：fiber / microwave / 5g / satellite / mesh）
# 注意：这些常量保持 float64（与原实现一致），生成结果的舍入才与原实现逐比特一致。
# ---------------------------------------------------------------------------
BASE_CAPACITY = np.array([8.5, 5.2, 6.1, 4.0, 4.5])
BASE_LATENCY = np.array([2.0, 8.0, 12.0, 35.0, 18.0])
DEGRADATION_SENSITIVITY = np.array([0.25, 0.82, 0.78, 0.92, 0.86])
QUALITY_NONLINEARITY = np.array([1.15, 1.65, 1.50, 1.80, 1.70])
PRIVATE_FREQUENCY = np.array([0.55, 1.10, 1.65, 0.85, 1.35])

# 六个场景的退化严重度终点（normal / sandstorm / blockage / thermal / uav / coupled）
SCENARIO_SEVERITY = (0.08, 0.62, 0.72, 0.42, 0.50, 0.88)

# 物理层链路参数
BANDWIDTH_HZ = np.array([10e9, 40e6, 100e6, 50e6, 20e6], dtype=np.float32)
TX_POWER_DBM = np.array([2.0, 27.0, 33.0, 50.0, 20.0], dtype=np.float32)
NOISE_FLOOR_DBM = np.array([-42.0, -96.0, -101.0, -128.0, -80.0], dtype=np.float32)
BASE_SNR_DB = np.array([35.0, 22.0, 20.0, 12.0, 17.0], dtype=np.float32)
BASE_PATH_LOSS_DB = np.array([1.0, 55.0, 70.0, 145.0, 82.0], dtype=np.float32)
PHYSICAL_SENSITIVITY = np.array([0.2, 0.8, 0.75, 1.0, 0.85], dtype=np.float32)
BASE_ARRIVAL_RATE = np.array([55.0, 14.0, 32.0, 8.0, 18.0], dtype=np.float32)

# 链路邻接矩阵（fiber-microwave-5g 为一簇，satellite-mesh 与 5g 相连）
ADJACENCY = np.array(
    [
        [1, 1, 1, 0, 0],
        [1, 1, 1, 1, 0],
        [1, 1, 1, 1, 1],
        [0, 1, 1, 1, 1],
        [0, 0, 1, 1, 1],
    ],
    dtype=np.float32,
)


@dataclass
class ExperimentData:
    """一次实验的全部数据（episode 维度对齐）。"""

    values: torch.Tensor                      # (E, L, T, F) 归一化后的输入特征
    targets: torch.Tensor                     # (E, L, H, 4) quality / capacity / outage / latency
    scenario: torch.Tensor                    # (E,) 场景编号
    adjacency: torch.Tensor                   # (E, L, L)
    physics: dict[str, torch.Tensor]          # 每个物理量 (E, L, T)

    def __len__(self) -> int:
        return int(self.values.shape[0])


@dataclass(frozen=True)
class Split:
    """按 episode 分层的训练 / 验证 / 测试索引。"""

    train: np.ndarray
    validation: np.ndarray
    test: np.ndarray

    def counts(self) -> dict[str, int]:
        return {
            "train": int(len(self.train)),
            "validation": int(len(self.validation)),
            "test": int(len(self.test)),
        }


class EpisodeDataset(Dataset):
    """单 episode 样本：基础输入 + 目标 + 场景 + 邻接 + 物理观测量。"""

    def __init__(self, data: ExperimentData, indices: np.ndarray) -> None:
        self.data = data
        self.indices = torch.from_numpy(np.asarray(indices, dtype=np.int64))

    def __len__(self) -> int:
        return int(self.indices.numel())

    def __getitem__(self, index: int) -> dict:
        i = int(self.indices[index])
        return {
            "values": self.data.values[i],
            "targets": self.data.targets[i],
            "scenario": self.data.scenario[i],
            "adjacency": self.data.adjacency[i],
            "physics": {name: field[i] for name, field in self.data.physics.items()},
        }


class NoisyView(Dataset):
    """在输入侧注入指定 SNR 的高斯噪声（RQ4 低信噪比测试）。"""

    def __init__(self, base: EpisodeDataset, snr_db: float, seed: int) -> None:
        self.base = base
        self.snr_db = float(snr_db)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        sample = self.base[index]
        generator = torch.Generator().manual_seed(self.seed + index)
        ratio = 10 ** (-self.snr_db / 20.0)
        values = sample["values"]
        rms = values.pow(2).mean(dim=(0, 1)).sqrt().clamp_min(1e-5)
        noise = torch.randn(values.shape, generator=generator) * rms * ratio
        return {**sample, "values": values + noise}


class LinkMaskView(Dataset):
    """把目标链路的输入置零，模拟"从未见过该链路"（RQ5 留一链路）。

    ``feature_indices`` 为空时置零整条链路；给定索引时只置零这些特征，
    从而在 ``c_t`` 路由下保留公共因子（它是全网可观测的）。
    """

    def __init__(
        self,
        base: EpisodeDataset,
        link_index: int,
        hide: bool = True,
        feature_indices: list[int] | None = None,
    ) -> None:
        self.base = base
        self.link_index = int(link_index)
        self.hide = bool(hide)
        self.feature_indices = list(feature_indices) if feature_indices else None

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        sample = self.base[index]
        if not self.hide:
            return sample
        values = sample["values"].clone()
        if self.feature_indices is None:
            values[self.link_index].zero_()
        else:
            values[self.link_index][..., self.feature_indices] = 0.0
        return {**sample, "values": values}


class MissingView(Dataset):
    """随机置零给定比例的输入元素，模拟缺失数据（E4 缺失实验）。"""

    def __init__(self, base: EpisodeDataset, rate: float, seed: int = 0) -> None:
        self.base = base
        self.rate = float(rate)
        self.seed = int(seed)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int) -> dict:
        sample = self.base[index]
        generator = torch.Generator().manual_seed(self.seed + index)
        values = sample["values"]
        keep = (torch.rand(values.shape, generator=generator) >= self.rate).float()
        return {**sample, "values": values * keep}


def filter_scenarios(indices: np.ndarray, scenario: torch.Tensor, allowed: list[int]) -> np.ndarray:
    """保留场景编号属于 ``allowed`` 的 episode 索引。"""
    labels = scenario.numpy()
    mask = np.isin(labels[indices], np.asarray(allowed, dtype=np.int64))
    return np.sort(indices[mask])


def split_indices(data: ExperimentData, config: Config) -> Split:
    """按场景分层、按 episode 切分 train/validation/test（默认 70/15/15）。"""
    settings = config.section("data")["split"]
    train_share = float(settings["train"])
    validation_share = float(settings["validation"])
    rng = np.random.default_rng(int(settings["seed"]))
    groups: dict[int, list[int]] = {}
    for index, label in enumerate(data.scenario.tolist()):
        groups.setdefault(int(label), []).append(index)
    train: list[int] = []
    validation: list[int] = []
    test: list[int] = []
    for indexes in groups.values():
        permutation = rng.permutation(indexes)
        train_end = int(train_share * len(indexes))
        validation_end = int((train_share + validation_share) * len(indexes))
        train.extend(permutation[:train_end])
        validation.extend(permutation[train_end:validation_end])
        test.extend(permutation[validation_end:])
    return Split(
        train=np.asarray(sorted(train), dtype=np.int64),
        validation=np.asarray(sorted(validation), dtype=np.int64),
        test=np.asarray(sorted(test), dtype=np.int64),
    )


def target_stats(data: ExperimentData, indices: np.ndarray, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """只用训练集统计每个链路、每个目标的均值/标准差（归一化损失用）。

    刻意在 CPU 上计算再搬到设备：GPU 归约的 float32 舍入与 CPU 不同，
    会让同一种子的结果产生 ~1e-5 的偏差并随训练放大。
    """
    targets = data.targets[torch.from_numpy(indices)]
    mean = targets.mean(dim=(0, 2))
    std = targets.std(dim=(0, 2)).clamp_min(1e-4)
    return mean.to(device), std.to(device)


# ---------------------------------------------------------------------------
# 生成
# ---------------------------------------------------------------------------
def _simulate_links(config: Config) -> dict[str, np.ndarray]:
    """共享退化 + 每链路私有差异 → 健康度/容量/中断/时延四条基础信号。"""
    links = config.links
    scenarios = config.scenarios
    settings = config.section("data")
    per_scenario = int(settings["episodes_per_scenario"])
    steps = int(settings["transitions"])
    seq_len = int(settings["seq_len"])
    pred_len = int(settings["pred_len"])
    feature_size = int(config.section("model")["feature_size"])
    common_share = float(settings["common_share"])
    private_share = float(settings["private_share"])
    if feature_size != 8:
        raise ValueError("feature_size 固定为 8（4 个任务特征 + 4 个共享/私有辅助特征）")
    if len(scenarios) > len(SCENARIO_SEVERITY):
        raise ValueError("场景数量超过内置严重度表长度")

    rng = np.random.default_rng(int(settings["seed"]))
    time = np.linspace(0, 1, steps, dtype=np.float32)
    links_count = len(links)
    num_episodes = per_scenario * len(scenarios)

    values = np.zeros((num_episodes, links_count, seq_len, feature_size), dtype=np.float32)
    targets = np.zeros((num_episodes, links_count, pred_len, 4), dtype=np.float32)
    sensor_augmented = bool(settings.get("sensor_augmented", False))
    sensor = np.zeros((num_episodes, links_count, steps), dtype=np.float32)
    scenario_ids = np.zeros(num_episodes, dtype=np.int64)

    episode = 0
    for scenario_index in range(len(scenarios)):
        severity = np.linspace(0.02, SCENARIO_SEVERITY[scenario_index], steps)
        for _ in range(per_scenario):
            common = np.clip(
                0.82 * severity
                + 0.18
                * (
                    0.5
                    + 0.5
                    * np.sin(
                        2 * np.pi * (0.6 + 0.15 * rng.random()) * time
                        + rng.uniform(0, 2 * np.pi)
                    )
                )
                + rng.normal(0, 0.02, steps),
                0,
                1,
            ).astype(np.float32)
            scenario_ids[episode] = scenario_index
            for link_index in range(links_count):
                private = np.clip(
                    0.72
                    * (
                        0.5
                        + 0.5
                        * np.sin(
                            2 * np.pi * PRIVATE_FREQUENCY[link_index] * time
                            + rng.uniform(0, 2 * np.pi)
                        )
                    )
                    + 0.28 * rng.random(steps)
                    + 0.08 * rng.standard_normal(steps),
                    0,
                    1,
                ).astype(np.float32)
                common_health = 1 - DEGRADATION_SENSITIVITY[link_index] * common
                latent = np.zeros(steps, dtype=np.float32)
                if sensor_augmented:
                    latent[0] = rng.normal(0.0, 0.35)
                    for step in range(1, steps):
                        latent[step] = 0.85 * latent[step - 1] + 0.25 * rng.normal()
                    latent = np.clip(latent, -2.0, 2.0)
                    sensor[episode, link_index] = latent
                health = np.clip(
                    common_share * common_health + private_share * (1 - private_share * private),
                    0,
                    1,
                )
                quality = np.clip(health ** QUALITY_NONLINEARITY[link_index], 0, 0.995)
                if sensor_augmented:
                    snr_true = (
                        BASE_SNR_DB[link_index]
                        + 20.0 * health
                        - 8.0 * private
                        - 12.0 * PHYSICAL_SENSITIVITY[link_index] * common
                        - 8.0 * latent
                    )
                    shannon = np.log2(1.0 + np.power(10.0, snr_true / 10.0))
                    arrival_t = BASE_ARRIVAL_RATE[link_index] * (0.35 + 0.65 * common)
                    service_t = np.maximum(health * 40.0, 1.0)
                    backlog = np.zeros(steps, dtype=np.float32)
                    for step in range(1, steps):
                        backlog[step] = max(
                            backlog[step - 1] + arrival_t[step - 1] - service_t[step - 1],
                            0.0,
                        )
                    capacity = np.clip(
                        np.minimum(
                            BASE_CAPACITY[link_index]
                            * quality
                            * (0.92 + 0.08 * private)
                            * (1.0 - 0.10 * latent),
                            0.32 * shannon,
                        ),
                        0,
                        10,
                    )
                else:
                    capacity = np.clip(
                        BASE_CAPACITY[link_index]
                        * quality
                        * (0.92 + 0.08 * private),
                        0,
                        10,
                    )
                outage = np.clip(
                    0.025
                    + 0.72 * common
                    + 0.10 * private * DEGRADATION_SENSITIVITY[link_index]
                    + 0.08 * latent,
                    0,
                    0.98,
                )
                latency = (
                    BASE_LATENCY[link_index]
                    * (1 + 2.8 * common * DEGRADATION_SENSITIVITY[link_index])
                    * (0.85 + 0.30 * private)
                    * (1.0 + 0.35 * latent)
                )
                if sensor_augmented:
                    latency = latency * (1.0 + 0.004 * backlog)
                # 特征列约定（供模型路由使用）：
                # 0 health / 1 capacity / 2 outage / 3 latency  —— 链路特异观测量
                # 4 private latent / 5 common latent(c_t) / 6,7 链路相位与频率
                # 默认路由把 0-3 送共享编码器、4-7 送私有适配器（原实现）；
                # 优化配置把 c_t(5) 送共享编码器，其余 7 列送私有适配器。
                values[episode, link_index, :, 0] = health[:seq_len]
                values[episode, link_index, :, 1] = capacity[:seq_len] / 10.0
                values[episode, link_index, :, 2] = outage[:seq_len]
                values[episode, link_index, :, 3] = latency[:seq_len] / 300.0
                values[episode, link_index, :, 4] = private[:seq_len]
                values[episode, link_index, :, 5] = common[:seq_len]
                values[episode, link_index, :, 6] = np.sin(2 * np.pi * time + link_index)[:seq_len]
                values[episode, link_index, :, 7] = np.cos(
                    2 * np.pi * PRIVATE_FREQUENCY[link_index] * time
                )[:seq_len]
                targets[episode, link_index] = np.stack(
                    (
                        quality[-pred_len:],
                        capacity[-pred_len:],
                        outage[-pred_len:],
                        latency[-pred_len:],
                    ),
                    axis=-1,
                )
            episode += 1
    return {
        "values": values,
        "targets": targets,
        "scenario": scenario_ids,
        "sensor": sensor,
    }


def _derive_physics(
    values: np.ndarray,
    sensor: np.ndarray | None = None,
) -> dict[str, torch.Tensor]:
    """由基础信号派生 10 个物理观测量（SNR/路径损耗/队列/丢包…），供物理约束使用。"""
    common = values[..., 5]
    private = values[..., 4]
    health = values[..., 0]
    episodes, links, steps, _ = values.shape

    snr = np.empty((episodes, links, steps), dtype=np.float32)
    path_loss = np.empty_like(snr)
    blockage = np.empty_like(snr)
    queue = np.zeros_like(snr)
    arrival = np.empty_like(snr)
    service = np.empty_like(snr)
    packet_loss = np.empty_like(snr)

    for link in range(links):
        snr[:, link] = (
            BASE_SNR_DB[link]
            + 20.0 * health[:, link]
            - 8.0 * private[:, link]
            - 12.0 * PHYSICAL_SENSITIVITY[link] * common[:, link]
        )
        path_loss[:, link] = (
            BASE_PATH_LOSS_DB[link]
            + 25.0 * (1.0 - health[:, link])
            + 12.0 * PHYSICAL_SENSITIVITY[link] * common[:, link]
        )
        blockage[:, link] = np.clip(PHYSICAL_SENSITIVITY[link] * common[:, link], 0.0, 1.0)
        service[:, link] = np.maximum(health[:, link] * (40.0 if sensor is not None else 90.0), 1.0)
        arrival[:, link] = BASE_ARRIVAL_RATE[link] * (0.35 + 0.65 * common[:, link])
        queue[:, link, 0] = 2.0 + 5.0 * common[:, link, 0]
        for step in range(1, steps):
            queue[:, link, step] = np.clip(
                queue[:, link, step - 1] + arrival[:, link, step - 1] - service[:, link, step - 1],
                0.0,
                500.0,
            )
        packet_loss[:, link] = np.clip(
            0.005 + 0.15 * blockage[:, link] + 0.08 * (1.0 - health[:, link]), 0.0, 1.0
        )

    def constant(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(
            np.broadcast_to(array[None, :, None], (episodes, links, steps)).copy()
        )

    payload = {
        "snr_db": torch.from_numpy(snr),
        "path_loss_db": torch.from_numpy(path_loss),
        "blockage": torch.from_numpy(blockage),
        "queue_backlog": torch.from_numpy(queue),
        "arrival_rate": torch.from_numpy(arrival),
        "service_rate": torch.from_numpy(service),
        "packet_loss": torch.from_numpy(packet_loss),
        "bandwidth_hz": constant(BANDWIDTH_HZ),
        "tx_power_dbm": constant(TX_POWER_DBM),
        "noise_floor_dbm": constant(NOISE_FLOOR_DBM),
    }
    if sensor is not None:
        observed = sensor[:, :, :steps]
        noise = np.random.default_rng(2026).normal(0.0, 0.05, observed.shape)
        payload["sensor_load"] = torch.from_numpy((observed + noise).astype(np.float32))
        payload["sensor_snr"] = torch.from_numpy(
            (snr - 8.0 * observed + 0.4 * noise).astype(np.float32)
        )
        payload["sensor_queue"] = torch.from_numpy(
            (queue + 60.0 * np.maximum(observed, 0.0) + 20.0 * noise).astype(np.float32)
        )
    return payload


def build_dataset(config: Config) -> ExperimentData:
    """确定性生成 6 场景 × N episode 的五链路数据（同一 seed 必得同一份数据）。"""
    signals = _simulate_links(config)
    values = signals["values"]
    episodes = values.shape[0]
    sensor = (
        signals.get("sensor")
        if config.section("data").get("sensor_augmented", False)
        else None
    )
    return ExperimentData(
        values=torch.from_numpy(values),
        targets=torch.from_numpy(signals["targets"]),
        scenario=torch.from_numpy(signals["scenario"]),
        adjacency=torch.from_numpy(np.tile(ADJACENCY, (episodes, 1, 1))),
        physics=_derive_physics(values, sensor),
    )

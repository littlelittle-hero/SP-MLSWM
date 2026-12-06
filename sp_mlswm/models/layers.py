"""神经网络构件：适配器、频谱编码、图注意力、门控、解码器。

这些层原先分散在 ``gated_graph.model`` / ``physics_gated.model`` /
``bigru.model`` / ``baselines.models`` 中且被交叉 import，现在只保留一份。
"""

from __future__ import annotations

import torch
from torch import nn

# Observed physical covariates used by the private physics branch.  Only the
# most recent PHYSICS_WINDOW steps are used, so the encoder never sees future
# targets.
PHYSICS_FIELDS = (
    "snr_db",
    "path_loss_db",
    "queue_backlog",
    "service_rate",
    "arrival_rate",
    "packet_loss",
    "tx_power_dbm",
    "noise_floor_dbm",
)
PHYSICS_SCALES = (50.0, 250.0, 500.0, 200.0, 100.0, 1.0, 50.0, 100.0)
PHYSICS_WINDOW = 3
PHYSICS_SCALE_MAP = dict(zip(PHYSICS_FIELDS, PHYSICS_SCALES))
SENSOR_FIELDS = PHYSICS_FIELDS + ("sensor_load", "sensor_snr", "sensor_queue")
SENSOR_SCALES = PHYSICS_SCALES + (2.0, 50.0, 500.0)
SENSOR_SCALE_MAP = dict(zip(SENSOR_FIELDS, SENSOR_SCALES))


class LinkAdapter(nn.Module):
    """把原始特征投影到隐空间（共享输入与私有输入各有一套）。"""

    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class SpectralEncoder(nn.Module):
    """频谱门控 + 时间卷积：模拟 SCA-LLM 的多光谱注意力思路。"""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.spectral_gate = nn.Sequential(
            nn.Linear(hidden + 1, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.Sigmoid(),
        )
        self.conv = nn.Conv1d(hidden, hidden, 3, padding=1)
        self.norm1 = nn.LayerNorm(hidden)
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        magnitude = torch.abs(torch.fft.rfft(x, dim=1)).mean(dim=1, keepdim=True)
        magnitude = magnitude.mean(dim=-1, keepdim=True).expand(-1, x.shape[1], -1)
        gated = x * self.spectral_gate(torch.cat((x, magnitude), dim=-1))
        x = self.norm1(x + self.dropout(gated))
        x = x + self.dropout(self.conv(x.permute(0, 2, 1)).permute(0, 2, 1))
        return self.norm2(x)


class HybridTemporalEncoder(nn.Module):
    """BiGRU + 残差频谱支（BiGRU+SCA 强时序版本）。"""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.gru = nn.GRU(hidden, hidden // 2, num_layers=1, batch_first=True, bidirectional=True)
        self.spectral = SpectralEncoder(hidden, dropout)
        self.spectral_projection = nn.Linear(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        recurrent, _ = self.gru(values)
        spectral = self.spectral(values)
        return self.norm(recurrent + self.dropout(self.spectral_projection(spectral)))


class GraphBlock(nn.Module):
    """带邻接掩码的多头注意力图块（跨链路消息）。"""

    def __init__(self, hidden: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_dim = hidden // heads
        self.qkv = nn.Linear(hidden, hidden * 3)
        self.projection = nn.Linear(hidden, hidden)
        self.norm1 = nn.LayerNorm(hidden)
        self.ffn = nn.Sequential(
            nn.Linear(hidden, hidden * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, hidden),
        )
        self.norm2 = nn.LayerNorm(hidden)
        self.dropout = nn.Dropout(dropout)

    def forward(self, nodes: torch.Tensor, adjacency: torch.Tensor) -> torch.Tensor:
        batch, links, _ = nodes.shape
        qkv = self.qkv(nodes).reshape(batch, links, 3, self.heads, self.head_dim)
        query, key, value = qkv.permute(2, 0, 3, 1, 4)
        logits = query @ key.transpose(-1, -2) / (self.head_dim ** 0.5)
        logits = logits + (adjacency - 1.0).unsqueeze(1)
        messages = (torch.softmax(logits, dim=-1) @ value).transpose(1, 2).reshape(batch, links, -1)
        nodes = self.norm1(nodes + self.dropout(self.projection(messages)))
        return self.norm2(nodes + self.dropout(self.ffn(nodes)))


class GatedGraphLayer(nn.Module):
    """图消息按链路、按场景门控：h_l ← h_l + g_l · (graph(h)_l − h_l)。"""

    def __init__(
        self,
        links: list[str],
        hidden: int,
        heads: int,
        dropout: float,
        gate_bias: float,
        zero_init: bool = False,
    ) -> None:
        super().__init__()
        self.graph = GraphBlock(hidden, heads, dropout)
        self.alpha = nn.Parameter(torch.zeros(1)) if zero_init else None
        self.gates = nn.ModuleDict(
            {
                link: nn.Sequential(
                    nn.Linear(hidden * 2, hidden // 2),
                    nn.GELU(),
                    nn.Linear(hidden // 2, 1),
                )
                for link in links
            }
        )
        for gate in self.gates.values():
            nn.init.constant_(gate[-1].bias, gate_bias)

    def forward(
        self,
        nodes: torch.Tensor,
        adjacency: torch.Tensor,
        scenario_context: torch.Tensor,
        links: list[str],
        scenario_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        graph_nodes = self.graph(nodes, adjacency)
        gate_values = []
        updated = []
        scale = torch.tanh(self.alpha) if self.alpha is not None else 1.0
        for index, link in enumerate(links):
            logits = self.gates[link](torch.cat((nodes[:, index], scenario_context), dim=-1))
            if scenario_gate is not None:
                logits = logits + scenario_gate
            gate = torch.sigmoid(logits)
            gate_values.append(gate)
            updated.append(
                nodes[:, index] + scale * gate * (graph_nodes[:, index] - nodes[:, index])
            )
        return torch.stack(updated, dim=1), torch.stack(gate_values, dim=1).squeeze(-1)


class TaskDecoder(nn.Module):
    """共享基础解码器：输出 4 个任务目标的均值与对数方差。"""

    def __init__(self, hidden: int, pred_len: int, dropout: float) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.trunk = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.mean = nn.Linear(hidden, pred_len * 4)
        self.logvar = nn.Linear(hidden, pred_len * 4)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.trunk(x)
        return (
            self.mean(hidden).reshape(-1, self.pred_len, 4),
            self.logvar(hidden).reshape(-1, self.pred_len, 4),
        )


class PrivateResidualDecoder(nn.Module):
    """私有残差解码器；``physics=True`` 时额外挂 5 个私有物理头。"""

    def __init__(
        self,
        hidden: int,
        pred_len: int,
        dropout: float,
        physics: bool,
        physics_fuse: bool = False,
        physics_dim: int = 24,
        physics_prior: bool = False,
        physics_aux: bool = False,
    ) -> None:
        super().__init__()
        self.pred_len = pred_len
        self.physics = bool(physics)
        self.trunk = nn.Sequential(
            nn.LayerNorm(hidden),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.task_mean = nn.Linear(hidden, pred_len * 4)
        self.task_logvar = nn.Linear(hidden, pred_len * 4)
        for layer in (self.task_mean, self.task_logvar):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        if physics_fuse:
            self.physics_encoder = nn.Sequential(
                nn.Linear(physics_dim, hidden),
                nn.GELU(),
                nn.Linear(hidden, hidden // 2),
            )
            self.physics_fuse = nn.Linear(hidden + hidden // 2, hidden)
            nn.init.zeros_(self.physics_fuse.weight)
            nn.init.zeros_(self.physics_fuse.bias)
            self.physics_aux_head = (
                nn.Linear(hidden // 2, pred_len * 4) if physics_aux else None
            )
        else:
            self.physics_encoder = None
            self.physics_fuse = None
            self.physics_aux_head = None
        if physics_prior:
            self.prior_scale = nn.Parameter(torch.ones(4))
            self.prior_bias = nn.Parameter(torch.zeros(4))
            self.prior_gate = nn.Parameter(torch.tensor(-2.0))
        else:
            self.prior_scale = None
            self.prior_bias = None
            self.prior_gate = None
        if self.physics:
            self.physics_mean = nn.Linear(hidden, pred_len * 5)
            self.physics_logvar = nn.Linear(hidden, pred_len * 5)

    def forward(
        self,
        values: torch.Tensor,
        physics: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        hidden = self.trunk(values)
        if self.physics_fuse is not None and physics is not None:
            physics_embedding = self.physics_encoder(physics)
            hidden = hidden + self.physics_fuse(
                torch.cat((hidden, physics_embedding), dim=-1)
            )
            aux = (
                self.physics_aux_head(physics_embedding).reshape(-1, self.pred_len, 4)
                if self.physics_aux_head is not None
                else None
            )
        else:
            aux = None
        data_mean = self.task_mean(hidden).reshape(-1, self.pred_len, 4)
        if self.prior_gate is not None and prior is not None:
            scaled = prior * self.prior_scale + self.prior_bias
            gate = torch.sigmoid(self.prior_gate)
            data_mean = data_mean + gate * (scaled - data_mean)
        output = {
            "task_mean": data_mean,
            "task_logvar": self.task_logvar(hidden).reshape(-1, self.pred_len, 4),
        }
        if aux is not None:
            output["physics_aux"] = aux
        if self.physics:
            raw = self.physics_mean(hidden).reshape(-1, self.pred_len, 5)
            output["physics_mean"] = torch.stack(
                (
                    torch.nn.functional.softplus(raw[..., 0]) * 50.0,
                    torch.nn.functional.softplus(raw[..., 1]) * 250.0,
                    torch.nn.functional.softplus(raw[..., 2]) * 500.0,
                    torch.nn.functional.softplus(raw[..., 3]) * 200.0,
                    torch.sigmoid(raw[..., 4]),
                ),
                dim=-1,
            )
            output["physics_logvar"] = self.physics_logvar(hidden).reshape(-1, self.pred_len, 5).clamp(-8, 4)
        return output


def activate(raw: torch.Tensor) -> torch.Tensor:
    """把原始输出映射回物理值域：[0,1] 质量、[0,+∞) 容量/时延。"""
    return torch.stack(
        (
            torch.sigmoid(raw[..., 0]),
            torch.nn.functional.softplus(raw[..., 1]),
            torch.sigmoid(raw[..., 2]),
            torch.nn.functional.softplus(raw[..., 3]),
        ),
        dim=-1,
    )

"""五个强基线：LSTM / GRU / PatchTST / CrossLink-GAT / SCA-style+LinkEmbed。

原文件 ``sp_mlswm_baselines.models`` 不变结构，仅改为复用统一的层与解码器。
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .layers import GraphBlock, LinkAdapter, SpectralEncoder, TaskDecoder, activate

BASELINES = ("LSTM", "GRU", "PatchTST", "CrossLink-GAT", "SCA+LinkEmbed")


class RecurrentBaseline(nn.Module):
    """逐链路 BiLSTM / BiGRU + 独立解码器（链路间不共享参数）。"""

    def __init__(
        self,
        *,
        links: list[str],
        feature_size: int,
        hidden: int,
        pred_len: int,
        dropout: float,
        cell: str,
    ) -> None:
        super().__init__()
        self.links = list(links)
        self.pred_len = pred_len
        recurrent = nn.LSTM if cell == "lstm" else nn.GRU
        self.encoders = nn.ModuleDict(
            {
                link: recurrent(
                    feature_size,
                    hidden,
                    num_layers=1,
                    batch_first=True,
                    bidirectional=True,
                )
                for link in self.links
            }
        )
        self.decoders = nn.ModuleDict(
            {link: TaskDecoder(hidden * 2, pred_len, dropout) for link in self.links}
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        outputs = {}
        for link_index, link in enumerate(self.links):
            _, hidden = self.encoders[link](batch["values"][:, link_index])
            if isinstance(hidden, tuple):  # LSTM 返回 (h, c)
                hidden = hidden[0]
            token = torch.cat((hidden[-2], hidden[-1]), dim=-1)
            mean, logvar = self.decoders[link](token)
            outputs[link] = {"mean": activate(mean), "log_variance": logvar.clamp(-8, 4)}
        return {"links": outputs}


class PatchTSTBaseline(nn.Module):
    """逐链路 patch + Transformer 编码器 + 共享解码器 + 链路嵌入。"""

    def __init__(
        self,
        *,
        links: list[str],
        feature_size: int,
        hidden: int,
        heads: int,
        pred_len: int,
        dropout: float,
        patch_len: int = 4,
        stride: int = 2,
        layers: int = 2,
    ) -> None:
        super().__init__()
        self.links = list(links)
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.patch_embedding = nn.Linear(patch_len * feature_size, hidden)
        self.position = nn.Parameter(torch.randn(1, 8, hidden) * 0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=heads,
            dim_feedforward=hidden * 2,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=layers)
        self.link_embedding = nn.Parameter(torch.randn(1, len(self.links), hidden) * 0.02)
        self.decoder = TaskDecoder(hidden, pred_len, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        tokens = []
        for link_index in range(len(self.links)):
            patches = batch["values"][:, link_index].unfold(1, self.patch_len, self.stride)
            patches = self.patch_embedding(patches.flatten(start_dim=2))
            patches = patches + self.position[:, : patches.shape[1]]
            tokens.append(self.transformer(patches).mean(dim=1) + self.link_embedding[0, link_index])
        nodes = torch.stack(tokens, dim=1)
        mean, logvar = self.decoder(nodes)
        mean = mean.reshape(nodes.shape[0], len(self.links), self.pred_len, 4)
        logvar = logvar.reshape(nodes.shape[0], len(self.links), self.pred_len, 4)
        return {
            "links": {
                link: {
                    "mean": activate(mean[:, index]),
                    "log_variance": logvar[:, index].clamp(-8, 4),
                }
                for index, link in enumerate(self.links)
            }
        }


class CrossLinkGATBaseline(nn.Module):
    """逐链路编码 + 单层图注意力 + 共享解码器（无门控、无残差）。"""

    def __init__(
        self,
        *,
        links: list[str],
        feature_size: int,
        hidden: int,
        heads: int,
        pred_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.links = list(links)
        self.pred_len = pred_len
        self.adapters = nn.ModuleDict(
            {link: LinkAdapter(feature_size, hidden, dropout) for link in self.links}
        )
        self.encoders = nn.ModuleDict(
            {link: SpectralEncoder(hidden, dropout) for link in self.links}
        )
        self.graph = GraphBlock(hidden, heads, dropout)
        self.decoder = TaskDecoder(hidden, pred_len, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        nodes = torch.stack(
            [
                self.encoders[link](self.adapters[link](batch["values"][:, index])).mean(dim=1)
                for index, link in enumerate(self.links)
            ],
            dim=1,
        )
        nodes = self.graph(nodes, batch["adjacency"])
        mean, logvar = self.decoder(nodes)
        mean = mean.reshape(nodes.shape[0], len(self.links), self.pred_len, 4)
        logvar = logvar.reshape(nodes.shape[0], len(self.links), self.pred_len, 4)
        return {
            "links": {
                link: {
                    "mean": activate(mean[:, index]),
                    "log_variance": logvar[:, index].clamp(-8, 4),
                }
                for index, link in enumerate(self.links)
            }
        }


class SCALinkEmbedBaseline(nn.Module):
    """SCA 风格共享编码器 + 链路嵌入 + 共享解码器（无图、无残差）。"""

    def __init__(
        self,
        *,
        links: list[str],
        feature_size: int,
        hidden: int,
        pred_len: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.links = list(links)
        self.pred_len = pred_len
        self.adapter = LinkAdapter(feature_size, hidden, dropout)
        self.encoder = SpectralEncoder(hidden, dropout)
        self.link_embedding = nn.Parameter(torch.randn(1, len(self.links), hidden) * 0.02)
        self.decoder = TaskDecoder(hidden, pred_len, dropout)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        nodes = torch.stack(
            [
                self.encoder(self.adapter(batch["values"][:, index])).mean(dim=1)
                for index in range(len(self.links))
            ],
            dim=1,
        )
        nodes = nodes + self.link_embedding
        mean, logvar = self.decoder(nodes)
        mean = mean.reshape(nodes.shape[0], len(self.links), self.pred_len, 4)
        logvar = logvar.reshape(nodes.shape[0], len(self.links), self.pred_len, 4)
        return {
            "links": {
                link: {
                    "mean": activate(mean[:, index]),
                    "log_variance": logvar[:, index].clamp(-8, 4),
                }
                for index, link in enumerate(self.links)
            }
        }


def build_baseline(name: str, config) -> nn.Module:
    """按名称构造基线；超参与 SP-MLSWM 共用同一份配置。"""
    model_settings = config.section("model")
    common: dict[str, Any] = {
        "links": config.links,
        "feature_size": int(model_settings["feature_size"]),
        "hidden": int(model_settings["hidden_size"]),
        "pred_len": int(config.pred_len),
        "dropout": float(model_settings["dropout"]),
    }
    heads = int(model_settings["heads"])
    if name == "LSTM":
        return RecurrentBaseline(cell="lstm", **common)
    if name == "GRU":
        return RecurrentBaseline(cell="gru", **common)
    if name == "PatchTST":
        return PatchTSTBaseline(heads=heads, **common)
    if name == "CrossLink-GAT":
        return CrossLinkGATBaseline(heads=heads, **common)
    if name == "SCA+LinkEmbed":
        return SCALinkEmbedBaseline(**common)
    raise ValueError(f"unknown baseline: {name}; available: {BASELINES}")

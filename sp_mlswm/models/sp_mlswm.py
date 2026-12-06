"""统一的 SP-MLSWM 模型。

原包有三份几乎相同的实现：

* ``gated_graph.model.GatedResidualSPMLSWM``：variant ∈ {independent, shared_decoder, sp_gated}
* ``physics_gated.model.PhysicsGatedModel``：sp_gated + 私有物理头
* ``bigru.model.BiGRUPhysicsGatedModel``：sp_gated + 私有物理头 + BiGRU 时序编码

差别只有三个开关（编码器类型 / 是否物理头 / 图开闭 / 残差有无），因此合并成一个
``SPMLSWM``，由 ``variant`` + ``temporal`` + ``physics`` + ``graph`` 四个开关控制，
前向输出保持原三者的并集：

    {"links": {link: {mean, log_variance[, physics, residual_gate]}},
     "shared_representation", "private_representation",
     "decoder_representation", "graph_gates"}
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn

from .layers import (
    PHYSICS_FIELDS,
    PHYSICS_SCALES,
    PHYSICS_SCALE_MAP,
    PHYSICS_WINDOW,
    SENSOR_FIELDS,
    SENSOR_SCALE_MAP,
    GatedGraphLayer,
    HybridTemporalEncoder,
    LinkAdapter,
    PrivateResidualDecoder,
    SpectralEncoder,
    TaskDecoder,
    activate,
)

VARIANTS = ("independent", "shared_decoder", "sp_gated", "sp_private")
TEMPORALS = ("spectral", "bigru", "linear")
POOLINGS = ("mean", "last", "mean_last", "attention")


class SPMLSWM(nn.Module):
    """共享频谱编码 → 跨链路门控图 → 共享基座解码器 + 私有残差（+ 私有物理头）。"""

    def __init__(
        self,
        *,
        links: list[str],
        num_scenarios: int,
        feature_size: int,
        common_feature_count: int,
        hidden: int,
        heads: int,
        graph_layers: int,
        pred_len: int,
        dropout: float,
        residual_scale_init: float,
        graph_gate_init: float,
        variant: str = "sp_gated",
        temporal: str = "spectral",
        physics: bool = False,
        physics_adaptive: bool = False,
        physics_fuse: bool = False,
        physics_control: str = "none",
        physics_mode: str = "current",
        physics_prior: bool = False,
        physics_prior_mode: str = "current",
        physics_aux: bool = False,
        physics_aux_weight: float = 0.1,
        physics_fields: tuple[str, ...] | list[str] | None = None,
        physics_monotone: bool = False,
        physics_capacity_bound: bool = False,
        physics_capacity_scale: float = 0.32,
        graph: bool = True,
        graph_zero_init: bool = False,
        scenario_gate: bool = False,
        pooling: str = "mean",
        link_output_affine: bool = False,
        shared_feature_indices: tuple[int, ...] | list[int] | None = None,
        private_feature_indices: tuple[int, ...] | list[int] | None = None,
        use_link_embedding: bool = True,
        use_environment: bool = True,
        # --- testbed-only experimental options (paper code leaves these off) ---
        common_skip: bool = False,
        small_init: bool = False,
        decoder_scale: float = 1.0,
        clean_shared_decoder: bool = False,
        ct_concat: bool = False,
        linear_shared_head: bool = False,
        activations: bool = True,
    ) -> None:
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant: {variant}")
        if temporal not in TEMPORALS:
            raise ValueError(f"unknown temporal encoder: {temporal}")
        if pooling not in POOLINGS:
            raise ValueError(f"unknown pooling: {pooling}")

        self.links = list(links)
        self.variant = variant
        self.temporal = temporal
        self.pooling = pooling
        self.physics = bool(physics)
        self.physics_adaptive = bool(physics_adaptive)
        self.physics_fuse = bool(physics_fuse)
        self.physics_control = str(physics_control)
        self.physics_mode = str(physics_mode)
        self.physics_prior = bool(physics_prior)
        self.physics_prior_mode = str(physics_prior_mode)
        self.physics_aux = bool(physics_aux)
        self.physics_aux_weight = float(physics_aux_weight) if physics_aux else 0.0
        self.physics_fields = tuple(physics_fields) if physics_fields else PHYSICS_FIELDS
        self.physics_monotone = bool(physics_monotone)
        self.physics_capacity_bound = bool(physics_capacity_bound)
        self.physics_capacity_scale = float(physics_capacity_scale)
        self.physics_log_scale = (
            nn.Parameter(torch.full((1,), -1.6094379))
            if self.physics and self.physics_adaptive
            else None
        )
        self.common_feature_count = int(common_feature_count)
        self.pred_len = int(pred_len)
        self.residual_scale = float(residual_scale_init)
        self.hidden = int(hidden)
        self.use_link_embedding = bool(use_link_embedding)
        self.use_environment = bool(use_environment)

        # 共享/私有输入路由：默认按 common_feature_count 连续切分；
        # 也可显式指定索引（例如把公共因子 c_t=第 5 列放进共享编码器，
        # 其余链路特异观测量放进私有适配器），让"共享编码器学共性、
        # 私有分支保留制式差异"成为结构事实而不是事后解释。
        self.shared_indices = tuple(
            int(index)
            for index in (
                shared_feature_indices
                if shared_feature_indices is not None
                else range(common_feature_count)
            )
        )
        self.private_indices = tuple(
            int(index)
            for index in (
                private_feature_indices
                if private_feature_indices is not None
                else range(common_feature_count, feature_size)
            )
        )
        if not self.shared_indices or not self.private_indices:
            raise ValueError("共享/私有输入都不能为空")
        if set(self.shared_indices) & set(self.private_indices):
            raise ValueError("共享与私有输入索引不能重叠")
        if max(self.shared_indices + self.private_indices) >= feature_size:
            raise ValueError("特征索引超出 feature_size")

        self.common_adapter = LinkAdapter(len(self.shared_indices), hidden, dropout)
        self.private_adapters = nn.ModuleDict(
            {
                link: LinkAdapter(len(self.private_indices), hidden, dropout)
                for link in self.links
            }
        )

        # BiGRU 版本额外给私有支加一条循环支路（原始值序列 → BiGRU → 与适配器融合）。
        # 注意：必须在共享编码器之前创建，初始化随机数顺序才与原 BiGRU 实现一致。
        self.private_recurrent: nn.ModuleDict | None
        self.private_fusion: nn.ModuleDict | None
        if temporal == "bigru":
            self.private_recurrent = nn.ModuleDict(
                {
                    link: nn.GRU(
                        feature_size,
                        hidden // 2,
                        num_layers=1,
                        batch_first=True,
                        bidirectional=True,
                    )
                    for link in self.links
                }
            )
            self.private_fusion = nn.ModuleDict(
                {
                    link: nn.Sequential(
                        nn.Linear(hidden * 2, hidden),
                        nn.GELU(),
                        nn.LayerNorm(hidden),
                    )
                    for link in self.links
                }
            )
        else:
            self.private_recurrent = None
            self.private_fusion = None

        # 共享编码器（independent 变体退化为每链路独立编码器）
        self.shared_encoder: nn.Module | None
        self.encoders: nn.ModuleDict | None
        if variant == "independent":
            self.shared_encoder = None
            self.encoders = nn.ModuleDict(
                {link: SpectralEncoder(hidden, dropout) for link in self.links}
            )
        else:
            if temporal == "bigru":
                self.shared_encoder = HybridTemporalEncoder(hidden, dropout)
            elif temporal == "linear":
                self.shared_encoder = nn.Identity()
            else:
                self.shared_encoder = SpectralEncoder(hidden, dropout)
            self.encoders = None

        self.scenario_embedding = (
            nn.Embedding(num_scenarios, hidden) if self.use_environment else None
        )
        self.link_embedding = (
            nn.Parameter(torch.randn(1, len(self.links), hidden) * 0.02)
            if self.use_link_embedding
            else None
        )
        # 时间维池化：mean 会丢失"趋势方向"，last 保留最近状态；attention 学习加权；
        # mean_last 同时保留窗口均值与末状态（低成本趋势特征）。
        self.pool_query = nn.Linear(hidden, 1) if pooling == "attention" else None
        self.pool_projection = (
            nn.Linear(hidden * 2, hidden) if pooling == "mean_last" else None
        )
        # 逐链路输出仿射校准：共享解码器输出前按链路做 scale/bias，缓解链路尺度差异。
        self.link_output_affine = bool(link_output_affine)
        if self.link_output_affine:
            self.output_scale = nn.Parameter(torch.ones(len(self.links), 4))
            self.output_bias = nn.Parameter(torch.zeros(len(self.links), 4))

        if common_skip:
            self.common_skip = nn.Linear(len(self.shared_indices), pred_len * 4)
            nn.init.zeros_(self.common_skip.weight)
            nn.init.zeros_(self.common_skip.bias)
        else:
            self.common_skip = None
        self.activations = bool(activations)
        self.clean_shared_decoder = bool(clean_shared_decoder)
        if ct_concat:
            ct_dim = 3 * len(self.shared_indices)
            self.ct_projection = nn.Linear(hidden + ct_dim, hidden)
            with torch.no_grad():
                self.ct_projection.weight.zero_()
                self.ct_projection.weight[:, :hidden] = torch.eye(hidden)
                self.ct_projection.bias.zero_()
        else:
            self.ct_projection = None
        self.linear_head = (
            nn.Linear(3 * len(self.shared_indices), pred_len * 4)
            if linear_shared_head
            else None
        )

        build_graph = graph and variant != "independent"
        self.gated_graph = nn.ModuleList(
            [
                GatedGraphLayer(self.links, hidden, heads, dropout, graph_gate_init, graph_zero_init)
                for _ in range(graph_layers)
            ]
            if build_graph
            else []
        )
        if scenario_gate and build_graph:
            self.scenario_graph_gate = nn.Embedding(num_scenarios, 1)
            nn.init.zeros_(self.scenario_graph_gate.weight)
        else:
            self.scenario_graph_gate = None

        self.standalone_decoders = (
            nn.ModuleDict({link: TaskDecoder(hidden, pred_len, dropout) for link in self.links})
            if variant == "independent"
            else None
        )
        self.shared_decoder = (
            TaskDecoder(hidden, pred_len, dropout) if variant != "independent" else None
        )
        self.decoder_scale = float(decoder_scale)
        if small_init:
            decoders = []
            if self.shared_decoder is not None:
                decoders.append(self.shared_decoder)
            if self.standalone_decoders is not None:
                decoders.extend(self.standalone_decoders.values())
            for decoder in decoders:
                nn.init.zeros_(decoder.mean.weight)
                nn.init.zeros_(decoder.mean.bias)
                nn.init.zeros_(decoder.logvar.weight)
                nn.init.zeros_(decoder.logvar.bias)

        if variant == "sp_gated":
            self.residual_decoders = nn.ModuleDict(
                {
                    link: PrivateResidualDecoder(
                        hidden,
                        pred_len,
                        dropout,
                        physics,
                        physics_fuse=physics_fuse,
                        physics_dim=len(self.physics_fields) * PHYSICS_WINDOW,
                        physics_prior=physics_prior,
                        physics_aux=physics_aux,
                    )
                    for link in self.links
                }
            )
            self.residual_gates = nn.ModuleDict(
                {
                    link: nn.Sequential(
                        nn.Linear(hidden, hidden // 2),
                        nn.GELU(),
                        nn.Linear(hidden // 2, 1),
                    )
                    for link in self.links
                }
            )
            for gate in self.residual_gates.values():
                nn.init.constant_(gate[-1].bias, -2.0)
        else:
            self.residual_decoders = None
            self.residual_gates = None

        if variant == "sp_private":
            self.private_decoders = nn.ModuleDict(
                {link: TaskDecoder(hidden, pred_len, dropout) for link in self.links}
            )
            self.private_gates = nn.ModuleDict(
                {
                    link: nn.Sequential(
                        nn.Linear(hidden, hidden // 2),
                        nn.GELU(),
                        nn.Linear(hidden // 2, 1),
                    )
                    for link in self.links
                }
            )
            for decoder in self.private_decoders.values():
                nn.init.zeros_(decoder.mean.weight)
                nn.init.zeros_(decoder.mean.bias)
                nn.init.zeros_(decoder.logvar.weight)
                nn.init.zeros_(decoder.logvar.bias)
            for gate in self.private_gates.values():
                nn.init.constant_(gate[-1].bias, 0.0)
            self.private_scale = 0.5
        else:
            self.private_decoders = None
            self.private_gates = None

    # ------------------------------------------------------------------
    def _pool(self, encoded: torch.Tensor) -> torch.Tensor:
        if self.pooling == "mean":
            return encoded.mean(dim=1)
        if self.pooling == "last":
            return encoded[:, -1]
        if self.pooling == "mean_last":
            return self.pool_projection(
                torch.cat((encoded.mean(dim=1), encoded[:, -1]), dim=-1)
            )
        weights = torch.softmax(self.pool_query(encoded).squeeze(-1), dim=1).unsqueeze(-1)
        return (encoded * weights).sum(dim=1)

    def _calibrate(self, index: int, mean: torch.Tensor) -> torch.Tensor:
        if not self.link_output_affine:
            return mean
        return mean * self.output_scale[index] + self.output_bias[index]

    def _activate(self, values: torch.Tensor) -> torch.Tensor:
        return activate(values) if self.activations else values

    def _physics_snr(self, batch: dict[str, torch.Tensor], index: int) -> torch.Tensor | None:
        """Observed SNR used by the hard monotonicity constraint."""
        source = batch.get("physics") or {}
        field = source.get("sensor_snr")
        if field is None:
            field = source.get("snr_db")
        if field is None:
            return None
        if self.physics_mode == "permuted":
            return torch.roll(field[:, index, -1], shifts=1, dims=0)
        if self.physics_mode == "future":
            return torch.roll(field[:, index, :], shifts=-PHYSICS_WINDOW, dims=-1)[:, -1]
        if self.physics_mode == "random":
            return torch.randn(field.shape[0], device=field.device, dtype=field.dtype) * 15.0
        return field[:, index, -1]

    def _finalize(
        self,
        index: int,
        mean: torch.Tensor,
        batch: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        values = self._activate(self._calibrate(index, mean))
        if self.physics_capacity_bound:
            snr = self._physics_snr(batch, index)
            if snr is not None:
                bound = self.physics_capacity_scale * torch.log2(
                    1.0 + torch.pow(10.0, snr.clamp(-20.0, 50.0) / 10.0)
                )
                values = torch.cat(
                    (
                        values[..., :1],
                        torch.minimum(
                            values[..., 1:2],
                            bound.clamp(max=10.0).unsqueeze(-1).unsqueeze(-1),
                        ),
                        values[..., 2:],
                    ),
                    dim=-1,
                )
        if not self.physics_monotone:
            return values
        snr = self._physics_snr(batch, index)
        if snr is None:
            return values
        # Hard monotonicity: quality increases and outage decreases with SNR.
        snr = (snr / 50.0).clamp(-1.0, 1.0).unsqueeze(-1)
        quality = values[..., 0].clamp(1e-4, 1 - 1e-4)
        outage = values[..., 2].clamp(1e-4, 1 - 1e-4)
        quality = torch.sigmoid(torch.logit(quality) + 0.3 * snr)
        outage = torch.sigmoid(torch.logit(outage) - 0.3 * snr)
        return torch.stack((quality, values[..., 1], outage, values[..., 3]), dim=-1)

    def _private_token(self, link: str, values: torch.Tensor, private_values: torch.Tensor) -> torch.Tensor:
        adapted = self._pool(self.private_adapters[link](private_values))
        if self.private_recurrent is None:
            return adapted
        recurrent, _ = self.private_recurrent[link](values)
        return self.private_fusion[link](
            torch.cat((adapted, recurrent.mean(dim=1)), dim=-1)
        )

    def _physics_features(
        self,
        batch: dict[str, torch.Tensor],
        index: int,
    ) -> torch.Tensor | None:
        """Most recent observed physics covariates for one private link."""
        if not self.physics_fuse:
            return None
        source = batch.get("physics") or {}
        first = next(iter(source.values()), None)
        if first is None:
            return None
        batch_size = first.shape[0]
        if self.physics_mode == "random":
            return torch.randn(
                batch_size,
                len(self.physics_fields) * PHYSICS_WINDOW,
                device=first.device,
                dtype=first.dtype,
            )
        parts = []
        for name in self.physics_fields:
            field = source.get(name)
            if field is None:
                return None
            scale = SENSOR_SCALE_MAP.get(name, PHYSICS_SCALE_MAP.get(name, 1.0))
            if self.physics_mode == "permuted":
                field = torch.roll(field, shifts=1, dims=0)
            elif self.physics_mode == "future":
                field = torch.roll(field, shifts=-PHYSICS_WINDOW, dims=-1)
            window = field[:, index, -PHYSICS_WINDOW:]
            if self.physics_control == "older":
                window = field[:, index, :PHYSICS_WINDOW]
            elif self.physics_control == "shuffle":
                order = torch.randperm(window.shape[0], device=window.device)
                window = window[order]
            elif self.physics_control == "random":
                window = torch.randn_like(window)
            parts.append(window / scale)
        return torch.cat([part.flatten(start_dim=1) for part in parts], dim=-1)

    def _physics_prior(
        self,
        batch: dict[str, torch.Tensor],
        index: int,
    ) -> torch.Tensor | None:
        """Fixed physics prior for quality/capacity/outage/latency."""
        if not self.physics_prior:
            return None
        source = batch.get("physics") or {}
        required = ("snr_db", "queue_backlog", "service_rate")
        if any(name not in source for name in required):
            return None
        snr = source["snr_db"][:, index, -1].clamp(-20.0, 50.0)
        queue = source["queue_backlog"][:, index, -1].clamp_min(0.0)
        service = source["service_rate"][:, index, -1].clamp_min(1.0)
        if self.physics_prior_mode == "permuted":
            snr = torch.roll(snr, shifts=1, dims=0)
            queue = torch.roll(queue, shifts=1, dims=0)
            service = torch.roll(service, shifts=1, dims=0)
        elif self.physics_prior_mode == "future":
            snr = torch.roll(snr, shifts=-1, dims=0)
            queue = torch.roll(queue, shifts=-1, dims=0)
            service = torch.roll(service, shifts=-1, dims=0)
        elif self.physics_prior_mode == "random":
            return torch.randn(
                snr.shape[0],
                self.pred_len,
                4,
                device=snr.device,
                dtype=snr.dtype,
            )
        quality = torch.sigmoid((snr - 15.0) / 10.0)
        capacity = torch.log2(1.0 + torch.pow(10.0, snr / 10.0)).clamp(max=10.0) / 10.0
        outage = torch.sigmoid((10.0 - snr) / 5.0)
        latency = (queue / (service + 1.0)).clamp(0.0, 5.0) / 5.0
        prior = torch.stack((quality, capacity, outage, latency), dim=-1)
        return prior.unsqueeze(1).expand(-1, self.pred_len, -1)

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        shared_tokens = []
        private_tokens = []
        for index, link in enumerate(self.links):
            values = batch["values"][:, index]
            common = values[..., list(self.shared_indices)]
            private_values = values[..., list(self.private_indices)]
            adapted = self.common_adapter(common)
            encoder = self.shared_encoder if self.shared_encoder is not None else self.encoders[link]
            shared_tokens.append(self._pool(encoder(adapted)))
            private_tokens.append(self._private_token(link, values, private_values))

        shared = torch.stack(shared_tokens, dim=1)
        private = torch.stack(private_tokens, dim=1)
        if self.scenario_embedding is not None:
            scenario_context = self.scenario_embedding(batch["scenario"])
        else:
            scenario_context = torch.zeros(
                shared.shape[0], self.hidden, device=shared.device, dtype=shared.dtype
            )
        if self.link_embedding is not None:
            nodes = shared + self.link_embedding
        else:
            nodes = shared
        nodes = nodes + scenario_context.unsqueeze(1)

        graph_gates = []
        scenario_gate = (
            self.scenario_graph_gate(batch["scenario"])
            if self.scenario_graph_gate is not None
            else None
        )
        for layer in self.gated_graph:
            nodes, gates = layer(
                nodes, batch["adjacency"], scenario_context, self.links, scenario_gate
            )
            graph_gates.append(gates)
        if self.variant == "sp_gated":
            decoder_tokens = nodes + private
        elif self.variant == "sp_private":
            decoder_tokens = nodes
        else:
            decoder_tokens = nodes if self.clean_shared_decoder else nodes + private

        ct_features = None
        if self.ct_projection is not None or self.linear_head is not None:
            cts = batch["values"][..., list(self.shared_indices)]
            last = cts[..., -1, :]
            mean = cts.mean(dim=2)
            delta = last - cts[..., -2, :] if cts.shape[2] > 1 else torch.zeros_like(last)
            ct_features = torch.cat((last, mean, delta), dim=-1)
        if self.ct_projection is not None:
            decoder_tokens = self.ct_projection(
                torch.cat((decoder_tokens, ct_features), dim=-1)
            )

        outputs: dict[str, dict[str, Any]] = {}
        skip_all = None
        if self.common_skip is not None:
            common_last = batch["values"][:, :, -1, list(self.shared_indices)]
            skip_all = self.common_skip(common_last).view(
                -1, len(self.links), self.pred_len, 4
            )
        if self.variant == "independent":
            for index, link in enumerate(self.links):
                mean, logvar = self.standalone_decoders[link](decoder_tokens[:, index])
                mean = self.decoder_scale * mean
                if skip_all is not None:
                    mean = mean + skip_all[:, index]
                outputs[link] = {
                    "mean": self._finalize(index, mean, batch),
                    "log_variance": logvar.clamp(-8, 4),
                }
        else:
            batch_size = decoder_tokens.shape[0]
            shared_mean, shared_logvar = self.shared_decoder(decoder_tokens)
            shared_mean = shared_mean.reshape(batch_size, len(self.links), self.pred_len, 4)
            if self.linear_head is not None:
                shared_mean = self.linear_head(ct_features).reshape(
                    batch_size, len(self.links), self.pred_len, 4
                )
            shared_mean = self.decoder_scale * shared_mean
            shared_logvar = shared_logvar.reshape(batch_size, len(self.links), self.pred_len, 4)
            for index, link in enumerate(self.links):
                mean = shared_mean[:, index]
                logvar = shared_logvar[:, index]
                if skip_all is not None:
                    mean = mean + skip_all[:, index]
                entry: dict[str, Any] = {}
                if self.variant == "sp_private":
                    private_mean, private_logvar = self.private_decoders[link](
                        private[:, index]
                    )
                    gate = self.private_scale * torch.sigmoid(
                        self.private_gates[link](private[:, index])
                    ).unsqueeze(-1)
                    mean = mean + gate * private_mean
                    logvar = logvar + gate * private_logvar
                    entry["private_gate"] = gate.squeeze(-1)
                if self.variant == "sp_gated":
                    residual = self.residual_decoders[link](
                        decoder_tokens[:, index],
                        self._physics_features(batch, index),
                        self._physics_prior(batch, index),
                    )
                    gate = self.residual_scale * torch.sigmoid(
                        self.residual_gates[link](decoder_tokens[:, index])
                    ).unsqueeze(-1)
                    mean = mean + gate * residual["task_mean"]
                    logvar = logvar + gate * residual["task_logvar"]
                    entry["residual_gate"] = gate.squeeze(-1)
                    if self.physics:
                        entry["physics"] = {
                            "mean": residual["physics_mean"],
                            "log_variance": residual["physics_logvar"],
                        }
                    if "physics_aux" in residual:
                        entry["physics_aux"] = residual["physics_aux"]
                outputs[link] = {
                    "mean": self._finalize(index, mean, batch),
                    "log_variance": logvar.clamp(-8, 4),
                    **entry,
                }

        return {
            "links": outputs,
            "shared_representation": shared,
            "private_representation": private,
            "decoder_representation": decoder_tokens,
            "graph_gates": torch.stack(graph_gates, dim=0) if graph_gates else torch.empty(0),
        }


# 实验里用到的模型标签 → 构造参数。
# 主实验（RQ1/RQ2）比较三个无物理头的变体；RQ3 用图开/关；RQ4/RQ5 与 BiGRU 用物理头。
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "independent": {"variant": "independent", "graph": False},
    "shared_decoder": {"variant": "shared_decoder", "graph": True},
    "sp_gated": {"variant": "sp_gated", "graph": True},
    "sp_private": {"variant": "sp_private", "graph": True},
    "sp_gated_physics": {"variant": "sp_gated", "graph": True, "physics": True},
    "bigru_physics": {
        "variant": "sp_gated",
        "graph": True,
        "physics": True,
        "temporal": "bigru",
    },
}


def build_model(config, **overrides: Any) -> SPMLSWM:
    """按配置构造模型；关键字参数可覆盖 variant/temporal/physics/graph。"""
    model_settings = config.section("model")
    options: dict[str, Any] = {
        "links": config.links,
        "num_scenarios": len(config.scenarios),
        "feature_size": int(model_settings["feature_size"]),
        "common_feature_count": int(model_settings["common_feature_count"]),
        "hidden": int(model_settings["hidden_size"]),
        "heads": int(model_settings["heads"]),
        "graph_layers": int(model_settings["graph_layers"]),
        "pred_len": int(config.pred_len),
        "dropout": float(model_settings["dropout"]),
        "residual_scale_init": float(model_settings["residual_scale_init"]),
        "graph_gate_init": float(model_settings["graph_gate_init"]),
        "pooling": str(model_settings.get("pooling", "mean")),
        "temporal": str(model_settings.get("temporal", "spectral")),
        "graph": bool(model_settings.get("graph", True)),
        "graph_zero_init": bool(model_settings.get("graph_zero_init", False)),
        "scenario_gate": bool(model_settings.get("scenario_gate", False)),
        "physics": bool(model_settings.get("physics", False)),
        "physics_adaptive": bool(model_settings.get("physics_adaptive", False)),
        "physics_fuse": bool(model_settings.get("physics_fuse", False)),
        "physics_control": str(model_settings.get("physics_control", "none")),
        "physics_mode": str(model_settings.get("physics_mode", "current")),
        "physics_prior": bool(model_settings.get("physics_prior", False)),
        "physics_prior_mode": str(model_settings.get("physics_prior_mode", "current")),
        "physics_aux": bool(model_settings.get("physics_aux", False)),
        "physics_aux_weight": float(model_settings.get("physics_aux_weight", 0.1)),
        "physics_fields": model_settings.get("physics_fields"),
        "physics_monotone": bool(model_settings.get("physics_monotone", False)),
        "physics_capacity_bound": bool(model_settings.get("physics_capacity_bound", False)),
        "physics_capacity_scale": float(model_settings.get("physics_capacity_scale", 0.32)),
        "link_output_affine": bool(model_settings.get("link_output_affine", False)),
        "shared_feature_indices": model_settings.get("shared_feature_indices"),
        "private_feature_indices": model_settings.get("private_feature_indices"),
        "use_link_embedding": bool(model_settings.get("use_link_embedding", True)),
        "use_environment": bool(model_settings.get("use_environment", True)),
        # --- testbed-only experimental options (paper code leaves these off) ---
        "common_skip": bool(model_settings.get("common_skip", False)),
        "small_init": bool(model_settings.get("small_init", False)),
        "decoder_scale": float(model_settings.get("decoder_scale", 1.0)),
        "clean_shared_decoder": bool(model_settings.get("clean_shared_decoder", False)),
        "ct_concat": bool(model_settings.get("ct_concat", False)),
        "linear_shared_head": bool(model_settings.get("linear_shared_head", False)),
        "activations": bool(model_settings.get("activations", True)),
    }
    options.update(overrides)
    return SPMLSWM(**options)


def build_named_model(name: str, config) -> SPMLSWM:
    """按实验标签构造模型（见 ``MODEL_SPECS``）。"""
    if name not in MODEL_SPECS:
        raise KeyError(f"unknown model label: {name}; available: {sorted(MODEL_SPECS)}")
    return build_model(config, **MODEL_SPECS[name])

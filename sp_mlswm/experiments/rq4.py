"""RQ4：私有物理约束的作用（跨场景 / 低 SNR / 少样本）。

协议与原文一致：
1. 只用 S1+S2（IID）训练共享基座（warmup）；
2. 复制同一份预热权重，冻结共享部分，只训练私有残差头与门控：
   - P2a：只加数据损失；
   - P2 ：数据损失 + 同一组私有物理约束；
3. 在 IID 测试集、S3–S6 跨场景测试集、20/15/10/5/0 dB 输入噪声、
   以及 20% 跨场景少样本微调后分别评估。

原包 ``sp_mlswm_rq34.rq4``。
"""

from __future__ import annotations

import copy

import numpy as np
from torch.utils.data import Subset

from ..data import EpisodeDataset, NoisyView, filter_scenarios
from ..models import build_model
from ..runtime import make_loader, set_seed
from ..trainer import evaluate, set_trainable, train
from .common import Context, format_nmse, prepare, safe_mean

SETTINGS = (("P2a_data_only", False), ("P2_private_physics", True))


def _subset_loaders(dataset, batch_size: int, seed: int):
    """把少样本池按 80/20 拆成微调集与验证集；池子太小时两者都指向同一份。"""
    total = len(dataset)
    boundary = max(1, int(0.8 * total))
    fit = Subset(dataset, range(boundary))
    rest = range(boundary, total)
    validation = Subset(dataset, rest) if total - boundary > 0 else fit
    return (
        make_loader(fit, batch_size, shuffle=True, seed=seed),
        make_loader(validation, batch_size),
    )


def run(config, ctx: Context | None = None) -> dict:
    ctx = ctx or prepare(config)
    spec = config.section("experiments")["rq4"]
    physics = config.section("physics")
    data, split = ctx.data, ctx.split
    batch_size = config.batch_size

    iid_scenarios = [int(value) for value in spec["iid_scenarios"]]
    cross_scenarios = [int(value) for value in spec["cross_scenarios"]]
    train_iid = filter_scenarios(split.train, data.scenario, iid_scenarios)
    validation_iid = filter_scenarios(split.validation, data.scenario, iid_scenarios)
    test_iid = filter_scenarios(split.test, data.scenario, iid_scenarios)
    test_cross = filter_scenarios(split.test, data.scenario, cross_scenarios)

    rng = np.random.default_rng(int(spec["adaptation_seed"]))
    permutation = rng.permutation(test_cross)
    adaptation_count = max(5, int(float(spec["adapt_share"]) * len(permutation)))
    adaptation_indices = np.sort(permutation[:adaptation_count])
    unseen_cross = np.sort(permutation[adaptation_count:])

    weights = ctx.physics_weights()
    links = config.links
    noise_levels = [int(value) for value in spec["noise_db"]]
    rows: list[dict] = []

    for seed in config.seeds:
        set_seed(seed)
        warmup = build_model(config, variant="sp_gated", physics=True).to(ctx.device)
        warmup_train = make_loader(
            EpisodeDataset(data, train_iid), batch_size, shuffle=True, seed=seed
        )
        warmup_validation = make_loader(EpisodeDataset(data, validation_iid), batch_size)
        train(
            warmup,
            warmup_train,
            warmup_validation,
            device=ctx.device,
            stats=ctx.stats,
            epochs=int(physics["warmup_epochs"]),
            patience=None,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            worst_link_weight=0.0,
            restore_best=False,  # 预热阶段取最后一轮权重（与原实现一致）
        )
        warmup_state = copy.deepcopy(warmup.state_dict())

        for setting, use_physics in SETTINGS:
            model = build_model(config, variant="sp_gated", physics=True).to(ctx.device)
            model.load_state_dict(warmup_state)
            calibration = [
                parameter
                for parameter in (
                    getattr(model, "output_scale", None),
                    getattr(model, "output_bias", None),
                )
                if parameter is not None
            ]
            trainable = set_trainable(
                model,
                [model.residual_decoders, model.residual_gates],
                extra_parameters=calibration,
            )
            train_loader = make_loader(
                EpisodeDataset(data, train_iid), batch_size, shuffle=True, seed=seed
            )
            validation_loader = make_loader(EpisodeDataset(data, validation_iid), batch_size)
            train(
                model,
                train_loader,
                validation_loader,
                device=ctx.device,
                stats=ctx.stats,
                epochs=int(physics["private_epochs"]),
                patience=int(physics["patience"]),
                learning_rate=float(physics["private_learning_rate"]),
                weight_decay=config.weight_decay,
                weights=weights if use_physics else None,
                worst_link_weight=0.0,
                parameters=trainable,
            )

            iid_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, test_iid), batch_size), ctx.device, weights=weights
            )
            cross_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, test_cross), batch_size), ctx.device, weights=weights
            )
            noise_metrics = {
                str(snr): evaluate(
                    model,
                    make_loader(
                        NoisyView(EpisodeDataset(data, test_iid), snr, seed + snr), batch_size
                    ),
                    ctx.device,
                    weights=weights,
                )
                for snr in noise_levels
            }

            adaptation = EpisodeDataset(data, adaptation_indices)
            adaptation_train, adaptation_validation = _subset_loaders(adaptation, 32, seed)
            train(
                model,
                adaptation_train,
                adaptation_validation,
                device=ctx.device,
                stats=ctx.stats,
                epochs=int(spec["adapt_epochs"]),
                patience=int(spec["adapt_patience"]),
                learning_rate=float(physics["private_learning_rate"]),
                weight_decay=config.weight_decay,
                weights=weights if use_physics else None,
                worst_link_weight=0.0,
                parameters=[parameter for parameter in model.parameters() if parameter.requires_grad],
            )
            few_shot_metrics = evaluate(
                model,
                make_loader(EpisodeDataset(data, unseen_cross), batch_size),
                ctx.device,
                weights=weights,
            )

            rows.append(
                {
                    "setting": setting,
                    "seed": int(seed),
                    "iid": iid_metrics,
                    "cross_scenario": cross_metrics,
                    "few_shot_cross_scenario": few_shot_metrics,
                    "noise": noise_metrics,
                }
            )
            print(
                f"[rq4] setting={setting} seed={seed} "
                f"cross={format_nmse(cross_metrics['average_nmse'])}"
            )

    summary = {}
    for setting, _ in SETTINGS:
        selected = [row for row in rows if row["setting"] == setting]
        if not selected:
            continue
        summary[setting] = {
            "iid_nmse": safe_mean([row["iid"]["average_nmse"] for row in selected]),
            "cross_nmse": safe_mean([row["cross_scenario"]["average_nmse"] for row in selected]),
            "few_shot_nmse": safe_mean(
                [row["few_shot_cross_scenario"]["average_nmse"] for row in selected]
            ),
            "iid_physical_residual": {
                link: safe_mean(
                    [
                        row["iid"]["links"].get(link, {}).get("physical_residual")
                        for row in selected
                    ]
                )
                for link in links
            },
            "cross_physical_residual": {
                link: safe_mean(
                    [
                        row["cross_scenario"]["links"].get(link, {}).get("physical_residual")
                        for row in selected
                    ]
                )
                for link in links
            },
            "noise_nmse": {
                str(snr): safe_mean([row["noise"][str(snr)]["average_nmse"] for row in selected])
                for snr in noise_levels
            },
        }
    payload = {
        "protocol": {
            "train_scenarios": iid_scenarios,
            "cross_scenarios": cross_scenarios,
            "noise_db": noise_levels,
            "adaptation_episodes": int(len(adaptation_indices)),
        },
        "summary": summary,
        "rows": rows,
    }
    ctx.save("rq4.json", payload)
    return payload

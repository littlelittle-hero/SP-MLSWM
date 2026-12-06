"""RQ5：五折 Leave-One-Link-Out 未见链路迁移。

每折把目标链路的输入置零，只用其余可见链路训练，然后：

- ``zero_shot``     未见链路零样本预测；
- ``data_only``     用少量目标链路 episode 只微调其私有残差（数据损失）；
- ``private_physics`` 同样的微调，但叠加同一套私有物理约束。

关键要求（原包强调）：可见链路预训练、目标链路微调与最终评估使用同一组
``losses.physics_components`` 字段和权重，只改变链路索引。因此本实现只有一份
物理公式（``losses.py``），不存在"给未见链路放宽约束"的第二套公式。

原包 ``sp_mlswm_rq345.rq5``。
"""

from __future__ import annotations

import copy

import numpy as np
from torch.utils.data import Subset

from ..data import EpisodeDataset, LinkMaskView
from ..models import build_model
from ..runtime import make_loader, set_seed
from ..trainer import evaluate, set_trainable, train
from .common import Context, format_nmse, prepare, safe_mean

ADAPTATION_SETTINGS = (("data_only", False), ("private_physics", True))


def _split_pool(dataset, batch_size: int, seed: int):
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
    spec = config.section("experiments")["rq5"]
    physics = config.section("physics")
    data, split = ctx.data, ctx.split
    batch_size = config.batch_size
    links = config.links
    weights = ctx.physics_weights()
    rng = np.random.default_rng(int(spec["adaptation_seed"]))
    # c_t 路由下，未见链路只应缺少链路特异观测；公共因子保持可用。
    model_settings = config.section("model")
    hide_features = (
        list(model_settings["private_feature_indices"])
        if model_settings.get("private_feature_indices") is not None
        else None
    )
    rows: list[dict] = []

    for target_index, target_link in enumerate(links):
        visible = [index for index in range(len(links)) if index != target_index]
        # 目标链路的少样本池：原协议取与目标链路同号的场景，不足时退回整个测试集。
        pool = np.asarray(
            [
                index
                for index in split.test
                if int(data.scenario[index]) == target_index % len(config.scenarios)
            ]
        )
        if len(pool) < 4:
            pool = split.test
        pool = rng.permutation(pool)
        adaptation_size = min(int(spec["adaptation_size"]), max(4, len(pool) // 5))
        adaptation_indices = np.sort(pool[:adaptation_size])
        adaptation_set = set(int(index) for index in adaptation_indices)
        unseen_indices = np.sort(
            np.asarray([index for index in split.test if int(index) not in adaptation_set])
        )

        for seed in config.seeds:
            set_seed(seed)
            model = build_model(config, variant="sp_gated", physics=True).to(ctx.device)
            train_loader = make_loader(
                LinkMaskView(
                    EpisodeDataset(data, split.train), target_index, feature_indices=hide_features
                ),
                batch_size,
                shuffle=True,
                seed=seed,
            )
            validation_loader = make_loader(
                LinkMaskView(
                    EpisodeDataset(data, split.validation),
                    target_index,
                    feature_indices=hide_features,
                ),
                batch_size,
            )
            train(
                model,
                train_loader,
                validation_loader,
                device=ctx.device,
                stats=ctx.stats,
                epochs=int(spec["epochs"]),
                patience=None,
                learning_rate=config.learning_rate,
                weight_decay=config.weight_decay,
                weights=weights,
                links=visible,
                worst_link_weight=0.0,
            )

            hidden_test = make_loader(
                LinkMaskView(
                    EpisodeDataset(data, split.test), target_index, feature_indices=hide_features
                ),
                batch_size,
            )
            zero_shot = evaluate(model, hidden_test, ctx.device, weights=weights, only=target_index)
            visible_unseen = make_loader(
                LinkMaskView(
                    EpisodeDataset(data, unseen_indices), target_index, hide=False
                ),
                batch_size,
            )

            for setting, use_physics in ADAPTATION_SETTINGS:
                adapted = copy.deepcopy(model)
                calibration = [
                    parameter
                    for parameter in (
                        getattr(adapted, "output_scale", None),
                        getattr(adapted, "output_bias", None),
                    )
                    if parameter is not None
                ]
                trainable = set_trainable(
                    adapted,
                    [
                        adapted.residual_decoders[target_link],
                        adapted.residual_gates[target_link],
                    ],
                    extra_parameters=calibration,
                )
                adaptation_train, adaptation_validation = _split_pool(
                    EpisodeDataset(data, adaptation_indices), 32, seed
                )
                train(
                    adapted,
                    adaptation_train,
                    adaptation_validation,
                    device=ctx.device,
                    stats=ctx.stats,
                    epochs=int(spec["adapt_epochs"]),
                    patience=int(spec["adapt_patience"]),
                    learning_rate=float(physics["private_learning_rate"]),
                    weight_decay=config.weight_decay,
                    weights=weights if use_physics else None,
                    links=[target_index],
                    worst_link_weight=0.0,
                    parameters=trainable,
                )
                metrics = evaluate(
                    adapted, visible_unseen, ctx.device, weights=weights, only=target_index
                )
                rows.append(
                    {
                        "target_link": target_link,
                        "seed": int(seed),
                        "setting": setting,
                        **metrics["links"][target_link],
                    }
                )
            rows.append(
                {
                    "target_link": target_link,
                    "seed": int(seed),
                    "setting": "zero_shot",
                    **zero_shot["links"][target_link],
                }
            )
            print(
                f"[rq5] heldout={target_link} seed={seed} "
                f"zero={format_nmse(zero_shot['links'][target_link]['nmse'])}"
            )

    summary = {}
    for link in links:
        summary[link] = {}
        for setting in ("zero_shot", "data_only", "private_physics"):
            selected = [
                row for row in rows if row["target_link"] == link and row["setting"] == setting
            ]
            summary[link][setting] = {
                "nmse": safe_mean([row["nmse"] for row in selected]),
                "physical_residual": safe_mean([row.get("physical_residual") for row in selected]),
            }
    payload = {
        "protocol": (
            "five-fold leave-one-link-out; target physical constraint uses the same "
            "residual function and weights as visible links"
        ),
        "summary": summary,
        "rows": rows,
    }
    ctx.save("rq5.json", payload)
    return payload

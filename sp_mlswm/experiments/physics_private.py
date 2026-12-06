"""Physics-to-private study: observed physical covariates fused into the private decoder (RQ4 protocol)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sp_mlswm.data import EpisodeDataset, filter_scenarios
from sp_mlswm.models import build_model
from sp_mlswm.runtime import make_loader, set_seed
from sp_mlswm.trainer import evaluate, set_trainable, train
from sp_mlswm.experiments.common import prepare, safe_mean

OUT = Path(r"D:\1111\runs\physics_private.json")


def subset_loaders(dataset, batch_size: int, seed: int):
    total = len(dataset)
    boundary = max(1, int(0.8 * total))
    fit = Subset(dataset, range(boundary))
    rest = range(boundary, total)
    validation = Subset(dataset, rest) if total - boundary > 0 else fit
    return (
        make_loader(fit, batch_size, shuffle=True, seed=seed),
        make_loader(validation, batch_size),
    )


def main() -> None:
    config = prepare_config()
    ctx = prepare(config)
    spec = config.section("experiments")["rq4"]
    physics = config.section("physics")
    data, split = ctx.data, ctx.split
    batch_size = config.batch_size

    iid = [int(v) for v in spec["iid_scenarios"]]
    cross = [int(v) for v in spec["cross_scenarios"]]
    train_iid = filter_scenarios(split.train, data.scenario, iid)
    validation_iid = filter_scenarios(split.validation, data.scenario, iid)
    test_iid = filter_scenarios(split.test, data.scenario, iid)
    test_cross = filter_scenarios(split.test, data.scenario, cross)

    rng = np.random.default_rng(int(spec["adaptation_seed"]))
    permutation = rng.permutation(test_cross)
    adaptation_count = max(5, int(float(spec["adapt_share"]) * len(permutation)))
    adaptation_indices = np.sort(permutation[:adaptation_count])
    unseen_cross = np.sort(permutation[adaptation_count:])

    base_weights = ctx.physics_weights()

    settings = {
        "P2a_data_only": {"fuse": False, "mode": "current", "weights": None},
        "P2_current": {"fuse": False, "mode": "current", "weights": base_weights},
        "P2_private_physics": {"fuse": True, "mode": "current", "weights": base_weights},
        "P2_permuted_physics": {"fuse": True, "mode": "permuted", "weights": base_weights},
        "P2_future_physics": {"fuse": True, "mode": "future", "weights": base_weights},
        "P2_random_features": {"fuse": True, "mode": "random", "weights": None},
        "P2_monotone": {"fuse": False, "mode": "current", "weights": None, "monotone": True},
        "P2_monotone_permuted": {"fuse": False, "mode": "permuted", "weights": None, "monotone": True},
        "P2_monotone_future": {"fuse": False, "mode": "future", "weights": None, "monotone": True},
        "P2_monotone_random": {"fuse": False, "mode": "random", "weights": None, "monotone": True},
    }

    results = {}
    for seed in config.seeds:
        set_seed(seed)
        warmup = build_model(config, variant="sp_gated", physics=True).to(ctx.device)
        train(
            warmup,
            make_loader(EpisodeDataset(data, train_iid), batch_size, shuffle=True, seed=seed),
            make_loader(EpisodeDataset(data, validation_iid), batch_size),
            device=ctx.device,
            stats=ctx.stats,
            epochs=int(physics["warmup_epochs"]),
            patience=None,
            learning_rate=config.learning_rate,
            weight_decay=config.weight_decay,
            worst_link_weight=0.0,
            restore_best=False,
        )
        warmup_state = copy.deepcopy(warmup.state_dict())

        for name, setting in settings.items():
            model = build_model(
                config,
                variant="sp_gated",
                physics=True,
                physics_fuse=setting["fuse"],
                physics_mode=setting["mode"],
                physics_monotone=setting.get("monotone", False),
            ).to(ctx.device)
            model.load_state_dict(warmup_state, strict=False)
            calibration = [
                parameter
                for parameter in (
                    getattr(model, "output_scale", None),
                    getattr(model, "output_bias", None),
                )
                if parameter is not None
            ]
            extra = calibration + ([model.physics_log_scale] if model.physics_log_scale is not None else [])
            trainable = set_trainable(
                model, [model.residual_decoders, model.residual_gates], extra_parameters=extra
            )
            train(
                model,
                make_loader(EpisodeDataset(data, train_iid), batch_size, shuffle=True, seed=seed),
                make_loader(EpisodeDataset(data, validation_iid), batch_size),
                device=ctx.device,
                stats=ctx.stats,
                epochs=int(physics["private_epochs"]),
                patience=int(physics["patience"]),
                learning_rate=float(physics["private_learning_rate"]),
                weight_decay=config.weight_decay,
                weights=setting["weights"],
                worst_link_weight=0.0,
                parameters=trainable,
            )
            iid_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, test_iid), batch_size), ctx.device,
                weights=setting["weights"],
            )
            cross_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, test_cross), batch_size), ctx.device,
                weights=setting["weights"],
            )
            adaptation = EpisodeDataset(data, adaptation_indices)
            adaptation_train, adaptation_validation = subset_loaders(adaptation, 32, seed)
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
                weights=setting["weights"],
                worst_link_weight=0.0,
                parameters=[parameter for parameter in model.parameters() if parameter.requires_grad],
            )
            few_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, unseen_cross), batch_size), ctx.device,
                weights=setting["weights"],
            )
            results.setdefault(name, []).append(
                {
                    "seed": seed,
                    "iid": float(iid_metrics["average_nmse"]),
                    "cross": float(cross_metrics["average_nmse"]),
                    "few_shot": float(few_metrics["average_nmse"]),
                    "residual": float(
                        np.nanmean(
                            [
                                entry.get("physical_residual", np.nan)
                                for entry in iid_metrics["links"].values()
                            ]
                        )
                    ),
                }
            )
            print(name, seed, round(results[name][-1]["iid"], 5))

    summary = {}
    for name, rows in results.items():
        summary[name] = {
            "iid": float(np.mean([r["iid"] for r in rows])),
            "cross": float(np.mean([r["cross"] for r in rows])),
            "few_shot": float(np.mean([r["few_shot"] for r in rows])),
            "residual": float(np.nanmean([r["residual"] for r in rows])),
            "rows": rows,
        }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: round(v[kk], 6) for kk in ("iid", "cross", "few_shot")} for k, v in summary.items()}, indent=2))


def prepare_config():
    from sp_mlswm import load_config

    return load_config(r"D:\1111\sp_mlswm\configs\optimized.json")


if __name__ == "__main__":
    main()



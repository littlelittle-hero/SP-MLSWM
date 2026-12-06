"""Synthetic physics-information validation.

The main benchmark derives every physics covariate from the same observed
values, so a physics-specific gain is not identifiable.  This diagnostic adds
an independent latent service-rate state z_t that affects the future latency
target but is not present in the values.  The physics branch can see z through
the service-rate covariate; the data-only branch cannot.  If the physics
covariates carry genuine information, P2-private must beat P2a and the
permuted/random controls.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sp_mlswm.data import EpisodeDataset, ExperimentData, filter_scenarios, target_stats
from sp_mlswm.models import build_model
from sp_mlswm.runtime import make_loader, set_seed
from sp_mlswm.trainer import evaluate, set_trainable, train
from sp_mlswm.experiments.common import prepare

OUT = Path(r"D:\1111\runs\physics_information.json")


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


def inject_independent_state(data: ExperimentData, pred_len: int, direct: bool = False) -> ExperimentData:
    """Add an independent AR(1) service-rate state and couple it to latency."""
    values = data.values
    episodes, links, steps, _ = values.shape
    generator = np.random.default_rng(20261206)
    state = np.zeros((episodes, links, steps), dtype=np.float32)
    for step in range(1, steps):
        state[:, :, step] = (
            0.9 * state[:, :, step - 1]
            + np.sqrt(1.0 - 0.9**2) * generator.normal(size=(episodes, links))
        )
    state_tensor = torch.from_numpy(state)
    targets = data.targets.clone()
    latency_std = targets[..., 3].std(dim=(0, 2), keepdim=True).clamp_min(1e-3)
    targets[..., 3] = (2.0 + 0.5 * state_tensor[..., -1:] if direct else targets[..., 3] + 3.0 * latency_std * state_tensor[..., -1:])
    physics = dict(data.physics)
    physics["service_rate"] = (60.0 + 20.0 * state_tensor).to(values.dtype)
    return ExperimentData(
        values=values,
        targets=targets,
        scenario=data.scenario,
        adjacency=data.adjacency,
        physics=physics,
    )


def main() -> None:
    config = prepare_config()
    ctx = prepare(config)
    direct = "--direct" in sys.argv
    data = inject_independent_state(ctx.data, config.pred_len, direct=direct)
    split = ctx.split
    stats = target_stats(data, split.train, ctx.device)
    spec = config.section("experiments")["rq4"]
    physics = config.section("physics")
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

    settings = {
        "P2a_data_only": {"fuse": False, "mode": "current"},
        "P2_private_physics": {"fuse": True, "mode": "current"},
        "P2_permuted_physics": {"fuse": True, "mode": "permuted"},
        "P2_random_features": {"fuse": True, "mode": "random"},
    }

    results = {}
    for seed in config.seeds[:3]:
        set_seed(seed)
        warmup = build_model(config, variant="sp_gated", physics=True).to(ctx.device)
        train(
            warmup,
            make_loader(EpisodeDataset(data, train_iid), batch_size, shuffle=True, seed=seed),
            make_loader(EpisodeDataset(data, validation_iid), batch_size),
            device=ctx.device,
            stats=stats,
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
            trainable = set_trainable(
                model, [model.residual_decoders, model.residual_gates], extra_parameters=calibration
            )
            train(
                model,
                make_loader(EpisodeDataset(data, train_iid), batch_size, shuffle=True, seed=seed),
                make_loader(EpisodeDataset(data, validation_iid), batch_size),
                device=ctx.device,
                stats=stats,
                epochs=int(physics["private_epochs"]),
                patience=int(physics["patience"]),
                learning_rate=float(physics["private_learning_rate"]),
                weight_decay=config.weight_decay,
                weights=None,
                worst_link_weight=0.0,
                parameters=trainable,
            )
            if setting["fuse"]:
                fuse_norm = sum(
                    float(model.residual_decoders[link].physics_fuse.weight.norm())
                    for link in model.links
                    if model.residual_decoders[link].physics_fuse is not None
                )
                print("fuse_norm", name, seed, round(fuse_norm, 4))
            iid_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, test_iid), batch_size), ctx.device
            )
            cross_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, test_cross), batch_size), ctx.device
            )
            adaptation = EpisodeDataset(data, adaptation_indices)
            adaptation_train, adaptation_validation = subset_loaders(adaptation, 32, seed)
            train(
                model,
                adaptation_train,
                adaptation_validation,
                device=ctx.device,
                stats=stats,
                epochs=int(spec["adapt_epochs"]),
                patience=int(spec["adapt_patience"]),
                learning_rate=float(physics["private_learning_rate"]),
                weight_decay=config.weight_decay,
                weights=None,
                worst_link_weight=0.0,
                parameters=[parameter for parameter in model.parameters() if parameter.requires_grad],
            )
            few_metrics = evaluate(
                model, make_loader(EpisodeDataset(data, unseen_cross), batch_size), ctx.device
            )
            results.setdefault(name, []).append(
                {
                    "seed": seed,
                    "iid": float(iid_metrics["average_nmse"]),
                    "cross": float(cross_metrics["average_nmse"]),
                    "few_shot": float(few_metrics["average_nmse"]),
                }
            )
            print(name, seed, round(results[name][-1]["iid"], 5))

    summary = {}
    for name, rows in results.items():
        summary[name] = {
            "iid": float(np.mean([r["iid"] for r in rows])),
            "cross": float(np.mean([r["cross"] for r in rows])),
            "few_shot": float(np.mean([r["few_shot"] for r in rows])),
            "rows": rows,
        }
    OUT.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: {m: round(v[m], 6) for m in ("iid", "cross", "few_shot")} for k, v in summary.items()}, indent=2))


def prepare_config():
    from sp_mlswm import load_config

    overrides = {"physics": {"private_epochs": 30}} if "--direct" in sys.argv else {}
    return load_config(r"D:\1111\sp_mlswm\configs\optimized.json", overrides=overrides)


if __name__ == "__main__":
    main()





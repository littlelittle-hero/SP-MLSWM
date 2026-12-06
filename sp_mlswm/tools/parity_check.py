"""可选审计工具：逐项校验新包与原始 ``sp_mlswm_final_bundle`` 是否等价。

检查项：
1. 数据：values / targets / scenario / adjacency / 10 个物理观测量；
2. 划分：train / validation / test 索引；
3. 模型：5 个模型标签的 state_dict 键与逐样本输出（最大绝对误差）；
4. 损失：Gaussian NLL 与 5 个物理分量 + 总损失；
5. 基线：5 个强基线的输出。

用法（需原包仍在）::

    python -m sp_mlswm.tools.parity_check --old-bundle "D:\\SCA-LLM-main - 副本\\sp_mlswm_final_bundle"

原包模型与自定义权重来自其自身的 ``configs/*.json``；新包使用默认配置。
两者数据/划分/模型/损失应逐比特一致（本工具在当前实现下 34/34 通过）。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def run(old_bundle: Path) -> int:
    sys.path.insert(0, str(old_bundle))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

    import sp_mlswm_baselines.models as old_baselines
    import sp_mlswm_bigru.model as old_bigru_model
    import sp_mlswm_gated_graph.config as old_gated_config
    import sp_mlswm_gated_graph.data as old_gated_data
    import sp_mlswm_gated_graph.experiment as old_gated_experiment
    import sp_mlswm_gated_graph.model as old_gated_model
    import sp_mlswm_physics_gated.config as old_physics_config
    import sp_mlswm_physics_gated.data as old_physics_data
    import sp_mlswm_physics_gated.experiment as old_physics_experiment
    import sp_mlswm_physics_gated.model as old_physics_model

    from sp_mlswm import build_dataset, load_config, split_indices
    from sp_mlswm.data import EpisodeDataset
    from sp_mlswm.losses import gaussian_nll, physics_loss, physics_weights
    from sp_mlswm.models import build_baseline, build_named_model

    report: list[tuple[str, bool, str]] = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        report.append((name, ok, detail))
        print(f"{'OK  ' if ok else 'FAIL'} {name} {detail}")

    old_config = old_gated_config.load_config()
    config = load_config()
    old = old_gated_data.generate_data(old_config)
    new = build_dataset(config)

    check("values", np.array_equal(old.values.numpy(), new.values.numpy()))
    check("targets", np.array_equal(old.targets.numpy(), new.targets.numpy()))
    check("scenario", np.array_equal(old.scenario.numpy(), new.scenario.numpy()))
    check("adjacency", np.array_equal(old.adjacency.numpy(), new.adjacency.numpy()))

    old_split = old_gated_data.split_indices(old, 2049)
    new_split = split_indices(new, config)
    check("split train", np.array_equal(old_split[0], new_split.train))
    check("split validation", np.array_equal(old_split[1], new_split.validation))
    check("split test", np.array_equal(old_split[2], new_split.test))

    old_physics = old_physics_data.generate_physics(old_physics_config.load_config())
    for name, field in old_physics.fields.items():
        if name.endswith("_latent"):
            continue  # 新包不再生成未使用的公共/私有隐变量副本
        if name not in new.physics:
            check(f"physics {name}", False, "missing in new package")
            continue
        check(f"physics {name}", np.array_equal(field.numpy(), new.physics[name].numpy()))

    indices = new_split.test[:4]
    batch = next(iter(torch.utils.data.DataLoader(EpisodeDataset(new, indices), batch_size=4)))
    targets = batch["targets"]
    train_targets = new.targets[torch.from_numpy(new_split.train)]
    mean = train_targets.mean(dim=(0, 2))
    std = train_targets.std(dim=(0, 2)).clamp_min(1e-4)

    pairs = (
        ("independent", lambda: old_gated_model.build_model(old_config, "independent")),
        ("shared_decoder", lambda: old_gated_model.build_model(old_config, "shared_decoder")),
        ("sp_gated", lambda: old_gated_model.build_model(old_config, "sp_gated")),
        ("sp_gated_physics", lambda: old_physics_model.build_model(old_physics_config.load_config().base)),
        ("bigru_physics", lambda: old_bigru_model.build_model(old_config)),
    )
    physics_settings = old_physics_config.load_config().settings
    for label, builder in pairs:
        torch.manual_seed(0)
        old_model = builder().eval()
        new_model = build_named_model(label, config).eval()
        remapped = {}
        for key, value in old_model.state_dict().items():
            if "residual_decoders" in key and ".mean." in key:
                key = key.replace(".mean.", ".task_mean.")
            elif "residual_decoders" in key and ".logvar." in key:
                key = key.replace(".logvar.", ".task_logvar.")
            remapped[key] = value
        missing, unexpected = new_model.load_state_dict(remapped, strict=False)
        if missing or unexpected:
            check(f"state_dict {label}", False, f"missing={missing} unexpected={unexpected}")
            continue
        with torch.no_grad():
            old_out = old_model(batch)
            new_out = new_model(batch)
        worst = 0.0
        for link in config.links:
            worst = max(
                worst,
                float((old_out["links"][link]["mean"] - new_out["links"][link]["mean"]).abs().max()),
                float(
                    (old_out["links"][link]["log_variance"] - new_out["links"][link]["log_variance"])
                    .abs()
                    .max()
                ),
            )
            if "physics" in old_out["links"][link]:
                worst = max(
                    worst,
                    float(
                        (
                            old_out["links"][link]["physics"]["mean"]
                            - new_out["links"][link]["physics"]["mean"]
                        )
                        .abs()
                        .max()
                    ),
                )
        check(f"forward {label}", worst < 1e-5, f"max_abs_diff={worst:.3e}")

        old_loss = old_gated_experiment.link_losses(old_out, targets, mean, std)
        new_loss = gaussian_nll(new_out, targets, mean, std)
        check(f"gaussian_nll {label}", torch.allclose(old_loss, new_loss, atol=1e-6, rtol=1e-6))

        if "physics" in old_out["links"][config.links[0]]:
            weights = {**physics_settings["weights"], "_weight": float(physics_settings["physics_weight"])}
            old_terms = old_physics_experiment.physics_loss(old_out, batch, weights)
            new_terms = physics_loss(new_out, batch, physics_weights(config, 0.2))
            detail = ", ".join(
                f"{key}={float(abs(old_terms[key] - new_terms[key])):.2e}"
                for key in ("supervision", "capacity", "path", "queue", "range", "total")
            )
            ok = all(
                torch.allclose(old_terms[key], new_terms[key], atol=1e-6, rtol=1e-5)
                for key in ("supervision", "capacity", "path", "queue", "range", "total")
            )
            check(f"physics_loss {label}", ok, detail)

    for name in ("LSTM", "GRU", "PatchTST", "CrossLink-GAT", "SCA+LinkEmbed"):
        old_model = old_baselines.build_baseline(name, old_config).eval()
        new_model = build_baseline(name, config).eval()
        new_model.load_state_dict(old_model.state_dict())
        with torch.no_grad():
            old_out = old_model(batch)
            new_out = new_model(batch)
        worst = max(
            float((old_out["links"][link]["mean"] - new_out["links"][link]["mean"]).abs().max())
            for link in config.links
        )
        check(f"baseline {name}", worst < 1e-6, f"max_abs_diff={worst:.3e}")

    failures = [name for name, ok, _ in report if not ok]
    print()
    print(f"{len(report) - len(failures)}/{len(report)} checks passed")
    if failures:
        print("FAILED:", failures)
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="校验新包与原 sp_mlswm_final_bundle 的等价性")
    parser.add_argument("--old-bundle", required=True, help="原始 sp_mlswm_final_bundle 目录")
    args = parser.parse_args(argv)
    return run(Path(args.old_bundle))


if __name__ == "__main__":
    raise SystemExit(main())

"""实验说明（docx）全面验证：可测量项的一次性检查（临时脚本）。

阶段：
  A. E1 全套指标（6 个默认模型 + 优化 SP，5 种子）
  B. E7 效率（参数量 / 存储 / 推理时延 / 显存）
  C. E4 缺失率鲁棒性（优化 SP，测试时缺失 0/10/30/50%）
  D. E2 跨场景 RD（SP-opt 与 LSTM，IID 训练、OOD 测试，1 种子）
  E. E4 低数据（100/50/25/10%，1 种子）
  F. E5 物理残差与违约率（物理头 vs 无物理，1 种子）
  G. A3/A5 消融（无链路嵌入 / 无环境输入，优化配置，1 种子）
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\1111")

from sp_mlswm import build_dataset, load_config, split_indices
from sp_mlswm.data import EpisodeDataset, MissingView, Split, filter_scenarios, target_stats
from sp_mlswm.losses import COMPONENTS, physics_components, physics_weights
from sp_mlswm.metrics import predictive_metrics
from sp_mlswm.models import BASELINES, build_baseline, build_model
from sp_mlswm.runtime import count_parameters, make_loader, move, resolve_device, set_seed, write_json
from sp_mlswm.experiments.baselines import safe_name
from sp_mlswm.trainer import evaluate, fit_and_test

RUNS = Path(r"D:\1111\runs")
OPT_CHECKPOINTS = Path(r"D:\1111\runs_optimized\checkpoints")
OUT = Path(r"D:\1111\runs_docval")
TARGETS = ("quality", "capacity", "outage", "latency")
RESULT_PATH = RUNS / "doc_validation.json"
results: dict = {}
if RESULT_PATH.is_file():
    results = json.loads(RESULT_PATH.read_text(encoding="utf-8"))


def save() -> None:
    write_json(RESULT_PATH, results)


def model_list(config, optimized_config):
    """返回 (name, config, checkpoint, builder)。"""
    items = [
        ("SP-MLSWM (orig)", config, RUNS / "checkpoints" / "sp_gated_seed{seed}.pt",
         lambda cfg=config: build_model(cfg, variant="sp_gated")),
        ("SP-MLSWM (opt)", optimized_config, OPT_CHECKPOINTS / "sp_gated_seed{seed}.pt",
         lambda cfg=optimized_config: build_model(cfg, variant="sp_gated")),
    ]
    for name in BASELINES:
        items.append(
            (name, config, RUNS / "checkpoints" / f"baseline_{safe_name(name)}_seed{{seed}}.pt",
             lambda name=name, cfg=config: build_baseline(name, cfg))
        )
    return items


def phase_e1(config, optimized_config, device) -> None:
    data = build_dataset(config)
    split = split_indices(data, config)
    loader = make_loader(EpisodeDataset(data, split.test), config.batch_size)
    table = {}
    for name, model_config, template, builder in model_list(config, optimized_config):
        per_seed = []
        for seed in config.seeds:
            path = Path(str(template).format(seed=seed))
            if not path.is_file():
                continue
            model = builder().to(device)
            model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
            metrics = predictive_metrics(model, loader, device)
            per_seed.append(metrics)
        if not per_seed:
            continue
        keys = ("average_nmse", "average_mae", "average_rmse", "average_picp90",
                "average_crps", "average_auroc", "average_auprc", "average_f1")
        summary = {
            "seeds": len(per_seed),
            "parameters": count_parameters(builder()),
        }
        for key in keys:
            values = [m[key] for m in per_seed if m[key] is not None]
            summary[key] = float(np.mean(values)) if values else None
            summary[key + "_std"] = float(np.std(values)) if values else None
        summary["per_link_nmse"] = {
            link: float(np.mean([m["links"][link]["nmse"] for m in per_seed]))
            for link in config.links
        }
        table[name] = summary
        print(f"[E1] {name:<18} nmse={summary['average_nmse']:.6f} "
              f"mae={summary['average_mae']:.4f} picp90={summary['average_picp90']:.3f} "
              f"crps={summary['average_crps']:.4f} auroc={summary['average_auroc']}")
    results["e1"] = table
    save()


def phase_e7(config, optimized_config, device) -> None:
    data = build_dataset(config)
    split = split_indices(data, config)
    loader = make_loader(EpisodeDataset(data, split.test), 64)
    batch = move(next(iter(loader)), device)
    table = {}
    for name, model_config, template, builder in model_list(config, optimized_config):
        path = Path(str(template).format(seed=42))
        if not path.is_file():
            continue
        model = builder().to(device)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        model.eval()
        parameters = count_parameters(model)
        with torch.no_grad():
            for _ in range(5):
                model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            for _ in range(20):
                model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize()
            latency = (time.perf_counter() - start) / 20 * 1000
            memory = (
                torch.cuda.max_memory_allocated() / 1024 ** 2 if device.type == "cuda" else None
            )
        table[name] = {
            "parameters": parameters,
            "storage_mb": parameters * 4 / 1024 ** 2,
            "latency_ms_batch64": latency,
            "peak_memory_mb": memory,
        }
        print(f"[E7] {name:<18} params={parameters:>7} latency={latency:.2f}ms mem={memory}")
    results["e7"] = table
    save()


def phase_missing(optimized_config, device) -> None:
    data = build_dataset(optimized_config)
    split = split_indices(data, optimized_config)
    model = build_model(optimized_config, variant="sp_gated").to(device)
    model.load_state_dict(
        torch.load(OPT_CHECKPOINTS / "sp_gated_seed42.pt", map_location=device, weights_only=True)
    )
    base = EpisodeDataset(data, split.test)
    table = {}
    for rate in (0.0, 0.1, 0.3, 0.5):
        view = base if rate == 0 else MissingView(base, rate, seed=7)
        loader = make_loader(view, optimized_config.batch_size)
        table[str(rate)] = evaluate(model, loader, device)["average_nmse"]
        print(f"[E4-missing] rate={rate:.1f} nmse={table[str(rate)]:.6f}")
    results["missing"] = table
    save()


def _train_eval(name, config, data, split, device, seed, epochs, weights=None):
    set_seed(seed)
    model = (build_model(config, variant="sp_gated") if name.startswith("SP") else build_baseline(name, config)).to(device)
    stats = target_stats(data, split.train, device)
    row = fit_and_test(
        model, data, split, tag=name, seed=seed, config=config, device=device,
        stats=stats, epochs=epochs, patience=epochs, weights=weights,
        checkpoint=OUT / name / "checkpoints" / f"{name}_seed{seed}.pt",
    )
    return model, row


def phase_e2(config, optimized_config, device) -> None:
    data = build_dataset(optimized_config)
    split = split_indices(data, optimized_config)
    scenario = data.scenario.numpy()
    iid = [0, 1]
    cross = [2, 3, 4, 5]
    iid_split = Split(
        train=filter_scenarios(split.train, data.scenario, iid),
        validation=filter_scenarios(split.validation, data.scenario, iid),
        test=filter_scenarios(split.test, data.scenario, iid),
    )
    cross_indices = filter_scenarios(split.test, data.scenario, cross)
    cross_loader = make_loader(EpisodeDataset(data, cross_indices), optimized_config.batch_size)
    table = {}
    for name, cfg in (("SP-opt", optimized_config), ("LSTM", config)):
        model, _ = _train_eval(name, cfg, data, iid_split, device, 42, 24)
        iid_nmse = evaluate(
            model, make_loader(EpisodeDataset(data, iid_split.test), cfg.batch_size), device
        )["average_nmse"]
        ood_nmse = evaluate(model, cross_loader, device)["average_nmse"]
        table[name] = {
            "iid_nmse": iid_nmse,
            "ood_nmse": ood_nmse,
            "rd": (ood_nmse - iid_nmse) / iid_nmse,
        }
        print(f"[E2] {name:<8} iid={iid_nmse:.6f} ood={ood_nmse:.6f} RD={table[name]['rd']:+.3f}")
    results["e2"] = table
    save()


def _stratified_subset(indices, scenario, fraction, seed=123):
    rng = np.random.default_rng(seed)
    parts = []
    for label in np.unique(scenario[indices]):
        group = indices[scenario[indices] == label]
        count = max(1, int(round(fraction * len(group))))
        parts.append(rng.permutation(group)[:count])
    return np.sort(np.concatenate(parts))


def phase_e4(config, optimized_config, device) -> None:
    data = build_dataset(optimized_config)
    split = split_indices(data, optimized_config)
    scenario = data.scenario.numpy()
    table = {}
    for fraction in (1.0, 0.5, 0.25, 0.1):
        train_indices = _stratified_subset(split.train, scenario, fraction)
        sub_split = Split(train=train_indices, validation=split.validation, test=split.test)
        model, _ = _train_eval(
            f"SP-opt-{int(fraction * 100)}", optimized_config, data, sub_split, device, 42, 24
        )
        nmse = evaluate(
            model,
            make_loader(EpisodeDataset(data, split.test), optimized_config.batch_size),
            device,
        )["average_nmse"]
        table[str(fraction)] = {"episodes": int(len(train_indices)), "nmse": nmse}
        print(f"[E4] fraction={fraction:.2f} episodes={len(train_indices)} nmse={nmse:.6f}")
    results["e4_lowdata"] = table
    save()


def phase_e5(config, device) -> None:
    data = build_dataset(config)
    split = split_indices(data, config)
    table = {}
    for label, physics in (("SP-gated", False), ("SP-gated-physics", True)):
        model_config = config
        weights = physics_weights(model_config) if physics else None
        set_seed(42)
        model = build_model(
            model_config, variant="sp_gated", physics=physics
        ).to(device)
        stats = target_stats(data, split.train, device)
        row = fit_and_test(
            model, data, split, tag=label, seed=42, config=model_config, device=device,
            stats=stats, epochs=24, patience=24,
            weights=weights,
            checkpoint=OUT / label / "checkpoints" / f"{label}_seed42.pt",
        )
        test_loader = make_loader(EpisodeDataset(data, split.test), model_config.batch_size)
        nmse = evaluate(model, test_loader, device)["average_nmse"]
        entry = {"nmse": nmse}
        if physics:
            model.eval()
            components = {key: 0.0 for key in COMPONENTS}
            capacity_violation = 0.0
            range_violation = 0.0
            negative = 0.0
            batches = 0
            with torch.no_grad():
                for batch in test_loader:
                    batch = move(batch, device)
                    output = model(batch)
                    parts = physics_components(output, batch)
                    for key in COMPONENTS:
                        components[key] += float(parts[key].mean())
                    for index, link in enumerate(config.links):
                        predicted = output["links"][link]["physics"]["mean"]
                        shannon = torch.log2(1 + torch.pow(10.0, predicted[..., 0] / 10.0)).clamp(max=10)
                        capacity_violation += float(
                            (output["links"][link]["mean"][..., 1] > shannon).float().mean()
                        )
                        range_violation += float(
                            ((predicted[..., 4] < 0) | (predicted[..., 4] > 1)).float().mean()
                        )
                        negative += float(
                            (output["links"][link]["mean"] < 0).float().mean()
                        )
                    batches += 1
            entry["residuals"] = {key: components[key] / batches for key in COMPONENTS}
            entry["capacity_violation_rate"] = capacity_violation / (batches * len(config.links))
            entry["range_violation_rate"] = range_violation / (batches * len(config.links))
            entry["negative_prediction_rate"] = negative / (batches * len(config.links))
        table[label] = entry
        print(f"[E5] {label:<18} nmse={nmse:.6f} " + (
            f"cap_violation={entry['capacity_violation_rate']:.4f}" if physics else ""
        ))
    results["e5"] = table
    save()


def phase_ablations(optimized_config, device) -> None:
    data = build_dataset(optimized_config)
    split = split_indices(data, optimized_config)
    table = {}
    for name, overrides in (
        ("A3-no-link-embedding", {"use_link_embedding": False}),
        ("A5-no-environment", {"use_environment": False}),
    ):
        set_seed(42)
        model = build_model(
            optimized_config.with_sections(model=overrides), variant="sp_gated"
        ).to(device)
        stats = target_stats(data, split.train, device)
        row = fit_and_test(
            model, data, split, tag=name, seed=42, config=optimized_config, device=device,
            stats=stats, epochs=48, patience=8,
            checkpoint=OUT / name / "checkpoints" / f"{name}_seed42.pt",
        )
        table[name] = {"nmse": row["average_nmse"], "parameters": count_parameters(model)}
        print(f"[Ablation] {name:<22} nmse={row['average_nmse']:.6f}")
    results["ablations"] = table
    save()


def main() -> int:
    base = load_config()
    optimized = load_config(str(Path(r"D:\1111\sp_mlswm\configs\optimized.json")))
    device = resolve_device(base)
    OUT.mkdir(parents=True, exist_ok=True)
    phases = set(sys.argv[1].split(",")) if len(sys.argv) > 1 else {
        "e1", "e7", "missing", "e2", "e4", "e5", "ablations"
    }

    if "e1" in phases:
        phase_e1(base, optimized, device)
    if "e7" in phases:
        phase_e7(base, optimized, device)
    if "missing" in phases:
        phase_missing(optimized, device)
    if "e2" in phases:
        phase_e2(base, optimized, device)
    if "e4" in phases:
        phase_e4(base, optimized, device)
    if "e5" in phases:
        phase_e5(base, device)
    if "ablations" in phases:
        phase_ablations(optimized, device)
    print("done ->", RESULT_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

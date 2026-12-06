"""Graph improvement study: zero-init gate + scenario gate + graph risk probe."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sp_mlswm import build_dataset, load_config, split_indices
from sp_mlswm.data import EpisodeDataset
from sp_mlswm.metrics import auprc
from sp_mlswm.models import build_model
from sp_mlswm.runtime import move, resolve_device, set_seed, write_json
from sp_mlswm.trainer import fit_and_test

OUT = Path(r"D:\1111\runs\graph_improve.json")
CONFIG = Path(r"D:\1111\sp_mlswm\configs\optimized.json")
VARIANTS = {
    "no_graph": {"graph": False},
    "graph": {},
    "zero": {"graph_zero_init": True},
    "zero_scenario": {"graph_zero_init": True, "scenario_gate": True},
}


def loader(data, indices, batch=64):
    return torch.utils.data.DataLoader(
        EpisodeDataset(data, indices), batch_size=batch, shuffle=False, num_workers=0
    )


def model_risk(model, data, indices, device):
    model.eval()
    probabilities = []
    labels = []
    with torch.no_grad():
        for batch in loader(data, indices):
            batch = move(batch, device)
            output = model(batch)
            for link_index, link in enumerate(model.links):
                probabilities.append(output["links"][link]["mean"][..., -1, 2].cpu())
                labels.append((batch["targets"][:, link_index, -1, 2] > 0.5).float().cpu())
    return auprc(torch.cat(probabilities), torch.cat(labels))


def collect_gates(model, data, indices, device):
    model.eval()
    features = []
    labels = []
    with torch.no_grad():
        for batch in loader(data, indices):
            batch = move(batch, device)
            output = model(batch)
            gates = output.get("graph_gates")
            if gates is None or gates.numel() == 0:
                continue
            # (layers, B, L) -> (B*L, layers)
            features.append(gates.permute(1, 2, 0).reshape(-1, gates.shape[0]).cpu())
            labels.append((batch["targets"][..., -1, 2] > 0.5).float().reshape(-1).cpu())
    if not features:
        return None, None
    return torch.cat(features), torch.cat(labels)


def risk_probe(features, labels, seed):
    if features is None:
        return None
    set_seed(seed)
    head = nn.Linear(features.shape[1], 1).cuda()
    optimizer = torch.optim.AdamW(head.parameters(), lr=0.05)
    loss_fn = nn.BCEWithLogitsLoss()
    features = features.cuda()
    labels = labels.cuda()
    for _ in range(400):
        optimizer.zero_grad()
        loss = loss_fn(head(features).squeeze(-1), labels)
        loss.backward()
        optimizer.step()
    return head


def main() -> None:
    config = load_config(CONFIG)
    data = build_dataset(config)
    split = split_indices(data, config)
    device = resolve_device(config)
    results = {}
    for name, overrides in VARIANTS.items():
        rows = []
        probe_scores = []
        for seed in config.seeds:
            set_seed(seed)
            model = build_model(config, variant="sp_gated", **overrides).to(device)
            result = fit_and_test(
                model,
                data,
                split,
                tag=name,
                seed=seed,
                config=config,
                device=device,
            )
            row = {
                "seed": seed,
                "nmse": float(result["average_nmse"]),
                "model_auprc": float(model_risk(model, data, split.test, device)),
                "parameters": result["parameters"],
            }
            # Post-hoc graph risk head: fit on train gates, score test gates.
            train_x, train_y = collect_gates(model, data, split.train, device)
            test_x, test_y = collect_gates(model, data, split.test, device)
            if train_x is not None:
                head = risk_probe(train_x, train_y, seed)
                with torch.no_grad():
                    probability = torch.sigmoid(head(test_x.cuda()).squeeze(-1)).cpu()
                score = auprc(probability, test_y)
                row["probe_auprc"] = float(score) if score is not None else None
                if row["probe_auprc"] is not None:
                    probe_scores.append(row["probe_auprc"])
            rows.append(row)
            print(name, seed, round(row["nmse"], 6), row.get("probe_auprc"))
        results[name] = {
            "nmse_mean": float(np.mean([r["nmse"] for r in rows])),
            "nmse_std": float(np.std([r["nmse"] for r in rows])),
            "model_auprc_mean": float(np.mean([r["model_auprc"] for r in rows])),
            "probe_auprc_mean": float(np.mean(probe_scores)) if probe_scores else None,
            "parameters": rows[0]["parameters"],
            "rows": rows,
        }
    write_json(OUT, results)
    print(json.dumps({k: {kk: v[kk] for kk in ("nmse_mean", "probe_auprc_mean")} for k, v in results.items()}, indent=2))


if __name__ == "__main__":
    main()

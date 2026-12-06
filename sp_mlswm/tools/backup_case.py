"""Illustrative risk-aware backup selection analysis (no training)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\1111")

from sp_mlswm import build_dataset, load_config, split_indices
from sp_mlswm.data import EpisodeDataset
from sp_mlswm.models import build_model
from sp_mlswm.runtime import make_loader, move, resolve_device
from sp_mlswm.trainer import evaluate

config = load_config(str(Path(r"D:\1111\sp_mlswm\configs\optimized.json")))
device = resolve_device(config)
data = build_dataset(config)
split = split_indices(data, config)
loader = make_loader(EpisodeDataset(data, split.test), config.batch_size)

rows = []
for seed in config.seeds:
    model = build_model(config, variant="sp_gated").to(device)
    model.load_state_dict(
        torch.load(
            Path(r"D:\1111\runs_optimized\checkpoints") / f"sp_gated_seed{seed}.pt",
            map_location=device,
            weights_only=True,
        )
    )
    model.eval()
    predicted_risk, actual_risk = [], []
    with torch.no_grad():
        for batch in loader:
            batch = move(batch, device)
            output = model(batch)
            probability = torch.stack(
                [output["links"][link]["mean"][..., 2].max(dim=1).values for link in config.links],
                dim=1,
            ).cpu()
            target = batch["targets"][..., 2].max(dim=2).values.cpu()
            predicted_risk.append(probability)
            actual_risk.append(target)
    predicted_risk = torch.cat(predicted_risk)
    actual_risk = torch.cat(actual_risk)

    primary = predicted_risk.argmax(dim=1)
    masked = predicted_risk.clone()
    masked[torch.arange(len(primary)), primary] = 2.0
    backup = masked.argmin(dim=1)
    oracle = actual_risk.clone()
    oracle[torch.arange(len(primary)), primary] = 2.0
    oracle = oracle.argmin(dim=1)

    primary_actual = actual_risk[torch.arange(len(primary)), primary]
    backup_actual = actual_risk[torch.arange(len(primary)), backup]
    oracle_actual = actual_risk[torch.arange(len(primary)), oracle]
    reduction = primary_actual - backup_actual
    rows.append(
        {
            "seed": int(seed),
            "risk_reduction_rate": float((backup_actual < primary_actual).float().mean()),
            "mean_risk_drop": float(reduction.mean()),
            "relative_drop": float((reduction.sum() / primary_actual.sum()).item()),
            "oracle_drop": float((primary_actual - oracle_actual).sum() / primary_actual.sum()),
            "high_risk_fraction": float((primary_actual > 0.5).float().mean()),
        }
    )
    print(rows[-1])

summary = {
    key: {
        "mean": float(np.mean([row[key] for row in rows])),
        "std": float(np.std([row[key] for row in rows])),
    }
    for key in rows[0]
    if key != "seed"
}
Path(r"D:\1111\runs\backup_case.json").write_text(
    json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False) + "\n",
    encoding="utf-8",
)
print("written", r"D:\1111\runs\backup_case.json")
print(summary)

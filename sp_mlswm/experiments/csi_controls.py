"""Confound controls for the UMa/UMi anchor.

1. independent_joint: two separate models (no shared parameters), each trained on
   the union of UMa+UMi (19,200 windows) -> controls for training-data quantity.
2. shared_half: one shared model trained on 4,800 windows per domain (9,600 total)
   -> controls for data efficiency of sharing.
3. shared_uma_only: shared architecture trained on UMa only -> like-for-like
   comparison with the single-domain SCA-LLM result (0.0755).
4. independent_2x: per-domain independent models trained for 2x epochs
   -> controls for optimization steps.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, r"D:\1111")

from sp_mlswm.experiments.csi_anchor import (
    BATCH,
    CSIWindows,
    DualWindows,
    IndependentCSI,
    SharedCSI,
    _DomainWrapper,
    evaluate,
    load_domain,
    train_model,
)

OUT = Path(r"D:\1111\runs\csi_controls.json")
SEEDS = (42, 43, 44)
domains = {name: load_domain(name) for name in ("UMa", "UMi")}
rows = []


def loader(dataset, shuffle=False):
    return torch.utils.data.DataLoader(
        dataset, batch_size=BATCH, shuffle=shuffle, num_workers=0
    )


for seed in SEEDS:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train = [CSIWindows(domains[name]["train"], True, seed) for name in ("UMa", "UMi")]
    test = [CSIWindows(domains[name]["test"], False) for name in ("UMa", "UMi")]
    dual_train = loader(DualWindows(*train), shuffle=True)

    # 1. independent parameters, joint data (two separate models)
    scores = []
    for index in range(2):
        torch.manual_seed(seed + 100 + index)
        model = SharedCSI().cuda()
        train_model(model, dual_train, epochs=40)
        scores.append(evaluate(model, loader(_DomainWrapper(test[index], index))))
    rows.append({"seed": seed, "model": "independent_joint", "UMa": scores[0], "UMi": scores[1]})
    print("independent_joint", seed, [round(v, 5) for v in scores])

    # 2. shared with half data
    half = [
        CSIWindows(domains[name]["train"][:4800], True, seed) for name in ("UMa", "UMi")
    ]
    torch.manual_seed(seed + 200)
    model = SharedCSI().cuda()
    train_model(model, loader(DualWindows(*half), shuffle=True), epochs=40)
    scores = [
        evaluate(model, loader(_DomainWrapper(test[index], index))) for index in range(2)
    ]
    rows.append({"seed": seed, "model": "shared_half", "UMa": scores[0], "UMi": scores[1]})
    print("shared_half", seed, [round(v, 5) for v in scores])

    # 3. shared UMa-only (single domain)
    torch.manual_seed(seed + 300)
    model = SharedCSI().cuda()
    train_model(model, loader(_DomainWrapper(train[0], 0), shuffle=True), epochs=40)
    score = evaluate(model, loader(_DomainWrapper(test[0], 0)))
    rows.append({"seed": seed, "model": "shared_uma_only", "UMa": score, "UMi": None})
    print("shared_uma_only", seed, [round(score, 5)])

    # 4. independent per-domain with 2x epochs
    scores = []
    for index in range(2):
        torch.manual_seed(seed + 400 + index)
        model = IndependentCSI().cuda()
        train_model(model, loader(_DomainWrapper(train[index], index), shuffle=True), epochs=80)
        scores.append(evaluate(model, loader(_DomainWrapper(test[index], index))))
    rows.append({"seed": seed, "model": "independent_2x", "UMa": scores[0], "UMi": scores[1]})
    print("independent_2x", seed, [round(v, 5) for v in scores])

summary = {}
for label in ("independent_joint", "shared_half", "shared_uma_only", "independent_2x"):
    entries = [row for row in rows if row["model"] == label]
    summary[label] = {
        "UMa_mean": float(np.mean([row["UMa"] for row in entries])),
        "UMa_std": float(np.std([row["UMa"] for row in entries])),
        "UMi_mean": (
            float(np.mean([row["UMi"] for row in entries if row["UMi"] is not None]))
            if any(row["UMi"] is not None for row in entries)
            else None
        ),
        "UMi_std": (
            float(np.std([row["UMi"] for row in entries if row["UMi"] is not None]))
            if any(row["UMi"] is not None for row in entries)
            else None
        ),
        "seeds": len(entries),
    }
OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")
print(json.dumps(summary, indent=2))
print("written", OUT)

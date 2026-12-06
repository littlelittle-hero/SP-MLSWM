"""RAN PM time-shuffled split control (leakage check)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sp_mlswm import load_config
from sp_mlswm.data import ExperimentData, Split
from sp_mlswm.experiments.ran_pm_stress import VARIANTS, build_data, evaluate, train
from sp_mlswm.models import build_model
from sp_mlswm.runtime import set_seed, write_json

OUT = Path(r"D:\1111\runs\ran_pm_shuffle.json")


def main() -> None:
    data, split, links = build_data()
    generator = np.random.default_rng(20261205)
    permutation = generator.permutation(len(data.values))
    shuffled = ExperimentData(
        values=data.values[torch.from_numpy(permutation)],
        targets=data.targets[torch.from_numpy(permutation)],
        scenario=data.scenario[torch.from_numpy(permutation)],
        adjacency=data.adjacency[torch.from_numpy(permutation)],
        physics={},
    )
    windows = len(shuffled.values)
    train_end = int(windows * 0.70)
    validation_end = int(windows * 0.85)
    gap = 1
    split = Split(
        train=np.arange(0, train_end),
        validation=np.arange(train_end + gap, validation_end),
        test=np.arange(validation_end + gap, windows),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    for label, settings in VARIANTS.items():
        config = load_config(
            overrides={
                "links": links,
                "data": {"pred_len": 1},
                "model": {
                    "hidden_size": 32,
                    "pooling": "last",
                    "activations": False,
                    "clean_shared_decoder": True,
                    "shared_feature_indices": settings["shared_feature_indices"],
                    "private_feature_indices": settings["private_feature_indices"],
                },
                "training": {"epochs": 60, "patience": 10, "batch_size": 128, "seeds": [42, 43, 44]},
                "paths": {"runs": "runs"},
            }
        )
        for seed in config.seeds:
            set_seed(seed)
            model = build_model(config, variant=settings["variant"]).to(device)
            train(model, shuffled, split, device)
            score = evaluate(model, shuffled, split.test, 128, device)
            rows.append({"variant": label, "seed": seed, "nmse": score})
            print(label, seed, round(score, 4))
    summary = {}
    for label in VARIANTS:
        entries = [row for row in rows if row["variant"] == label]
        summary[label] = {
            "mean": float(np.mean([row["nmse"] for row in entries])),
            "std": float(np.std([row["nmse"] for row in entries])),
            "seeds": len(entries),
        }
    write_json(OUT, {"summary": summary, "rows": rows})
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

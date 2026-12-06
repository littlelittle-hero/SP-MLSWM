"""A2 and c_t-routing ablations on the 3-link testbed (MSE + persistence skip)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"D:\1111")

from sp_mlswm import load_config
from sp_mlswm.data import EpisodeDataset, ExperimentData, Split
from sp_mlswm.models import build_model
from sp_mlswm.runtime import move, set_seed

DATA = Path(r"D:\1111\testbed\testbed_dataset.npz")
OUT = Path(r"D:\1111\testbed\ablation.json")


def load():
    payload = np.load(DATA)
    data = ExperimentData(
        values=torch.from_numpy(payload["values"]),
        targets=torch.from_numpy(payload["targets"]),
        scenario=torch.zeros(len(payload["values"]), dtype=torch.long),
        adjacency=torch.from_numpy(payload["adjacency"]),
        physics={},
    )
    split = Split(
        train=payload["train"], validation=payload["validation"], test=payload["test"]
    )
    return data, split, [str(link) for link in payload["links"]]


def loader(data, indices, batch, shuffle, seed=0):
    return torch.utils.data.DataLoader(
        EpisodeDataset(data, indices),
        batch_size=batch,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


def predict(model, batch):
    output = model(batch)
    stacked = torch.stack([output["links"][link]["mean"] for link in model.links], dim=1)
    skip = batch["values"][:, :, -1, 0:4].unsqueeze(2)
    return stacked + skip


@torch.no_grad()
def evaluate(model, data, indices, batch):
    model.eval()
    error = 0.0
    power = 0.0
    for sample in loader(data, indices, batch, False):
        sample = move(sample, torch.device("cuda"))
        prediction = predict(model, sample)
        error += float(((prediction - sample["targets"]) ** 2).sum())
        power += float((sample["targets"] ** 2).sum())
    return error / max(power, 1e-12)


def train(model, data, split, batch=64, epochs=40, patience=10):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    train_loader = loader(data, split.train, batch, True, 42)
    best = copy.deepcopy(model.state_dict())
    best_score = float("inf")
    stale = 0
    for _ in range(epochs):
        model.train()
        for sample in train_loader:
            sample = move(sample, torch.device("cuda"))
            optimizer.zero_grad()
            loss = loss_fn(predict(model, sample), sample["targets"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = evaluate(model, data, split.validation, batch)
        if score < best_score - 1e-4:
            best_score = score
            best = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best)


VARIANTS = {
    "full": {
        "variant": "sp_gated",
        "shared_feature_indices": [5],
        "private_feature_indices": [0, 1, 2, 3, 4, 6, 7],
    },
    "no_private": {
        "variant": "shared_decoder",
        "shared_feature_indices": [5],
        "private_feature_indices": [0, 1, 2, 3, 4, 6, 7],
    },
    "leak": {
        "variant": "sp_gated",
        "shared_feature_indices": [0, 1, 2, 3, 4],
        "private_feature_indices": [5, 6, 7],
    },
    "private_fusion": {
        "variant": "sp_private",
        "shared_feature_indices": [5],
        "private_feature_indices": [0, 1, 2, 3, 4, 6, 7],
    },
}


def main():
    data, split, links = load()
    rows = []
    for label, settings in VARIANTS.items():
        config = load_config(
            overrides={
                "links": links,
                "data": {"pred_len": 3},
                "model": {
                    "hidden_size": 32,
                    "pooling": "last",
                    "clean_shared_decoder": True,
                    "activations": False,
                    "ct_concat": True,
                    "shared_feature_indices": settings["shared_feature_indices"],
                    "private_feature_indices": settings["private_feature_indices"],
                },
                "training": {"epochs": 40, "patience": 10, "batch_size": 64, "seeds": [42, 43, 44]},
                "paths": {"runs": "runs"},
            }
        )
        for seed in config.seeds:
            set_seed(seed)
            model = build_model(config, variant=settings["variant"]).cuda()
            train(model, data, split)
            score = evaluate(model, data, split.test, 64)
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
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

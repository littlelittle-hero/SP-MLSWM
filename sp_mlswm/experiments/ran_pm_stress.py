"""Real multi-RAT stress test used in Table XIII (18 links, persistence skip, MSE).

Data: public RAN PM counters (Zenodo 17815388, CC BY 4.0), prepared by
``sp_mlswm.tools.prepare_ran_pm_multilink``.  Variants: full / no-private / leak.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from sp_mlswm import load_config
from sp_mlswm.data import EpisodeDataset, ExperimentData, Split
from sp_mlswm.models import build_model
from sp_mlswm.runtime import move, set_seed, write_json

DATA = Path(r"D:\1111\data_public\ran_pm_multilink.npz")
OUT = Path(r"D:\1111\runs\ran_pm_multilink.json")
HORIZON = 1


def build_data():
    payload = np.load(DATA)
    raw_values = payload["values"].astype(np.float64).transpose(0, 2, 1, 3)
    raw_targets = payload["targets"].astype(np.float64).transpose(0, 2, 1, 3)
    hours = payload["hours"].astype(np.float64)
    links = [str(link) for link in payload["links"]]
    sites = [str(site) for site in payload["sites"]]
    windows = raw_values.shape[0]

    train_end = int(windows * 0.70)
    validation_end = int(windows * 0.85)
    gap = HORIZON
    train = np.arange(0, train_end)
    validation = np.arange(train_end + gap, validation_end)
    test = np.arange(validation_end + gap, windows)

    mean = raw_values[train].mean(axis=(0, 1, 2))
    std = raw_values[train].std(axis=(0, 1, 2)) + 1e-6
    values = np.clip((raw_values - mean) / std, -10.0, 10.0)

    common = values[..., 2].mean(axis=1)
    private = values[..., 2] - common[:, None, :]
    phase = 2.0 * np.pi * hours / 24.0
    sin = np.broadcast_to(np.sin(phase)[:, None, None], values.shape[:3])
    cos = np.broadcast_to(np.cos(phase)[:, None, None], values.shape[:3])
    features = np.stack(
        [
            values[..., 0],
            values[..., 1],
            values[..., 2],
            values[..., 3],
            private,
            np.broadcast_to(common[:, None, :], values.shape[:3]),
            sin,
            cos,
        ],
        axis=-1,
    )

    target_mean = raw_targets[train].mean(axis=(0, 1, 2))
    target_std = raw_targets[train].std(axis=(0, 1, 2)) + 1e-6
    targets = (raw_targets - target_mean) / target_std

    count = features.shape[0]
    link_count = features.shape[1]
    adjacency = np.zeros((link_count, link_count), dtype=np.float32)
    for site in sorted(set(sites)):
        indices = [index for index, value in enumerate(sites) if value == site]
        adjacency[np.ix_(indices, indices)] = 1.0
    adjacency = np.broadcast_to(adjacency, (count, link_count, link_count)).copy()

    data = ExperimentData(
        values=torch.from_numpy(features.astype(np.float32)),
        targets=torch.from_numpy(targets.astype(np.float32)),
        scenario=torch.zeros(count, dtype=torch.long),
        adjacency=torch.from_numpy(adjacency),
        physics={},
    )
    return data, Split(train=train, validation=validation, test=test), links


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
}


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
    return stacked + batch["values"][:, :, -1, 0:4].unsqueeze(2)


@torch.no_grad()
def evaluate(model, data, indices, batch, device):
    model.eval()
    error = 0.0
    power = 0.0
    for sample in loader(data, indices, batch, False):
        sample = move(sample, device)
        prediction = predict(model, sample)
        error += float(((prediction - sample["targets"]) ** 2).sum())
        power += float((sample["targets"] ** 2).sum())
    return error / max(power, 1e-12)


def train(model, data, split, device, batch=128, epochs=60, patience=10):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    train_loader = loader(data, split.train, batch, True, 42)
    best = copy.deepcopy(model.state_dict())
    best_score = float("inf")
    stale = 0
    for _ in range(epochs):
        model.train()
        for sample in train_loader:
            sample = move(sample, device)
            optimizer.zero_grad()
            loss = loss_fn(predict(model, sample), sample["targets"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = evaluate(model, data, split.validation, batch, device)
        if score < best_score - 1e-4:
            best_score = score
            best = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break
    model.load_state_dict(best)


def main() -> None:
    data, split, links = build_data()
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
                "training": {
                    "epochs": 60,
                    "patience": 10,
                    "batch_size": 128,
                    "seeds": [42, 43, 44],
                },
                "paths": {"runs": "runs"},
            }
        )
        for seed in config.seeds:
            set_seed(seed)
            model = build_model(config, variant=settings["variant"]).to(device)
            train(model, data, split, device)
            score = evaluate(model, data, split.test, 128, device)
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

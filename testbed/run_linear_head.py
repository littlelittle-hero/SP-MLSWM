"""Sanity check: pure Linear(3D -> pred_len*4) shared head on the testbed."""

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
OUT = Path(r"D:\1111\testbed\linear_head.json")


def load():
    payload = np.load(DATA)
    data = ExperimentData(
        values=torch.from_numpy(payload["values"]),
        targets=torch.from_numpy(payload["targets"]),
        scenario=torch.zeros(len(payload["values"]), dtype=torch.long),
        adjacency=torch.from_numpy(payload["adjacency"]),
        physics={},
    )
    split = Split(payload["train"], payload["validation"], payload["test"])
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
    return torch.stack([output["links"][link]["mean"] for link in model.links], dim=1)


@torch.no_grad()
def evaluate(model, data, indices, batch=64):
    model.eval()
    error = 0.0
    power = 0.0
    for sample in loader(data, indices, batch, False):
        sample = move(sample, torch.device("cuda"))
        prediction = predict(model, sample)
        error += float(((prediction - sample["targets"]) ** 2).sum())
        power += float((sample["targets"] ** 2).sum())
    return error / max(power, 1e-12)


def analytical(data, split):
    values = data.values.numpy()
    targets = data.targets.numpy()
    cts = values[..., [5]]
    last = cts[..., -1, :]
    mean = cts.mean(axis=2)
    delta = last - cts[..., -2, :]
    features = np.concatenate([last, mean, delta], axis=-1)  # (E, L, 3)
    x = features.reshape(-1, 3)
    y = targets.reshape(-1, targets.shape[2] * 4)
    train_rows = np.repeat(split.train, features.shape[1])
    test_rows = np.repeat(split.test, features.shape[1])
    design = np.concatenate([np.ones((len(x), 1)), x], axis=1)
    weights = np.linalg.solve(
        design[train_rows].T @ design[train_rows] + 1e-8 * np.eye(4),
        design[train_rows].T @ y[train_rows],
    )
    prediction = design[test_rows] @ weights
    return float(((prediction - y[test_rows]) ** 2).sum() / (y[test_rows] ** 2).sum())


def main():
    data, split, links = load()
    reference = analytical(data, split)
    rows = []
    for seed in (42, 43, 44):
        set_seed(seed)
        config = load_config(
            overrides={
                "links": links,
                "data": {"pred_len": 3},
                "model": {
                    "hidden_size": 32,
                    "pooling": "last",
                    "graph": False,
                    "clean_shared_decoder": True,
                    "linear_shared_head": True,
                    "activations": False,
                    "shared_feature_indices": [5],
                    "private_feature_indices": [0, 1, 2, 3, 4, 6, 7],
                },
                "training": {"epochs": 200, "patience": 20, "batch_size": 64, "seeds": [seed]},
                "paths": {"runs": "runs"},
            }
        )
        model = build_model(config, variant="shared_decoder").cuda()
        for parameter in model.parameters():
            parameter.requires_grad = False
        for parameter in model.linear_head.parameters():
            parameter.requires_grad = True
        optimizer = torch.optim.AdamW(model.linear_head.parameters(), lr=1e-2)
        loss_fn = nn.MSELoss()
        for _ in range(200):
            model.train()
            for sample in loader(data, split.train, 64, True, seed):
                sample = move(sample, torch.device("cuda"))
                optimizer.zero_grad()
                loss = loss_fn(predict(model, sample), sample["targets"])
                loss.backward()
                optimizer.step()
        score = evaluate(model, data, split.test)
        rows.append({"seed": seed, "nmse": score})
        print(seed, round(score, 4))

    mean = float(np.mean([row["nmse"] for row in rows]))
    OUT.write_text(
        json.dumps({"analytical": reference, "model_mean": mean, "rows": rows}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print("analytical", round(reference, 4), "model", round(mean, 4))
    print("written", OUT)


if __name__ == "__main__":
    main()

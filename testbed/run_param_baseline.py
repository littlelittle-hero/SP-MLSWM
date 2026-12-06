"""Parameter-matched recurrent baselines on the 3-link testbed (MSE, persistence skip)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, r"D:\1111")

from sp_mlswm.data import EpisodeDataset, ExperimentData, Split
from sp_mlswm.runtime import move, set_seed

DATA = Path(r"D:\1111\testbed\testbed_dataset.npz")
OUT = Path(r"D:\1111\testbed\param_baselines.json")


class Recurrent(nn.Module):
    def __init__(self, cell: str, hidden: int = 192, pred_len: int = 3) -> None:
        super().__init__()
        rnn = nn.GRU if cell == "GRU" else nn.LSTM
        self.rnn = rnn(8, hidden, num_layers=2, batch_first=True, dropout=0.1)
        self.head = nn.Linear(hidden, pred_len * 4)

    def forward(self, batch):
        values = batch["values"]  # (B, L, T, 8)
        batch_size, links, steps, features = values.shape
        output, _ = self.rnn(values.reshape(batch_size * links, steps, features))
        prediction = self.head(output[:, -1]).reshape(batch_size, links, 3, 4)
        skip = batch["values"][:, :, -1, 0:4].unsqueeze(2)
        return prediction + skip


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
    return data, split


def loader(data, indices, batch, shuffle, seed=0):
    return torch.utils.data.DataLoader(
        EpisodeDataset(data, indices),
        batch_size=batch,
        shuffle=shuffle,
        num_workers=0,
        generator=torch.Generator().manual_seed(seed),
    )


@torch.no_grad()
def evaluate(model, data, indices):
    model.eval()
    error = 0.0
    power = 0.0
    for sample in loader(data, indices, 64, False):
        sample = move(sample, torch.device("cuda"))
        prediction = model(sample)
        error += float(((prediction - sample["targets"]) ** 2).sum())
        power += float((sample["targets"] ** 2).sum())
    return error / max(power, 1e-12)


def train(model, data, split, seed):
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.MSELoss()
    best = copy.deepcopy(model.state_dict())
    best_score = float("inf")
    stale = 0
    for _ in range(60):
        model.train()
        for sample in loader(data, split.train, 64, True, seed):
            sample = move(sample, torch.device("cuda"))
            optimizer.zero_grad()
            loss = loss_fn(model(sample), sample["targets"])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        score = evaluate(model, data, split.validation)
        if score < best_score - 1e-4:
            best_score = score
            best = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= 10:
                break
    model.load_state_dict(best)


def main():
    data, split = load()
    rows = []
    for cell in ("GRU", "LSTM"):
        for seed in (42, 43, 44):
            set_seed(seed)
            model = Recurrent(cell).cuda()
            train(model, data, split, seed)
            score = evaluate(model, data, split.test)
            rows.append({"model": cell, "seed": seed, "nmse": score, "params": sum(p.numel() for p in model.parameters())})
            print(cell, seed, round(score, 4))
    summary = {}
    for cell in ("GRU", "LSTM"):
        entries = [row for row in rows if row["model"] == cell]
        summary[cell] = {
            "mean": float(np.mean([row["nmse"] for row in entries])),
            "std": float(np.std([row["nmse"] for row in entries])),
            "params": entries[0]["params"],
        }
    OUT.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

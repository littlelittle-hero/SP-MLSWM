"""Convert the 3-link testbed log into an episode dataset and run diagnostics."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

LOG = Path(r"D:\1111\testbed\testbed_log.csv")
OUT = Path(r"D:\1111\testbed\testbed_dataset.npz")
DIAG = Path(r"D:\1111\testbed\diagnostics.json")
SEQ, HORIZON = 12, 3
LINKS = ("wifi", "lte", "5g")

frame = pd.read_csv(LOG)
frame["timestamp"] = frame["timestamp"].round(0).astype(int)
frame = frame[frame["timestamp"] < frame["timestamp"].max()]
pivots = {}
for metric in ("rtt_mean", "loss", "throughput"):
    pivots[metric] = frame.pivot_table(index="timestamp", columns="link", values=metric, aggfunc="mean")
    pivots[metric] = pivots[metric].interpolate(limit=5).ffill().bfill()

index = pivots["rtt_mean"].index
rtt = pivots["rtt_mean"][list(LINKS)].to_numpy(dtype=np.float64)
loss = pivots["loss"][list(LINKS)].to_numpy(dtype=np.float64)
throughput = pivots["throughput"][list(LINKS)].to_numpy(dtype=np.float64)

raw = np.stack(
    [
        -np.log(np.clip(rtt, 1e-3, None)),
        np.log1p(throughput),
        loss,
        rtt,
    ],
    axis=-1,
)  # (T, L, 4)

windows = raw.shape[0] - SEQ - HORIZON + 1
values_raw = np.stack([raw[start : start + SEQ] for start in range(windows)]).transpose(0, 2, 1, 3)
targets_raw = np.stack(
    [raw[start + SEQ : start + SEQ + HORIZON] for start in range(windows)]
).transpose(0, 2, 1, 3)
hours = (index.to_numpy(dtype=np.float64) % 600.0) / 600.0

train_end = int(windows * 0.70)
validation_end = int(windows * 0.85)
gap = HORIZON
train = np.arange(0, train_end)
validation = np.arange(train_end + gap, validation_end)
test = np.arange(validation_end + gap, windows)

mean = values_raw[train].mean(axis=(0, 1, 2))
std = values_raw[train].std(axis=(0, 1, 2)) + 1e-6
values = np.clip((values_raw - mean) / std, -10, 10)
common = values[..., 3].mean(axis=1)  # cross-link mean latency = c_t
private = values[..., 3] - common[:, None, :]
phase = 2 * np.pi * (
    (index.to_numpy(dtype=np.float64)[SEQ - 1 : SEQ - 1 + windows] % 600.0) / 600.0
)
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

target_mean = targets_raw[train].mean(axis=(0, 1, 2))
target_std = targets_raw[train].std(axis=(0, 1, 2)) + 1e-6
targets = (targets_raw - target_mean) / target_std

adjacency = np.ones((len(LINKS), len(LINKS)), dtype=np.float32)
adjacency = np.broadcast_to(adjacency, (windows, len(LINKS), len(LINKS))).copy()

np.savez_compressed(
    OUT,
    values=features.astype(np.float32),
    targets=targets.astype(np.float32),
    adjacency=adjacency,
    train=train,
    validation=validation,
    test=test,
    links=np.asarray(LINKS),
)
print("shape", features.shape, targets.shape, "windows", windows, "split", len(train), len(validation), len(test))


def nmse(prediction, target):
    return float(((prediction - target) ** 2).sum() / (target**2).sum())


def ridge(features_, target, alpha=1e-2):
    x = features_.reshape(len(features_), -1)
    y = target.reshape(len(target), -1)
    design = np.concatenate([np.ones((len(x), 1)), x], axis=1)
    weights = np.linalg.solve(
        design[train].T @ design[train] + alpha * np.eye(design.shape[1]),
        design[train].T @ y[train],
    )
    return nmse(design[test] @ weights, y[test])


last = values[:, :, -1, :]
persistence = np.repeat(last[:, :, None, :], targets.shape[2], axis=2)
persistence_nmse = nmse(persistence[test], targets[test])
common_last = last[:, :, 3].mean(axis=1, keepdims=True)
common_last = np.broadcast_to(common_last[:, :, None], (windows, len(LINKS), 1))
c_nmse = ridge(common_last, targets)
flat = values[train].reshape(train_end, -1)
flat = flat - flat.mean(axis=0, keepdims=True)
u, s, vt = np.linalg.svd(flat, full_matrices=False)
share = float(s[0] ** 2 / (s**2).sum())
score = ((values.reshape(windows, -1) - flat.mean(axis=0)) @ vt[0]).reshape(windows, 1, 1)
score = np.broadcast_to(score, (windows, len(LINKS), 1))
pca_nmse = ridge(score, targets)
private_nmse = ridge(last, targets)
best = min(c_nmse, pca_nmse, private_nmse)
diagnostics = {
    "persistence": persistence_nmse,
    "c_t_mean_linear": c_nmse,
    "pca_share": share,
    "c_t_pca_linear": pca_nmse,
    "private_only_ridge": private_nmse,
    "headroom_vs_persistence": 1 - best / persistence_nmse,
}
DIAG.write_text(json.dumps(diagnostics, indent=2) + "\n", encoding="utf-8")
print(json.dumps(diagnostics, indent=2))

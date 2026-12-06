"""Prepare a real multi-link / multi-RAT dataset with a common factor and private observations.

Source: Zenodo 17815388 (CC BY 4.0), Dataset_01 (LTE 2100 + NR 1800).
Links: 5 sites x 3 sectors x 2 technologies = 30 links.
Common factor c_t: cross-link mean of standardized RB utilisation.
Private observations: each link's own CQI / volume / load / latency.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(r"D:\1111\data_public\pm_counters\Dataset_01\Dataset_01\Baseband_02")
FILES = {"LTE": (BASE / "Dataset_01_LTE_2100.csv", "4G"), "NR": (BASE / "Dataset_01_NR_1800.csv", "5G")}
OUT = Path(r"D:\1111\data_public\ran_pm_multilink.npz")
SEQ, HORIZON = 12, 1
SITES = 3


def counters(path: Path, prefix: str) -> pd.DataFrame:
    frame = pd.read_csv(path, parse_dates=["Timestamp"]).sort_values("Timestamp")
    cqi_cols = [f"{prefix} CQI rank {index}" for index in range(1, 5)]
    counts = frame[cqi_cols].fillna(0.0).to_numpy(dtype=np.float64)
    total = counts.sum(axis=1)
    ranks = np.arange(1, 5, dtype=np.float64)
    frame["cqi"] = np.divide(counts @ ranks, total, out=np.zeros_like(total), where=total > 0)
    frame["volume"] = np.log1p(
        (
            frame[f"{prefix} data volume DL"].fillna(0.0)
            + frame[f"{prefix} data volume UL"].fillna(0.0)
        )
        * 4.0
    )
    frame["load"] = (frame[f"{prefix} RB utilization"].fillna(0.0) / 100.0).clip(0.0, 1.0)
    frame["latency"] = 1.0 / (1.0 - frame["load"].clip(upper=0.95))
    return frame


frames = {name: counters(path, prefix) for name, (path, prefix) in FILES.items()}
pivots = {}
for name, frame in frames.items():
    for metric in ("cqi", "volume", "load", "latency"):
        pivot = frame.pivot_table(
            index="Timestamp", columns=["Base station", "Sector"], values=metric, aggfunc="mean"
        )
        pivot = pivot.interpolate(limit=8).ffill().bfill()
        pivots[(name, metric)] = pivot

index = pivots[("LTE", "cqi")].index
all_sites = sorted({column[0] for column in pivots[("LTE", "cqi")].columns})
scored = []
for site in all_sites:
    columns = [(site, sector) for sector in (1, 2, 3)]
    if not all(column in pivots[(name, "cqi")].columns for name in FILES for column in columns):
        continue
    score = np.mean(
        [
            float(1.0 - pivots[(name, metric)][column].isna().mean())
            for name in FILES
            for metric in ("cqi", "volume", "load", "latency")
            for column in columns
        ]
    )
    scored.append((score, site))
selected = [site for score, site in sorted(scored, reverse=True)[:SITES]]

links, series = [], []
for site in selected:
    for name in ("LTE", "NR"):
        for sector in (1, 2, 3):
            column = (site, sector)
            links.append(f"{site}/{name}/S{sector}")
            series.append(
                np.stack(
                    [
                        pivots[(name, metric)][column].reindex(index).to_numpy(dtype=np.float32)
                        for metric in ("cqi", "volume", "load", "latency")
                    ],
                    axis=-1,
                )
            )
raw = np.stack(series, axis=1)  # (T, L, 4)
hours = index.hour.to_numpy() + index.minute.to_numpy() / 60.0
windows = raw.shape[0] - SEQ - HORIZON + 1
values = np.stack([raw[start : start + SEQ] for start in range(windows)])
targets = np.stack([raw[start + SEQ : start + SEQ + HORIZON] for start in range(windows)])
window_hours = hours[SEQ - 1 : SEQ - 1 + windows]
sites_array = np.asarray([link.split("/")[0] for link in links])

OUT.parent.mkdir(parents=True, exist_ok=True)
np.savez_compressed(
    OUT,
    values=values.astype(np.float32),
    targets=targets.astype(np.float32),
    hours=window_hours.astype(np.float32),
    links=np.asarray(links),
    sites=sites_array,
)
print("sites", selected)
print("shape", values.shape, targets.shape, "windows", windows, "links", len(links))
print("missing per metric", [float(np.isnan(raw[..., i]).mean()) for i in range(4)])

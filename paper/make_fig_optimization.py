"""Regenerate Figure 5 with readable labels (horizontal bars)."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Values match runs/optimization_summary.json and the original Figure 5.
LABELS = [
    "h32 (orig)",
    "h40",
    "h64",
    "h64+24ep",
    "h64+48ep",
    "h40+last",
    "LSTM-12",
    "LSTM-24",
    "GRU-24",
]
AGGREGATE = [0.0983, 0.0468, 0.0171, 0.0041, 0.0025, 0.0078, 0.0347, 0.0243, 0.0238]
MACRO = [0.0279, 0.0149, 0.0072, 0.0030, 0.0023, 0.0060, 0.0610, 0.0429, 0.0423]

COLORS = ["#d95319"] * 6 + ["#4a7ebb"] * 3


def draw(ax, values, title):
    positions = np.arange(len(values))
    bars = ax.barh(positions, values, color=COLORS, height=0.68)
    ax.set_yticks(positions)
    ax.set_yticklabels(LABELS, fontsize=9)
    ax.invert_yaxis()
    ax.set_xscale("log")
    ax.set_title(title, fontsize=10.5)
    ax.set_xlabel("NMSE (log scale)", fontsize=9)
    ax.tick_params(axis="x", labelsize=8.5)
    ax.grid(axis="x", which="both", color="#cccccc", linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for bar, value in zip(bars, values):
        ax.text(
            value * 1.08,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f}",
            va="center",
            ha="left",
            fontsize=8,
        )
    ax.set_xlim(min(values) * 0.55, max(values) * 2.4)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.titlesize": 10.5,
            "axes.labelsize": 9,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 4.3), dpi=300)
    draw(axes[0], AGGREGATE, "Aggregate NMSE (lower is better)")
    draw(axes[1], MACRO, "Macro per-target NMSE (lower is better)")
    fig.tight_layout(pad=0.6)
    out = Path(__file__).resolve().parent / "figures" / "fig_optimization.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()


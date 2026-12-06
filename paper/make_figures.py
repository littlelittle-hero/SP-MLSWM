"""Draw the SP-MLSWM architecture figure for the paper."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parent / "figures"
OUT.mkdir(exist_ok=True)


def box(ax, x, y, w, h, text, color="#eef3fa", edge="#3b5b80", fontsize=8.5, weight="normal"):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.08",
        linewidth=1.0, edgecolor=edge, facecolor=color,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, weight=weight, color="#1b1b1b")


def arrow(ax, x1, y1, x2, y2, color="#3b5b80", style="-|>", lw=1.1):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle=style, color=color, lw=lw,
                                shrinkA=2, shrinkB=2))


fig, ax = plt.subplots(figsize=(9.2, 4.6))
ax.set_xlim(0, 10.4)
ax.set_ylim(0, 5.6)
ax.axis("off")

# inputs
box(ax, 0.15, 3.9, 2.15, 1.05, "Common factor $c_t$\n(1 feature, shared)", "#fdf1e6", "#c05621")
box(ax, 0.15, 0.85, 2.15, 1.55,
    "Link-specific input $x_\\ell$\n(7 features)\n+ link embedding $e_\\ell$\n+ scenario embedding $u$",
    "#eef3fa", "#3b5b80")

# encoders
box(ax, 2.75, 3.9, 2.25, 1.05, "Shared adapter +\nspectral encoder", "#fdf1e6", "#c05621")
box(ax, 2.75, 1.35, 2.25, 0.95, "Private adapter", "#eef3fa", "#3b5b80")

# graph + private residual
box(ax, 5.45, 3.55, 2.15, 1.45, "Gated cross-link\ngraph (2 layers)\n$\\tilde h = G_{cross}(h, A)$",
    "#e8f5ec", "#2f6b45")
box(ax, 5.45, 1.35, 2.15, 1.05, "Private residual\ndecoder + gate", "#eef3fa", "#3b5b80")

# decoders / heads
box(ax, 8.05, 3.55, 2.15, 1.0, "Shared base decoder\n+ per-link calibration", "#e8f5ec", "#2f6b45")
box(ax, 8.05, 1.95, 2.15, 0.95, "Probabilistic heads\nmean / log-variance", "#f3eef9", "#5b3b80")
box(ax, 8.05, 0.55, 2.15, 0.95, "Risk & physics outputs\noutage $p$, $\\hat\\gamma$, $\\hat Q$",
    "#f3eef9", "#5b3b80")

# arrows
arrow(ax, 2.30, 4.42, 2.75, 4.42)
arrow(ax, 2.30, 1.62, 2.75, 1.62)
arrow(ax, 5.00, 4.42, 5.45, 4.28)
arrow(ax, 5.00, 1.82, 5.45, 1.87)
arrow(ax, 7.60, 4.28, 8.05, 4.05)
arrow(ax, 7.60, 1.87, 8.05, 2.42)
arrow(ax, 9.12, 3.55, 9.12, 2.90)
arrow(ax, 9.12, 1.95, 9.12, 1.50)
# skip connection: private residual into decoder
ax.annotate("", xy=(8.05, 3.95), xytext=(7.60, 2.10),
            arrowprops=dict(arrowstyle="-|>", color="#777777", lw=1.0,
                            connectionstyle="arc3,rad=-0.25", shrinkA=2, shrinkB=2))
ax.text(7.25, 3.05, "residual\nsum", fontsize=7.2, color="#555555", ha="center")

ax.text(0.15, 5.25, "(a) shared vs. link-specific inputs", fontsize=8.5,
        style="italic", color="#555555")
ax.text(5.45, 5.25, "(b) encoders, graph, private residual and heads", fontsize=8.5,
        style="italic", color="#555555")
fig.suptitle("SP-MLSWM: shared--private multi-link spectral world model", fontsize=10.5, y=0.98)
fig.tight_layout(rect=(0, 0, 1, 0.94))
path = OUT / "fig_architecture.png"
fig.savefig(path, dpi=200)
print("wrote", path)

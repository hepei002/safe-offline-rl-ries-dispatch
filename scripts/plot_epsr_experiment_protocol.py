from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "submit - EPSR" / "manuscript" / "figures"

BLUE = "#1F6F8B"
TEAL = "#2A9D8F"
ORANGE = "#D9822B"
SLATE = "#36454F"
GRAY = "#7A7F87"
LIGHT_BLUE = "#DDEBF2"
LIGHT_TEAL = "#DDEFEA"
LIGHT_ORANGE = "#F7E6D2"
LIGHT_GRAY = "#EEF0F2"
WHITE = "#FFFFFF"


def panel_label(ax, letter: str, title: str) -> None:
    ax.text(0.00, 1.04, letter, transform=ax.transAxes, fontsize=9, weight="bold")
    ax.text(0.075, 1.04, title, transform=ax.transAxes, fontsize=8.2,
            weight="bold", color=SLATE)


def box(ax, x, y, w, h, text, face=LIGHT_GRAY, edge=GRAY, size=6.4,
        weight="normal") -> None:
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.01,rounding_size=0.02",
        facecolor=face, edgecolor=edge, linewidth=0.8,
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=size, color=SLATE, weight=weight, linespacing=1.15)


def draw_temporal(ax) -> None:
    panel_label(ax, "a", "Fixed replay and test split")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    y = 0.71
    segments = [
        (0.05, 0.28, LIGHT_GRAY, GRAY, "2017\narchive only"),
        (0.33, 0.29, LIGHT_BLUE, BLUE, "2018\nfixed replay"),
        (0.62, 0.33, LIGHT_TEAL, TEAL, "2019\nfrozen-policy test"),
    ]
    for x, w, face, edge, label in segments:
        ax.add_patch(Rectangle((x, y), w, 0.13, facecolor=face,
                               edgecolor=edge, linewidth=0.8))
        ax.text(x + w / 2, y + 0.065, label, ha="center", va="center",
                fontsize=6.3, color=SLATE)
    ax.annotate("", xy=(0.95, y - 0.03), xytext=(0.05, y - 0.03),
                arrowprops=dict(arrowstyle="-|>", color=GRAY, lw=0.8))
    ax.text(0.05, y - 0.105, "UTC hourly index", fontsize=5.8, color=GRAY)

    box(ax, 0.08, 0.36, 0.36, 0.16,
        "Expert: 180 episodes\nMixed: 60 episodes", LIGHT_BLUE, BLUE)
    box(ax, 0.56, 0.36, 0.36, 0.16,
        "Episode split 80:20\nNo target-shift update", LIGHT_TEAL, TEAL)
    ax.annotate("", xy=(0.56, 0.44), xytext=(0.44, 0.44),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.8))
    box(ax, 0.18, 0.10, 0.64, 0.13,
        "BC   TD3+BC   CQL   IQL\n10 seeds · 5,000 updates",
        WHITE, SLATE, size=6.2, weight="bold")
    ax.annotate("", xy=(0.50, 0.23), xytext=(0.50, 0.36),
                arrowprops=dict(arrowstyle="-|>", color=SLATE, lw=0.8))


def draw_shift_matrix(ax) -> None:
    panel_label(ax, "b", "Declared shift factors")
    rows = ["In-dist.", "Load +20%", "Renew. -20%", "Cold wave",
            "Equipment", "Compound"]
    cols = ["Elec.\nload", "Heat\nload", "PV", "Wind", "COP", "Temp."]
    values = np.array([
        [0, 0, 0, 0, 0, 0],
        [1, 1, 0, 0, 0, 0],
        [0, 0, -1, -1, 0, 0],
        [0, 1, 0, 0, -1, -1],
        [0, 0, -1, -1, -1, 0],
        [1, 1, -1, -1, -1, -1],
    ])
    colors = {-1: LIGHT_ORANGE, 0: WHITE, 1: LIGHT_TEAL}
    edges = {-1: ORANGE, 0: "#CBD0D5", 1: TEAL}
    for i in range(len(rows)):
        for j in range(len(cols)):
            v = int(values[i, j])
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor=colors[v],
                                   edgecolor=edges[v], linewidth=0.65))
            if v:
                ax.text(j + 0.5, i + 0.5, "+" if v > 0 else "−",
                        ha="center", va="center", fontsize=7.0,
                        color=edges[v], weight="bold")
    ax.set_xlim(0, len(cols))
    ax.set_ylim(len(rows), 0)
    ax.set_xticks(np.arange(len(cols)) + 0.5, cols, fontsize=5.7)
    ax.xaxis.tick_bottom()
    ax.tick_params(axis="x", pad=2, length=0)
    ax.set_yticks(np.arange(len(rows)) + 0.5, rows, fontsize=5.8)
    ax.tick_params(axis="y", pad=3, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)


def draw_scope(ax) -> None:
    panel_label(ax, "c", "Evaluation scope")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    box(ax, 0.05, 0.70, 0.90, 0.17,
        "Broad assurance\n2 policies × 10 seeds × 12 starts × 6 shifts",
        LIGHT_BLUE, BLUE, size=6.4)
    box(ax, 0.05, 0.43, 0.90, 0.17,
        "Feeder audit\nTD3+BC × 10 seeds × 4 seasons × 6 shifts",
        LIGHT_TEAL, TEAL, size=6.4)
    box(ax, 0.05, 0.16, 0.90, 0.17,
        "Hidden-model mismatch\n10 seeds × 4 seasons × 2 shifts × 13 models",
        LIGHT_ORANGE, ORANGE, size=6.4)
    ax.text(0.50, 0.04,
            "Paired contrasts · 95% CI · 5,000 bootstrap resamples",
            ha="center", va="center", fontsize=5.7, color=GRAY)


def main() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 7.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    })
    fig, axes = plt.subplots(
        1, 3, figsize=(7.2, 2.55),
        gridspec_kw={"width_ratios": [1.22, 1.0, 1.03], "wspace": 0.28},
    )
    draw_temporal(axes[0])
    draw_shift_matrix(axes[1])
    draw_scope(axes[2])
    fig.subplots_adjust(left=0.035, right=0.99, top=0.88, bottom=0.13)
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ["pdf", "svg", "png"]:
        fig.savefig(OUT / f"fig03_experiment_protocol.{suffix}", dpi=600,
                    bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


BLUE = "#1F6F8B"
TEAL = "#2A9D8F"
ORANGE = "#D9822B"
SLATE = "#36454F"
GRAY = "#7A7F87"
LIGHT_BLUE = "#DDEBF2"
LIGHT_TEAL = "#DDEFEA"
LIGHT_ORANGE = "#F7E6D2"
LIGHT_GRAY = "#EEF0F2"


def box(ax, x, y, w, h, text, face, edge=SLATE, *, size=7.4, weight="normal"):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.012",
        linewidth=0.85,
        edgecolor=edge,
        facecolor=face,
        zorder=2,
    )
    ax.add_patch(patch)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=size,
        color=SLATE,
        weight=weight,
        linespacing=1.2,
        zorder=3,
    )
    return patch


def arrow(ax, x1, y1, x2, y2, *, color=GRAY, width=0.9, style="-"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=width,
            linestyle=style,
            mutation_scale=8,
            shrinkA=1,
            shrinkB=1,
        ),
        zorder=1,
    )


def region(ax, x, y, w, h, title, face):
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.01,rounding_size=0.014",
        linewidth=0.75,
        edgecolor="#AEB4BA",
        facecolor=face,
        zorder=0,
    )
    ax.add_patch(patch)
    ax.text(x + 0.012, y + h - 0.025, title, fontsize=8.5, weight="bold", color=SLATE)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.5,
            "axes.linewidth": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, ax = plt.subplots(figsize=(7.2, 4.15))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    region(ax, 0.025, 0.735, 0.95, 0.23, "Offline evidence and frozen models", "#F7F8F9")
    box(ax, 0.055, 0.785, 0.16, 0.10, "2018 fixed trajectories\nexpert + mixed", LIGHT_BLUE, edge=BLUE)
    box(ax, 0.285, 0.785, 0.17, 0.10, "Offline policy learners\nBC · TD3+BC · CQL · IQL", LIGHT_BLUE, edge=BLUE)
    box(ax, 0.535, 0.785, 0.16, 0.10, "Safe reference\nstate–action pairs", LIGHT_TEAL, edge=TEAL)
    box(ax, 0.765, 0.785, 0.17, 0.10, "Frozen support scale\n$\tau_l$ · $\tau_h$", LIGHT_TEAL, edge=TEAL)
    arrow(ax, 0.215, 0.835, 0.285, 0.835, color=BLUE)
    arrow(ax, 0.215, 0.815, 0.535, 0.815, color=TEAL)
    arrow(ax, 0.695, 0.835, 0.765, 0.835, color=TEAL)

    region(ax, 0.025, 0.315, 0.95, 0.38, "Runtime assurance at hour $t$", "#FBFBFB")
    box(ax, 0.055, 0.495, 0.11, 0.085, "State\n$s_t$", LIGHT_GRAY, edge=GRAY, weight="bold")
    box(ax, 0.205, 0.495, 0.14, 0.085, "Frozen policy\n$\pi_\theta(s_t)$", LIGHT_BLUE, edge=BLUE, weight="bold")
    box(ax, 0.395, 0.495, 0.12, 0.085, "Raw action\n$a_t$", LIGHT_BLUE, edge=BLUE, weight="bold")
    arrow(ax, 0.165, 0.538, 0.205, 0.538, color=BLUE)
    arrow(ax, 0.345, 0.538, 0.395, 0.538, color=BLUE)

    box(ax, 0.565, 0.585, 0.16, 0.075, "Support distance\n$R_t(s_t,a_t)$", LIGHT_TEAL, edge=TEAL)
    box(ax, 0.565, 0.455, 0.16, 0.075, "Hard-shortfall test\n$h(s_t,a_t)$", LIGHT_ORANGE, edge=ORANGE)
    box(ax, 0.565, 0.345, 0.16, 0.065, "One-step backup\n$B(s_t)$", LIGHT_GRAY, edge=GRAY)
    arrow(ax, 0.515, 0.545, 0.565, 0.620, color=TEAL)
    arrow(ax, 0.515, 0.530, 0.565, 0.492, color=ORANGE)
    arrow(ax, 0.165, 0.505, 0.565, 0.378, color=GRAY, style="--")

    decision = Polygon(
        [[0.775, 0.505], [0.825, 0.565], [0.875, 0.505], [0.825, 0.445]],
        closed=True,
        facecolor="#FFF5E8",
        edgecolor=ORANGE,
        linewidth=0.95,
        zorder=2,
    )
    ax.add_patch(decision)
    ax.text(0.825, 0.505, "Gate\n+ veto", ha="center", va="center", fontsize=7.2, color=SLATE, weight="bold")
    arrow(ax, 0.725, 0.622, 0.797, 0.545, color=TEAL)
    arrow(ax, 0.725, 0.492, 0.775, 0.505, color=ORANGE)
    arrow(ax, 0.725, 0.378, 0.800, 0.462, color=GRAY)
    box(ax, 0.895, 0.465, 0.07, 0.08, "Safe\naction", LIGHT_TEAL, edge=TEAL, size=7.0, weight="bold")
    arrow(ax, 0.875, 0.505, 0.895, 0.505, color=TEAL)

    ax.text(0.655, 0.315, "low risk: pass   ·   intermediate: blend   ·   veto/high risk: correct or switch", ha="center", va="bottom", fontsize=6.8, color=GRAY)

    region(ax, 0.025, 0.035, 0.95, 0.235, "Shifted physical deployment and independent audit", "#F7F8F9")
    box(ax, 0.055, 0.095, 0.17, 0.10, "Distribution shifts\nload · cold · renewable\ndegradation · compound", LIGHT_ORANGE, edge=ORANGE, size=7.0)
    box(ax, 0.285, 0.095, 0.20, 0.10, "Electricity–heat plant\nCHP · heat pump · storage", LIGHT_BLUE, edge=BLUE, weight="bold")
    box(ax, 0.545, 0.095, 0.16, 0.10, "Adapted IEEE 33-bus\nradial power flow", LIGHT_TEAL, edge=TEAL, weight="bold")
    box(ax, 0.765, 0.095, 0.17, 0.10, "Audit metrics\ncost · shortfall · voltage\nintervention · latency", LIGHT_GRAY, edge=GRAY, size=7.0)
    arrow(ax, 0.225, 0.145, 0.285, 0.145, color=ORANGE)
    arrow(ax, 0.485, 0.145, 0.545, 0.145, color=BLUE)
    arrow(ax, 0.705, 0.145, 0.765, 0.145, color=TEAL)
    ax.plot([0.930, 0.930, 0.500], [0.465, 0.290, 0.290], color=TEAL, lw=0.9, zorder=1)
    arrow(ax, 0.500, 0.290, 0.385, 0.195, color=TEAL)

    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    output = ROOT / "submit - EPSR" / "manuscript" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ["pdf", "svg", "png"]:
        fig.savefig(
            output / f"fig01_framework.{suffix}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    main()

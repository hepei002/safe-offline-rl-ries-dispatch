from __future__ import annotations

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle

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


def rounded(ax, xy, width, height, label, face, edge, fontsize=7.0):
    patch = FancyBboxPatch(
        xy,
        width,
        height,
        boxstyle="round,pad=0.012,rounding_size=0.025",
        facecolor=face,
        edgecolor=edge,
        linewidth=0.9,
    )
    ax.add_patch(patch)
    ax.text(
        xy[0] + width / 2,
        xy[1] + height / 2,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=SLATE,
        linespacing=1.15,
    )


def arrow(ax, start, end, color, *, style="-"):
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(
            arrowstyle="-|>",
            color=color,
            lw=1.0,
            linestyle=style,
            mutation_scale=8,
            shrinkA=1,
            shrinkB=1,
        ),
    )


def draw_energy_hub(ax):
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.98, "a", fontsize=9, weight="bold", va="top")
    ax.text(0.06, 0.98, "Coupled park model", fontsize=8.5, weight="bold", va="top", color=SLATE)

    rounded(ax, (0.05, 0.70), 0.17, 0.10, "Grid", LIGHT_GRAY, GRAY)
    rounded(ax, (0.05, 0.50), 0.17, 0.10, "PV + wind", LIGHT_TEAL, TEAL)
    rounded(ax, (0.05, 0.24), 0.17, 0.10, "Gas", LIGHT_ORANGE, ORANGE)
    rounded(ax, (0.35, 0.60), 0.19, 0.12, "Electric bus", LIGHT_BLUE, BLUE, 7.3)
    rounded(ax, (0.35, 0.24), 0.19, 0.12, "Heat bus", LIGHT_ORANGE, ORANGE, 7.3)
    rounded(ax, (0.68, 0.76), 0.22, 0.10, "Electric load", LIGHT_GRAY, GRAY)
    rounded(ax, (0.68, 0.54), 0.22, 0.10, "Battery", LIGHT_BLUE, BLUE)
    rounded(ax, (0.68, 0.30), 0.22, 0.10, "Thermal store", LIGHT_ORANGE, ORANGE)
    rounded(ax, (0.68, 0.08), 0.22, 0.10, "Heat load", LIGHT_GRAY, GRAY)
    rounded(ax, (0.36, 0.43), 0.17, 0.09, "Heat pump", LIGHT_TEAL, TEAL)
    rounded(ax, (0.36, 0.07), 0.17, 0.09, "CHP", LIGHT_ORANGE, ORANGE)

    arrow(ax, (0.22, 0.75), (0.35, 0.67), BLUE)
    arrow(ax, (0.22, 0.55), (0.35, 0.65), BLUE)
    arrow(ax, (0.54, 0.67), (0.68, 0.81), BLUE)
    arrow(ax, (0.54, 0.64), (0.68, 0.59), BLUE)
    arrow(ax, (0.68, 0.57), (0.54, 0.62), BLUE, style="--")
    arrow(ax, (0.45, 0.60), (0.445, 0.52), BLUE)
    arrow(ax, (0.445, 0.43), (0.445, 0.36), ORANGE)
    arrow(ax, (0.54, 0.30), (0.68, 0.35), ORANGE)
    arrow(ax, (0.68, 0.33), (0.54, 0.29), ORANGE, style="--")
    arrow(ax, (0.54, 0.27), (0.68, 0.13), ORANGE)
    arrow(ax, (0.22, 0.29), (0.36, 0.115), ORANGE)
    arrow(ax, (0.445, 0.16), (0.445, 0.24), ORANGE)
    arrow(ax, (0.45, 0.16), (0.45, 0.60), BLUE, style="--")
    ax.text(0.585, 0.695, "electricity", color=BLUE, fontsize=6.5)
    ax.text(0.575, 0.245, "heat", color=ORANGE, fontsize=6.5)


def draw_feeder(ax):
    ax.set_xlim(-0.5, 18.5)
    ax.set_ylim(-3.0, 2.2)
    ax.axis("off")
    ax.text(-0.45, 2.1, "b", fontsize=9, weight="bold", va="top")
    ax.text(0.35, 2.1, "Adapted IEEE 33-bus feeder (22 kV)", fontsize=8.5, weight="bold", va="top", color=SLATE)

    coords = {i: (i - 1, 0.5) for i in range(1, 19)}
    for offset, bus in enumerate(range(19, 23)):
        coords[bus] = (1.0 + offset, -0.8)
    for offset, bus in enumerate(range(23, 26)):
        coords[bus] = (2.0 + offset, 1.55)
    for offset, bus in enumerate(range(26, 34)):
        coords[bus] = (5.0 + offset, -2.0)
    branches = [(i, i + 1) for i in range(1, 18)]
    branches += [(2, 19), (19, 20), (20, 21), (21, 22)]
    branches += [(3, 23), (23, 24), (24, 25)]
    branches += [(6, 26)] + [(i, i + 1) for i in range(26, 33)]
    for parent, child in branches:
        x1, y1 = coords[parent]
        x2, y2 = coords[child]
        if y1 != y2 and parent in {2, 3, 6}:
            ax.plot([x1, x1, x2], [y1, y2, y2], color="#A6ADB4", lw=1.0, zorder=0)
        else:
            ax.plot([x1, x2], [y1, y2], color="#A6ADB4", lw=1.0, zorder=0)

    device = {6: ("CHP", ORANGE), 18: ("HP", TEAL), 25: ("PV", TEAL), 30: ("Battery", BLUE), 33: ("Wind", TEAL)}
    for bus, (x, y) in coords.items():
        color = device.get(bus, ("", GRAY))[1]
        face = "white" if bus not in device else {ORANGE: LIGHT_ORANGE, TEAL: LIGHT_TEAL, BLUE: LIGHT_BLUE}[color]
        circle = Circle((x, y), 0.16 if bus in device else 0.11, facecolor=face, edgecolor=color, lw=0.9, zorder=2)
        ax.add_patch(circle)
        ax.text(x, y, str(bus), ha="center", va="center", fontsize=5.7, color=SLATE, zorder=3)
        if bus in device:
            label, _ = device[bus]
            dy = 0.37 if y >= 0.5 else -0.42
            ax.text(x, y + dy, label, ha="center", va="center", fontsize=6.3, color=color, weight="bold")
    ax.text(0, 0.05, "slack", ha="center", fontsize=6.3, color=GRAY)
    ax.text(9.0, -2.75, "Hourly park load follows benchmark bus proportions; controllable devices use documented buses", ha="center", fontsize=6.4, color=GRAY)


def main() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.25),
        gridspec_kw={"width_ratios": [1.0, 1.5], "wspace": 0.04},
    )
    draw_energy_hub(axes[0])
    draw_feeder(axes[1])
    fig.subplots_adjust(left=0.015, right=0.995, top=0.98, bottom=0.05)
    output = ROOT / "submit - EPSR" / "manuscript" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ["pdf", "svg", "png"]:
        fig.savefig(
            output / f"fig02_system_network.{suffix}",
            dpi=600,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


if __name__ == "__main__":
    # Retain the original command as an alias for the revised vector layout.
    from scripts.plot_epsr_physical_topology import main as draw_current_topology
    draw_current_topology()

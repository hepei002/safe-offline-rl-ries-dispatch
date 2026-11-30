from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse, FancyBboxPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "results" / "figures" / "method_mechanisms"

INK = "#263947"
MUTED = "#73838E"
LINE = "#AAB5BC"
PANEL = "#F6F7F8"
BLUE = "#346B8C"
BLUE_PALE = "#EDF3F6"
ORANGE = "#D98235"
ORANGE_PALE = "#FAF1E8"
TEAL = "#2C8C82"
TEAL_PALE = "#EAF4F2"
WHITE = "#FFFFFF"

FONT_LARGE = 9.0
FONT_SMALL = 7.0


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": FONT_SMALL,
            "text.color": INK,
            "axes.facecolor": WHITE,
            "figure.facecolor": WHITE,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.facecolor": WHITE,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.04,
        }
    )


def save_figure(fig: plt.Figure, stem: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        ".pdf": {},
        ".svg": {},
        ".png": {"dpi": 450},
        ".tiff": {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}},
    }.items():
        fig.savefig(OUTPUT_DIR / f"{stem}{suffix}", **kwargs)
    plt.close(fig)


def zone(ax: plt.Axes, x: float, y: float, w: float, h: float, title: str, face: str) -> None:
    ax.add_patch(Rectangle((x, y), w, h, facecolor=face, edgecolor=LINE, linewidth=0.75, zorder=0))
    ax.text(x + 1.3, y + h - 2.2, title, fontsize=FONT_LARGE, fontweight="bold", va="top")


def process_box(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    label: str,
    *,
    edge: str = LINE,
    face: str = WHITE,
    rounded: bool = False,
) -> None:
    if rounded:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.8",
            facecolor=face,
            edgecolor=edge,
            linewidth=1.05,
        )
    else:
        patch = Rectangle((x, y), w, h, facecolor=face, edgecolor=edge, linewidth=1.05)
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=FONT_LARGE, fontweight="bold", linespacing=1.05)


def data_parallelogram(ax: plt.Axes, x: float, y: float, w: float, h: float, label: str) -> None:
    skew = 2.0
    points = np.array([[x + skew, y], [x + w, y], [x + w - skew, y + h], [x, y + h]])
    ax.add_patch(Polygon(points, closed=True, facecolor=WHITE, edgecolor=TEAL, linewidth=1.05))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", fontsize=FONT_LARGE, fontweight="bold")


def diamond(ax: plt.Axes, cx: float, cy: float, rx: float, ry: float, label: str) -> None:
    pts = np.array([[cx, cy + ry], [cx + rx, cy], [cx, cy - ry], [cx - rx, cy]])
    ax.add_patch(Polygon(pts, closed=True, facecolor=WHITE, edgecolor=BLUE, linewidth=1.1))
    ax.text(cx, cy, label, ha="center", va="center", fontsize=FONT_LARGE, fontweight="bold", linespacing=1.0)


def orth_arrow(
    ax: plt.Axes,
    points: list[tuple[float, float]],
    *,
    color: str = INK,
    lw: float = 1.15,
    label: str | None = None,
    label_xy: tuple[float, float] | None = None,
) -> None:
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=lw, solid_capstyle="butt", zorder=2)
    ax.annotate(
        "",
        xy=points[-1],
        xytext=points[-2],
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "shrinkA": 0, "shrinkB": 0, "mutation_scale": 8},
        zorder=3,
    )
    if label and label_xy:
        ax.text(*label_xy, label, fontsize=FONT_SMALL, color=color, ha="center", va="center", fontweight="bold")


def pipe_arrow(ax: plt.Axes, start: tuple[float, float], end: tuple[float, float], color: str, lw: float = 3.0) -> None:
    ax.plot([start[0], end[0]], [start[1], end[1]], color=color, linewidth=lw, solid_capstyle="butt", zorder=1)
    ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 8})


def icon_pv(ax: plt.Axes, x: float, y: float) -> None:
    pts = np.array([[x, y], [x + 6.3, y], [x + 5.5, y + 3.5], [x - 0.8, y + 3.5]])
    ax.add_patch(Polygon(pts, closed=True, facecolor=BLUE_PALE, edgecolor=BLUE, linewidth=1.0))
    for frac in (0.33, 0.66):
        ax.plot([x + 6.3 * frac - 0.8 * (1 - frac), x + 6.3 * frac], [y + 3.5, y], color=BLUE, lw=0.45)
    ax.plot([x - 0.35, x + 5.9], [y + 1.75, y + 1.75], color=BLUE, lw=0.45)
    ax.plot([x + 2.7, x + 2.7], [y, y - 1.2], color=BLUE, lw=0.8)


def icon_wind(ax: plt.Axes, x: float, y: float) -> None:
    ax.plot([x, x], [y, y + 5.0], color=BLUE, lw=1.0)
    ax.add_patch(plt.Circle((x, y + 5.0), 0.35, facecolor=WHITE, edgecolor=BLUE, lw=0.9))
    for angle in (90, 210, 330):
        rad = np.deg2rad(angle)
        ax.plot([x, x + 3.0 * np.cos(rad)], [y + 5.0, y + 5.0 + 3.0 * np.sin(rad)], color=BLUE, lw=1.0)


def icon_grid(ax: plt.Axes, x: float, y: float) -> None:
    ax.plot([x, x - 2.0, x + 2.0, x], [y + 6.0, y, y, y + 6.0], color=BLUE, lw=0.95)
    for yy, width in ((y + 4.7, 2.5), (y + 3.2, 3.4), (y + 1.7, 2.6)):
        ax.plot([x - width / 2, x + width / 2], [yy, yy], color=BLUE, lw=0.75)


def icon_gas(ax: plt.Axes, x: float, y: float) -> None:
    ax.add_patch(Rectangle((x, y), 5.0, 4.0, facecolor=ORANGE_PALE, edgecolor=ORANGE, linewidth=0.9))
    ax.add_patch(Ellipse((x + 2.5, y + 4.0), 5.0, 1.1, facecolor=ORANGE_PALE, edgecolor=ORANGE, linewidth=0.9))
    ax.add_patch(Ellipse((x + 2.5, y), 5.0, 1.1, facecolor=ORANGE_PALE, edgecolor=ORANGE, linewidth=0.9))


def icon_battery(ax: plt.Axes, x: float, y: float) -> None:
    ax.add_patch(Rectangle((x, y), 7.0, 4.2, facecolor=WHITE, edgecolor=BLUE, linewidth=1.0))
    ax.add_patch(Rectangle((x + 7.0, y + 1.2), 0.8, 1.8, facecolor=BLUE, edgecolor=BLUE, linewidth=0.8))
    for i in range(3):
        ax.add_patch(Rectangle((x + 0.8 + i * 1.8, y + 0.8), 1.1, 2.6, facecolor=BLUE_PALE, edgecolor="none"))


def icon_tank(ax: plt.Axes, x: float, y: float) -> None:
    ax.add_patch(Rectangle((x, y), 6.2, 5.1, facecolor=WHITE, edgecolor=ORANGE, linewidth=0.95))
    ax.add_patch(Ellipse((x + 3.1, y + 5.1), 6.2, 1.2, facecolor=WHITE, edgecolor=ORANGE, linewidth=0.95))
    ax.add_patch(Ellipse((x + 3.1, y), 6.2, 1.2, facecolor=WHITE, edgecolor=ORANGE, linewidth=0.95))
    ax.plot([x + 1.0, x + 1.0], [y + 0.6, y + 4.5], color=ORANGE, lw=1.3)


def icon_building(ax: plt.Axes, x: float, y: float, color: str) -> None:
    ax.add_patch(Rectangle((x, y), 6.4, 8.0, facecolor=WHITE, edgecolor=color, linewidth=1.0))
    for row in range(2):
        for col in range(2):
            ax.add_patch(Rectangle((x + 1.1 + 2.5 * col, y + 4.5 - 2.3 * row), 1.2, 1.2, facecolor="none", edgecolor=color, linewidth=0.7))


def make_system_topology() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.25))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 62)
    ax.set_axis_off()

    zone(ax, 1.5, 13.0, 20.0, 47.0, "Supply", PANEL)
    zone(ax, 23.0, 13.0, 50.0, 47.0, "Conversion and storage", BLUE_PALE)
    zone(ax, 74.5, 13.0, 24.0, 47.0, "Demand", ORANGE_PALE)
    zone(ax, 1.5, 1.0, 97.0, 10.0, "Control interface", PANEL)

    # Physical supply icons.
    icon_pv(ax, 5.4, 47.0)
    ax.text(8.0, 44.4, "Photovoltaic", ha="center", fontsize=FONT_SMALL)
    icon_wind(ax, 16.0, 47.0)
    ax.text(16.0, 44.4, "Wind", ha="center", fontsize=FONT_SMALL)
    icon_grid(ax, 8.2, 27.0)
    ax.text(8.2, 24.6, "Grid", ha="center", fontsize=FONT_SMALL)
    icon_gas(ax, 14.2, 17.8)
    ax.text(16.7, 14.6, "Gas", ha="center", fontsize=FONT_SMALL)

    # Carrier pipes.
    pipe_arrow(ax, (20.0, 39.5), (82.0, 39.5), BLUE, lw=3.2)
    pipe_arrow(ax, (39.0, 23.0), (82.0, 23.0), ORANGE, lw=3.2)
    ax.text(25.0, 41.1, "Electricity", color=BLUE, fontsize=FONT_SMALL, fontweight="bold")
    ax.text(41.0, 24.6, "Heat", color=ORANGE, fontsize=FONT_SMALL, fontweight="bold")

    # Supply connections remain outside labels and nodes.
    orth_arrow(ax, [(8.0, 46.2), (8.0, 42.5), (25.5, 42.5), (25.5, 39.7)], color=BLUE)
    orth_arrow(ax, [(16.0, 46.5), (16.0, 43.5), (29.0, 43.5), (29.0, 39.7)], color=BLUE)
    orth_arrow(ax, [(10.3, 30.0), (20.0, 30.0), (20.0, 39.5)], color=BLUE)

    # Conversion equipment.
    process_box(ax, 30.0, 28.0, 10.0, 7.0, "Combined heat\nand power", edge=ORANGE, face=WHITE)
    orth_arrow(ax, [(19.2, 20.0), (25.0, 20.0), (25.0, 31.5), (29.8, 31.5)], color=ORANGE)
    orth_arrow(ax, [(35.0, 35.0), (35.0, 39.3)], color=BLUE)
    orth_arrow(ax, [(37.2, 28.0), (37.2, 23.2)], color=ORANGE)

    process_box(ax, 44.0, 28.0, 10.0, 7.0, "Heat pump", edge=TEAL, face=WHITE)
    orth_arrow(ax, [(49.0, 39.3), (49.0, 35.2)], color=BLUE)
    orth_arrow(ax, [(49.0, 28.0), (49.0, 23.2)], color=ORANGE)

    icon_battery(ax, 58.0, 47.0)
    ax.text(61.5, 44.6, "Battery", ha="center", fontsize=FONT_SMALL)
    orth_arrow(ax, [(61.5, 46.8), (61.5, 39.7)], color=BLUE)
    orth_arrow(ax, [(64.0, 39.7), (64.0, 46.8)], color=BLUE)

    icon_tank(ax, 63.0, 15.4)
    ax.text(66.1, 13.9, "Thermal store", ha="center", fontsize=FONT_SMALL)
    orth_arrow(ax, [(66.0, 22.8), (66.0, 20.9)], color=ORANGE)
    orth_arrow(ax, [(68.5, 20.9), (68.5, 22.8)], color=ORANGE)

    # Demand icons.
    icon_building(ax, 83.0, 34.5, BLUE)
    ax.text(86.2, 32.8, "Electric demand", ha="center", fontsize=FONT_SMALL)
    icon_building(ax, 83.0, 18.0, ORANGE)
    ax.text(86.2, 16.3, "Heat demand", ha="center", fontsize=FONT_SMALL)

    # Control interface: data → process → physical model → terminal output.
    data_parallelogram(ax, 14.0, 2.8, 17.0, 4.4, "Observed state")
    ax.text(22.5, 1.8, "Load · weather · storage", ha="center", fontsize=FONT_SMALL, color=MUTED)
    process_box(ax, 36.0, 2.8, 13.0, 4.4, "Policy action", edge=BLUE, face=WHITE)
    process_box(ax, 56.0, 2.8, 14.0, 4.4, "Physical model", edge=ORANGE, face=WHITE)
    process_box(ax, 78.0, 2.8, 14.0, 4.4, "Safe dispatch", edge=TEAL, face=WHITE, rounded=True)
    orth_arrow(ax, [(31.0, 5.0), (35.8, 5.0)], color=INK)
    orth_arrow(ax, [(49.0, 5.0), (55.8, 5.0)], color=INK)
    orth_arrow(ax, [(70.0, 5.0), (77.8, 5.0)], color=TEAL, lw=1.35)

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    save_figure(fig, "fig_system_topology_state_action")


def make_adaptive_safety_mechanism() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 3.85))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 50)
    ax.set_axis_off()

    zone(ax, 1.5, 1.5, 60.0, 47.0, "Decision logic", PANEL)
    zone(ax, 63.0, 1.5, 35.5, 47.0, "Action-space correction", BLUE_PALE)

    process_box(ax, 4.5, 31.0, 13.0, 6.0, "Policy action", edge=BLUE, face=WHITE)
    diamond(ax, 27.0, 34.0, 6.0, 5.0, "Shortfall\ncheck")
    orth_arrow(ax, [(17.5, 34.0), (20.8, 34.0)], color=INK)

    # Mutually exclusive shortfall branch.
    process_box(ax, 42.0, 40.5, 13.0, 5.5, "Full projection", edge=ORANGE, face=WHITE, rounded=True)
    orth_arrow(ax, [(27.0, 39.0), (27.0, 43.25), (41.8, 43.25)], color=ORANGE, label="yes", label_xy=(31.0, 44.2))

    diamond(ax, 36.0, 24.5, 6.5, 5.0, "Support\nrisk")
    orth_arrow(ax, [(27.0, 29.0), (27.0, 24.5), (29.3, 24.5)], color=BLUE, label="no", label_xy=(28.0, 27.0))

    process_box(ax, 17.0, 8.0, 11.0, 5.5, "Pass through", edge=BLUE, face=WHITE, rounded=True)
    process_box(ax, 31.0, 8.0, 12.0, 5.5, "Minimal blend", edge=TEAL, face=WHITE, rounded=True)
    process_box(ax, 46.0, 8.0, 12.0, 5.5, "Full projection", edge=ORANGE, face=WHITE, rounded=True)

    orth_arrow(ax, [(31.0, 24.5), (22.5, 24.5), (22.5, 13.7)], color=BLUE, label="low", label_xy=(24.8, 22.5))
    orth_arrow(ax, [(36.0, 19.5), (36.0, 13.7)], color=TEAL, label="middle", label_xy=(38.4, 17.0))
    orth_arrow(ax, [(42.5, 24.5), (52.0, 24.5), (52.0, 13.7)], color=ORANGE, label="high", label_xy=(50.5, 22.5))

    # Compact reference-calibrated risk scale.
    ax.plot([17.0, 31.0], [4.7, 4.7], color=BLUE, lw=2.0)
    ax.plot([31.0, 43.5], [4.7, 4.7], color=TEAL, lw=2.0)
    ax.plot([43.5, 58.0], [4.7, 4.7], color=ORANGE, lw=2.0)
    ax.text(31.0, 3.2, r"$r_l$", ha="center", fontsize=FONT_SMALL)
    ax.text(43.5, 3.2, r"$r_h$", ha="center", fontsize=FONT_SMALL)

    # Conceptual action geometry: all correction paths remain visually separate.
    feasible = np.array([[66.5, 11.0], [69.0, 33.0], [79.0, 43.0], [93.0, 35.0], [95.0, 16.0], [84.0, 7.0]])
    ax.add_patch(Polygon(feasible, closed=True, facecolor=TEAL_PALE, edgecolor=TEAL, linewidth=1.1))
    ax.text(78.0, 12.0, "Feasible set", fontsize=FONT_SMALL, color=TEAL, fontweight="bold")

    raw = np.array([89.0, 31.5])
    blend = np.array([84.0, 27.0])
    projection = np.array([78.5, 22.0])
    ax.plot([raw[0], projection[0]], [raw[1], projection[1]], color=LINE, lw=1.0, ls="--")
    ax.scatter(*raw, s=34, color=BLUE, edgecolor=WHITE, linewidth=0.7, zorder=5)
    ax.scatter(*blend, s=34, color=TEAL, marker="D", edgecolor=WHITE, linewidth=0.7, zorder=5)
    ax.scatter(*projection, s=34, color=ORANGE, edgecolor=WHITE, linewidth=0.7, zorder=5)
    orth_arrow(ax, [tuple(raw), tuple(blend)], color=TEAL, lw=1.3)
    orth_arrow(ax, [tuple(blend), tuple(projection)], color=ORANGE, lw=1.3)
    ax.text(89.0, 34.0, "Policy action", ha="center", fontsize=FONT_SMALL, color=BLUE, fontweight="bold")
    ax.text(83.5, 24.2, "Safe action", ha="center", fontsize=FONT_SMALL, color=TEAL, fontweight="bold")
    ax.text(76.0, 20.0, "Projection", ha="center", fontsize=FONT_SMALL, color=ORANGE, fontweight="bold")

    unsafe = np.array([95.0, 43.0])
    veto_target = np.array([91.5, 35.5])
    ax.scatter(*unsafe, s=45, color=ORANGE, marker="x", linewidth=1.8, zorder=5)
    orth_arrow(ax, [tuple(unsafe), (95.0, 38.5), tuple(veto_target)], color=ORANGE, lw=1.35)
    ax.text(92.0, 45.3, "Shortfall", ha="center", fontsize=FONT_SMALL, color=ORANGE, fontweight="bold")
    ax.text(94.0, 37.0, "veto", ha="center", fontsize=FONT_SMALL, color=ORANGE, fontweight="bold")

    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)
    save_figure(fig, "fig_adaptive_gate_projection_geometry")


def main() -> None:
    configure_style()
    make_system_topology()
    make_adaptive_safety_mechanism()
    print(f"Redesigned chapter 3–4 figures written to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

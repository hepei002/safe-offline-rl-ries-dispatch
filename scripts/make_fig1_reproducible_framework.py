from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures" / "redesigned_manuscript" / "reproducible_fig1"

# Restricted three-colour system plus neutral greys.
NAVY = "#17365D"
TEAL = "#167A72"
ORANGE = "#D6652F"
INK = "#24313D"
MID = "#6E7882"
LINE = "#AAB4BD"
PALE_BLUE = "#F2F6FA"
PALE_TEAL = "#F1F8F7"
PALE_ORANGE = "#FBF5F1"
PALE_GREY = "#F7F8F9"

mpl.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.linewidth": 0.8,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def rounded_box(ax, x, y, w, h, text, *, ec=NAVY, fc="white", lw=1.15,
                fontsize=9, weight="normal", radius=0.08, zorder=3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.015,rounding_size={radius}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=zorder,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color=INK, weight=weight, linespacing=1.18,
            zorder=zorder + 1)
    return box


def module_box(ax, x, y, w, h, title, subtitle="", *, ec=NAVY, fc="white"):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.015,rounding_size=0.08",
        facecolor=fc, edgecolor=ec, linewidth=1.15, zorder=3,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.62, title, ha="center", va="center",
                fontsize=9, color=INK, weight="bold", zorder=4)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center",
                fontsize=8, color=INK, zorder=4)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=9, color=INK, weight="bold", zorder=4)
    return box


def arrow(ax, p0, p1, *, color=INK, lw=1.15, style="-|>", dashed=False,
          connection="arc3,rad=0", zorder=2, mutation=10):
    arr = FancyArrowPatch(
        p0, p1, arrowstyle=style, mutation_scale=mutation,
        linewidth=lw, color=color,
        linestyle=(0, (3, 2)) if dashed else "solid",
        connectionstyle=connection, shrinkA=0, shrinkB=0, zorder=zorder,
    )
    ax.add_patch(arr)
    return arr


def orthogonal_arrow(ax, points, *, color=INK, lw=1.15, dashed=False, zorder=2):
    for p0, p1 in zip(points[:-2], points[1:-1]):
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=color, lw=lw,
                linestyle=(0, (3, 2)) if dashed else "solid", zorder=zorder)
    arrow(ax, points[-2], points[-1], color=color, lw=lw, dashed=dashed, zorder=zorder)


def section_panel(ax, x, y, w, h, label, letter):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=PALE_GREY,
                           edgecolor=LINE, linewidth=0.9, zorder=0))
    ax.text(x + 0.16, y + h - 0.22, f"({letter})  {label}", ha="left", va="top",
            fontsize=11, weight="bold", color=NAVY, zorder=5)


def draw_energy_system(ax, x, y, w, h):
    rounded_box(ax, x, y, w, h, "", ec=NAVY, fc="white", lw=1.2, radius=0.08)
    ax.text(x + 0.15, y + h - 0.18, "Regional electricity–heat system",
            ha="left", va="top", fontsize=9, weight="bold", color=NAVY)

    # Coupled physical buses; labels replace decorative device illustrations.
    y_e = y + 1.34
    y_h = y + 0.68
    ax.plot([x + 0.28, x + w - 0.28], [y_e, y_e], color=NAVY, lw=2.0, zorder=3)
    ax.plot([x + 0.28, x + w - 0.28], [y_h, y_h], color=ORANGE, lw=2.0, zorder=3)
    ax.text(x + 0.28, y_e + 0.13, "Electricity", fontsize=9, color=NAVY, ha="left")
    ax.text(x + 0.28, y_h + 0.13, "Heat", fontsize=9, color=ORANGE, ha="left")

    # Compact source/conversion/storage labels, attached directly to their buses.
    labels_e = [("Grid", 0.18), ("PV / wind", 0.48), ("Battery", 0.78)]
    for label, f in labels_e:
        xx = x + w * f
        ax.plot([xx, xx], [y_e, y_e + 0.28], color=NAVY, lw=1.0)
        ax.text(xx, y_e + 0.33, label, ha="center", va="bottom", fontsize=8, color=INK)

    labels_h = [("CHP", 0.20), ("Heat pump", 0.50), ("Thermal\nstore", 0.84)]
    for label, f in labels_h:
        xx = x + w * f
        ax.plot([xx, xx], [y_h - 0.25, y_h], color=ORANGE, lw=1.0)
        ax.text(xx, y_h - 0.31, label, ha="center", va="top", fontsize=8,
                color=INK, linespacing=1.0)

    # Conversion coupling and demand terminals.
    x_chp = x + w * 0.20
    x_hp = x + w * 0.50
    ax.plot([x_chp, x_chp], [y_h, y_e], color=TEAL, lw=1.3)
    ax.plot([x_hp, x_hp], [y_h, y_e], color=TEAL, lw=1.3)
    ax.text(x + w - 0.16, y_e, "Electric load", ha="right", va="bottom", fontsize=9, color=NAVY)
    ax.text(x + w - 0.16, y_h, "Heat load", ha="right", va="bottom", fontsize=9, color=ORANGE)


def make_figure():
    fig, ax = plt.subplots(figsize=(13.2, 5.9), constrained_layout=False)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 7.2)
    ax.axis("off")

    section_panel(ax, 0.25, 5.15, 15.5, 1.75, "Offline preparation", "a")
    section_panel(ax, 0.25, 0.30, 15.5, 4.55, "Closed-loop deployment", "b")

    # -------------------- offline preparation --------------------
    module_box(ax, 0.75, 5.55, 2.40, 0.78,
               "Fixed trajectories", "state · action · next state",
               ec=NAVY, fc="white")
    module_box(ax, 4.05, 5.55, 2.15, 0.78,
               "Offline policy", "BC · TD3+BC · CQL · IQL",
               ec=NAVY, fc=PALE_BLUE)
    module_box(ax, 7.05, 5.55, 2.15, 0.78,
               "Reference support", "mean · covariance · quantiles",
               ec=TEAL, fc=PALE_TEAL)
    module_box(ax, 10.05, 5.55, 2.15, 0.78,
               "Dynamics ensemble", "bootstrapped models",
               ec=TEAL, fc=PALE_TEAL)
    module_box(ax, 13.05, 5.55, 2.15, 0.78,
               "Physics model", "balances · limits · SOC",
               ec=ORANGE, fc=PALE_ORANGE)

    # One clean data bus feeds the three learned artifacts.
    ax.plot([1.95, 1.95], [5.55, 5.34], color=TEAL, lw=1.15)
    ax.plot([1.95, 11.12], [5.34, 5.34], color=TEAL, lw=1.15)
    arrow(ax, (5.12, 5.34), (5.12, 5.55), color=NAVY)
    arrow(ax, (8.12, 5.34), (8.12, 5.55), color=TEAL)
    arrow(ax, (11.12, 5.34), (11.12, 5.55), color=TEAL)

    # -------------------- deployment plant and shift protocol --------------------
    draw_energy_system(ax, 0.75, 1.15, 3.35, 2.42)
    module_box(ax, 0.75, 3.76, 4.35, 0.66,
               "Predefined shifts", "load · cold wave · renewables · equipment · compound",
               ec=ORANGE, fc=PALE_ORANGE)
    arrow(ax, (2.43, 3.84), (2.43, 3.57), color=ORANGE)

    # Policy receives the current state and proposes a raw action.
    module_box(ax, 4.75, 2.28, 1.72, 0.76, "Offline RL policy", "$a_t=\pi(s_t)$",
               ec=NAVY, fc=PALE_BLUE)
    arrow(ax, (4.10, 2.80), (4.75, 2.80), color=NAVY)
    ax.text(4.42, 2.91, "$s_t$", ha="center", va="bottom", fontsize=8, color=NAVY)
    arrow(ax, (5.12, 5.55), (5.40, 3.04), color=NAVY, dashed=True,
          connection="arc3,rad=0.05")

    # -------------------- adaptive safety controller --------------------
    sx, sy, sw, sh = 6.95, 1.15, 4.75, 3.27
    ax.add_patch(FancyBboxPatch((sx, sy), sw, sh,
                                boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor="white", edgecolor=TEAL, linewidth=1.3, zorder=1))
    ax.text(sx + 0.18, sy + sh - 0.20, "Adaptive safety layer",
            ha="left", va="top", fontsize=11, weight="bold", color=TEAL)

    module_box(ax, 7.30, 3.18, 1.72, 0.58, "Pre-action support", "$R_t^{pre}$",
               ec=TEAL, fc=PALE_TEAL)
    diamond = Polygon([[9.48, 3.47], [10.12, 3.91], [10.76, 3.47], [10.12, 3.03]],
                      closed=True, facecolor=PALE_ORANGE, edgecolor=ORANGE,
                      linewidth=1.2, zorder=3)
    ax.add_patch(diamond)
    ax.text(10.12, 3.47, "Shortfall\nveto", ha="center", va="center",
            fontsize=9, weight="bold", color=INK, linespacing=1.05, zorder=4)
    arrow(ax, (6.47, 2.66), (7.30, 3.35), color=INK, connection="arc3,rad=-0.08")
    arrow(ax, (6.47, 2.76), (9.48, 3.40), color=INK, connection="arc3,rad=-0.13")
    ax.text(6.82, 3.02, "$a_t$", ha="center", va="bottom", fontsize=8, color=INK)
    arrow(ax, (9.02, 3.47), (9.48, 3.47), color=TEAL)

    # Three correction regimes are encoded as a compact decision strip.
    module_box(ax, 7.20, 2.05, 1.30, 0.58, "Pass", "$R\leq r_l$",
               ec=NAVY, fc=PALE_BLUE)
    module_box(ax, 8.68, 2.05, 1.46, 0.58, "Blend", "$r_l<R<r_h$",
               ec=TEAL, fc=PALE_TEAL)
    module_box(ax, 10.32, 2.05, 1.18, 0.58, "Project", "$R\geq r_h$ or veto",
               ec=ORANGE, fc=PALE_ORANGE)
    arrow(ax, (8.15, 3.18), (7.85, 2.63), color=NAVY)
    arrow(ax, (8.20, 3.18), (9.41, 2.63), color=TEAL)
    arrow(ax, (10.12, 3.03), (10.91, 2.63), color=ORANGE)

    rounded_box(ax, 8.15, 1.38, 2.65, 0.44,
                "Physics-constrained minimum correction",
                ec=ORANGE, fc=PALE_ORANGE, weight="bold", fontsize=8)
    orthogonal_arrow(
        ax,
        [(14.13, 5.55), (14.13, 4.64), (11.84, 4.64), (11.84, 1.60), (10.80, 1.60)],
        color=ORANGE, lw=1.15, dashed=True,
    )
    arrow(ax, (10.91, 2.05), (10.35, 1.82), color=ORANGE)
    arrow(ax, (9.41, 2.05), (9.41, 1.82), color=TEAL)

    # Safe action returns to the plant as a control-system feedback loop.
    module_box(ax, 12.18, 2.23, 1.38, 0.72, "Safe action", "$a_t^{safe}$",
               ec=TEAL, fc=PALE_TEAL)
    arrow(ax, (11.70, 2.59), (12.18, 2.59), color=TEAL)
    orthogonal_arrow(ax, [(12.87, 2.23), (12.87, 0.72), (2.43, 0.72), (2.43, 1.15)],
                     color=TEAL, lw=1.35)
    ax.text(7.55, 0.55, "safe execution and state update",
            ha="center", va="center", fontsize=9, color=TEAL, weight="bold")

    # Retrospective diagnostics are explicitly separated from the online gate.
    module_box(ax, 13.80, 1.15, 1.48, 1.16,
               "Diagnostics", "prediction error",
               ec=LINE, fc=PALE_GREY)
    orthogonal_arrow(
        ax,
        [(11.12, 5.55), (11.12, 5.01), (15.47, 5.01), (15.47, 1.73), (15.28, 1.73)],
        color=MID, lw=1.15, dashed=True,
    )
    arrow(ax, (4.10, 1.46), (13.80, 1.46), color=MID, dashed=True,
          connection="arc3,rad=0.08")
    ax.text(14.54, 0.97, "not used by online gate", ha="center", va="top",
            fontsize=8, color=MID)

    # Minimal legend: line type carries semantics, colour carries function.
    ax.plot([12.15, 13.05], [4.08, 4.08], color=INK, lw=1.2)
    ax.text(13.14, 4.08, "online information", va="center", fontsize=8, color=INK)
    ax.plot([12.15, 13.05], [3.77, 3.77], color=MID, lw=1.2, linestyle=(0, (3, 2)))
    ax.text(13.14, 3.77, "offline or diagnostic link", va="center", fontsize=8, color=MID)

    OUT.mkdir(parents=True, exist_ok=True)
    stem = OUT / "fig1_reproducible_closed_loop"
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches="tight", pad_inches=0.03,
                pil_kwargs={"compression": "tiff_lzw"})
    plt.close(fig)
    print(f"Wrote reproducible Fig. 1 to {OUT}")


if __name__ == "__main__":
    make_figure()

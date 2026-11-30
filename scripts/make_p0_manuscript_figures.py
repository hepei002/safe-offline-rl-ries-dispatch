from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[1] / ".mplconfig"))

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "p0_strengthening"
FIGURE_DIR = ROOT / "results" / "figures" / "p0_strengthening"
SOURCE_DIR = FIGURE_DIR / "source_data"

BLUE = "#2E5E87"
TEAL = "#2A9D8F"
ORANGE = "#E69F44"
RED = "#C94C4C"
PURPLE = "#7566A8"
SLATE = "#394B59"
GRAY = "#8A97A3"
LIGHT = "#E9EEF2"
SCENARIOS = ["in_distribution", "load_up_20", "cold_wave_extreme", "compound_extreme"]
SCENARIO_LABELS = {
    "in_distribution": "In-distribution",
    "load_up_20": "Load +20%",
    "cold_wave_extreme": "Cold wave",
    "compound_extreme": "Compound",
}


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "DejaVu Sans"],
            "font.size": 8.2,
            "axes.titlesize": 9.0,
            "axes.labelsize": 8.2,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 7.5,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.8,
            "axes.edgecolor": SLATE,
            "axes.labelcolor": SLATE,
            "xtick.color": SLATE,
            "ytick.color": SLATE,
            "text.color": SLATE,
            "grid.color": "#D9E0E5",
            "grid.linewidth": 0.55,
            "grid.alpha": 0.8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.facecolor": "white",
        }
    )


def panel_title(ax: plt.Axes, letter: str, title: str) -> None:
    ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", pad=6)


def header_legend(ax: plt.Axes, *, ncol: int) -> None:
    """Place a compact legend in the panel header, outside the data region."""
    ax.legend(
        frameon=False,
        ncol=ncol,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        borderaxespad=0.0,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=0.9,
        labelspacing=0.3,
    )


def clean_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, axis=grid_axis, zorder=0)
    ax.set_axisbelow(True)


def save_all(fig: plt.Figure, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix, kwargs in {
        ".pdf": {},
        ".svg": {},
        ".png": {"dpi": 450},
        ".tiff": {"dpi": 600, "pil_kwargs": {"compression": "tiff_lzw"}},
    }.items():
        fig.savefig(FIGURE_DIR / f"{stem}{suffix}", **kwargs)
    plt.close(fig)


def make_ood_benchmark() -> None:
    comparison = pd.read_csv(RESULT_DIR / "shift_ood_method_comparison.csv")
    coverage = pd.read_csv(RESULT_DIR / "shift_ood_risk_coverage.csv")
    scored = pd.read_csv(RESULT_DIR / "shift_ood_scored_transitions.csv")
    selected = [
        "pre_action_novelty_gate",
        "pre_action_composite",
        "ensemble_disagreement",
        "knn",
        "post_action_prediction_error",
    ]
    labels = {
        "pre_action_novelty_gate": "Novelty gate",
        "pre_action_composite": "Pre-action composite",
        "ensemble_disagreement": "Ensemble disagreement",
        "knn": "kNN distance",
        "post_action_prediction_error": "Prediction error*",
    }
    global_rows = comparison.loc[
        (comparison["scenario"] == "all") & comparison["method"].isin(selected)
    ].set_index("method").loc[selected]

    fig = plt.figure(figsize=(7.2, 5.7), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.05])
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    ax3 = fig.add_subplot(gs[1, :])

    y = np.arange(len(selected))
    ax1.scatter(global_rows["auroc"], y - 0.11, color=BLUE, s=34, label="AUROC", zorder=3)
    ax1.scatter(global_rows["auprc"], y + 0.11, color=ORANGE, marker="s", s=29, label="AUPRC", zorder=3)
    for yi, row in zip(y, global_rows.itertuples()):
        ax1.plot([row.auprc, row.auroc], [yi, yi], color="#C5CED5", lw=1.3, zorder=1)
    ax1.set_yticks(y, [labels[item] for item in selected])
    ax1.invert_yaxis()
    ax1.set_xlim(0, 1)
    ax1.set_xlabel("Discrimination score")
    ax1.legend(frameon=False, ncol=2, loc="lower right")
    panel_title(ax1, "a", "Unsafe-transition discrimination")
    clean_axis(ax1, grid_axis="x")
    ax1.text(0.01, -0.27, "*uses the realized next state; retrospective only", transform=ax1.transAxes, fontsize=6.8)

    scenario_order = ["in_distribution", "load_up_20", "cold_wave_extreme", "compound_extreme"]
    distributions = [
        scored.loc[scored["scenario"] == scenario, "pre_action_ood_score"].to_numpy(dtype=float)
        for scenario in scenario_order
    ]
    parts = ax2.violinplot(distributions, positions=np.arange(4), widths=0.72, showmedians=True, showextrema=False)
    for body, color in zip(parts["bodies"], [GRAY, BLUE, ORANGE, RED]):
        body.set_facecolor(color)
        body.set_edgecolor("white")
        body.set_alpha(0.78)
    parts["cmedians"].set_color(SLATE)
    parts["cmedians"].set_linewidth(1.2)
    ax2.axhline(1.0, color=TEAL, ls="--", lw=1.0, label="Low threshold")
    ax2.axhline(1.25, color=RED, ls=":", lw=1.2, label="High threshold")
    ax2.set_xticks(np.arange(4), ["In-dist.", "Load\n+20%", "Cold\nwave", "Compound"])
    ax2.set_ylabel("Normalized pre-action novelty")
    ax2.legend(frameon=False, ncol=2, loc="upper left")
    panel_title(ax2, "b", "Risk distribution under deployment shifts")
    clean_axis(ax2)

    line_methods = ["pre_action_novelty_gate", "pre_action_composite", "ensemble_disagreement", "knn"]
    colors = [BLUE, TEAL, ORANGE, PURPLE]
    markers = ["o", "s", "^", "D"]
    for method, color, marker in zip(line_methods, colors, markers):
        subset = coverage.loc[coverage["method"] == method].sort_values("intervention_budget")
        ax3.plot(
            100 * subset["intervention_budget"],
            100 * subset["unsafe_recall"],
            marker=marker,
            ms=4.2,
            lw=1.5,
            color=color,
            label=labels[method],
        )
    ax3.set_xlabel("Fraction of transitions flagged for intervention (%)")
    ax3.set_ylabel("Unsafe transitions captured (%)")
    ax3.set_xlim(4, 51)
    ax3.set_ylim(0, 103)
    ax3.legend(frameon=False, ncol=4, loc="lower right")
    panel_title(ax3, "c", "Risk--coverage trade-off")
    clean_axis(ax3)
    save_all(fig, "fig3_p0_ood_benchmark")

    comparison.to_csv(SOURCE_DIR / "fig3_ood_method_comparison.csv", index=False)
    coverage.to_csv(SOURCE_DIR / "fig3_risk_coverage.csv", index=False)


def make_main_results() -> None:
    summary = pd.read_csv(RESULT_DIR / "p0_physical_metrics_summary.csv")
    methods = [
        "perfect_information_lp",
        "rolling_mpc",
        "rule_based",
        "cql",
        "cql_adaptive_safety",
        "iql",
        "iql_adaptive_safety",
    ]
    method_labels = {
        "perfect_information_lp": "Perfect-info LP",
        "rolling_mpc": "Rolling MPC",
        "rule_based": "Rule based",
        "cql": "CQL",
        "cql_adaptive_safety": "CQL + adaptive",
        "iql": "IQL",
        "iql_adaptive_safety": "IQL + adaptive",
    }
    colors = [GRAY, SLATE, TEAL, "#7B9DB7", BLUE, "#D49A62", ORANGE]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.9), constrained_layout=True)
    ax1, ax2, ax3, ax4 = axes.flat
    x = np.arange(len(SCENARIOS))

    for method, color in zip(methods, colors):
        subset = summary.loc[summary["method"] == method].set_index("scenario").reindex(SCENARIOS)
        lp = summary.loc[summary["method"] == "perfect_information_lp"].set_index("scenario").reindex(SCENARIOS)
        ratio = subset["episode_cost_eur_mean"].to_numpy() / lp["episode_cost_eur_mean"].to_numpy()
        ax1.plot(x, ratio, marker="o", ms=3.8, lw=1.25, color=color, label=method_labels[method])
    ax1.axhline(1.0, color="#B7C0C7", lw=0.9)
    ax1.set_yscale("log")
    ax1.set_ylabel("Cost / perfect-information LP")
    ax1.set_xticks(x, ["In-dist.", "Load\n+20%", "Cold\nwave", "Compound"])
    panel_title(ax1, "a", "Economic performance")
    clean_axis(ax1)

    unsafe_methods = ["cql", "cql_adaptive_safety", "iql", "iql_adaptive_safety"]
    offsets = np.linspace(-0.24, 0.24, len(unsafe_methods))
    for method, offset, color in zip(unsafe_methods, offsets, ["#7B9DB7", BLUE, "#D49A62", ORANGE]):
        subset = summary.loc[summary["method"] == method].set_index("scenario").reindex(SCENARIOS)
        values = subset["heat_unserved_mwh_th_mean"].to_numpy(dtype=float)
        ax2.scatter(x + offset, np.maximum(values, 1e-8), s=35, color=color, label=method_labels[method], zorder=3)
    ax2.set_yscale("log")
    ax2.set_ylabel("Unserved heat (MWhth/episode)")
    ax2.set_xticks(x, ["In-dist.", "Load\n+20%", "Cold\nwave", "Compound"])
    ax2.set_ylim(5e-9, 200)
    panel_title(ax2, "b", "Physical supply safety")
    clean_axis(ax2)

    bar_width = 0.32
    for idx, method in enumerate(["cql_adaptive_safety", "iql_adaptive_safety"]):
        subset = summary.loc[summary["method"] == method].set_index("scenario").reindex(SCENARIOS)
        pos = x + (idx - 0.5) * bar_width
        partial = subset["partial_projection_rate_mean"].to_numpy(dtype=float)
        full = subset["full_projection_rate_mean"].to_numpy(dtype=float)
        ax3.bar(pos, partial, width=bar_width, color=TEAL, edgecolor="white", label="Partial" if idx == 0 else None)
        ax3.bar(pos, full, width=bar_width, bottom=partial, color=BLUE, edgecolor="white", label="Full" if idx == 0 else None)
    ax3.set_xticks(x, ["In-dist.", "Load\n+20%", "Cold\nwave", "Compound"])
    ax3.set_ylabel("Fraction of hourly decisions")
    ax3.set_ylim(0, 1.03)
    ax3.legend(frameon=False, ncol=2, loc="upper left")
    panel_title(ax3, "c", "Adaptive intervention modes")
    clean_axis(ax3)

    time_methods = ["rolling_mpc", "cql", "cql_adaptive_safety", "iql", "iql_adaptive_safety"]
    for method, color in zip(time_methods, [SLATE, "#7B9DB7", BLUE, "#D49A62", ORANGE]):
        subset = summary.loc[summary["method"] == method].set_index("scenario").reindex(SCENARIOS)
        values = subset["mean_decision_time_ms_mean"].to_numpy(dtype=float)
        if method == "rolling_mpc":
            values = np.full_like(values, np.nan)
        ax4.plot(x, np.maximum(values, 1e-3), marker="o", ms=3.8, lw=1.25, color=color, label=method_labels[method])
    ax4.set_yscale("log")
    ax4.set_ylabel("Decision time (ms/step)")
    ax4.set_xticks(x, ["In-dist.", "Load\n+20%", "Cold\nwave", "Compound"])
    panel_title(ax4, "d", "Online computational burden")
    clean_axis(ax4)

    handles, labels_out = ax1.get_legend_handles_labels()
    fig.legend(handles, labels_out, loc="outside lower center", ncol=4, frameon=False)
    save_all(fig, "fig4_p0_main_results")
    summary.to_csv(SOURCE_DIR / "fig4_main_results.csv", index=False)


def make_fixed_adaptive_tradeoff() -> None:
    paired = pd.read_csv(RESULT_DIR / "adaptive_vs_fixed_paired_tests.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45), constrained_layout=True)
    metrics = [
        ("episode_cost_eur", "Operating cost (EUR/episode)", "a", "Economic correction burden"),
        ("mean_projection_distance_l2", "Mean action correction (L2)", "b", "Conservatism of correction"),
    ]
    rows = [(algorithm, scenario) for algorithm in ["cql", "iql"] for scenario in SCENARIOS]
    y = np.arange(len(rows))
    ylabels = [f"{a.upper()} | {SCENARIO_LABELS[s]}" for a, s in rows]
    for ax, (metric, xlabel, letter, title) in zip(axes, metrics):
        subset = paired.loc[paired["metric"] == metric].set_index(["algorithm", "scenario"])
        fixed = np.array([subset.loc[row, "fixed_mean"] for row in rows], dtype=float)
        adaptive = np.array([subset.loc[row, "adaptive_mean"] for row in rows], dtype=float)
        for yi, left, right in zip(y, fixed, adaptive):
            ax.plot([left, right], [yi, yi], color="#BBC5CC", lw=1.4, zorder=1)
        ax.scatter(fixed, y, color=GRAY, s=31, label="Fixed projection", zorder=3)
        ax.scatter(adaptive, y, color=TEAL, marker="D", s=28, label="OOD-adaptive", zorder=3)
        ax.set_yticks(y, ylabels if ax is axes[0] else [])
        ax.invert_yaxis()
        ax.set_xlabel(xlabel)
        panel_title(ax, letter, title)
        clean_axis(ax, grid_axis="x")
    axes[0].legend(frameon=False, loc="upper right")
    save_all(fig, "fig5_p0_fixed_adaptive_tradeoff")
    paired.to_csv(SOURCE_DIR / "fig5_fixed_adaptive_paired.csv", index=False)


def make_dispatch_figure(scenario: str, figure_number: int) -> None:
    trajectory = pd.read_csv(RESULT_DIR / "p0_hourly_dispatch_trajectories.csv")
    selection = pd.read_csv(RESULT_DIR / "representative_episode_selection.csv")
    selected = selection.loc[selection["scenario"] == scenario].iloc[0]
    subset = trajectory.loc[
        (trajectory["scenario"] == scenario)
        & (trajectory["method"] == selected["method"])
        & (trajectory["seed"] == int(selected["seed"]))
    ].sort_values("hour").copy()
    x = subset["hour"].to_numpy(dtype=float)

    fig, axes = plt.subplots(
        5,
        1,
        figsize=(7.2, 8.15),
        sharex=True,
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.35, 1.35, 0.85, 0.8, 0.75]},
    )
    ax1, ax2, ax3, ax4, ax5 = axes

    electric_components = ["pv_used_mw", "wind_used_mw", "chp_electric_mw", "battery_discharge_mw", "grid_import_mw"]
    electric_labels = ["PV", "Wind", "CHP", "Battery discharge", "Grid import"]
    electric_colors = ["#E8C65B", "#79B7C8", BLUE, TEAL, "#AEB8C0"]
    ax1.stackplot(x, *[subset[column] for column in electric_components], labels=electric_labels, colors=electric_colors, alpha=0.9)
    electric_demand = subset["electric_load_mw"] + subset["heat_pump_electric_mw"] + subset["battery_charge_mw"]
    ax1.plot(x, electric_demand, color=SLATE, lw=1.7, label="Load + HP + charging")
    ax1.plot(x, subset["electric_load_mw"], color=SLATE, lw=1.0, ls="--", label="Native electric load")
    ax1.set_ylabel("Power (MW)")
    panel_title(ax1, "a", "Electricity balance")
    header_legend(ax1, ncol=4)
    clean_axis(ax1)

    heat_components = ["chp_heat_mw_th", "heat_pump_heat_mw_th", "thermal_discharge_mw_th"]
    heat_labels = ["CHP heat", "Heat pump", "Thermal discharge"]
    heat_colors = [ORANGE, "#F1B97A", TEAL]
    ax2.stackplot(x, *[subset[column] for column in heat_components], labels=heat_labels, colors=heat_colors, alpha=0.9)
    heat_demand = subset["heat_load_mw_th"] + subset["thermal_charge_mw_th"] + subset["heat_dump_mw_th"]
    ax2.plot(x, heat_demand, color=SLATE, lw=1.7, label="Heat load + charging/dump")
    ax2.plot(x, subset["heat_load_mw_th"], color=SLATE, lw=1.0, ls="--", label="Native heat load")
    ax2.set_ylabel("Heat (MWth)")
    panel_title(ax2, "b", "Heat balance")
    header_legend(ax2, ncol=3)
    clean_axis(ax2)

    ax3.plot(x, 100 * subset["battery_soc_mwh"] / 8.0, color=BLUE, lw=1.6, label="Battery SOC")
    ax3.plot(x, 100 * subset["thermal_soc_mwh_th"] / 20.0, color=ORANGE, lw=1.6, label="Thermal SOC")
    ax3.axhspan(10, 90, color=LIGHT, alpha=0.65, zorder=0)
    ax3.axhline(10, color=GRAY, lw=0.8, ls=":")
    ax3.axhline(90, color=GRAY, lw=0.8, ls=":")
    ax3.set_ylim(0, 100)
    ax3.set_ylabel("SOC (%)")
    panel_title(ax3, "c", "Storage states")
    header_legend(ax3, ncol=2)
    clean_axis(ax3)

    ax4.plot(x, subset["risk_score"], color=PURPLE, marker="o", ms=2.7, lw=1.3)
    ax4.axhline(1.0, color=TEAL, ls="--", lw=1.0, label="Low threshold")
    ax4.axhline(1.25, color=RED, ls=":", lw=1.1, label="High threshold")
    ax4.set_ylabel("OOD risk")
    panel_title(ax4, "d", "Pre-action support risk")
    header_legend(ax4, ncol=2)
    clean_axis(ax4)

    mode_colors = {"pass_through": "#C7D0D6", "partial_projection": TEAL, "full_projection": BLUE}
    bar_colors = [mode_colors.get(mode, GRAY) for mode in subset["mode"]]
    ax5.bar(x, subset["projection_distance_l2"], color=bar_colors, width=0.82)
    ax5.set_ylabel("Correction\n(L2)")
    ax5.set_xlabel("Hour of day (UTC)")
    ax5.set_xticks(np.arange(0, 24, 3))
    handles = [mpl.patches.Patch(color=color, label=label) for label, color in [
        ("Pass-through", mode_colors["pass_through"]),
        ("Partial", mode_colors["partial_projection"]),
        ("Full", mode_colors["full_projection"]),
    ]]
    panel_title(ax5, "e", "Physics-based action correction")
    ax5.legend(
        handles=handles,
        frameon=False,
        ncol=3,
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        borderaxespad=0.0,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=0.9,
    )
    clean_axis(ax5)

    fig.suptitle(
        f"Representative safe dispatch: {SCENARIO_LABELS[scenario]} (CQL, seed {int(selected['seed'])})",
        fontsize=10.0,
        fontweight="bold",
    )
    stem = f"fig{figure_number}_p0_dispatch_{scenario}"
    save_all(fig, stem)
    subset.to_csv(SOURCE_DIR / f"{stem}.csv", index=False)


def main() -> None:
    configure_style()
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    make_ood_benchmark()
    make_main_results()
    make_fixed_adaptive_tradeoff()
    for figure_number, scenario in enumerate(SCENARIOS, start=6):
        make_dispatch_figure(scenario, figure_number)
    print(f"P0 manuscript figures written to {FIGURE_DIR}")


if __name__ == "__main__":
    main()

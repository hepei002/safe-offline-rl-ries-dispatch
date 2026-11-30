from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "p0_strengthening"
TABLE_DIR = ROOT / "manuscript" / "latex" / "tables"
SCENARIOS = ["in_distribution", "load_up_20", "cold_wave_extreme", "compound_extreme"]
SCENARIO_LABELS = {
    "in_distribution": "In-distribution",
    "load_up_20": "Load +20\\%",
    "cold_wave_extreme": "Cold-wave extreme",
    "compound_extreme": "Compound extreme",
}
METHOD_LABELS = {
    "perfect_information_lp": "Perfect-information LP",
    "rolling_mpc": "Rolling MPC",
    "rule_based": "Rule based",
    "cql": "CQL",
    "cql_adaptive_safety": "CQL + adaptive safety",
    "iql": "IQL",
    "iql_adaptive_safety": "IQL + adaptive safety",
}


def fmt_cost(mean: float, std: float, seeds: int) -> str:
    if seeds > 1:
        return f"{mean:,.0f} $\\pm$ {std:,.0f}"
    return f"{mean:,.0f}"


def fmt_unserved(value: float) -> str:
    if value < 1e-6:
        return "$<10^{-6}$"
    return f"{value:.2f}"


def write_main_results(summary: pd.DataFrame) -> None:
    methods = [
        "perfect_information_lp",
        "rolling_mpc",
        "rule_based",
        "cql",
        "cql_adaptive_safety",
        "iql",
        "iql_adaptive_safety",
    ]
    rows = []
    for scenario in SCENARIOS:
        for method in methods:
            row = summary.loc[(summary["scenario"] == scenario) & (summary["method"] == method)].iloc[0]
            time_value = "--" if method in {"perfect_information_lp", "rolling_mpc", "rule_based"} else f"{row['mean_decision_time_ms_mean']:.1f}"
            intervention = "--" if "adaptive" not in method else f"{row['intervention_rate_mean']:.2f}"
            rows.append(
                " & ".join(
                    [
                        SCENARIO_LABELS[scenario],
                        METHOD_LABELS[method],
                        fmt_cost(row["episode_cost_eur_mean"], row["episode_cost_eur_std"], int(row["seeds"])),
                        fmt_unserved(row["electric_unserved_mwh_mean"]),
                        fmt_unserved(row["heat_unserved_mwh_th_mean"]),
                        intervention,
                        time_value,
                    ]
                )
                + r" \\" 
            )
        rows.append(r"\addlinespace")
    text = r"""\begin{table}[t]
\centering
\caption{Main 24-hour dispatch results. RL entries report mean $\pm$ standard deviation over five training seeds; deterministic controllers are single trajectories. EENS and EHNS denote unserved electricity and heat.}
\label{tab:main_results}
\scriptsize
\setlength{\tabcolsep}{3.2pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrr}
\toprule
Scenario & Method & Cost (EUR) & EENS (MWh) & EHNS (MWhth) & Interv. & Time (ms) \\
\midrule
""" + "\n".join(rows[:-1]) + r"""
\bottomrule
\end{tabular}}
\begin{minipage}{0.98\textwidth}\footnotesize
Time is measured per decision for the RL implementations; classical-controller runtime is omitted here because it was not re-instrumented in the corrected five-seed run. Values below $10^{-6}$ are numerical tolerance, not exact mathematical zeros.
\end{minipage}
\end{table}
"""
    (TABLE_DIR / "table_main_results.tex").write_text(text, encoding="utf-8")


def paired_raw_adaptive(episode: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for algorithm in ["cql", "iql"]:
        for scenario in SCENARIOS:
            raw = episode.loc[(episode["method"] == algorithm) & (episode["scenario"] == scenario)].set_index("seed")
            safe = episode.loc[
                (episode["method"] == f"{algorithm}_adaptive_safety") & (episode["scenario"] == scenario)
            ].set_index("seed")
            common = sorted(set(raw.index) & set(safe.index))
            before = raw.loc[common, "aggregate_unserved_energy_index"].to_numpy(dtype=float)
            after = safe.loc[common, "aggregate_unserved_energy_index"].to_numpy(dtype=float)
            test = stats.ttest_rel(after, before)
            rows.append(
                {
                    "algorithm": algorithm,
                    "scenario": scenario,
                    "raw": before.mean(),
                    "adaptive": after.mean(),
                    "delta": (after - before).mean(),
                    "p_value": float(test.pvalue),
                }
            )
    return pd.DataFrame(rows)


def write_paired_tests(episode: pd.DataFrame) -> None:
    paired = paired_raw_adaptive(episode)
    rows = []
    for row in paired.itertuples():
        p = "$<0.001$" if row.p_value < 0.001 else f"{row.p_value:.3f}"
        rows.append(
            f"{SCENARIO_LABELS[row.scenario]} & {row.algorithm.upper()} & {row.raw:.2f} & {fmt_unserved(row.adaptive)} & {row.delta:.2f} & {p} \\\\"
        )
    text = r"""\begin{table}[t]
\centering
\caption{Paired five-seed reductions in the aggregate unserved-energy index (EENS + EHNS) after adaptive safety correction. Negative $\Delta$ indicates a reduction.}
\label{tab:paired_tests}
\small
\begin{tabular}{llrrrr}
\toprule
Scenario & Backbone & Raw & Adaptive & Mean $\Delta$ & $p$ value \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    (TABLE_DIR / "table_paired_tests.tex").write_text(text, encoding="utf-8")
    paired.to_csv(RESULT_DIR / "raw_vs_adaptive_paired_safety_tests.csv", index=False)


def write_fixed_adaptive(paired: pd.DataFrame) -> None:
    rows = []
    for algorithm in ["cql", "iql"]:
        for scenario in SCENARIOS:
            group = paired.loc[(paired["algorithm"] == algorithm) & (paired["scenario"] == scenario)].set_index("metric")
            cost = group.loc["episode_cost_eur"]
            distance = group.loc["mean_projection_distance_l2"]
            p = "$<0.001$" if distance["p_value"] < 0.001 else f"{distance['p_value']:.3f}"
            rows.append(
                f"{algorithm.upper()} & {SCENARIO_LABELS[scenario]} & {cost['fixed_mean']:,.0f} & {cost['adaptive_mean']:,.0f} & {100 * cost['relative_delta']:+.1f} & {distance['fixed_mean']:.3f} & {distance['adaptive_mean']:.3f} & {100 * distance['relative_delta']:+.1f} & {p} \\\\"
            )
    text = r"""\begin{table}[t]
\centering
\caption{Fixed versus OOD-adaptive safety correction over five paired seeds. Cost $\Delta$ and distance $\Delta$ are relative changes of adaptive against fixed projection.}
\label{tab:fixed_adaptive_tradeoff}
\scriptsize
\setlength{\tabcolsep}{3.0pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrrr}
\toprule
& & \multicolumn{3}{c}{Operating cost (EUR)} & \multicolumn{4}{c}{Action-correction distance} \\
\cmidrule(lr){3-5}\cmidrule(lr){6-9}
Backbone & Scenario & Fixed & Adaptive & $\Delta$ (\%) & Fixed & Adaptive & $\Delta$ (\%) & $p$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (TABLE_DIR / "table_fixed_adaptive_tradeoff.tex").write_text(text, encoding="utf-8")


def write_physical_metrics(summary: pd.DataFrame) -> None:
    rows = []
    for method in ["cql_adaptive_safety", "iql_adaptive_safety"]:
        for scenario in SCENARIOS:
            row = summary.loc[(summary["method"] == method) & (summary["scenario"] == scenario)].iloc[0]
            rows.append(
                f"{METHOD_LABELS[method]} & {SCENARIO_LABELS[scenario]} & {row['grid_import_mwh_mean']:.1f} & {row['chp_gas_input_mwh_lhv_mean']:.1f} & {row['heat_dump_mwh_th_mean']:.1f} & {row['max_abs_electric_balance_residual_mw_mean']:.1e} & {row['max_abs_heat_balance_residual_mw_th_mean']:.1e} & {row['battery_soc_violation_mwh_mean'] + row['thermal_soc_violation_mwh_th_mean']:.1e} \\\\"
            )
    text = r"""\begin{table}[t]
\centering
\caption{Engineering operation metrics for the protected policies (five-seed means). Gas input is reported on a lower-heating-value basis; SOC violation sums battery and thermal-store bound exceedance.}
\label{tab:physical_metrics}
\scriptsize
\setlength{\tabcolsep}{3.1pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{llrrrrrr}
\toprule
Method & Scenario & Grid import & CHP gas & Heat dump & $|r^e|_{\max}$ & $|r^h|_{\max}$ & SOC viol. \\
& & (MWh) & (MWh LHV) & (MWhth) & (MW) & (MWth) & (MWh/MWhth) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (TABLE_DIR / "table_physical_metrics.tex").write_text(text, encoding="utf-8")


def write_ood_benchmarks(comparison: pd.DataFrame, coverage: pd.DataFrame) -> None:
    methods = [
        ("pre_action_novelty_gate", "Pre-action novelty gate"),
        ("pre_action_composite", "Pre-action composite"),
        ("ensemble_disagreement", "Ensemble disagreement"),
        ("knn", "kNN distance"),
        ("post_action_prediction_error", "Prediction error"),
    ]
    rows = []
    for method, label in methods:
        row = comparison.loc[(comparison["method"] == method) & (comparison["scenario"] == "all")].iloc[0]
        cov = coverage.loc[(coverage["method"] == method) & np.isclose(coverage["intervention_budget"], 0.2)]
        recall = "--" if cov.empty else f"{100 * cov.iloc[0]['unsafe_recall']:.1f}"
        residual = "--" if cov.empty else f"{100 * cov.iloc[0]['residual_unsafe_rate']:.2f}"
        rows.append(
            f"{label} & {'Yes' if bool(row['online_available']) else 'No'} & {row['auroc']:.3f} & {row['auprc']:.3f} & {recall} & {residual} \\\\"
        )
    text = r"""\begin{table}[t]
\centering
\caption{OOD-risk benchmark on 2,880 shifted-protocol transitions (unsafe prevalence 2.43\%). Coverage metrics use a 20\% intervention budget.}
\label{tab:ood_benchmarks}
\scriptsize
\setlength{\tabcolsep}{3.5pt}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lrrrrr}
\toprule
Risk score & Online & AUROC & AUPRC & Unsafe recall (\%) & Residual unsafe (\%) \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}}
\end{table}
"""
    (TABLE_DIR / "table_ood_benchmarks.tex").write_text(text, encoding="utf-8")


def write_metric_definitions() -> None:
    text = r"""\begin{table}[t]
\centering
\caption{Evaluation metrics separating economics, supply adequacy, modeled feasibility, intervention and computation.}
\label{tab:metric_definitions}
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{p{0.22\linewidth}p{0.48\linewidth}p{0.21\linewidth}}
\toprule
Metric & Benchmark definition & Interpretation \\
\midrule
Episode operating cost & Sum of grid purchase, CHP fuel, export credit, renewable-curtailment penalty and emergency unserved-energy penalties over 24 h & Economic dispatch quality \\
EENS / EHNS & Hourly electric shedding (MW) or heat shedding (MWth) integrated over the one-hour time steps & Unserved electricity / heat \\
Aggregate unserved-energy index & EENS + EHNS; retained only for paired hypothesis tests and never presented as dimensionless & Compact supply-adequacy indicator \\
Balance residuals & Maximum absolute residual of the explicit electricity and heat balance equations & Numerical consistency of dispatch \\
SOC violation & Cumulative excursion outside battery or thermal-storage energy bounds & Inter-temporal feasibility \\
Projection distance & Euclidean distance between raw and corrected normalized policy actions & Magnitude of physical correction \\
Intervention rate & Fraction of hours in which the safety layer changes the raw action & Reliance on the safety layer \\
Decision time & Mean wall-clock time for one policy and safety-layer decision & Online computational burden \\
\bottomrule
\end{tabular}
\end{table}
"""
    (TABLE_DIR / "table_metric_definitions.tex").write_text(text, encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    summary = pd.read_csv(RESULT_DIR / "p0_physical_metrics_summary.csv")
    episode = pd.read_csv(RESULT_DIR / "p0_episode_physical_metrics.csv")
    paired = pd.read_csv(RESULT_DIR / "adaptive_vs_fixed_paired_tests.csv")
    comparison = pd.read_csv(RESULT_DIR / "shift_ood_method_comparison.csv")
    coverage = pd.read_csv(RESULT_DIR / "shift_ood_risk_coverage.csv")
    write_main_results(summary)
    write_paired_tests(episode)
    write_fixed_adaptive(paired)
    write_physical_metrics(summary)
    write_ood_benchmarks(comparison, coverage)
    write_metric_definitions()
    print(f"P0 LaTeX tables written to {TABLE_DIR}")


if __name__ == "__main__":
    main()

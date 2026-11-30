from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


METRICS = [
    "episode_cost_eur",
    "hard_unserved_energy",
    "unsafe_step_rate",
    "unsafe_episode",
    "minimum_voltage_pu",
    "voltage_violation_hours",
    "maximum_branch_loading_pu",
    "branch_overload_hours",
    "network_loss_mwh",
    "intervention_rate",
    "mean_projection_distance_l2",
    "mean_decision_time_ms",
]


def t_interval(values: np.ndarray) -> tuple[float, float, float]:
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, mean, mean
    half = float(stats.t.ppf(0.975, len(values) - 1) * stats.sem(values))
    return mean, mean - half, mean + half


def cvar90(values: np.ndarray) -> float:
    threshold = float(np.quantile(values, 0.9))
    tail = values[values >= threshold]
    return float(np.mean(tail))


def paired_bootstrap(
    differences: np.ndarray,
    *,
    samples: int,
    rng: np.random.Generator,
) -> tuple[float, float, float, float]:
    observed = float(np.mean(differences))
    if len(differences) < 2:
        return observed, observed, observed, float("nan")
    indices = rng.integers(0, len(differences), size=(samples, len(differences)))
    boot = differences[indices].mean(axis=1)
    low, high = np.quantile(boot, [0.025, 0.975])
    probability_below_zero = float(np.mean(boot < 0.0))
    return observed, float(low), float(high), probability_below_zero


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "configs" / "epsr_rebuild_experiments.yaml").read_text(
            encoding="utf-8"
        )
    )
    directory = ROOT / config["authoritative_results_dir"] / "runtime_assurance"
    episodes = pd.read_parquet(directory / "episode_metrics.parquet")
    steps = pd.read_parquet(directory / "step_metrics.parquet")

    summary_rows: list[dict[str, object]] = []
    for key, group in episodes.groupby(["algorithm", "mode", "scenario"]):
        row: dict[str, object] = dict(zip(["algorithm", "mode", "scenario"], key))
        row["observations"] = len(group)
        row["seeds"] = int(group["seed"].nunique())
        row["episode_starts"] = int(group["start_utc"].nunique())
        for metric in METRICS:
            if not group[metric].notna().any():
                row[f"{metric}_mean"] = np.nan
                row[f"{metric}_ci95_low"] = np.nan
                row[f"{metric}_ci95_high"] = np.nan
                continue
            seed_means = (
                group.groupby("seed", as_index=False)[metric]
                .mean()[metric]
                .to_numpy(dtype=float)
            )
            mean, low, high = t_interval(seed_means)
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95_low"] = low
            row[f"{metric}_ci95_high"] = high
        row["episode_cost_eur_cvar90"] = cvar90(
            group["episode_cost_eur"].to_numpy(dtype=float)
        )
        summary_rows.append(row)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(directory / "summary_with_ci.csv", index=False)

    comparisons = [
        "raw",
        "full_backup",
        "shortfall_only",
        "fixed_alpha",
        "random_matched_budget",
        "behavior_fallback",
        "simplex_switch",
    ]
    effect_metrics = [
        "episode_cost_eur",
        "hard_unserved_energy",
        "unsafe_step_rate",
        "intervention_rate",
        "mean_projection_distance_l2",
        "mean_decision_time_ms",
    ]
    samples = int(config["statistics"]["paired_bootstrap_samples"])
    rng = np.random.default_rng(20261117)
    effect_rows: list[dict[str, object]] = []
    keys = ["algorithm", "seed", "scenario", "start_utc"]
    proposed = episodes.loc[episodes["mode"] == "support_aware"]
    for comparator in comparisons:
        other = episodes.loc[episodes["mode"] == comparator]
        merged = proposed.merge(
            other,
            on=keys,
            suffixes=("_proposed", "_comparator"),
            validate="one_to_one",
        )
        for (algorithm, scenario), group in merged.groupby(
            ["algorithm", "scenario"]
        ):
            for metric in effect_metrics:
                differences = (
                    group[f"{metric}_proposed"].to_numpy(dtype=float)
                    - group[f"{metric}_comparator"].to_numpy(dtype=float)
                )
                seed_difference = pd.DataFrame(
                    {"seed": group["seed"].to_numpy(), "difference": differences}
                ).groupby("seed", as_index=False)["difference"].mean()
                mean, low, high, probability = paired_bootstrap(
                    seed_difference["difference"].to_numpy(dtype=float),
                    samples=samples,
                    rng=rng,
                )
                effect_rows.append(
                    {
                        "algorithm": algorithm,
                        "scenario": scenario,
                        "comparator": comparator,
                        "metric": metric,
                        "paired_episode_cases": len(differences),
                        "seed_level_pairs": len(seed_difference),
                        "proposed_minus_comparator_mean": mean,
                        "ci95_low": low,
                        "ci95_high": high,
                        "bootstrap_probability_below_zero": probability,
                    }
                )
    pd.DataFrame(effect_rows).to_csv(
        directory / "paired_bootstrap_effects.csv", index=False
    )

    raw = steps.loc[steps["mode"] == "raw"].copy()
    decile_parts: list[pd.DataFrame] = []
    for algorithm, group in raw.groupby("algorithm"):
        part = group.copy()
        part["risk_decile"] = pd.qcut(
            part["risk_score"], 10, labels=False, duplicates="drop"
        )
        calibration = part.groupby("risk_decile", as_index=False).agg(
            observations=("risk_score", "size"),
            risk_mean=("risk_score", "mean"),
            unsafe_rate=(
                "predicted_raw_hard_safety",
                lambda values: float((values > 1e-6).mean()),
            ),
            hard_shortfall_mean=("predicted_raw_hard_safety", "mean"),
        )
        calibration.insert(0, "algorithm", algorithm)
        decile_parts.append(calibration)
    pd.concat(decile_parts, ignore_index=True).to_csv(
        directory / "risk_decile_calibration.csv", index=False
    )
    print(
        summary[
            [
                "algorithm",
                "mode",
                "scenario",
                "episode_cost_eur_mean",
                "hard_unserved_energy_mean",
                "intervention_rate_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

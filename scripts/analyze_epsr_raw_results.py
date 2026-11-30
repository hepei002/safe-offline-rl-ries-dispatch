from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_epsr_raw_policies import aggregate_with_ci


def cvar90(values: pd.Series) -> float:
    threshold = float(values.quantile(0.9))
    return float(values.loc[values >= threshold].mean())


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "configs" / "epsr_rebuild_experiments.yaml").read_text(
            encoding="utf-8"
        )
    )
    directory = ROOT / config["authoritative_results_dir"] / "raw_policy_evaluation"
    episodes = pd.read_parquet(directory / "episode_metrics.parquet")
    aggregate_with_ci(episodes).to_csv(directory / "summary_with_ci.csv", index=False)
    overall = episodes.groupby("method", as_index=False).agg(
        observations=("episode_cost_eur", "size"),
        seeds=("seed", "nunique"),
        episode_cost_eur_mean=("episode_cost_eur", "mean"),
        hard_unserved_energy_mean=("hard_unserved_energy", "mean"),
        unsafe_step_rate_mean=("unsafe_step_rate", "mean"),
        minimum_voltage_pu_mean=("minimum_voltage_pu", "mean"),
        voltage_violation_hours_mean=("voltage_violation_hours", "mean"),
        mean_decision_time_ms=("mean_decision_time_ms", "mean"),
    )
    cvar = (
        episodes.groupby("method")["episode_cost_eur"]
        .apply(cvar90)
        .rename("episode_cost_eur_cvar90")
        .reset_index()
    )
    overall = overall.merge(cvar, on="method", how="left")
    overall.to_csv(directory / "overall_method_summary.csv", index=False)

    learned = episodes.loc[episodes["method"].isin(["bc", "td3_bc", "cql", "iql"])]
    rank_rows = []
    for scenario, group in learned.groupby("scenario"):
        means = group.groupby("method", as_index=False).agg(
            hard=("hard_unserved_energy", "mean"),
            cost=("episode_cost_eur", "mean"),
        )
        means = means.sort_values(["hard", "cost"]).reset_index(drop=True)
        means["rank"] = np.arange(1, len(means) + 1)
        means.insert(0, "scenario", scenario)
        rank_rows.append(means)
    pd.concat(rank_rows, ignore_index=True).to_csv(
        directory / "learned_policy_ranking.csv", index=False
    )
    print(overall.to_string(index=False))


if __name__ == "__main__":
    main()

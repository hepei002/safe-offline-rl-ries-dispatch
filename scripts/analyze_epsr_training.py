from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def robust_window(values: pd.Series, fraction: float, *, tail: bool) -> np.ndarray:
    array = values.to_numpy(dtype=float)
    count = max(5, int(np.ceil(len(array) * fraction)))
    return array[-count:] if tail else array[:count]


def main() -> None:
    config = yaml.safe_load(
        (ROOT / "configs" / "epsr_rebuild_experiments.yaml").read_text(
            encoding="utf-8"
        )
    )
    output = ROOT / config["authoritative_results_dir"] / "training"
    rows: list[dict[str, object]] = []
    for path in sorted(output.glob("curve_*_seed*.csv")):
        curve = pd.read_csv(path)
        algorithm = str(curve["algorithm"].iloc[0])
        seed = int(curve["seed"].iloc[0])
        first_critic = robust_window(curve["critic_loss"], 0.2, tail=False)
        last_critic = robust_window(curve["critic_loss"], 0.2, tail=True)
        actor = curve.loc[curve["actor_loss"].abs() > 1e-12, "actor_loss"]
        if actor.empty:
            first_actor = last_actor = np.asarray([0.0])
        else:
            first_actor = robust_window(actor, 0.2, tail=False)
            last_actor = robust_window(actor, 0.2, tail=True)
        first_critic_median = float(np.median(first_critic))
        last_critic_median = float(np.median(last_critic))
        rows.append(
            {
                "algorithm": algorithm,
                "seed": seed,
                "logged_points": len(curve),
                "first_critic_median": first_critic_median,
                "last_critic_median": last_critic_median,
                "critic_reduction_fraction": (
                    (first_critic_median - last_critic_median)
                    / max(abs(first_critic_median), 1e-12)
                ),
                "last_critic_cv": float(
                    np.std(last_critic)
                    / max(abs(float(np.mean(last_critic))), 1e-12)
                ),
                "first_actor_median": float(np.median(first_actor)),
                "last_actor_median": float(np.median(last_actor)),
                "finite_curve": bool(
                    np.isfinite(curve[["actor_loss", "critic_loss"]].to_numpy()).all()
                ),
            }
        )
    diagnostics = pd.DataFrame(rows)
    diagnostics.to_csv(output / "convergence_diagnostics.csv", index=False)
    grouped = (
        diagnostics.groupby("algorithm", as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            first_critic_median_mean=("first_critic_median", "mean"),
            last_critic_median_mean=("last_critic_median", "mean"),
            critic_reduction_fraction_mean=("critic_reduction_fraction", "mean"),
            critic_reduction_fraction_std=("critic_reduction_fraction", "std"),
            last_critic_cv_mean=("last_critic_cv", "mean"),
            all_finite=("finite_curve", "all"),
        )
        .sort_values("algorithm")
    )
    training = pd.read_csv(output / "training_summary.csv")
    validation = (
        training.groupby("algorithm", as_index=False)
        .agg(
            validation_action_mse_mean=("validation_action_mse", "mean"),
            validation_action_mse_std=("validation_action_mse", "std"),
            training_time_s_mean=("training_time_s", "mean"),
            training_time_s_std=("training_time_s", "std"),
        )
        .sort_values("algorithm")
    )
    grouped = grouped.merge(validation, on="algorithm", how="left")
    grouped["diagnosis"] = np.where(
        grouped["all_finite"]
        & (grouped["critic_reduction_fraction_mean"] > 0.5),
        "finite and materially reduced",
        "finite but weak reduction / inspect",
    )
    grouped.to_csv(output / "convergence_by_algorithm.csv", index=False)
    print(grouped.to_string(index=False))


if __name__ == "__main__":
    main()

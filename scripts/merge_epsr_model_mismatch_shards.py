from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.experiments.result_integrity import assert_episode_grid
from src.experiments.model_mismatch import default_mismatch_specs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="+")
    args = parser.parse_args()
    config = yaml.safe_load(
        (ROOT / "configs" / "epsr_rebuild_experiments.yaml").read_text(
            encoding="utf-8"
        )
    )
    base = ROOT / config["authoritative_results_dir"]
    parts: list[pd.DataFrame] = []
    manifests: list[dict] = []
    for name in args.shards:
        directory = base / name
        parts.append(pd.read_parquet(directory / "episode_metrics.parquet"))
        manifests.append(
            json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        )
    if any(m.get("observation_contract") != "nominal_shared_v2" for m in manifests):
        raise ValueError("mismatch shards must use shared nominal observations")
    episodes = pd.concat(parts, ignore_index=True)
    keys = ["algorithm", "seed", "scenario", "start_utc", "mode", "mismatch"]
    if episodes.duplicated(keys).any():
        raise ValueError("duplicate model-mismatch episode keys across shards")
    expected = set(int(item) for item in config["training"]["seeds"])
    if set(episodes["seed"].astype(int)) != expected:
        raise ValueError("merged model-mismatch seeds are incomplete")
    algorithms = {m['selected_algorithm'] for m in manifests}
    if len(algorithms)!=1:
        raise ValueError('inconsistent selected policies')
    assert_episode_grid(episodes, {
        'algorithm': sorted(algorithms), 'seed': sorted(expected),
        'scenario': ['in_distribution','compound_stress'],
        'start_utc': [pd.Timestamp(x).isoformat() for x in config['evaluation']['seasonal_start_utc'][::3]],
        'mode': ['raw','full_backup','simplex_switch','support_aware'],
        'mismatch': [s.name for s in default_mismatch_specs()],
    })
    metrics = [
        "episode_cost_eur",
        "hard_unserved_energy",
        "unsafe_step_rate",
        "unsafe_episode",
        "nominal_final_unsafe_step_rate",
        "unmodeled_unsafe_step_rate",
        "minimum_voltage_pu",
        "voltage_violation_hours",
        "maximum_branch_loading_pu",
        "branch_overload_hours",
        "network_loss_mwh",
        "intervention_rate",
        "mean_projection_distance_l2",
        "mean_decision_time_ms",
    ]
    summary = episodes.groupby(
        ["algorithm", "mode", "scenario", "mismatch"], as_index=False
    ).agg(
        observations=("episode_cost_eur", "size"),
        seeds=("seed", "nunique"),
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
    )
    output = base / "model_mismatch"
    output.mkdir(parents=True, exist_ok=True)
    episodes.to_parquet(output / "episode_metrics.parquet", index=False)
    episodes.to_csv(output / "episode_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "source_shards": list(args.shards),
                "seeds": sorted(expected),
                "episode_rows": int(len(episodes)),
                "shard_manifests": manifests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

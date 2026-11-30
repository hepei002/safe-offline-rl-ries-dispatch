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

from scripts.evaluate_epsr_runtime_assurance import summarize
from src.ood.risk import evaluate_ood_scores
from src.experiments.result_integrity import assert_episode_grid


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "shards",
        nargs="+",
        help="Shard directory names below results/epsr_rebuild.",
    )
    args = parser.parse_args()
    config = yaml.safe_load(
        (ROOT / "configs" / "epsr_rebuild_experiments.yaml").read_text(
            encoding="utf-8"
        )
    )
    base = ROOT / config["authoritative_results_dir"]
    episode_parts: list[pd.DataFrame] = []
    step_parts: list[pd.DataFrame] = []
    manifests: list[dict] = []
    for name in args.shards:
        directory = base / name
        episode_parts.append(pd.read_parquet(directory / "episode_metrics.parquet"))
        step_parts.append(pd.read_parquet(directory / "step_metrics.parquet"))
        manifests.append(
            json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        )
    episodes = pd.concat(episode_parts, ignore_index=True)
    steps = pd.concat(step_parts, ignore_index=True)
    episode_keys = ["algorithm", "seed", "scenario", "start_utc", "mode"]
    step_keys = episode_keys + ["hour"]
    if episodes.duplicated(episode_keys).any():
        raise ValueError("duplicate episode keys across runtime-assurance shards")
    if steps.duplicated(step_keys).any():
        raise ValueError("duplicate step keys across runtime-assurance shards")
    expected_algorithms = set(config["evaluation"]["primary_safety_algorithms"])
    expected_seeds = set(int(item) for item in config["training"]["seeds"])
    if set(episodes["algorithm"]) != expected_algorithms:
        raise ValueError("merged algorithms do not match configured primary algorithms")
    for algorithm, group in episodes.groupby("algorithm"):
        if set(group["seed"].astype(int)) != expected_seeds:
            raise ValueError(f"merged seeds incomplete for {algorithm}")
    assert_episode_grid(episodes, {
        'algorithm': sorted(expected_algorithms),
        'seed': sorted(expected_seeds),
        'scenario': config['evaluation']['scenarios'],
        'start_utc': [pd.Timestamp(x).isoformat() for x in config['evaluation']['seasonal_start_utc']],
        'mode': [x for x in config['evaluation']['runtime_assurance_modes'] if x!='network_support_aware'],
    })
    if len(steps) != len(episodes)*int(config['evaluation']['episode_hours']):
        raise ValueError('hourly-step count is incomplete')

    output = base / "runtime_assurance"
    output.mkdir(parents=True, exist_ok=True)
    summary = summarize(episodes)
    risk_rows = []
    for algorithm, group in steps.loc[steps["mode"] == "raw"].groupby("algorithm"):
        metrics = evaluate_ood_scores(
            group["risk_score"].to_numpy(dtype=float),
            group["predicted_raw_hard_safety"].to_numpy(dtype=float),
        )
        risk_rows.append({"algorithm": algorithm, **metrics})
    episodes.to_parquet(output / "episode_metrics.parquet", index=False)
    episodes.to_csv(output / "episode_metrics.csv", index=False)
    steps.to_parquet(output / "step_metrics.parquet", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(risk_rows).to_csv(output / "risk_discrimination.csv", index=False)
    manifest = {
        "source_shards": list(args.shards),
        "algorithms": sorted(expected_algorithms),
        "seeds": sorted(expected_seeds),
        "scenarios": list(config["evaluation"]["scenarios"]),
        "modes": sorted(episodes["mode"].unique().tolist()),
        "episode_rows": int(len(episodes)),
        "step_rows": int(len(steps)),
        "shard_manifests": manifests,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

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
from src.experiments.result_integrity import assert_episode_grid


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
    episodes: list[pd.DataFrame] = []
    steps: list[pd.DataFrame] = []
    manifests: list[dict] = []
    for name in args.shards:
        directory = base / name
        episodes.append(pd.read_parquet(directory / "episode_metrics.parquet"))
        steps.append(pd.read_parquet(directory / "step_metrics.parquet"))
        manifests.append(
            json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        )
    episode_frame = pd.concat(episodes, ignore_index=True)
    step_frame = pd.concat(steps, ignore_index=True)
    episode_keys = ["algorithm", "seed", "scenario", "start_utc", "mode"]
    if episode_frame.duplicated(episode_keys).any():
        raise ValueError("duplicate network-validation episode keys across shards")
    expected = set(int(item) for item in config["training"]["seeds"])
    if set(episode_frame["seed"].astype(int)) != expected:
        raise ValueError("merged network-validation seeds are incomplete")
    assert_episode_grid(episode_frame, {
        'algorithm': [config['network_validation']['algorithm']],
        'seed': sorted(expected),
        'scenario': config['evaluation']['scenarios'],
        'start_utc': [pd.Timestamp(x).isoformat() for x in config['network_validation']['seasonal_start_utc']],
        'mode': config['network_validation']['modes'],
    })
    assert_episode_grid(step_frame, {
        'algorithm': [config['network_validation']['algorithm']],
        'seed': sorted(expected),
        'scenario': config['evaluation']['scenarios'],
        'start_utc': [pd.Timestamp(x).isoformat() for x in config['network_validation']['seasonal_start_utc']],
        'mode': config['network_validation']['modes'],
        'hour': list(range(int(config['evaluation']['episode_hours']))),
    })
    summary = summarize(episode_frame)
    output = base / "network_validation"
    output.mkdir(parents=True, exist_ok=True)
    episode_frame.to_parquet(output / "episode_metrics.parquet", index=False)
    episode_frame.to_csv(output / "episode_metrics.csv", index=False)
    step_frame.to_parquet(output / "step_metrics.parquet", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "source_shards": list(args.shards),
                "seeds": sorted(expected),
                "episode_rows": int(len(episode_frame)),
                "step_rows": int(len(step_frame)),
                "shard_manifests": manifests,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()

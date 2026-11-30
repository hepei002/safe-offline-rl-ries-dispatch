from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.offline_rl.baselines import (
    action_mse,
    load_transition_arrays,
    save_policy_bundle,
    train_offline_algorithm,
)


CONFIG_PATH = ROOT / "configs" / "epsr_rebuild_experiments.yaml"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def split_by_episode(
    frames: list[pd.DataFrame],
    validation_fraction: float,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    validation_parts: list[pd.DataFrame] = []
    rows: list[dict[str, object]] = []
    for frame in frames:
        quality = str(frame["quality"].iloc[0])
        episodes = np.asarray(sorted(frame["episode_id"].unique()), dtype=object)
        shuffled = episodes.copy()
        rng.shuffle(shuffled)
        n_validation = max(1, int(round(len(shuffled) * validation_fraction)))
        validation_ids = set(shuffled[:n_validation].tolist())
        is_validation = frame["episode_id"].isin(validation_ids)
        train_parts.append(frame.loc[~is_validation].copy())
        validation_parts.append(frame.loc[is_validation].copy())
        rows.append(
            {
                "quality": quality,
                "train_episodes": int((~is_validation).groupby(frame["episode_id"]).any().sum()),
                "validation_episodes": len(validation_ids),
                "train_transitions": int((~is_validation).sum()),
                "validation_transitions": int(is_validation.sum()),
            }
        )
    return (
        pd.concat(train_parts, ignore_index=True),
        pd.concat(validation_parts, ignore_index=True),
        pd.DataFrame(rows),
    )


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    output = ROOT / config["authoritative_results_dir"] / "training"
    models = output / "models"
    output.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    dataset_paths = [ROOT / item for item in config["dataset"]["training_paths"]]
    frames = [pd.read_parquet(path) for path in dataset_paths]
    train_frame, validation_frame, split_summary = split_by_episode(
        frames,
        float(config["dataset"]["validation_episode_fraction"]),
        int(config["dataset"]["split_seed"]),
    )
    split_summary.to_csv(output / "dataset_split_summary.csv", index=False)
    train_data = load_transition_arrays(train_frame)
    validation_data = load_transition_arrays(validation_frame)
    training_config = dict(config["training"])
    algorithms = list(training_config.pop("algorithms"))
    seeds = list(training_config.pop("seeds"))
    curve_stride = int(training_config.pop("curve_stride", 1))
    rows: list[dict[str, object]] = []

    for algorithm in algorithms:
        for seed in seeds:
            tic = time.perf_counter()
            result = train_offline_algorithm(
                algorithm,
                train_data,
                training_config,
                seed=int(seed),
            )
            elapsed = time.perf_counter() - tic
            train_mse = action_mse(result.policy, train_data)
            validation_mse = action_mse(result.policy, validation_data)
            model_path = models / f"{algorithm}_seed{int(seed):02d}.pt"
            metadata = {
                "training_steps": int(training_config["steps"]),
                "training_transitions": len(train_data.observations),
                "validation_transitions": len(validation_data.observations),
                "train_action_mse": train_mse,
                "validation_action_mse": validation_mse,
                "training_time_s": elapsed,
                "dataset_sha256": {
                    str(path.relative_to(ROOT)): sha256(path) for path in dataset_paths
                },
            }
            save_policy_bundle(
                model_path,
                result,
                obs_dim=train_data.observations.shape[1],
                action_dim=train_data.actions.shape[1],
                hidden_dim=int(training_config["hidden_dim"]),
                metadata=metadata,
            )
            curve = pd.DataFrame(result.learning_curve)
            curve.insert(0, "step", np.arange(1, len(curve) + 1))
            curve = curve.iloc[::curve_stride].copy()
            curve["algorithm"] = algorithm
            curve["seed"] = int(seed)
            curve.to_csv(output / f"curve_{algorithm}_seed{int(seed):02d}.csv", index=False)
            rows.append(
                {
                    "algorithm": algorithm,
                    "seed": int(seed),
                    "training_steps": int(training_config["steps"]),
                    "training_time_s": elapsed,
                    "train_action_mse": train_mse,
                    "validation_action_mse": validation_mse,
                    "final_actor_loss": result.learning_curve["actor_loss"][-1],
                    "final_critic_loss": result.learning_curve["critic_loss"][-1],
                    "model_path": str(model_path.relative_to(ROOT)),
                    "model_sha256": sha256(model_path),
                }
            )
            print(
                f"{algorithm} seed={seed} time={elapsed:.2f}s "
                f"train_mse={train_mse:.5f} val_mse={validation_mse:.5f}",
                flush=True,
            )

    summary = pd.DataFrame(rows)
    summary.to_csv(output / "training_summary.csv", index=False)
    manifest = {
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "config_sha256": sha256(CONFIG_PATH),
        "dataset_files": {
            str(path.relative_to(ROOT)): sha256(path) for path in dataset_paths
        },
        "models": rows,
    }
    (output / "training_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(summary.groupby("algorithm")[["training_time_s", "validation_action_mse"]].agg(["mean", "std"]))


if __name__ == "__main__":
    main()


from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.backup_controller import OneStepModelBackupController


def main() -> None:
    frame, system = load_dispatch_inputs()
    cost = yaml.safe_load(
        (ROOT / "configs" / "behavior_policies.yaml").read_text(encoding="utf-8")
    )
    start = pd.Timestamp("2019-01-08T00:00:00Z")
    episode = frame.loc[start : start + pd.Timedelta(hours=23)].copy()
    env = IntegratedEnergyEnv(
        episode, system, cost, episode_hours=len(episode), start_index=0
    )
    observation, _ = env.reset(seed=0)
    controller = OneStepModelBackupController()
    times: list[float] = []
    hard: list[float] = []
    distances: list[float] = []
    done = False
    while not done:
        decision = controller.action(env)
        times.append(decision.solve_time_ms)
        hard.append(decision.hard_safety_cost)
        distances.append(float(np.linalg.norm(decision.action)))
        observation, _, done, truncated, info = env.step(decision.action)
        if truncated:
            break
    print(
        json.dumps(
            {
                "hours": len(times),
                "mean_solve_time_ms": float(np.mean(times)),
                "p95_solve_time_ms": float(np.quantile(times, 0.95)),
                "hard_safety_total": float(np.sum(hard)),
                "mean_action_norm": float(np.mean(distances)),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

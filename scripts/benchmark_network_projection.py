from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.network.ieee33 import IEEE33Network
from src.offline_rl.baselines import load_policy_bundle
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.fixed_projection import FixedProjectionConfig, FixedSafetyProjectionLayer
from src.safety.network_projection import NetworkAwareProjectionLayer, NetworkProjectionConfig


def main() -> None:
    experiment = yaml.safe_load(
        (ROOT / "configs" / "epsr_rebuild_experiments.yaml").read_text(encoding="utf-8")
    )
    network_payload = yaml.safe_load(
        (ROOT / "configs" / "ieee33_network.yaml").read_text(encoding="utf-8")
    )["network"]
    frame, system_config = load_dispatch_inputs()
    cost_config = yaml.safe_load(
        (ROOT / "configs" / "behavior_policies.yaml").read_text(encoding="utf-8")
    )
    start = pd.Timestamp(experiment["evaluation"]["seasonal_start_utc"][0])
    episode = frame.loc[start : start + pd.Timedelta(hours=23)].copy()
    policy, _ = load_policy_bundle(
        ROOT
        / experiment["authoritative_results_dir"]
        / "training"
        / "models"
        / "cql_seed00.pt"
    )
    network = IEEE33Network(
        base_voltage_kv=float(network_payload["base_voltage_kv"]),
        base_power_mva=float(network_payload["base_power_mva"]),
        voltage_min_pu=float(network_payload["voltage_min_pu"]),
        voltage_max_pu=float(network_payload["voltage_max_pu"]),
        branch_current_limit_pu=float(network_payload["branch_current_limit_pu"]),
        tolerance=float(network_payload["tolerance"]),
        max_iterations=int(network_payload["max_iterations"]),
    )
    fixed = FixedSafetyProjectionLayer(
        FixedProjectionConfig(prefer_fast_fallback=True, use_mpc_fallback=False)
    )
    layer = NetworkAwareProjectionLayer(
        network,
        fixed,
        device_buses=network_payload["device_buses"],
        load_power_factor=float(network_payload["load_power_factor"]),
        heat_pump_power_factor=float(network_payload["heat_pump_power_factor"]),
        config=NetworkProjectionConfig(use_solver=False),
    )
    env = IntegratedEnergyEnv(
        episode,
        system_config,
        cost_config,
        episode_hours=len(episode),
        start_index=0,
    )
    observation, _ = env.reset(seed=0)
    rows: list[dict[str, float | str | bool]] = []
    done = False
    while not done:
        raw_action = policy.predict(observation)
        tic = time.perf_counter()
        result = layer.project(env, raw_action)
        elapsed_ms = (time.perf_counter() - tic) * 1000.0
        observation, _, done, truncated, info = env.step(result.action)
        rows.append(
            {
                "status": result.status,
                "raw_hard_safety": result.raw_hard_safety_cost,
                "projected_hard_safety": float(info["hard_safety_cost"]),
                "raw_min_voltage_pu": result.raw_min_voltage_pu,
                "projected_min_voltage_pu": result.projected_min_voltage_pu,
                "raw_network_feasible": result.raw_network_feasible,
                "projected_network_feasible": result.projected_network_feasible,
                "projection_distance_l2": result.projection_distance_l2,
                "solve_time_ms": elapsed_ms,
            }
        )
        if truncated:
            break
    steps = pd.DataFrame(rows)
    summary = {
        "hours": int(len(steps)),
        "raw_hard_safety_total": float(steps["raw_hard_safety"].sum()),
        "projected_hard_safety_total": float(steps["projected_hard_safety"].sum()),
        "raw_min_voltage_pu": float(steps["raw_min_voltage_pu"].min()),
        "projected_min_voltage_pu": float(steps["projected_min_voltage_pu"].min()),
        "raw_voltage_violation_hours": int(
            (steps["raw_min_voltage_pu"] < network.voltage_min_pu - 1e-9).sum()
        ),
        "projected_voltage_violation_hours": int(
            (steps["projected_min_voltage_pu"] < network.voltage_min_pu - 1e-9).sum()
        ),
        "projected_network_feasible_hours": int(
            steps["projected_network_feasible"].sum()
        ),
        "mean_projection_distance_l2": float(steps["projection_distance_l2"].mean()),
        "mean_solve_time_ms": float(steps["solve_time_ms"].mean()),
        "total_runtime_s": float(steps["solve_time_ms"].sum() / 1000.0),
    }
    output = ROOT / experiment["authoritative_results_dir"] / "network_projection_benchmark"
    output.mkdir(parents=True, exist_ok=True)
    steps.to_csv(output / "steps.csv", index=False)
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

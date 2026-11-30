from __future__ import annotations

import argparse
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

from scripts.evaluate_epsr_runtime_assurance import (
    load_or_fit_risk_estimator,
    make_network,
    state_action_frame,
)
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.experiments.model_mismatch import (
    default_mismatch_specs,
    make_deployment_model,
    nominal_controller_observation,
)
from src.network.ieee33 import dispatch_to_bus_power
from src.offline_rl.baselines import load_policy_bundle
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.backup_controller import OneStepModelBackupController
from src.safety.fixed_projection import FixedProjectionConfig, FixedSafetyProjectionLayer
from src.safety.network_projection import NetworkAwareProjectionLayer, NetworkProjectionConfig
from src.safety.runtime_assurance import RuntimeAssuranceConfig, RuntimeAssuranceController
from src.shift.protocols import apply_shift_protocol, load_shift_protocol, scenario_by_name


CONFIG_PATH = ROOT / "configs" / "epsr_rebuild_experiments.yaml"
NETWORK_CONFIG_PATH = ROOT / "configs" / "ieee33_network.yaml"
SHIFT_CONFIG_PATH = ROOT / "configs" / "shift_protocol.yaml"


def select_primary_algorithm(raw_summary_path: Path, candidates: list[str]) -> str:
    summary = pd.read_csv(raw_summary_path)
    subset = summary.loc[
        summary["method"].isin(candidates)
        & (summary["scenario"] == "in_distribution")
    ].copy()
    if subset.empty:
        raise RuntimeError("raw-policy summary is missing primary algorithm candidates")
    subset["selection_score"] = (
        subset["hard_unserved_energy_mean"] * 1_000_000.0
        + subset["episode_cost_eur_mean"]
    )
    return str(subset.sort_values("selection_score").iloc[0]["method"])


def run_mismatch_episode(
    policy,
    nominal_frame: pd.DataFrame,
    nominal_system: dict,
    cost_config: dict,
    spec,
    estimator,
    controller,
    network,
    network_config: dict,
    *,
    algorithm: str,
    seed: int,
    scenario: str,
    start_utc: str,
    mode: str,
) -> dict[str, object]:
    actual_frame, actual_system = make_deployment_model(
        nominal_frame,
        nominal_system,
        spec,
        seed=seed,
    )
    actual_env = IntegratedEnergyEnv(
        actual_frame,
        actual_system,
        cost_config,
        episode_hours=len(actual_frame),
        start_index=0,
    )
    safety_env = IntegratedEnergyEnv(
        nominal_frame,
        nominal_system,
        cost_config,
        episode_hours=len(nominal_frame),
        start_index=0,
    )
    actual_env.reset(seed=seed)
    safety_env.reset(seed=seed)
    rng = np.random.default_rng(seed + 104729)
    rows: list[dict[str, float]] = []
    terminated = False
    while not terminated:
        observation = nominal_controller_observation(
            safety_env,
            actual_env,
            sensor_noise_relative_std=float(spec.sensor_noise_relative_std),
            rng=rng,
        )
        tic = time.perf_counter()
        raw = policy.predict(observation)
        risk = estimator.score_pre_action_array(observation, raw)
        decision = controller.decide(
            safety_env,
            raw,
            mode=mode,
            risk_score=risk,
        )
        decision_ms = (time.perf_counter() - tic) * 1000.0
        _, reward, terminated, truncated, info = actual_env.step(decision.action)
        rows.append(
            {
                "cost": -float(reward),
                "hard": float(info["hard_safety_cost"]),
                "nominal_raw_hard": decision.raw_hard_safety_cost,
                "nominal_final_hard": decision.corrected_hard_safety_cost,
                "soft": float(info["soft_operation_cost"]),
                "risk": risk,
                "intervened": float(decision.intervened),
                "distance": decision.projection_distance_l2,
                "decision_ms": decision_ms,
            }
        )
        if truncated:
            break
    steps = pd.DataFrame(rows)
    return {
        "algorithm": algorithm,
        "seed": seed,
        "scenario": scenario,
        "start_utc": start_utc,
        "mode": mode,
        "mismatch": spec.name,
        "episode_cost_eur": float(steps["cost"].sum()),
        "hard_unserved_energy": float(steps["hard"].sum()),
        "unsafe_step_rate": float((steps["hard"] > 1e-6).mean()),
        "unsafe_episode": float((steps["hard"] > 1e-6).any()),
        "nominal_final_unsafe_step_rate": float((steps["nominal_final_hard"] > 1e-6).mean()),
        "unmodeled_unsafe_step_rate": float(
            ((steps["hard"] > 1e-6) & (steps["nominal_final_hard"] <= 1e-6)).mean()
        ),
        "minimum_voltage_pu": np.nan,
        "voltage_violation_hours": np.nan,
        "maximum_branch_loading_pu": np.nan,
        "branch_overload_hours": np.nan,
        "network_loss_mwh": np.nan,
        "intervention_rate": float(steps["intervened"].mean()),
        "mean_projection_distance_l2": float(steps["distance"].mean()),
        "mean_decision_time_ms": float(steps["decision_ms"].mean()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="")
    parser.add_argument("--output-suffix", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    output_root = ROOT / config["authoritative_results_dir"]
    algorithm = select_primary_algorithm(
        output_root / "raw_policy_evaluation" / "summary_with_ci.csv",
        list(config["evaluation"]["primary_safety_algorithms"]),
    )
    protocol = load_shift_protocol(SHIFT_CONFIG_PATH)
    network_payload = yaml.safe_load(NETWORK_CONFIG_PATH.read_text(encoding="utf-8"))
    network, network_config = make_network(network_payload)
    frame, system_config = load_dispatch_inputs()
    cost_config = yaml.safe_load((ROOT / "configs" / "behavior_policies.yaml").read_text(encoding="utf-8"))
    reference = pd.read_parquet(ROOT / "data" / "processed" / "offline" / "expert.parquet")
    estimator = load_or_fit_risk_estimator(
        reference,
        protocol,
        output_root / "risk_estimator.pt",
    )
    low, high = estimator.pre_action_thresholds()
    fixed = FixedSafetyProjectionLayer(
        FixedProjectionConfig(prefer_fast_fallback=True, use_mpc_fallback=False)
    )
    network_layer = NetworkAwareProjectionLayer(
        network,
        fixed,
        device_buses=network_config["device_buses"],
        load_power_factor=float(network_config["load_power_factor"]),
        heat_pump_power_factor=float(network_config["heat_pump_power_factor"]),
        config=NetworkProjectionConfig(use_solver=False),
    )
    controller = RuntimeAssuranceController(
        fixed,
        RuntimeAssuranceConfig(low_risk_threshold=low, high_risk_threshold=high),
        network_layer=network_layer,
        backup_controller=OneStepModelBackupController(),
    )
    model_dir = output_root / "training" / "models"
    starts_all = [pd.Timestamp(item) for item in config["evaluation"]["seasonal_start_utc"]]
    starts = starts_all[::3]
    scenarios = ["in_distribution", "compound_stress"]
    modes = ["raw", "full_backup", "simplex_switch", "support_aware"]
    specs = default_mismatch_specs()
    rows: list[dict[str, object]] = []
    hours = int(config["evaluation"]["episode_hours"])
    seeds = (
        [int(item) for item in args.seeds.split(",") if item.strip()]
        if args.seeds
        else list(config["training"]["seeds"])
    )
    for seed in seeds:
        policy, _ = load_policy_bundle(model_dir / f"{algorithm}_seed{int(seed):02d}.pt")
        for scenario_name in scenarios:
            scenario = scenario_by_name(protocol, scenario_name)
            for start in starts:
                base = frame.loc[start : start + pd.Timedelta(hours=hours - 1)].copy()
                nominal, _ = apply_shift_protocol(base, scenario)
                for spec in specs:
                    for mode in modes:
                        rows.append(
                            run_mismatch_episode(
                                policy,
                                nominal,
                                system_config,
                                cost_config,
                                spec,
                                estimator,
                                controller,
                                network,
                                network_config,
                                algorithm=algorithm,
                                seed=int(seed),
                                scenario=scenario_name,
                                start_utc=start.isoformat(),
                                mode=mode,
                            )
                        )
        print(f"model mismatch evaluated {algorithm} seed={seed}", flush=True)

    episodes = pd.DataFrame(rows)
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
    summary = episodes.groupby(["algorithm", "mode", "scenario", "mismatch"], as_index=False).agg(
        observations=("episode_cost_eur", "size"),
        seeds=("seed", "nunique"),
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
    )
    output = output_root / ("model_mismatch" + str(args.output_suffix))
    output.mkdir(parents=True, exist_ok=True)
    episodes.to_parquet(output / "episode_metrics.parquet", index=False)
    episodes.to_csv(output / "episode_metrics.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    (output / "manifest.json").write_text(
        json.dumps(
            {
                "selected_algorithm": algorithm,
                "observation_contract": "nominal_shared_v2",
                "controller_information": (
                    "Policy, support estimator and physical layer share nominal "
                    "forecasts and device parameters, plus time and measured SOC. "
                    "Hidden deployment exogenous values and parameters are not exposed."
                ),
                "network_metrics": "not evaluated; separate focused feeder audit",
                "selection_rule": "minimum in-distribution hard-unserved energy, then operating cost",
                "mismatch_specs": [spec.__dict__ for spec in specs],
                "modes": modes,
                "scenarios": scenarios,
                "episode_starts": [item.isoformat() for item in starts],
                "seeds": seeds,
                "network_mode_note": (
                    "Network-aware correction is evaluated separately on the feeder; "
                    "this experiment isolates aggregate safety-model mismatch."
                ),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary[["mode", "scenario", "mismatch", "hard_unserved_energy_mean", "voltage_violation_hours_mean", "episode_cost_eur_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()


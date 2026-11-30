from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.evaluate_epsr_runtime_assurance import (
    CONFIG_PATH,
    NETWORK_CONFIG_PATH,
    SHIFT_CONFIG_PATH,
    load_or_fit_risk_estimator,
    make_network,
    run_episode,
    summarize,
)
from src.offline_rl.baselines import load_policy_bundle
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.backup_controller import OneStepModelBackupController
from src.safety.fixed_projection import FixedProjectionConfig, FixedSafetyProjectionLayer
from src.safety.network_projection import NetworkAwareProjectionLayer, NetworkProjectionConfig
from src.safety.runtime_assurance import RuntimeAssuranceConfig, RuntimeAssuranceController
from src.shift.protocols import apply_shift_protocol, load_shift_protocol, scenario_by_name


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="")
    parser.add_argument("--output-suffix", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    protocol = load_shift_protocol(SHIFT_CONFIG_PATH)
    network_payload = yaml.safe_load(NETWORK_CONFIG_PATH.read_text(encoding="utf-8"))
    network, network_config = make_network(network_payload)
    frame, system_config = load_dispatch_inputs()
    cost_config = yaml.safe_load(
        (ROOT / "configs" / "behavior_policies.yaml").read_text(encoding="utf-8")
    )
    reference = pd.read_parquet(
        ROOT / "data" / "processed" / "offline" / "expert.parquet"
    )
    estimator = load_or_fit_risk_estimator(
        reference,
        protocol,
        ROOT / config["authoritative_results_dir"] / "risk_estimator.pt",
    )
    reference_risk = estimator.score_pre_action(reference)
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
        RuntimeAssuranceConfig(
            low_risk_threshold=low,
            high_risk_threshold=high,
            fixed_alpha=0.5,
        ),
        network_layer=network_layer,
        backup_controller=OneStepModelBackupController(),
    )

    validation = config["network_validation"]
    algorithm = str(validation["algorithm"])
    starts = [pd.Timestamp(item) for item in validation["seasonal_start_utc"]]
    modes = list(validation["modes"])
    scenarios = list(config["evaluation"]["scenarios"])
    seeds = (
        [int(item) for item in args.seeds.split(",") if item.strip()]
        if args.seeds
        else list(config["training"]["seeds"])
    )
    episode_hours = int(config["evaluation"]["episode_hours"])
    model_dir = ROOT / config["authoritative_results_dir"] / "training" / "models"
    output = (
        ROOT
        / config["authoritative_results_dir"]
        / ("network_validation" + str(args.output_suffix))
    )
    output.mkdir(parents=True, exist_ok=True)

    episode_rows: list[dict[str, object]] = []
    step_parts: list[pd.DataFrame] = []
    for seed in seeds:
        policy, _ = load_policy_bundle(model_dir / f"{algorithm}_seed{int(seed):02d}.pt")
        behavior, _ = load_policy_bundle(model_dir / f"bc_seed{int(seed):02d}.pt")
        for scenario_name in scenarios:
            scenario = scenario_by_name(protocol, scenario_name)
            for start in starts:
                base = frame.loc[
                    start : start + pd.Timedelta(hours=episode_hours - 1)
                ].copy()
                shifted, _ = apply_shift_protocol(base, scenario)
                for mode in modes:
                    episode, steps = run_episode(
                        policy,
                        behavior,
                        shifted,
                        system_config,
                        cost_config,
                        estimator,
                        controller,
                        network,
                        network_config,
                        reference_risk,
                        algorithm=algorithm,
                        seed=int(seed),
                        scenario=scenario_name,
                        start_utc=start.isoformat(),
                        mode=mode,
                    )
                    episode_rows.append(episode)
                    step_parts.append(steps)
        print(f"network validation evaluated {algorithm} seed={seed}", flush=True)

    episodes = pd.DataFrame(episode_rows)
    steps = pd.concat(step_parts, ignore_index=True)
    summary = summarize(episodes)
    episodes.to_parquet(output / "episode_metrics.parquet", index=False)
    episodes.to_csv(output / "episode_metrics.csv", index=False)
    steps.to_parquet(output / "step_metrics.parquet", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    manifest = {
        "algorithm": algorithm,
        "seeds": seeds,
        "scenarios": scenarios,
        "episode_starts": [item.isoformat() for item in starts],
        "modes": modes,
        "episode_hours": episode_hours,
        "risk_thresholds": {"low": low, "high": high},
        "network_config": str(NETWORK_CONFIG_PATH.relative_to(ROOT)),
        "scope_note": (
            "Focused network validation uses four seasonal starts; the broader "
            "runtime-assurance experiment uses all twelve monthly starts."
        ),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    print(
        summary[
            [
                "algorithm",
                "mode",
                "scenario",
                "hard_unserved_energy_mean",
                "minimum_voltage_pu_mean",
                "voltage_violation_hours_mean",
                "intervention_rate_mean",
                "mean_decision_time_ms_mean",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd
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
)
from src.offline_rl.baselines import load_policy_bundle
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.backup_controller import OneStepModelBackupController
from src.safety.fixed_projection import FixedProjectionConfig, FixedSafetyProjectionLayer
from src.safety.network_projection import NetworkAwareProjectionLayer, NetworkProjectionConfig
from src.safety.runtime_assurance import RuntimeAssuranceConfig, RuntimeAssuranceController
from src.shift.protocols import load_shift_protocol


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    protocol = load_shift_protocol(SHIFT_CONFIG_PATH)
    network_payload = yaml.safe_load(NETWORK_CONFIG_PATH.read_text(encoding="utf-8"))
    network, network_config = make_network(network_payload)
    frame, system = load_dispatch_inputs()
    cost = yaml.safe_load(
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
        RuntimeAssuranceConfig(low, high, fixed_alpha=0.5),
        network_layer=network_layer,
        backup_controller=OneStepModelBackupController(),
    )
    model_dir = ROOT / config["authoritative_results_dir"] / "training" / "models"
    policy, _ = load_policy_bundle(model_dir / "td3_bc_seed00.pt")
    behavior, _ = load_policy_bundle(model_dir / "bc_seed00.pt")
    start = pd.Timestamp(config["evaluation"]["seasonal_start_utc"][0])
    episode_frame = frame.loc[start : start + pd.Timedelta(hours=23)].copy()
    rows = []
    for mode in config["evaluation"]["runtime_assurance_modes"]:
        if mode == "network_support_aware":
            continue
        episode, _ = run_episode(
            policy,
            behavior,
            episode_frame,
            system,
            cost,
            estimator,
            controller,
            network,
            network_config,
            reference_risk,
            algorithm="td3_bc",
            seed=0,
            scenario="in_distribution",
            start_utc=start.isoformat(),
            mode=mode,
        )
        rows.append(episode)
    print(
        pd.DataFrame(rows)[
            [
                "mode",
                "episode_cost_eur",
                "hard_unserved_energy",
                "intervention_rate",
                "mean_projection_distance_l2",
                "mean_risk_score",
            ]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()

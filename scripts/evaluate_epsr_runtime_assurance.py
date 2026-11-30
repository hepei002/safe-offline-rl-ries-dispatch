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

from src.envs.integrated_energy_env import ACTION_NAMES, OBSERVATION_NAMES, IntegratedEnergyEnv
from src.network.ieee33 import IEEE33Network, dispatch_to_bus_power
from src.offline_rl.baselines import load_policy_bundle
from src.ood.ensemble import DynamicsEnsembleRiskEstimator
from src.ood.risk import evaluate_ood_scores
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.backup_controller import OneStepModelBackupController
from src.safety.fixed_projection import FixedProjectionConfig, FixedSafetyProjectionLayer
from src.safety.network_projection import NetworkAwareProjectionLayer, NetworkProjectionConfig
from src.safety.runtime_assurance import (
    RuntimeAssuranceConfig,
    RuntimeAssuranceController,
)
from src.shift.protocols import apply_shift_protocol, load_shift_protocol, scenario_by_name


CONFIG_PATH = ROOT / "configs" / "epsr_rebuild_experiments.yaml"
NETWORK_CONFIG_PATH = ROOT / "configs" / "ieee33_network.yaml"
SHIFT_CONFIG_PATH = ROOT / "configs" / "shift_protocol.yaml"


def state_action_frame(observation: np.ndarray, action: np.ndarray) -> pd.DataFrame:
    payload = {
        f"obs_{name}": float(value)
        for name, value in zip(OBSERVATION_NAMES, observation)
    }
    payload.update(
        {
            f"action_{name}": float(value)
            for name, value in zip(ACTION_NAMES, action)
        }
    )
    return pd.DataFrame([payload])


def make_network(payload: dict) -> tuple[IEEE33Network, dict]:
    cfg = dict(payload["network"])
    return (
        IEEE33Network(
            base_voltage_kv=float(cfg["base_voltage_kv"]),
            base_power_mva=float(cfg["base_power_mva"]),
            voltage_min_pu=float(cfg["voltage_min_pu"]),
            voltage_max_pu=float(cfg["voltage_max_pu"]),
            branch_current_limit_pu=float(cfg["branch_current_limit_pu"]),
            tolerance=float(cfg["tolerance"]),
            max_iterations=int(cfg["max_iterations"]),
        ),
        cfg,
    )


def fit_risk_estimator(reference: pd.DataFrame, protocol) -> DynamicsEnsembleRiskEstimator:
    safe = reference.loc[reference["hard_safety_cost"] <= 1e-6].copy()
    cfg = protocol.ood
    return DynamicsEnsembleRiskEstimator(
        n_models=int(cfg.get("n_models", 5)),
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        epochs=int(cfg.get("epochs", 45)),
        learning_rate=float(cfg.get("learning_rate", 1e-3)),
        batch_size=int(cfg.get("batch_size", 256)),
        seed=int(cfg.get("seed", 29)),
    ).fit(safe)


def load_or_fit_risk_estimator(
    reference: pd.DataFrame,
    protocol,
    cache_path: Path,
) -> DynamicsEnsembleRiskEstimator:
    if cache_path.exists():
        try:
            return torch.load(cache_path, map_location="cpu", weights_only=False)
        except TypeError:
            # PyTorch before 2.0 does not expose the weights_only argument.
            return torch.load(cache_path, map_location="cpu")
    estimator = fit_risk_estimator(reference, protocol)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(estimator, cache_path)
    return estimator


def run_episode(
    policy,
    behavior_policy,
    frame: pd.DataFrame,
    system_config: dict,
    cost_config: dict,
    estimator: DynamicsEnsembleRiskEstimator,
    controller: RuntimeAssuranceController,
    network: IEEE33Network,
    network_config: dict,
    reference_risk: np.ndarray,
    *,
    algorithm: str,
    seed: int,
    scenario: str,
    start_utc: str,
    mode: str,
    random_scores: np.ndarray | None = None,
    audit_network: bool = True,
) -> tuple[dict[str, object], pd.DataFrame]:
    env = IntegratedEnergyEnv(
        frame,
        system_config,
        cost_config,
        episode_hours=len(frame),
        start_index=0,
    )
    observation, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed + sum(ord(char) for char in scenario + mode))
    records: list[dict[str, object]] = []
    terminated = False
    hour = 0
    while not terminated:
        tic = time.perf_counter()
        raw_action = policy.predict(observation)
        behavior_action = behavior_policy.predict(observation)
        risk = estimator.score_pre_action_array(observation, raw_action)
        random_score = (
            float(random_scores[hour])
            if random_scores is not None
            else float(rng.choice(reference_risk))
        )
        decision = controller.decide(
            env,
            raw_action,
            mode=mode,
            risk_score=risk,
            behavior_action=behavior_action,
            random_score=random_score,
        )
        decision_time_ms = (time.perf_counter() - tic) * 1000.0
        next_observation, reward, terminated, truncated, info = env.step(decision.action)
        if audit_network:
            dispatch = info["dispatch"]
            p, q = dispatch_to_bus_power(
                dispatch,
                device_buses=network_config["device_buses"],
                load_power_factor=float(network_config["load_power_factor"]),
                heat_pump_power_factor=float(
                    network_config["heat_pump_power_factor"]
                ),
            )
            flow = network.solve(p, q)
            min_voltage = flow.min_voltage_pu
            max_loading = flow.max_branch_loading_pu
            network_loss = flow.active_loss_mw
            network_feasible = flow.feasible
        else:
            min_voltage = np.nan
            max_loading = np.nan
            network_loss = np.nan
            network_feasible = np.nan
        records.append(
            {
                "algorithm": algorithm,
                "seed": seed,
                "scenario": scenario,
                "start_utc": start_utc,
                "mode": mode,
                "hour": hour,
                "risk_score": risk,
                "risk_weight": decision.risk_weight,
                "intervened": decision.intervened,
                "projection_distance_l2": decision.projection_distance_l2,
                "predicted_raw_hard_safety": decision.raw_hard_safety_cost,
                "predicted_corrected_hard_safety": decision.corrected_hard_safety_cost,
                "realized_hard_safety": float(info["hard_safety_cost"]),
                "realized_soft_operation": float(info["soft_operation_cost"]),
                "step_cost_eur": -float(reward),
                "min_voltage_pu": min_voltage,
                "max_branch_loading_pu": max_loading,
                "network_loss_mw": network_loss,
                "network_feasible": network_feasible,
                "decision_time_ms": decision_time_ms,
            }
        )
        observation = next_observation
        hour += 1
        if truncated:
            break
    steps = pd.DataFrame(records)
    episode = {
        "algorithm": algorithm,
        "seed": seed,
        "scenario": scenario,
        "start_utc": start_utc,
        "mode": mode,
        "episode_cost_eur": float(steps["step_cost_eur"].sum()),
        "hard_unserved_energy": float(steps["realized_hard_safety"].sum()),
        "soft_operation_energy": float(steps["realized_soft_operation"].sum()),
        "unsafe_step_rate": float((steps["realized_hard_safety"] > 1e-6).mean()),
        "unsafe_episode": float((steps["realized_hard_safety"] > 1e-6).any()),
        "minimum_voltage_pu": (
            float(steps["min_voltage_pu"].min()) if audit_network else np.nan
        ),
        "voltage_violation_hours": (
            int(
                (
                    steps["min_voltage_pu"]
                    < network.voltage_min_pu - 1e-9
                ).sum()
            )
            if audit_network
            else np.nan
        ),
        "maximum_branch_loading_pu": (
            float(steps["max_branch_loading_pu"].max())
            if audit_network
            else np.nan
        ),
        "branch_overload_hours": (
            int((steps["max_branch_loading_pu"] > 1.0 + 1e-9).sum())
            if audit_network
            else np.nan
        ),
        "network_loss_mwh": (
            float(steps["network_loss_mw"].sum()) if audit_network else np.nan
        ),
        "intervention_rate": float(steps["intervened"].mean()),
        "mean_projection_distance_l2": float(steps["projection_distance_l2"].mean()),
        "mean_decision_time_ms": float(steps["decision_time_ms"].mean()),
        "mean_risk_score": float(steps["risk_score"].mean()),
    }
    return episode, steps


def summarize(episodes: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "episode_cost_eur",
        "hard_unserved_energy",
        "unsafe_step_rate",
        "unsafe_episode",
        "minimum_voltage_pu",
        "voltage_violation_hours",
        "maximum_branch_loading_pu",
        "branch_overload_hours",
        "network_loss_mwh",
        "intervention_rate",
        "mean_projection_distance_l2",
        "mean_decision_time_ms",
    ]
    grouped = episodes.groupby(["algorithm", "mode", "scenario"], as_index=False)
    return grouped.agg(
        observations=("episode_cost_eur", "size"),
        seeds=("seed", "nunique"),
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--algorithms",
        default="",
        help="Comma-separated subset; defaults to primary_safety_algorithms.",
    )
    parser.add_argument(
        "--seeds",
        default="",
        help="Comma-separated seed subset; defaults to all configured seeds.",
    )
    parser.add_argument(
        "--output-suffix",
        default="",
        help="Suffix for an independently mergeable result shard.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.set_num_threads(1)
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    protocol = load_shift_protocol(SHIFT_CONFIG_PATH)
    network_payload = yaml.safe_load(NETWORK_CONFIG_PATH.read_text(encoding="utf-8"))
    network, network_config = make_network(network_payload)
    frame, system_config = load_dispatch_inputs()
    cost_config = yaml.safe_load((ROOT / "configs" / "behavior_policies.yaml").read_text(encoding="utf-8"))
    reference = pd.read_parquet(ROOT / "data" / "processed" / "offline" / "expert.parquet")
    estimator = load_or_fit_risk_estimator(
        reference,
        protocol,
        ROOT / config["authoritative_results_dir"] / "risk_estimator.pt",
    )
    reference_risk = estimator.score_pre_action(reference)
    low, high = estimator.pre_action_thresholds()
    fixed = FixedSafetyProjectionLayer(
        FixedProjectionConfig(
            prefer_fast_fallback=True,
            use_mpc_fallback=False,
        )
    )
    network_layer = NetworkAwareProjectionLayer(
        network,
        fixed,
        device_buses=network_config["device_buses"],
        load_power_factor=float(network_config["load_power_factor"]),
        heat_pump_power_factor=float(network_config["heat_pump_power_factor"]),
        config=NetworkProjectionConfig(use_solver=False),
    )
    backup_controller = OneStepModelBackupController()
    controller = RuntimeAssuranceController(
        fixed,
        RuntimeAssuranceConfig(
            low_risk_threshold=low,
            high_risk_threshold=high,
            fixed_alpha=0.5,
        ),
        network_layer=network_layer,
        backup_controller=backup_controller,
    )

    output_name = "runtime_assurance" + str(args.output_suffix)
    output = ROOT / config["authoritative_results_dir"] / output_name
    output.mkdir(parents=True, exist_ok=True)
    model_dir = ROOT / config["authoritative_results_dir"] / "training" / "models"
    starts = [pd.Timestamp(item) for item in config["evaluation"]["seasonal_start_utc"]]
    scenarios = list(config["evaluation"]["scenarios"])
    modes = [
        mode
        for mode in config["evaluation"]["runtime_assurance_modes"]
        if mode != "network_support_aware"
    ]
    # The random comparator uses the same score/weight multiset as the paired
    # support-aware trajectory, but assigns it to randomly permuted hours.
    # Run support-aware first so this matched allocation is available.
    ordered_modes = [mode for mode in modes if mode != "random_matched_budget"]
    support_index = ordered_modes.index("support_aware")
    ordered_modes.insert(support_index + 1, "random_matched_budget")
    episode_hours = int(config["evaluation"]["episode_hours"])
    episode_rows: list[dict[str, object]] = []
    step_parts: list[pd.DataFrame] = []

    algorithms = (
        [item.strip() for item in args.algorithms.split(",") if item.strip()]
        if args.algorithms
        else list(config["evaluation"]["primary_safety_algorithms"])
    )
    seeds = (
        [int(item) for item in args.seeds.split(",") if item.strip()]
        if args.seeds
        else list(config["training"]["seeds"])
    )

    for algorithm in algorithms:
        for seed in seeds:
            policy, _ = load_policy_bundle(model_dir / f"{algorithm}_seed{int(seed):02d}.pt")
            behavior, _ = load_policy_bundle(model_dir / f"bc_seed{int(seed):02d}.pt")
            for scenario_name in scenarios:
                scenario = scenario_by_name(protocol, scenario_name)
                for start in starts:
                    base = frame.loc[start : start + pd.Timedelta(hours=episode_hours - 1)].copy()
                    shifted, _ = apply_shift_protocol(base, scenario)
                    support_risk_scores: np.ndarray | None = None
                    for mode in ordered_modes:
                        random_scores = None
                        if mode == "random_matched_budget":
                            if support_risk_scores is None:
                                raise RuntimeError(
                                    "support-aware scores must precede matched random evaluation"
                                )
                            permutation_seed = (
                                int(seed) * 1_000_003
                                + sum(
                                    ord(char)
                                    for char in scenario_name + start.isoformat()
                                )
                            )
                            random_scores = np.random.default_rng(
                                permutation_seed
                            ).permutation(support_risk_scores)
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
                            random_scores=random_scores,
                            audit_network=False,
                        )
                        episode_rows.append(episode)
                        step_parts.append(steps)
                        if mode == "support_aware":
                            support_risk_scores = steps["risk_score"].to_numpy(
                                dtype=float
                            )
            print(f"runtime assurance evaluated {algorithm} seed={seed}", flush=True)

    episodes = pd.DataFrame(episode_rows)
    steps = pd.concat(step_parts, ignore_index=True)
    summary = summarize(episodes)
    risk_metrics = []
    raw_steps = steps.loc[steps["mode"] == "raw"].copy()
    for algorithm, group in raw_steps.groupby("algorithm"):
        metrics = evaluate_ood_scores(
            group["risk_score"].to_numpy(dtype=float),
            group["predicted_raw_hard_safety"].to_numpy(dtype=float),
        )
        risk_metrics.append({"algorithm": algorithm, **metrics})
    episodes.to_parquet(output / "episode_metrics.parquet", index=False)
    episodes.to_csv(output / "episode_metrics.csv", index=False)
    steps.to_parquet(output / "step_metrics.parquet", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(risk_metrics).to_csv(output / "risk_discrimination.csv", index=False)
    manifest = {
        "risk_thresholds": {"low": low, "high": high},
        "reference_risk_quantiles": {
            str(q): float(np.quantile(reference_risk, q))
            for q in [0.5, 0.9, 0.95, 0.99]
        },
        "modes": modes,
        "random_comparator": (
            "Within each paired algorithm/seed/scenario/start case, the "
            "support-aware pre-action score sequence is randomly permuted. "
            "This preserves its score and correction-weight multiset while "
            "breaking alignment with operating time."
        ),
        "excluded_from_broad_evaluation": ["network_support_aware"],
        "network_metrics": (
            "Not evaluated in the broad aggregate experiment; AC feeder "
            "metrics are produced only by the focused network-validation run."
        ),
        "algorithms": algorithms,
        "seeds": seeds,
        "scenarios": scenarios,
        "episode_starts": [item.isoformat() for item in starts],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary[["algorithm", "mode", "scenario", "episode_cost_eur_mean", "hard_unserved_energy_mean", "voltage_violation_hours_mean", "intervention_rate_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()


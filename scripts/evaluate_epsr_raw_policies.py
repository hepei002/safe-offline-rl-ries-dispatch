from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.network.ieee33 import IEEE33Network, dispatch_to_bus_power
from src.offline_rl.baselines import load_policy_bundle
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.policies.common import policy_cost
from src.policies.rolling_mpc import run_rolling_mpc
from src.policies.rule_based import run_rule_based_policy
from src.shift.protocols import apply_shift_protocol, load_shift_protocol, scenario_by_name


CONFIG_PATH = ROOT / "configs" / "epsr_rebuild_experiments.yaml"
NETWORK_CONFIG_PATH = ROOT / "configs" / "ieee33_network.yaml"
SHIFT_CONFIG_PATH = ROOT / "configs" / "shift_protocol.yaml"


def make_network(payload: dict) -> tuple[IEEE33Network, dict]:
    cfg = dict(payload["network"])
    network = IEEE33Network(
        base_voltage_kv=float(cfg["base_voltage_kv"]),
        base_power_mva=float(cfg["base_power_mva"]),
        voltage_min_pu=float(cfg["voltage_min_pu"]),
        voltage_max_pu=float(cfg["voltage_max_pu"]),
        branch_current_limit_pu=float(cfg["branch_current_limit_pu"]),
        tolerance=float(cfg["tolerance"]),
        max_iterations=int(cfg["max_iterations"]),
    )
    return network, cfg


def episode_from_policy(
    policy,
    frame: pd.DataFrame,
    system_config: dict,
    cost_config: dict,
    network: IEEE33Network,
    network_config: dict,
    *,
    seed: int,
) -> dict[str, float]:
    env = IntegratedEnergyEnv(
        frame,
        system_config,
        cost_config,
        episode_hours=len(frame),
        start_index=0,
    )
    observation, _ = env.reset(seed=seed)
    costs: list[float] = []
    hard: list[float] = []
    soft: list[float] = []
    min_voltage: list[float] = []
    max_loading: list[float] = []
    losses: list[float] = []
    decision_ms: list[float] = []
    terminated = False
    while not terminated:
        tic = time.perf_counter()
        action = policy.predict(observation)
        decision_ms.append((time.perf_counter() - tic) * 1000.0)
        observation, reward, terminated, truncated, info = env.step(action)
        dispatch = info["dispatch"]
        p, q = dispatch_to_bus_power(
            dispatch,
            device_buses=network_config["device_buses"],
            load_power_factor=float(network_config["load_power_factor"]),
            heat_pump_power_factor=float(network_config["heat_pump_power_factor"]),
        )
        flow = network.solve(p, q)
        costs.append(-float(reward))
        hard.append(float(info["hard_safety_cost"]))
        soft.append(float(info["soft_operation_cost"]))
        min_voltage.append(flow.min_voltage_pu)
        max_loading.append(flow.max_branch_loading_pu)
        losses.append(flow.active_loss_mw)
        if truncated:
            break
    return summarize_episode(costs, hard, soft, min_voltage, max_loading, losses, decision_ms, network)


def episode_from_dispatch(
    dispatch: pd.DataFrame,
    system_config: dict,
    cost_config: dict,
    network: IEEE33Network,
    network_config: dict,
    *,
    elapsed_ms_per_step: float,
) -> dict[str, float]:
    costs: list[float] = []
    hard: list[float] = []
    soft: list[float] = []
    min_voltage: list[float] = []
    max_loading: list[float] = []
    losses: list[float] = []
    for _, row in dispatch.iterrows():
        payload = row.to_dict()
        p, q = dispatch_to_bus_power(
            payload,
            device_buses=network_config["device_buses"],
            load_power_factor=float(network_config["load_power_factor"]),
            heat_pump_power_factor=float(network_config["heat_pump_power_factor"]),
        )
        flow = network.solve(p, q)
        costs.append(policy_cost(pd.DataFrame([payload]), system_config, cost_config))
        hard.append(float(payload.get("electric_shedding_mw", 0.0) + payload.get("heat_shedding_mw_th", 0.0)))
        soft.append(float(payload.get("heat_dump_mw_th", 0.0) + payload.get("pv_curtailment_mw", 0.0) + payload.get("wind_curtailment_mw", 0.0)))
        min_voltage.append(flow.min_voltage_pu)
        max_loading.append(flow.max_branch_loading_pu)
        losses.append(flow.active_loss_mw)
    return summarize_episode(
        costs,
        hard,
        soft,
        min_voltage,
        max_loading,
        losses,
        [elapsed_ms_per_step] * len(dispatch),
        network,
    )


def summarize_episode(
    costs: list[float],
    hard: list[float],
    soft: list[float],
    min_voltage: list[float],
    max_loading: list[float],
    losses: list[float],
    decision_ms: list[float],
    network: IEEE33Network,
) -> dict[str, float]:
    hard_array = np.asarray(hard)
    voltage_array = np.asarray(min_voltage)
    loading_array = np.asarray(max_loading)
    return {
        "episode_cost_eur": float(np.sum(costs)),
        "hard_unserved_energy": float(np.sum(hard_array)),
        "soft_operation_energy": float(np.sum(soft)),
        "unsafe_step_rate": float(np.mean(hard_array > 1e-6)),
        "unsafe_episode": float(np.any(hard_array > 1e-6)),
        "minimum_voltage_pu": float(np.min(voltage_array)),
        "voltage_violation_hours": float(np.sum(voltage_array < network.voltage_min_pu - 1e-9)),
        "maximum_branch_loading_pu": float(np.max(loading_array)),
        "branch_overload_hours": float(np.sum(loading_array > 1.0 + 1e-9)),
        "network_loss_mwh": float(np.sum(losses)),
        "mean_decision_time_ms": float(np.mean(decision_ms)),
    }


def aggregate_with_ci(episode: pd.DataFrame) -> pd.DataFrame:
    keys = ["method", "scenario"]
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
        "mean_decision_time_ms",
    ]
    rows: list[dict[str, object]] = []
    for key, group in episode.groupby(keys):
        payload: dict[str, object] = dict(zip(keys, key))
        payload["observations"] = len(group)
        payload["seeds"] = int(group["seed"].nunique())
        payload["episode_starts"] = int(group["start_utc"].nunique())
        for metric in metrics:
            values = (
                group.groupby("seed", as_index=False)[metric]
                .mean()[metric]
                .to_numpy(dtype=float)
            )
            mean = float(np.mean(values))
            sem = float(stats.sem(values)) if len(values) > 1 else 0.0
            half = float(stats.t.ppf(0.975, len(values) - 1) * sem) if len(values) > 1 else 0.0
            payload[f"{metric}_mean"] = mean
            payload[f"{metric}_ci95_low"] = mean - half
            payload[f"{metric}_ci95_high"] = mean + half
        rows.append(payload)
    return pd.DataFrame(rows)


def main() -> None:
    config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    network_payload = yaml.safe_load(NETWORK_CONFIG_PATH.read_text(encoding="utf-8"))
    network, network_config = make_network(network_payload)
    protocol = load_shift_protocol(SHIFT_CONFIG_PATH)
    frame, system_config = load_dispatch_inputs()
    cost_config = yaml.safe_load((ROOT / "configs" / "behavior_policies.yaml").read_text(encoding="utf-8"))
    output = ROOT / config["authoritative_results_dir"] / "raw_policy_evaluation"
    output.mkdir(parents=True, exist_ok=True)
    training_dir = ROOT / config["authoritative_results_dir"] / "training" / "models"
    starts = [pd.Timestamp(item) for item in config["evaluation"]["seasonal_start_utc"]]
    scenarios = list(config["evaluation"]["scenarios"])
    episode_hours = int(config["evaluation"]["episode_hours"])
    rows: list[dict[str, object]] = []

    for algorithm in config["training"]["algorithms"]:
        for seed in config["training"]["seeds"]:
            policy, metadata = load_policy_bundle(training_dir / f"{algorithm}_seed{int(seed):02d}.pt")
            for scenario_name in scenarios:
                scenario = scenario_by_name(protocol, scenario_name)
                for start in starts:
                    base = frame.loc[start : start + pd.Timedelta(hours=episode_hours - 1)].copy()
                    shifted, _ = apply_shift_protocol(base, scenario)
                    metrics = episode_from_policy(
                        policy,
                        shifted,
                        system_config,
                        cost_config,
                        network,
                        network_config,
                        seed=int(seed),
                    )
                    rows.append(
                        {
                            "method": algorithm,
                            "seed": int(seed),
                            "scenario": scenario_name,
                            "start_utc": start.isoformat(),
                            "training_steps": metadata["training_steps"],
                            **metrics,
                        }
                    )
            print(f"evaluated {algorithm} seed={seed}", flush=True)

    for scenario_name in scenarios:
        scenario = scenario_by_name(protocol, scenario_name)
        for start in starts:
            lookahead = frame.loc[start : start + pd.Timedelta(hours=episode_hours + 23 - 1)].copy()
            shifted, _ = apply_shift_protocol(lookahead, scenario)
            episode = shifted.iloc[:episode_hours]
            tic = time.perf_counter()
            rule = run_rule_based_policy(episode, system_config, cost_config)
            elapsed = (time.perf_counter() - tic) * 1000.0 / episode_hours
            rows.append(
                {
                    "method": "rule_based",
                    "seed": -1,
                    "scenario": scenario_name,
                    "start_utc": start.isoformat(),
                    "training_steps": 0,
                    **episode_from_dispatch(rule, system_config, cost_config, network, network_config, elapsed_ms_per_step=elapsed),
                }
            )
            tic = time.perf_counter()
            mpc = run_rolling_mpc(
                shifted,
                system_config,
                cost_config,
                evaluation_hours=episode_hours,
                noisy=False,
                seed=0,
            )
            elapsed = (time.perf_counter() - tic) * 1000.0 / episode_hours
            rows.append(
                {
                    "method": "rolling_mpc",
                    "seed": -1,
                    "scenario": scenario_name,
                    "start_utc": start.isoformat(),
                    "training_steps": 0,
                    **episode_from_dispatch(mpc, system_config, cost_config, network, network_config, elapsed_ms_per_step=elapsed),
                }
            )

    episode = pd.DataFrame(rows)
    summary = aggregate_with_ci(episode)
    episode.to_parquet(output / "episode_metrics.parquet", index=False)
    episode.to_csv(output / "episode_metrics.csv", index=False)
    summary.to_csv(output / "summary_with_ci.csv", index=False)
    manifest = {
        "config": str(CONFIG_PATH.relative_to(ROOT)),
        "network_config": str(NETWORK_CONFIG_PATH.relative_to(ROOT)),
        "shift_protocol": str(SHIFT_CONFIG_PATH.relative_to(ROOT)),
        "rows": len(episode),
        "methods": sorted(episode["method"].unique().tolist()),
        "scenarios": scenarios,
        "episode_starts": [item.isoformat() for item in starts],
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(summary[["method", "scenario", "episode_cost_eur_mean", "hard_unserved_energy_mean", "minimum_voltage_pu_mean"]].to_string(index=False))


if __name__ == "__main__":
    main()


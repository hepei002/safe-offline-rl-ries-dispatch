from __future__ import annotations

from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import yaml
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.envs.integrated_energy_env import ACTION_NAMES, OBSERVATION_NAMES, IntegratedEnergyEnv
from src.experiments.week13_14 import ConstantPolicy
from src.offline_rl.baselines import load_transition_parquets, train_offline_algorithm
from src.ood.ensemble import DynamicsEnsembleRiskEstimator
from src.ood.risk import OodRiskScorer, evaluate_ood_scores
from src.optimization.deterministic_dispatch import (
    CONFIG_PATH,
    DISPATCH_CONFIG_PATH,
    load_dispatch_inputs,
    solve_dispatch_day,
)
from src.policies.common import policy_cost
from src.policies.rolling_mpc import run_rolling_mpc
from src.policies.rule_based import run_rule_based_policy
from src.safety.adaptive_layer import AdaptiveSafetyConfig, AdaptiveSafetyLayer
from src.safety.fixed_projection import FixedProjectionConfig, FixedSafetyProjectionLayer
from src.shift.protocols import apply_shift_protocol, load_shift_protocol, scenario_by_name


OUT_DIR = ROOT / "results" / "p0_strengthening"
CONFIG_WEEK = ROOT / "configs" / "week13_14_experiments.yaml"
SHIFT_CONFIG = ROOT / "configs" / "shift_protocol.yaml"
SHIFT_TRANSITIONS = ROOT / "results" / "shift_protocol_ood" / "shift_eval_transitions.parquet"


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def state_action_columns(frame: pd.DataFrame) -> tuple[list[str], list[str]]:
    obs = [f"obs_{name}" for name in OBSERVATION_NAMES if f"obs_{name}" in frame.columns]
    actions = [f"action_{name}" for name in ACTION_NAMES if f"action_{name}" in frame.columns]
    return obs, actions


def make_state_action_frame(observation: np.ndarray, action: np.ndarray) -> pd.DataFrame:
    payload = {f"obs_{name}": float(value) for name, value in zip(OBSERVATION_NAMES, observation)}
    payload.update({f"action_{name}": float(value) for name, value in zip(ACTION_NAMES, action)})
    return pd.DataFrame([payload])


def select_evaluation_frame(frame: pd.DataFrame, config: dict) -> pd.DataFrame:
    evaluation = config["evaluation"]
    start = pd.Timestamp(evaluation["start_utc"])
    if start.tzinfo is None:
        start = start.tz_localize("UTC")
    else:
        start = start.tz_convert("UTC")
    episode_hours = int(evaluation["episode_hours"])
    lookahead = int(config.get("lookahead_hours", 24))
    return frame.loc[start : start + pd.Timedelta(hours=episode_hours + lookahead - 2)].copy()


def step_operating_cost(dispatch: dict[str, float], system_config: dict, cost_config: dict) -> float:
    costs = cost_config["costs"]
    gas_unit_cost = (
        float(costs["natural_gas_eur_per_mwh_lhv"])
        / float(system_config["chp"]["electric_efficiency_lhv"])
    )
    return float(
        dispatch.get("grid_import_mw", 0.0) * dispatch.get("electricity_import_price_eur_per_mwh", 0.0)
        - dispatch.get("grid_export_mw", 0.0) * float(costs["electricity_export_eur_per_mwh"])
        + dispatch.get("chp_electric_mw", 0.0) * gas_unit_cost
        + (dispatch.get("pv_curtailment_mw", 0.0) + dispatch.get("wind_curtailment_mw", 0.0))
        * float(costs["renewable_curtailment_penalty_eur_per_mwh"])
        + dispatch.get("electric_shedding_mw", 0.0)
        * float(system_config["reliability"]["electricity_shedding_penalty_eur_per_mwh"])
        + dispatch.get("heat_shedding_mw_th", 0.0)
        * float(system_config["reliability"]["heat_shedding_penalty_eur_per_mwh_th"])
    )


def prepare_risk_estimators(reference: pd.DataFrame, protocol) -> tuple[
    DynamicsEnsembleRiskEstimator, OodRiskScorer, OodRiskScorer, np.ndarray
]:
    safe_reference = reference.loc[reference["hard_safety_cost"] <= 1e-9].copy()
    if len(safe_reference) >= 200:
        reference = safe_reference
    cfg = protocol.ood
    ensemble = DynamicsEnsembleRiskEstimator(
        n_models=int(cfg.get("n_models", 5)),
        hidden_dim=int(cfg.get("hidden_dim", 64)),
        epochs=int(cfg.get("epochs", 45)),
        learning_rate=float(cfg.get("learning_rate", 1e-3)),
        batch_size=int(cfg.get("batch_size", 256)),
        seed=int(cfg.get("seed", 29)),
    ).fit(reference)
    obs_cols, action_cols = state_action_columns(reference)
    reference_x = reference[obs_cols + action_cols].to_numpy(dtype=float)
    mahalanobis = OodRiskScorer(method="mahalanobis").fit(reference_x)
    knn = OodRiskScorer(method="knn", n_neighbors=10).fit(reference_x)
    return ensemble, mahalanobis, knn, reference_x


def add_shift_ood_baselines(
    ensemble: DynamicsEnsembleRiskEstimator,
    mahalanobis: OodRiskScorer,
    knn: OodRiskScorer,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    shift = pd.read_parquet(SHIFT_TRANSITIONS)
    components = ensemble.score_components(shift)
    for column in components:
        shift[column] = components[column].to_numpy(dtype=float)
    obs_cols, action_cols = state_action_columns(shift)
    samples = shift[obs_cols + action_cols].to_numpy(dtype=float)
    shift["mahalanobis_score"] = mahalanobis.score(samples)
    shift["knn_score"] = knn.score(samples)

    methods = {
        "pre_action_novelty_gate": ("pre_action_ood_score", True),
        "pre_action_composite": ("pre_action_composite_score", True),
        "ensemble_disagreement": ("ensemble_disagreement", True),
        "state_action_novelty": ("state_action_novelty", True),
        "mahalanobis": ("mahalanobis_score", True),
        "knn": ("knn_score", True),
        "post_action_full_composite": ("ensemble_ood_score", False),
        "post_action_prediction_error": ("ensemble_prediction_error", False),
    }
    rows = []
    for method, (column, online_available) in methods.items():
        for scenario, group in [("all", shift), *list(shift.groupby("scenario"))]:
            metrics = evaluate_ood_scores(
                group[column].to_numpy(dtype=float),
                group["hard_safety_cost"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "method": method,
                    "score_column": column,
                    "online_available": online_available,
                    "scenario": scenario,
                    "transitions": len(group),
                    **metrics,
                }
            )
    comparison = pd.DataFrame(rows)
    coverage = risk_coverage_table(
        shift,
        methods={name: column for name, (column, online) in methods.items() if online},
        label_column="hard_safety_cost",
        group_columns=None,
    )
    keep = [
        "scenario",
        "hard_safety_cost",
        "pre_action_ood_score",
        "pre_action_composite_score",
        "ensemble_disagreement",
        "ensemble_prediction_error",
        "state_action_novelty",
        "mahalanobis_score",
        "knn_score",
    ]
    return comparison, coverage, shift[keep].copy()


def risk_coverage_table(
    frame: pd.DataFrame,
    *,
    methods: dict[str, str],
    label_column: str,
    group_columns: list[str] | None,
) -> pd.DataFrame:
    groups = [((), frame)] if not group_columns else list(frame.groupby(group_columns, dropna=False))
    rows = []
    budgets = [0.05, 0.10, 0.20, 0.30, 0.50]
    for group_key, group in groups:
        if group_columns and not isinstance(group_key, tuple):
            group_key = (group_key,)
        group_payload = dict(zip(group_columns or [], group_key))
        labels = group[label_column].to_numpy(dtype=float) > 1e-6
        positives = max(int(labels.sum()), 1)
        for method, column in methods.items():
            scores = group[column].to_numpy(dtype=float)
            order = np.argsort(-scores, kind="mergesort")
            for budget in budgets:
                n_flagged = max(int(np.ceil(len(group) * budget)), 1)
                flagged = np.zeros(len(group), dtype=bool)
                flagged[order[:n_flagged]] = True
                captured = int((labels & flagged).sum())
                unflagged = ~flagged
                rows.append(
                    {
                        **group_payload,
                        "method": method,
                        "intervention_budget": budget,
                        "precision": captured / n_flagged,
                        "unsafe_recall": captured / positives,
                        "residual_unsafe_rate": float(labels[unflagged].mean()) if unflagged.any() else 0.0,
                    }
                )
    return pd.DataFrame(rows)


def evaluate_rl_episode(
    policy,
    frame: pd.DataFrame,
    system_config: dict,
    cost_config: dict,
    *,
    algorithm: str,
    seed: int,
    scenario: str,
    safety_mode: str,
    ensemble: DynamicsEnsembleRiskEstimator,
    mahalanobis: OodRiskScorer,
    knn: OodRiskScorer,
    fixed_layer: FixedSafetyProjectionLayer,
    adaptive_layer: AdaptiveSafetyLayer,
    episode_hours: int,
) -> pd.DataFrame:
    env = IntegratedEnergyEnv(frame, system_config, cost_config, episode_hours=episode_hours, start_index=0)
    observation, _ = env.reset(seed=seed, options={"start_index": 0})
    records = []
    terminated = False
    hour = 0
    while not terminated:
        timestamp = frame.index[hour]
        tic = time.perf_counter()
        raw_action = np.clip(np.asarray(policy.predict(observation), dtype=np.float32), -1.0, 1.0)
        sa = make_state_action_frame(observation, raw_action)
        pre = ensemble.score_pre_action_components(sa).iloc[0]
        risk = float(pre["pre_action_ood_score"])
        obs_cols, action_cols = state_action_columns(sa)
        sample = sa[obs_cols + action_cols].to_numpy(dtype=float)
        risk_mahalanobis = float(mahalanobis.score(sample)[0])
        risk_knn = float(knn.score(sample)[0])
        action = raw_action.copy()
        mode = "pass_through"
        raw_hard = np.nan
        projection_distance = 0.0
        if safety_mode == "fixed":
            result = fixed_layer.project(env, raw_action)
            action = result.action
            mode = "full_projection" if result.projection_distance_l2 > 1e-6 else "pass_through"
            raw_hard = result.raw_hard_safety_cost
            projection_distance = result.projection_distance_l2
        elif safety_mode == "adaptive":
            result = adaptive_layer.project(env, raw_action, risk_score=risk)
            action = result.action
            mode = result.mode
            raw_hard = result.raw_hard_safety_cost
            projection_distance = result.projection_distance_l2
        elif safety_mode != "none":
            raise ValueError(f"unknown safety mode: {safety_mode}")
        decision_time_ms = (time.perf_counter() - tic) * 1000.0
        next_observation, reward, terminated, truncated, info = env.step(action)
        dispatch = dict(info["dispatch"])
        record = {
            "utc_timestamp": timestamp,
            "hour": hour,
            "method": algorithm if safety_mode == "none" else f"{algorithm}_{safety_mode}_safety",
            "algorithm": algorithm,
            "seed": seed,
            "scenario": scenario,
            "safety_mode": safety_mode,
            "risk_score": risk,
            "risk_disagreement": float(pre["pre_action_disagreement"]),
            "risk_novelty": float(pre["pre_action_novelty"]),
            "risk_mahalanobis": risk_mahalanobis,
            "risk_knn": risk_knn,
            "mode": mode,
            "projection_distance_l2": projection_distance,
            "raw_hard_safety_step": raw_hard,
            "decision_time_ms": decision_time_ms,
            "step_cost_eur": -float(reward),
            **{f"raw_action_{name}": float(value) for name, value in zip(ACTION_NAMES, raw_action)},
            **{f"safe_action_{name}": float(value) for name, value in zip(ACTION_NAMES, action)},
            **dispatch,
        }
        records.append(record)
        observation = next_observation
        hour += 1
        if truncated:
            break
    return pd.DataFrame(records)


def classical_trajectory(
    dispatch: pd.DataFrame,
    *,
    method: str,
    scenario: str,
    system_config: dict,
    cost_config: dict,
) -> pd.DataFrame:
    result = dispatch.copy().reset_index().rename(columns={dispatch.index.name or "index": "utc_timestamp"})
    result["hour"] = np.arange(len(result))
    result["method"] = method
    result["algorithm"] = method
    result["seed"] = -1
    result["scenario"] = scenario
    result["safety_mode"] = "classical"
    result["risk_score"] = np.nan
    result["risk_disagreement"] = np.nan
    result["risk_novelty"] = np.nan
    result["risk_mahalanobis"] = np.nan
    result["risk_knn"] = np.nan
    result["mode"] = "classical"
    result["projection_distance_l2"] = 0.0
    result["raw_hard_safety_step"] = (
        result["electric_shedding_mw"] + result["heat_shedding_mw_th"]
    )
    result["decision_time_ms"] = np.nan
    result["step_cost_eur"] = [
        step_operating_cost(row, system_config, cost_config) for row in result.to_dict(orient="records")
    ]
    return result


def summarize_episode_metrics(trajectories: pd.DataFrame, system_config: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    battery = system_config["battery"]
    thermal = system_config["thermal_storage"]
    battery_low = float(battery["soc_min"]) * float(battery["energy_capacity_mwh"])
    battery_high = float(battery["soc_max"]) * float(battery["energy_capacity_mwh"])
    thermal_low = float(thermal["soc_min"]) * float(thermal["energy_capacity_mwh_th"])
    thermal_high = float(thermal["soc_max"]) * float(thermal["energy_capacity_mwh_th"])
    eta_chp = float(system_config["chp"]["electric_efficiency_lhv"])
    rows = []
    group_cols = ["method", "algorithm", "seed", "scenario", "safety_mode"]
    for key, group in trajectories.groupby(group_cols, dropna=False):
        renewable_available = float((group["pv_available_mw"] + group["wind_available_mw"]).sum())
        curtailment = float((group["pv_curtailment_mw"] + group["wind_curtailment_mw"]).sum())
        battery_violation = np.maximum(battery_low - group["battery_soc_mwh"], 0.0) + np.maximum(
            group["battery_soc_mwh"] - battery_high, 0.0
        )
        thermal_violation = np.maximum(thermal_low - group["thermal_soc_mwh_th"], 0.0) + np.maximum(
            group["thermal_soc_mwh_th"] - thermal_high, 0.0
        )
        rows.append(
            {
                **dict(zip(group_cols, key)),
                "episode_cost_eur": float(group["step_cost_eur"].sum()),
                "electric_unserved_mwh": float(group["electric_shedding_mw"].sum()),
                "heat_unserved_mwh_th": float(group["heat_shedding_mw_th"].sum()),
                "aggregate_unserved_energy_index": float(
                    group["electric_shedding_mw"].sum() + group["heat_shedding_mw_th"].sum()
                ),
                "renewable_available_mwh": renewable_available,
                "renewable_curtailment_mwh": curtailment,
                "renewable_curtailment_rate": curtailment / max(renewable_available, 1e-9),
                "heat_dump_mwh_th": float(group["heat_dump_mw_th"].sum()),
                "grid_import_mwh": float(group["grid_import_mw"].sum()),
                "grid_export_mwh": float(group["grid_export_mw"].sum()),
                "chp_gas_input_mwh_lhv": float(group["chp_electric_mw"].sum() / eta_chp),
                "max_abs_electric_balance_residual_mw": float(group["electric_balance_residual_mw"].abs().max()),
                "max_abs_heat_balance_residual_mw_th": float(group["heat_balance_residual_mw_th"].abs().max()),
                "battery_soc_violation_mwh": float(battery_violation.sum()),
                "thermal_soc_violation_mwh_th": float(thermal_violation.sum()),
                "unsafe_episode": float(
                    (group["electric_shedding_mw"].sum() + group["heat_shedding_mw_th"].sum()) > 1e-6
                ),
                "mean_projection_distance_l2": float(group["projection_distance_l2"].mean()),
                "intervention_rate": float((group["projection_distance_l2"] > 1e-6).mean()),
                "partial_projection_rate": float((group["mode"] == "partial_projection").mean()),
                "full_projection_rate": float((group["mode"] == "full_projection").mean()),
                "mean_decision_time_ms": float(group["decision_time_ms"].mean()),
                "mean_pre_action_risk": float(group["risk_score"].mean()),
            }
        )
    episode = pd.DataFrame(rows)
    metrics = [
        column
        for column in episode.columns
        if column not in group_cols and column not in {"unsafe_episode"}
    ]
    summary = episode.groupby(["method", "scenario"], as_index=False).agg(
        seeds=("seed", "nunique"),
        unsafe_episode_rate=("unsafe_episode", "mean"),
        **{f"{metric}_mean": (metric, "mean") for metric in metrics},
        **{f"{metric}_std": (metric, "std") for metric in metrics},
    ).fillna(0.0)
    return episode, summary


def paired_adaptive_vs_fixed(episode: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = [
        "episode_cost_eur",
        "electric_unserved_mwh",
        "heat_unserved_mwh_th",
        "renewable_curtailment_rate",
        "chp_gas_input_mwh_lhv",
        "mean_projection_distance_l2",
        "mean_decision_time_ms",
    ]
    for algorithm in ["cql", "iql"]:
        for scenario in sorted(episode["scenario"].unique()):
            fixed = episode.loc[
                (episode["method"] == f"{algorithm}_fixed_safety") & (episode["scenario"] == scenario)
            ].set_index("seed")
            adaptive = episode.loc[
                (episode["method"] == f"{algorithm}_adaptive_safety") & (episode["scenario"] == scenario)
            ].set_index("seed")
            common = sorted(set(fixed.index) & set(adaptive.index))
            if not common:
                continue
            for metric in metrics:
                base = fixed.loc[common, metric].to_numpy(dtype=float)
                treatment = adaptive.loc[common, metric].to_numpy(dtype=float)
                delta = treatment - base
                if np.allclose(delta, delta[0]):
                    p_value = 1.0 if np.isclose(delta[0], 0.0) else 0.0
                    t_stat = np.inf * np.sign(delta[0]) if not np.isclose(delta[0], 0.0) else 0.0
                    effect = np.inf * np.sign(delta[0]) if not np.isclose(delta[0], 0.0) else 0.0
                else:
                    test = stats.ttest_rel(treatment, base)
                    p_value = float(test.pvalue)
                    t_stat = float(test.statistic)
                    effect = float(delta.mean() / delta.std(ddof=1))
                rows.append(
                    {
                        "algorithm": algorithm,
                        "scenario": scenario,
                        "metric": metric,
                        "pairs": len(common),
                        "fixed_mean": float(base.mean()),
                        "adaptive_mean": float(treatment.mean()),
                        "mean_delta": float(delta.mean()),
                        "relative_delta": float(delta.mean() / max(abs(base.mean()), 1e-9)),
                        "paired_t": t_stat,
                        "p_value": p_value,
                        "cohens_dz": effect,
                    }
                )
    return pd.DataFrame(rows)


def policy_risk_metrics(trajectories: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw = trajectories.loc[trajectories["safety_mode"] == "none"].copy()
    raw["hard_safety_step"] = raw["electric_shedding_mw"] + raw["heat_shedding_mw_th"]
    methods = {
        "pre_action_novelty_gate": "risk_score",
        "ensemble_disagreement": "risk_disagreement",
        "state_action_novelty": "risk_novelty",
        "mahalanobis": "risk_mahalanobis",
        "knn": "risk_knn",
    }
    rows = []
    for algorithm, group in [("all", raw), *list(raw.groupby("algorithm"))]:
        for method, column in methods.items():
            metrics = evaluate_ood_scores(
                group[column].to_numpy(dtype=float),
                group["hard_safety_step"].to_numpy(dtype=float),
            )
            rows.append(
                {
                    "algorithm": algorithm,
                    "method": method,
                    "steps": len(group),
                    **metrics,
                }
            )
    coverage = risk_coverage_table(
        raw,
        methods=methods,
        label_column="hard_safety_step",
        group_columns=["algorithm"],
    )
    return pd.DataFrame(rows), coverage


def representative_selection(episode: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scenario in ["in_distribution", "load_up_20", "cold_wave_extreme", "compound_extreme"]:
        group = episode.loc[
            (episode["method"] == "cql_adaptive_safety") & (episode["scenario"] == scenario)
        ].sort_values("episode_cost_eur")
        if group.empty:
            continue
        row = group.iloc[len(group) // 2]
        rows.append(
            {
                "scenario": scenario,
                "method": "cql_adaptive_safety",
                "seed": int(row["seed"]),
                "episode_cost_eur": float(row["episode_cost_eur"]),
                "electric_unserved_mwh": float(row["electric_unserved_mwh"]),
                "heat_unserved_mwh_th": float(row["heat_unserved_mwh_th"]),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = load_yaml(CONFIG_WEEK)
    cost_config = load_yaml(DISPATCH_CONFIG_PATH)
    protocol = load_shift_protocol(SHIFT_CONFIG)
    frame, system_config = load_dispatch_inputs(system_config_path=CONFIG_PATH)
    eval_frame = select_evaluation_frame(frame, config)
    episode_hours = int(config["evaluation"]["episode_hours"])
    scenarios = list(config["evaluation"]["scenarios"])
    scenario_frames = {
        name: apply_shift_protocol(eval_frame, scenario_by_name(protocol, name))[0] for name in scenarios
    }

    reference_frames = [pd.read_parquet(ROOT / path) for path in protocol.reference_distribution["dataset_paths"]]
    reference = pd.concat(reference_frames, ignore_index=True)
    ensemble, mahalanobis, knn, _ = prepare_risk_estimators(reference, protocol)
    low_threshold, high_threshold = ensemble.pre_action_thresholds()
    pd.DataFrame(
        [
            {
                "low_threshold": low_threshold,
                "high_threshold": high_threshold,
                "calibration": "reference p90 and p99 of pre-action state-action novelty",
                "prediction_error_used_online": False,
            }
        ]
    ).to_csv(OUT_DIR / "pre_action_risk_thresholds.csv", index=False)

    shift_comparison, shift_coverage, shift_scores = add_shift_ood_baselines(ensemble, mahalanobis, knn)
    shift_comparison.to_csv(OUT_DIR / "shift_ood_method_comparison.csv", index=False)
    shift_coverage.to_csv(OUT_DIR / "shift_ood_risk_coverage.csv", index=False)
    shift_scores.to_csv(OUT_DIR / "shift_ood_scored_transitions.csv", index=False)

    all_paths = [str(ROOT / path) for path in config["experiment"]["dataset_paths"]["all"]]
    transitions = load_transition_parquets(all_paths)
    fixed_layer = FixedSafetyProjectionLayer(
        FixedProjectionConfig(prefer_fast_fallback=True, distance_weights=(1.0, 1.0, 0.5, 0.5))
    )
    adaptive_layer = AdaptiveSafetyLayer(
        fixed_layer,
        AdaptiveSafetyConfig(
            low_risk_threshold=low_threshold,
            high_risk_threshold=high_threshold,
            blend_grid_size=int(config["adaptive_safety"]["blend_grid_size"]),
            hard_safety_tolerance=float(config["adaptive_safety"]["hard_safety_tolerance"]),
            force_project_if_hard_violation=bool(config["adaptive_safety"]["force_project_if_hard_violation"]),
        ),
    )

    trajectories = []
    for scenario, shifted in scenario_frames.items():
        day = shifted.iloc[:episode_hours].copy()
        lp = solve_dispatch_day(day, system_config, cost_config, enforce_terminal_soc=False).frame
        trajectories.append(
            classical_trajectory(lp, method="perfect_information_lp", scenario=scenario, system_config=system_config, cost_config=cost_config)
        )
        rule = run_rule_based_policy(day, system_config, cost_config)
        trajectories.append(
            classical_trajectory(rule, method="rule_based", scenario=scenario, system_config=system_config, cost_config=cost_config)
        )
        mpc = run_rolling_mpc(shifted, system_config, cost_config, evaluation_hours=episode_hours)
        trajectories.append(
            classical_trajectory(mpc, method="rolling_mpc", scenario=scenario, system_config=system_config, cost_config=cost_config)
        )

    manifest = []
    for algorithm in ["cql", "iql"]:
        for seed in config["experiment"]["seeds"]:
            tic = time.perf_counter()
            training = train_offline_algorithm(algorithm, transitions, config["training"], seed=int(seed))
            manifest.append(
                {
                    "algorithm": algorithm,
                    "seed": int(seed),
                    "training_time_s": time.perf_counter() - tic,
                    "training_steps": int(config["training"]["steps"]),
                }
            )
            for scenario, shifted in scenario_frames.items():
                for mode in ["none", "fixed", "adaptive"]:
                    trajectories.append(
                        evaluate_rl_episode(
                            training.policy,
                            shifted,
                            system_config,
                            cost_config,
                            algorithm=algorithm,
                            seed=int(seed),
                            scenario=scenario,
                            safety_mode=mode,
                            ensemble=ensemble,
                            mahalanobis=mahalanobis,
                            knn=knn,
                            fixed_layer=fixed_layer,
                            adaptive_layer=adaptive_layer,
                            episode_hours=episode_hours,
                        )
                    )
    trajectory = pd.concat(trajectories, ignore_index=True)
    trajectory.to_csv(OUT_DIR / "p0_hourly_dispatch_trajectories.csv", index=False)
    pd.DataFrame(manifest).to_csv(OUT_DIR / "p0_training_manifest.csv", index=False)
    episode, summary = summarize_episode_metrics(trajectory, system_config)
    episode.to_csv(OUT_DIR / "p0_episode_physical_metrics.csv", index=False)
    summary.to_csv(OUT_DIR / "p0_physical_metrics_summary.csv", index=False)
    paired_adaptive_vs_fixed(episode).to_csv(OUT_DIR / "adaptive_vs_fixed_paired_tests.csv", index=False)
    risk_metrics, risk_coverage = policy_risk_metrics(trajectory)
    risk_metrics.to_csv(OUT_DIR / "policy_action_risk_detection.csv", index=False)
    risk_coverage.to_csv(OUT_DIR / "policy_action_risk_coverage.csv", index=False)
    representative_selection(episode).to_csv(OUT_DIR / "representative_episode_selection.csv", index=False)
    print(f"P0 analysis complete: {OUT_DIR}")


if __name__ == "__main__":
    main()

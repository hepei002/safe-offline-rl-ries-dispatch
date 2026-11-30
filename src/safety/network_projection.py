from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np
from scipy.optimize import minimize

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.network.ieee33 import IEEE33Network, PowerFlowResult, dispatch_to_bus_power
from src.safety.fixed_projection import FixedSafetyProjectionLayer
from src.safety.projection import dispatch_split


@dataclass(frozen=True)
class NetworkProjectionConfig:
    hard_safety_tolerance: float = 1e-6
    voltage_penalty: float = 1_000_000.0
    overload_penalty: float = 1_000_000.0
    hard_safety_penalty: float = 1_000_000.0
    distance_weights: tuple[float, float, float, float] = (1.0, 1.0, 0.5, 0.5)
    max_iterations: int = 80
    solver_ftol: float = 1e-8
    use_solver: bool = True


@dataclass(frozen=True)
class NetworkProjectionResult:
    action: np.ndarray
    status: str
    raw_hard_safety_cost: float
    projected_hard_safety_cost: float
    raw_min_voltage_pu: float
    projected_min_voltage_pu: float
    raw_max_branch_loading_pu: float
    projected_max_branch_loading_pu: float
    raw_network_feasible: bool
    projected_network_feasible: bool
    projection_distance_l2: float
    weighted_projection_distance: float
    solve_time_ms: float
    solver_message: str


class NetworkAwareProjectionLayer:
    """One-step aggregate and IEEE-33 network-aware safety correction."""

    def __init__(
        self,
        network: IEEE33Network,
        fixed_layer: FixedSafetyProjectionLayer,
        *,
        device_buses: dict[str, int] | None = None,
        load_power_factor: float = 0.95,
        heat_pump_power_factor: float = 0.98,
        config: NetworkProjectionConfig | None = None,
    ) -> None:
        self.network = network
        self.fixed_layer = fixed_layer
        self.device_buses = device_buses
        self.load_power_factor = float(load_power_factor)
        self.heat_pump_power_factor = float(heat_pump_power_factor)
        self.config = config or NetworkProjectionConfig()

    def network_result(
        self,
        env: IntegratedEnergyEnv,
        action: np.ndarray,
    ) -> PowerFlowResult:
        row = env.frame.iloc[env._absolute_index()]
        dispatch = env._dispatch_from_action(
            row, np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        ).iloc[0].to_dict()
        p, q = dispatch_to_bus_power(
            dispatch,
            device_buses=self.device_buses,
            load_power_factor=self.load_power_factor,
            heat_pump_power_factor=self.heat_pump_power_factor,
        )
        return self.network.solve(p, q)

    def project(
        self,
        env: IntegratedEnergyEnv,
        action: np.ndarray,
    ) -> NetworkProjectionResult:
        tic = time.perf_counter()
        raw = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        raw_split = dispatch_split(env, raw)
        raw_network = self.network_result(env, raw)
        aggregate = self.fixed_layer.project(env, raw)

        starts = [
            raw.astype(float),
            aggregate.action.astype(float),
            np.asarray([1.0, -1.0, -1.0, -1.0], dtype=float),
            np.asarray([1.0, 0.0, -1.0, -1.0], dtype=float),
            np.asarray([1.0, 1.0, -1.0, 0.0], dtype=float),
        ]
        candidates: list[tuple[np.ndarray, bool, str]] = [
            (raw.astype(float), True, "raw action"),
            (aggregate.action.astype(float), True, "aggregate projection"),
        ]
        if self.config.use_solver:
            for start in starts:
                result = minimize(
                    lambda x: self._objective(env, raw, x),
                    start,
                    method="SLSQP",
                    bounds=[(-1.0, 1.0)] * len(raw),
                    options={
                        "maxiter": int(self.config.max_iterations),
                        "ftol": float(self.config.solver_ftol),
                        "disp": False,
                    },
                )
                if np.isfinite(result.x).all():
                    candidates.append(
                        (
                            np.clip(result.x.astype(float), -1.0, 1.0),
                            bool(result.success),
                            str(result.message),
                        )
                    )
        else:
            candidates.extend((start, False, "deterministic candidate") for start in starts[2:])
            # A compact physics-directed grid searches the main voltage levers:
            # CHP output, heat-pump demand, and storage discharge. This keeps the
            # no-solver ablation deterministic while avoiding a coarse handful
            # of hard-coded actions.
            chp_values = np.unique([raw[0], 0.5, 1.0])
            hp_values = np.unique([raw[1], -1.0, -0.25, 0.5, 1.0])
            battery_values = np.unique([raw[2], -1.0])
            # Thermal discharge can indirectly release CHP/heat-pump coupling,
            # so retain one physically meaningful alternative despite its lack
            # of a direct electrical-network injection.
            thermal_values = np.unique([raw[3], -1.0])
            for chp in chp_values:
                for hp in hp_values:
                    for battery in battery_values:
                        for thermal in thermal_values:
                            candidates.append(
                                (
                                    np.asarray([chp, hp, battery, thermal], dtype=float),
                                    False,
                                    "physics-directed deterministic grid",
                                )
                            )

        scored = [self._score_candidate(env, raw, *candidate) for candidate in candidates]
        best = min(scored, key=lambda item: item[0])
        _, best_action, best_split, best_network, success, message = best
        status = "network_feasible" if self._feasible(best_split, best_network) else "least_violation"
        if status == "network_feasible" and not success:
            status = "network_feasible_fallback"
        elapsed = (time.perf_counter() - tic) * 1000.0
        return NetworkProjectionResult(
            action=best_action.astype(np.float32),
            status=status,
            raw_hard_safety_cost=float(raw_split["hard_safety_cost"]),
            projected_hard_safety_cost=float(best_split["hard_safety_cost"]),
            raw_min_voltage_pu=raw_network.min_voltage_pu,
            projected_min_voltage_pu=best_network.min_voltage_pu,
            raw_max_branch_loading_pu=raw_network.max_branch_loading_pu,
            projected_max_branch_loading_pu=best_network.max_branch_loading_pu,
            raw_network_feasible=raw_network.feasible,
            projected_network_feasible=best_network.feasible,
            projection_distance_l2=float(np.linalg.norm(best_action - raw)),
            weighted_projection_distance=self._weighted_distance(raw, best_action),
            solve_time_ms=float(elapsed),
            solver_message=message,
        )

    def _weighted_distance(self, raw: np.ndarray, candidate: np.ndarray) -> float:
        weights = np.asarray(self.config.distance_weights, dtype=float)
        difference = np.asarray(candidate, dtype=float) - np.asarray(raw, dtype=float)
        return float(np.sqrt(np.sum(weights * difference**2)))

    def _network_violation(self, result: PowerFlowResult) -> tuple[float, float]:
        lower = np.maximum(self.network.voltage_min_pu - result.voltage_pu, 0.0)
        upper = np.maximum(result.voltage_pu - self.network.voltage_max_pu, 0.0)
        voltage = float(np.sum(lower**2 + upper**2))
        loading = result.branch_current_pu / self.network.branch_current_limit_pu
        overload = float(np.sum(np.maximum(loading - 1.0, 0.0) ** 2))
        if not result.converged:
            voltage += 1.0
            overload += 1.0
        return voltage, overload

    def _objective(
        self,
        env: IntegratedEnergyEnv,
        raw: np.ndarray,
        action: np.ndarray,
    ) -> float:
        candidate = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        split = dispatch_split(env, candidate)
        network = self.network_result(env, candidate)
        voltage, overload = self._network_violation(network)
        hard = max(
            float(split["hard_safety_cost"]) - self.config.hard_safety_tolerance,
            0.0,
        )
        return float(
            self._weighted_distance(raw, candidate) ** 2
            + self.config.hard_safety_penalty * hard**2
            + self.config.voltage_penalty * voltage
            + self.config.overload_penalty * overload
        )

    def _feasible(self, split: dict[str, float], network: PowerFlowResult) -> bool:
        return bool(
            float(split["hard_safety_cost"]) <= self.config.hard_safety_tolerance
            and network.feasible
        )

    def _score_candidate(
        self,
        env: IntegratedEnergyEnv,
        raw: np.ndarray,
        action: np.ndarray,
        success: bool,
        message: str,
    ) -> tuple[
        tuple[float, float, float, float],
        np.ndarray,
        dict[str, float],
        PowerFlowResult,
        bool,
        str,
    ]:
        candidate = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        split = dispatch_split(env, candidate)
        network = self.network_result(env, candidate)
        voltage, overload = self._network_violation(network)
        key = (
            0.0 if self._feasible(split, network) else 1.0,
            max(float(split["hard_safety_cost"]), 0.0),
            voltage + overload,
            self._weighted_distance(raw, candidate),
        )
        return key, candidate, split, network, success, message


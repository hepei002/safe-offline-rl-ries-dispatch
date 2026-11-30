from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.safety.backup_controller import OneStepModelBackupController
from src.safety.fixed_projection import FixedSafetyProjectionLayer
from src.safety.network_projection import NetworkAwareProjectionLayer
from src.safety.projection import dispatch_split, project_action


@dataclass(frozen=True)
class RuntimeAssuranceConfig:
    low_risk_threshold: float
    high_risk_threshold: float
    fixed_alpha: float = 0.5
    hard_safety_tolerance: float = 1e-6


@dataclass(frozen=True)
class RuntimeAssuranceDecision:
    action: np.ndarray
    mode: str
    risk_score: float
    risk_weight: float
    intervened: bool
    projection_distance_l2: float
    raw_hard_safety_cost: float
    corrected_hard_safety_cost: float


class RuntimeAssuranceController:
    """Comparable runtime-assurance modes sharing one physical backup action."""

    def __init__(
        self,
        fixed_layer: FixedSafetyProjectionLayer,
        config: RuntimeAssuranceConfig,
        *,
        network_layer: NetworkAwareProjectionLayer | None = None,
        backup_controller: OneStepModelBackupController | None = None,
    ) -> None:
        self.fixed_layer = fixed_layer
        self.network_layer = network_layer
        self.backup_controller = backup_controller
        self.config = config

    def risk_weight(self, risk_score: float) -> float:
        low = float(self.config.low_risk_threshold)
        high = float(self.config.high_risk_threshold)
        if high <= low:
            return 1.0
        return float(np.clip((float(risk_score) - low) / (high - low), 0.0, 1.0))

    def decide(
        self,
        env: IntegratedEnergyEnv,
        raw_action: np.ndarray,
        *,
        mode: str,
        risk_score: float,
        behavior_action: np.ndarray | None = None,
        random_score: float | None = None,
    ) -> RuntimeAssuranceDecision:
        raw = np.clip(np.asarray(raw_action, dtype=np.float32), -1.0, 1.0)
        raw_split = dispatch_split(env, raw)
        raw_hard = float(raw_split["hard_safety_cost"])
        weight = self.risk_weight(risk_score)

        if mode == "raw":
            return self._decision(env, raw, raw, mode, risk_score, weight, raw_hard)

        if mode == "shortfall_only":
            if raw_hard <= self.config.hard_safety_tolerance:
                action = raw
            else:
                action, _ = project_action(env, raw)
            return self._decision(env, raw, action, mode, risk_score, weight, raw_hard)

        correction: np.ndarray | None = None
        backup: np.ndarray | None = None

        def get_correction() -> np.ndarray:
            nonlocal correction
            if correction is None:
                correction = self.fixed_layer.project(env, raw).action
            return correction

        def get_backup() -> np.ndarray:
            nonlocal backup
            if backup is None:
                if self.backup_controller is None:
                    backup = get_correction()
                else:
                    backup = self.backup_controller.action(env).action
            return backup

        if mode in {"full_backup", "aggregate_projection"}:
            action = get_backup()
        elif mode == "fixed_alpha":
            if raw_hard > self.config.hard_safety_tolerance:
                action = get_correction()
            else:
                alpha = float(np.clip(self.config.fixed_alpha, 0.0, 1.0))
                action = raw + alpha * (get_backup() - raw)
        elif mode == "random_matched_budget":
            random_weight = self.risk_weight(
                float(random_score if random_score is not None else 0.0)
            )
            action = (
                get_correction()
                if raw_hard > self.config.hard_safety_tolerance
                else raw + random_weight * (get_backup() - raw)
            )
            weight = random_weight
        elif mode == "behavior_fallback":
            if behavior_action is None:
                raise ValueError("behavior_action is required for behavior_fallback")
            if raw_hard > self.config.hard_safety_tolerance:
                action = get_correction()
            else:
                action = (
                    np.clip(
                        np.asarray(behavior_action, dtype=np.float32), -1.0, 1.0
                    )
                    if weight >= 1.0
                    else raw
                )
        elif mode == "simplex_switch":
            action = (
                get_backup()
                if weight >= 1.0 or raw_hard > self.config.hard_safety_tolerance
                else raw
            )
        elif mode == "support_aware":
            if raw_hard > self.config.hard_safety_tolerance:
                action = get_correction()
                weight = 1.0
            elif weight <= 0.0:
                action = raw
            else:
                action = raw + weight * (get_backup() - raw)
        elif mode == "network_support_aware":
            if self.network_layer is None:
                raise ValueError("network_layer is required for network_support_aware")
            raw_network = self.network_layer.network_result(env, raw)
            network_backup = self.network_layer.project(env, get_backup()).action
            if raw_hard > self.config.hard_safety_tolerance or not raw_network.feasible:
                action = network_backup
                weight = 1.0
            else:
                action = raw + weight * (network_backup - raw)
        else:
            raise ValueError(f"unknown runtime-assurance mode: {mode}")
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)

        # Storage actions use a signed, piecewise charge/discharge decoder.
        # Consequently, a convex blend of two individually feasible actions is
        # not guaranteed to remain feasible.  Every non-raw assurance mode is
        # therefore audited once more after blending or switching, and the
        # physical veto has final authority.
        if (
            float(dispatch_split(env, action)["hard_safety_cost"])
            > self.config.hard_safety_tolerance
        ):
            action = np.clip(
                np.asarray(self.fixed_layer.project(env, action).action),
                -1.0,
                1.0,
            ).astype(np.float32)

        # A blend toward a network-feasible backup can likewise leave a
        # non-convex candidate set.  Re-run the network selector on the blended
        # action so the network-aware mode reports its actual final action.
        if mode == "network_support_aware" and self.network_layer is not None:
            if not self.network_layer.network_result(env, action).feasible:
                action = np.clip(
                    np.asarray(self.network_layer.project(env, action).action),
                    -1.0,
                    1.0,
                ).astype(np.float32)
        return self._decision(env, raw, action, mode, risk_score, weight, raw_hard)

    def _decision(
        self,
        env: IntegratedEnergyEnv,
        raw: np.ndarray,
        action: np.ndarray,
        mode: str,
        risk_score: float,
        weight: float,
        raw_hard: float,
    ) -> RuntimeAssuranceDecision:
        corrected = dispatch_split(env, action)
        distance = float(np.linalg.norm(np.asarray(action) - raw))
        return RuntimeAssuranceDecision(
            action=np.asarray(action, dtype=np.float32),
            mode=mode,
            risk_score=float(risk_score),
            risk_weight=float(weight),
            intervened=bool(distance > 1e-6),
            projection_distance_l2=distance,
            raw_hard_safety_cost=float(raw_hard),
            corrected_hard_safety_cost=float(corrected["hard_safety_cost"]),
        )


from __future__ import annotations

from dataclasses import dataclass
import time

import numpy as np

from src.envs.integrated_energy_env import IntegratedEnergyEnv, encode_dispatch_action
from src.optimization.deterministic_dispatch import solve_dispatch_day
from src.safety.projection import dispatch_split


@dataclass(frozen=True)
class BackupDecision:
    action: np.ndarray
    status: str
    hard_safety_cost: float
    solve_time_ms: float


class OneStepModelBackupController:
    """Independent one-step model-based backup for runtime assurance.

    Unlike a minimum-distance feasibility projection, the backup is computed
    independently of the learned action. It therefore supplies a meaningful
    correction direction even when the learned proposal is immediately feasible
    but weakly supported by the offline data.
    """

    def action(self, env: IntegratedEnergyEnv) -> BackupDecision:
        tic = time.perf_counter()
        try:
            row = env.frame.iloc[[env._absolute_index()]].copy()
            result = solve_dispatch_day(
                row,
                env.system_config,
                env.cost_config,
                initial_battery_soc_mwh=env.battery_soc_mwh,
                initial_thermal_soc_mwh_th=env.thermal_soc_mwh_th,
                enforce_terminal_soc=False,
            )
            if result.status == "optimal" and not result.frame.empty:
                candidate = encode_dispatch_action(
                    result.frame.iloc[0], env.system_config
                )
                split = dispatch_split(env, candidate)
                return BackupDecision(
                    action=np.clip(candidate, -1.0, 1.0).astype(np.float32),
                    status="optimal",
                    hard_safety_cost=float(split["hard_safety_cost"]),
                    solve_time_ms=float((time.perf_counter() - tic) * 1000.0),
                )
        except Exception:
            pass
        candidate = np.asarray([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        split = dispatch_split(env, candidate)
        return BackupDecision(
            action=candidate,
            status="conservative_fallback",
            hard_safety_cost=float(split["hard_safety_cost"]),
            solve_time_ms=float((time.perf_counter() - tic) * 1000.0),
        )


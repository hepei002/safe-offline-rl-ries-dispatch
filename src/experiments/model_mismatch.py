from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.policies.common import storage_bounds


@dataclass(frozen=True)
class MismatchSpec:
    name: str
    load_actual_multiplier: float = 1.0
    renewable_actual_multiplier: float = 1.0
    cop_actual_multiplier: float = 1.0
    chp_parameter_multiplier: float = 1.0
    storage_parameter_multiplier: float = 1.0
    sensor_noise_relative_std: float = 0.0


def make_deployment_model(
    nominal_frame: pd.DataFrame,
    nominal_system_config: dict,
    spec: MismatchSpec,
    *,
    seed: int,
) -> tuple[pd.DataFrame, dict]:
    """Create the hidden deployment model while retaining a nominal safety model."""

    rng = np.random.default_rng(seed)
    actual_frame = nominal_frame.copy()
    actual_frame["electric_load_mw"] *= float(spec.load_actual_multiplier)
    actual_frame["heat_load_mw_th"] *= float(spec.load_actual_multiplier)
    for column in ["pv_available_mw", "wind_available_mw"]:
        actual_frame[column] *= float(spec.renewable_actual_multiplier)
        actual_frame[column] = actual_frame[column].clip(lower=0.0)
    actual_frame["cop_ashp_radiator"] *= float(spec.cop_actual_multiplier)
    actual_frame["cop_ashp_radiator"] = actual_frame["cop_ashp_radiator"].clip(lower=1.0)

    if spec.sensor_noise_relative_std > 0.0:
        for column in [
            "electric_load_mw",
            "heat_load_mw_th",
            "pv_available_mw",
            "wind_available_mw",
        ]:
            noise = rng.normal(0.0, float(spec.sensor_noise_relative_std), len(actual_frame))
            actual_frame[column] = (actual_frame[column] * (1.0 + noise)).clip(lower=0.0)

    actual_system = deepcopy(nominal_system_config)
    chp_multiplier = float(spec.chp_parameter_multiplier)
    actual_system["chp"]["electric_efficiency_lhv"] *= chp_multiplier
    actual_system["chp"]["heat_to_power_ratio"] *= chp_multiplier
    actual_system["chp"]["heat_capacity_mw_th"] *= chp_multiplier

    storage_multiplier = float(spec.storage_parameter_multiplier)
    for storage_name, capacity_key in [
        ("battery", "energy_capacity_mwh"),
        ("thermal_storage", "energy_capacity_mwh_th"),
    ]:
        storage = actual_system[storage_name]
        storage[capacity_key] *= storage_multiplier
        storage["charge_efficiency"] = float(
            np.clip(storage["charge_efficiency"] * storage_multiplier, 0.5, 1.0)
        )
        storage["discharge_efficiency"] = float(
            np.clip(storage["discharge_efficiency"] * storage_multiplier, 0.5, 1.0)
        )
    return actual_frame, actual_system


def synchronize_nominal_safety_state(
    safety_env: IntegratedEnergyEnv,
    deployment_env: IntegratedEnergyEnv,
    *,
    sensor_noise_relative_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> None:
    """Synchronize time and measured SOC, without revealing hidden parameters."""

    safety_env.start_index = deployment_env.start_index
    safety_env.current_step = deployment_env.current_step
    generator = rng or np.random.default_rng(0)
    battery = float(deployment_env.battery_soc_mwh)
    thermal = float(deployment_env.thermal_soc_mwh_th)
    if sensor_noise_relative_std > 0.0:
        battery *= 1.0 + float(generator.normal(0.0, sensor_noise_relative_std))
        thermal *= 1.0 + float(generator.normal(0.0, sensor_noise_relative_std))
    (battery_low, battery_high), (thermal_low, thermal_high) = storage_bounds(
        safety_env.system_config
    )
    safety_env.battery_soc_mwh = float(np.clip(battery, battery_low, battery_high))
    safety_env.thermal_soc_mwh_th = float(np.clip(thermal, thermal_low, thermal_high))


def default_mismatch_specs() -> list[MismatchSpec]:
    specs = [MismatchSpec(name="matched")]
    for value in [0.05, 0.10, 0.20]:
        specs.append(
            MismatchSpec(
                name=f"load_underforecast_{int(value * 100)}",
                load_actual_multiplier=1.0 + value,
            )
        )
    for value in [0.10, 0.20, 0.30]:
        specs.append(
            MismatchSpec(
                name=f"renewable_overforecast_{int(value * 100)}",
                renewable_actual_multiplier=1.0 - value,
            )
        )
    for value in [0.05, 0.10, 0.20]:
        specs.append(
            MismatchSpec(
                name=f"cop_overestimate_{int(value * 100)}",
                cop_actual_multiplier=1.0 - value,
            )
        )
    for value in [0.10, 0.20]:
        specs.append(
            MismatchSpec(
                name=f"storage_overestimate_{int(value * 100)}",
                storage_parameter_multiplier=1.0 - value,
            )
        )
    specs.append(
        MismatchSpec(
            name="compound_mismatch",
            load_actual_multiplier=1.15,
            renewable_actual_multiplier=0.80,
            cop_actual_multiplier=0.85,
            chp_parameter_multiplier=0.90,
            storage_parameter_multiplier=0.85,
            sensor_noise_relative_std=0.03,
        )
    )
    return specs


def nominal_controller_observation(
    safety_env: IntegratedEnergyEnv,
    deployment_env: IntegratedEnergyEnv,
    *,
    sensor_noise_relative_std: float = 0.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Shared policy/risk/safety information, with hidden plant parameters excluded.

    Nominal exogenous forecasts and nominal normalization are used; only time
    and measured storage energy are synchronized from the deployment state.
    """
    synchronize_nominal_safety_state(
        safety_env, deployment_env,
        sensor_noise_relative_std=sensor_noise_relative_std, rng=rng,
    )
    return safety_env._observation().copy()


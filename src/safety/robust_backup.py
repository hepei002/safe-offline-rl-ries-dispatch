"""Fixed conservative-model comparator with an explicit adequacy diagnostic.

Engineering bounds are assumptions, not learned confidence intervals. This
controller never reads the hidden deployment environment. It does not certify
AC feeder limits or prove recursive feasibility.
"""
from copy import deepcopy
from dataclasses import dataclass
import time
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv,encode_dispatch_action
from src.optimization.deterministic_dispatch import solve_dispatch_day
from src.experiments.terminal_accounting import inventory_values
from src.safety.projection import dispatch_split


@dataclass(frozen=True)
class RobustEnvelope:
    load_error_upper: float=.20
    renewable_error_lower: float=.30
    cop_error_lower: float=.20
    chp_parameter_error_lower: float=.10
    storage_efficiency_error_lower: float=.20
    exogenous_relative_noise_bound: float=.09
    soc_measurement_relative_error_bound: float=.09

    def __post_init__(self):
        if any(not 0<=float(v)<1 for v in self.__dict__.values()):
            raise ValueError('uncertainty fractions must be in [0,1)')


@dataclass(frozen=True)
class RobustBackupDecision:
    action: np.ndarray
    status: str
    nominal_hard_shortfall: float
    conservative_hard_shortfall: float
    solve_time_ms: float


def conservative_environment(nominal: IntegratedEnergyEnv,envelope: RobustEnvelope):
    row=nominal.frame.iloc[[nominal._absolute_index()]].copy()
    row[['electric_load_mw','heat_load_mw_th']]*=(1+envelope.load_error_upper)*(1+envelope.exogenous_relative_noise_bound)
    row[['pv_available_mw','wind_available_mw']]*=(1-envelope.renewable_error_lower)*(1-envelope.exogenous_relative_noise_bound)
    row['cop_ashp_radiator']=(row.cop_ashp_radiator*(1-envelope.cop_error_lower)).clip(lower=1)
    system=deepcopy(nominal.system_config)
    for key in ['electric_efficiency_lhv','heat_to_power_ratio','heat_capacity_mw_th']:
        system['chp'][key]*=1-envelope.chp_parameter_error_lower
    for name in ['battery','thermal_storage']:
        for key in ['charge_efficiency','discharge_efficiency']:
            system[name][key]=max(.5,system[name][key]*(1-envelope.storage_efficiency_error_lower))
    worst=IntegratedEnergyEnv(row,system,nominal.cost_config,episode_hours=1,start_index=0)
    worst.reset(seed=0)
    # A lower energy estimate is conservative for both available discharge and
    # charging headroom. Nominal capacity is an upper bound by assumption.
    worst.battery_soc_mwh=nominal.battery_soc_mwh/(1+envelope.soc_measurement_relative_error_bound)
    worst.thermal_soc_mwh_th=nominal.thermal_soc_mwh_th/(1+envelope.soc_measurement_relative_error_bound)
    return worst


class FixedRobustBackup:
    def __init__(self,envelope=None):self.envelope=envelope or RobustEnvelope()

    def action(self,nominal):
        tic=time.perf_counter();worst=conservative_environment(nominal,self.envelope)
        values=inventory_values(nominal.system_config,nominal.cost_config)
        status='optimized'
        try:
            result=solve_dispatch_day(worst.frame,worst.system_config,worst.cost_config,
                initial_battery_soc_mwh=worst.battery_soc_mwh,
                initial_thermal_soc_mwh_th=worst.thermal_soc_mwh_th,
                enforce_terminal_soc=False,
                terminal_inventory_values=(values.battery_eur_per_mwh,values.heat_eur_per_mwh_th))
            proposed=encode_dispatch_action(result.frame.iloc[0],worst.system_config)
        except RuntimeError:
            proposed=np.array([1,1,-1,-1],dtype=np.float32);status='solver_failure_fallback'
        # Replay the encoded command under exactly the nonlinear signed-storage
        # decoder used by the environment. Do not trust LP objective alone.
        candidates=[np.asarray(proposed,dtype=np.float32),np.array([1,1,-1,-1],dtype=np.float32)]
        evaluated=[(float(dispatch_split(worst,a)['hard_safety_cost']),a) for a in candidates]
        # Prefer the economic solve whenever it satisfies the same numerical
        # tolerance; use maximum supply only if it materially improves adequacy.
        h,action=evaluated[0]
        if h>1e-6 and evaluated[1][0]<h-1e-6:
            h,action=evaluated[1];status='supply_fallback'
        if h>1e-6:status+=':conservative_shortfall'
        return RobustBackupDecision(action,status,float(dispatch_split(nominal,action)['hard_safety_cost']),
            h,(time.perf_counter()-tic)*1000)

"""Explicit-direction nominal/adverse-model lookahead comparators.

This is an engineering comparator, not a claimed new controller. Capacity
uncertainty is handled with a common usable-inventory window. Future nominal
forecasts may be supplied, but hidden actual trajectories are never read.
"""
from copy import deepcopy
from dataclasses import dataclass
import time
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv,encode_dispatch_action
from src.optimization.physical_dispatch_milp import solve_physical_dispatch
from src.experiments.terminal_accounting import inventory_values
from src.safety.robust_backup import RobustEnvelope
from src.safety.projection import dispatch_split


def zero_envelope():return RobustEnvelope(**{k:0. for k in RobustEnvelope.__dataclass_fields__})


def common_inventory_window(storage,capacity_key,capacity_lower_factor):
    capacity=float(storage[capacity_key])
    lower=float(storage['soc_min'])*capacity
    upper=float(storage['soc_max'])*capacity*float(capacity_lower_factor)
    if not 0<capacity_lower_factor<=1 or upper<=lower:
        raise ValueError('empty common inventory window or invalid capacity lower bound')
    return lower,upper


def planning_environment(nominal,envelope,capacity_lower_factor,horizon_hours):
    if horizon_hours<1:raise ValueError('positive planning horizon required')
    start=nominal._absolute_index();end=min(start+horizon_hours,len(nominal.frame))
    frame=nominal.frame.iloc[start:end].copy()
    frame[['electric_load_mw','heat_load_mw_th']]*=(1+envelope.load_error_upper)*(1+envelope.exogenous_relative_noise_bound)
    frame[['pv_available_mw','wind_available_mw']]*=(1-envelope.renewable_error_lower)*(1-envelope.exogenous_relative_noise_bound)
    frame['cop_ashp_radiator']=(frame.cop_ashp_radiator*(1-envelope.cop_error_lower)).clip(lower=1)
    system=deepcopy(nominal.system_config)
    for key in ['electric_efficiency_lhv','heat_to_power_ratio','heat_capacity_mw_th']:
        system['chp'][key]*=1-envelope.chp_parameter_error_lower
    initial=[]
    for name,capacity_key,energy in [('battery','energy_capacity_mwh',nominal.battery_soc_mwh),
            ('thermal_storage','energy_capacity_mwh_th',nominal.thermal_soc_mwh_th)]:
        storage=system[name]
        low,high=common_inventory_window(storage,capacity_key,capacity_lower_factor)
        # Common lower usable energy: max(0, measured lower energy - largest
        # possible physical minimum). Lower clipping of a nominal SOC sensor
        # cannot create positive usable inventory in this construction.
        usable=max(0.,energy/(1+envelope.soc_measurement_relative_error_bound)-low)
        energy_lower=low+min(usable,high-low)
        storage['soc_max']=high/float(storage[capacity_key])
        for key in ['charge_efficiency','discharge_efficiency']:
            storage[key]=max(.5,storage[key]*(1-envelope.storage_efficiency_error_lower))
        initial.append(energy_lower)
    shadow=IntegratedEnergyEnv(frame,system,nominal.cost_config,episode_hours=len(frame));shadow.reset(seed=0)
    shadow.battery_soc_mwh,shadow.thermal_soc_mwh_th=initial
    return shadow


@dataclass(frozen=True)
class PhysicalBackupDecision:
    action: np.ndarray
    status: str
    nominal_hard_shortfall: float
    conservative_hard_shortfall: float
    planned_future_electric_unserved_mwh: float
    planned_future_heat_unserved_mwh_th: float
    planned_horizon_hours: int
    solve_time_ms: float
    planned_first_battery_mwh: float
    planned_first_heat_mwh_th: float


class PhysicalBackupController:
    def __init__(self,*,horizon_hours=1,envelope=None,capacity_lower_factor=1.):
        if int(horizon_hours)!=horizon_hours or horizon_hours<1:raise ValueError('invalid horizon')
        if not 0<capacity_lower_factor<=1:raise ValueError('invalid capacity lower factor')
        self.horizon_hours=int(horizon_hours)
        self.envelope=envelope if envelope is not None else zero_envelope()
        self.capacity_lower_factor=float(capacity_lower_factor)

    def action(self,nominal,*,previous_chp_electric_mw=None,previous_heat_pump_heat_mw_th=None):
        tic=time.perf_counter()
        shadow=planning_environment(nominal,self.envelope,self.capacity_lower_factor,self.horizon_hours)
        values=inventory_values(nominal.system_config,nominal.cost_config)
        # Solver failure is explicit. A failed solve must not be relabelled a
        # certified fallback or silently replaced with a different objective.
        result=solve_physical_dispatch(shadow.frame,shadow.system_config,shadow.cost_config,
            initial_battery_soc_mwh=shadow.battery_soc_mwh,initial_thermal_soc_mwh_th=shadow.thermal_soc_mwh_th,
            enforce_terminal_soc=False,terminal_inventory_values=(values.battery_eur_per_mwh,values.heat_eur_per_mwh_th),
            previous_chp_electric_mw=previous_chp_electric_mw,
            previous_heat_pump_heat_mw_th=previous_heat_pump_heat_mw_th)
        first=result.frame.iloc[0];action=encode_dispatch_action(first,shadow.system_config)
        hard=float(dispatch_split(shadow,action)['hard_safety_cost'])
        status='optimal' if hard<=1e-6 else 'optimal_with_modeled_shortfall'
        return PhysicalBackupDecision(action,status,float(dispatch_split(nominal,action)['hard_safety_cost']),hard,
            float(result.frame.electric_shedding_mw.sum()),float(result.frame.heat_shedding_mw_th.sum()),
            len(shadow.frame),(time.perf_counter()-tic)*1000,float(first.battery_soc_mwh),
            float(first.thermal_soc_mwh_th))

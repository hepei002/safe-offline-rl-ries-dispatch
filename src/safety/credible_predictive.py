"""Causal belief-preserving finite-episode correction with an upper-cost ledger.

Conditional research controller, not universal/AC/hydraulic safety. It refuses
changing forecasts/configuration, skipped steps, inconsistent meters and
unsupported numerical errors rather than silently rebuilding a larger prior.
"""
from dataclasses import dataclass
import hashlib
import json
import time
import numpy as np
import pandas as pd
from src.envs.integrated_energy_env import encode_dispatch_action
from src.optimization.credible_storage_dispatch import solve_credible_dispatch
from src.safety.robust_backup import RobustEnvelope
from src.safety.storage_belief import initial_belief,propagate_storage,condition_on_meter


@dataclass(frozen=True)
class CredibleControlDecision:
    action: np.ndarray
    plan: object
    initial_upper_budget_eur: object
    remaining_upper_budget_after_eur: object
    spent_upper_eur: float
    ledger_active: bool
    decision_ms: float


class CrediblePredictiveController:
    def __init__(self,*,horizon_hours=24,envelope=None,capacity_lower_factor=.8,
                 relative_cost_budget=.05,persistent_belief=True,enable_ledger=True,
                 power_rounding_bound=1e-5,numerical_budget_reserve_eur_per_hour=.001):
        if not isinstance(horizon_hours,int) or not 1<=horizon_hours<=24:raise ValueError('horizon 1..24 required')
        if enable_ledger and (not persistent_belief or horizon_hours!=24):
            raise ValueError('episode ledger requires persistent belief and full remaining 24h permission')
        if not np.isfinite(numerical_budget_reserve_eur_per_hour) or numerical_budget_reserve_eur_per_hour<0:
            raise ValueError('finite nonnegative numerical budget reserve required')
        self.horizon_hours=horizon_hours;self.envelope=envelope if envelope is not None else RobustEnvelope()
        self.capacity_lower_factor=capacity_lower_factor;self.relative_cost_budget=relative_cost_budget
        self.persistent_belief=persistent_belief;self.enable_ledger=enable_ledger
        self.power_rounding_bound=power_rounding_bound;self.numeric_reserve=numerical_budget_reserve_eur_per_hour
        self.reset()

    def reset(self):
        self.step=None;self.beliefs={};self.last_plan=None;self.frozen_information=None
        self.initial_budget=None;self.remaining_budget=None;self.spent_upper=0.;self.episode_certified=True

    def _information_hash(self,nominal):
        first=nominal.start_index;last=first+nominal.episode_hours
        fields=['electric_load_mw','heat_load_mw_th','pv_available_mw','wind_available_mw','cop_ashp_radiator']
        if 'electricity_import_price_eur_per_mwh' in nominal.frame:fields+=['electricity_import_price_eur_per_mwh']
        frame=nominal.frame.iloc[first:last][fields]
        return hashlib.sha256(pd.util.hash_pandas_object(frame,index=True).to_numpy().tobytes()
            +json.dumps([nominal.system_config,nominal.cost_config],sort_keys=True).encode()).hexdigest()

    def action(self,nominal,*,proposal=None,previous_chp_electric_mw=None,previous_heat_pump_heat_mw_th=None):
        tic=time.perf_counter();step=nominal.current_step;remaining=nominal.episode_hours-step
        if not 1<=remaining<=24:raise ValueError('unfinished episode of at most 24 hours required')
        information=self._information_hash(nominal)
        if self.step is None:
            if step!=0:raise ValueError('controller must initialize at first decision')
            self.frozen_information=information
        elif step!=self.step+1:raise ValueError('skipped/repeated controller decision; reset explicitly for a new episode')
        elif information!=self.frozen_information:raise ValueError('forecast/configuration changed outside the frozen episode contract')
        if step and (previous_chp_electric_mw is None or previous_heat_pump_heat_mw_th is None):
            raise ValueError('previous measured CHP/HP outputs required for ramp safety')
        e=self.envelope
        for name,capacity,attr,loss,charge,discharge in [
            ('battery','energy_capacity_mwh','battery_soc_mwh','hourly_self_discharge','battery_charge_mw','battery_discharge_mw'),
            ('thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th','hourly_heat_loss','thermal_charge_mw_th','thermal_discharge_mw_th')]:
            s=nominal.system_config[name];reported=getattr(nominal,attr)
            if self.step is None or not self.persistent_belief:
                belief=initial_belief(s,capacity,reported,self.capacity_lower_factor,e.soc_measurement_relative_error_bound)
            else:
                first=self.last_plan.frame.iloc[0]
                eta_c_lo=max(.5,s['charge_efficiency']*(1-e.storage_efficiency_error_lower))
                eta_d_lo=max(.5,s['discharge_efficiency']*(1-e.storage_efficiency_error_lower))
                prediction=propagate_storage(self.beliefs[name],charge=max(0.,first[charge]),discharge=max(0.,first[discharge]),
                    retention=1-s[loss],eta_c_lower=eta_c_lo,eta_c_upper=s['charge_efficiency'],
                    eta_d_lower=eta_d_lo,eta_d_upper=s['discharge_efficiency'],
                    energy_rounding_bound=self.power_rounding_bound/eta_d_lo+1e-10)
                belief=condition_on_meter(prediction,reported,e.soc_measurement_relative_error_bound,
                    s['soc_min']*s[capacity],s['soc_max']*s[capacity],soc_min=s['soc_min'],soc_max=s['soc_max'])
            self.beliefs[name]=belief
        start=nominal._absolute_index();h=min(remaining,self.horizon_hours)
        budget=None
        if self.enable_ledger and self.remaining_budget is not None and self.episode_certified:
            budget=self.remaining_budget-remaining*self.numeric_reserve
        result=solve_credible_dispatch(nominal.frame.iloc[start:start+h],nominal.system_config,nominal.cost_config,
            reported_battery_mwh=nominal.battery_soc_mwh,reported_heat_mwh_th=nominal.thermal_soc_mwh_th,
            envelope=e,capacity_lower_factor=self.capacity_lower_factor,
            previous_chp_electric_mw=previous_chp_electric_mw,previous_heat_pump_heat_mw_th=previous_heat_pump_heat_mw_th,
            proposal=proposal,relative_cost_budget=self.relative_cost_budget,initial_state_vertices=self.beliefs,
            absolute_upper_budget_eur=budget,power_rounding_bound=self.power_rounding_bound)
        if self.episode_certified and self.step is not None and self.enable_ledger and not result.all_horizon_supply_certified:
            raise RuntimeError('previously certified shrinking-horizon plan lost feasibility; audit assumptions/numerics')
        self.episode_certified &= result.all_horizon_supply_certified
        if self.enable_ledger and self.step is None and self.episode_certified:
            self.initial_budget=result.allowed_upper_cost_eur+remaining*self.numeric_reserve
            self.remaining_budget=self.initial_budget
        action=encode_dispatch_action(result.frame.iloc[0],nominal.system_config)
        first=result.frame.iloc[0];s=nominal.system_config
        issued=np.array([(float(action[0])+1)*.5*s['chp']['electric_capacity_mw'],
            (float(action[1])+1)*.5*s['heat_pump']['heat_capacity_mw_th'],
            max(float(action[2]),0)*s['battery']['charge_power_mw']-max(-float(action[2]),0)*s['battery']['discharge_power_mw'],
            max(float(action[3]),0)*s['thermal_storage']['charge_power_mw_th']-max(-float(action[3]),0)*s['thermal_storage']['discharge_power_mw_th']])
        planned=np.array([first.chp_electric_mw,first.heat_pump_heat_mw_th,first.battery_charge_mw-first.battery_discharge_mw,
            first.thermal_charge_mw_th-first.thermal_discharge_mw_th])
        if np.max(np.abs(issued-planned))>self.power_rounding_bound+1e-10:
            raise RuntimeError('encoded command exceeds declared numerical power bound')
        bill=float(first.stage_upper_cost_eur);self.spent_upper+=bill
        active=self.enable_ledger and self.episode_certified
        if active:
            self.remaining_budget-=bill
            if self.remaining_budget < -max(.01,remaining*self.numeric_reserve):raise RuntimeError('upper-cost ledger overspent')
        self.last_plan=result;self.step=step
        return CredibleControlDecision(action,result,self.initial_budget,self.remaining_budget,self.spent_upper,active,
            (time.perf_counter()-tic)*1000)

"""V2.1 controller: unchanged physical model with audited MIP primal refinement.

After initial hard admission, cached_lp never requests another MILP. This is
a structural property, not a measured speedup or a hard real-time guarantee.
The selected sector need not contain the global minimum correction.
"""
from dataclasses import dataclass,replace
import time
import numpy as np
from src.envs.integrated_energy_env import encode_dispatch_action
from src.safety.credible_predictive import CrediblePredictiveController
from src.safety.storage_belief import initial_belief,propagate_storage,condition_on_meter
from src.optimization.credible_problem_v21 import build_credible_problem
from src.optimization.credible_planning_v2 import (economic_reference,full_mip_correction,cached_sector_correction,
    canonical_certificate,package_plan,PlanAuditFailure,PlanningFailure)


@dataclass(frozen=True)
class DecisionV21:
    action: np.ndarray
    plan: object
    initial_admitted: bool
    initial_upper_budget_eur: object
    remaining_upper_budget_after_eur: object
    spent_upper_eur: float
    ledger_active: bool
    decision_ms: float
    solve_history: list
    cached_fallback: bool


class CredibleControllerV21(CrediblePredictiveController):
    def __init__(self,*,strategy='cached_lp',lp_time_limit_s=10.,force_failure_steps=(),**kwargs):
        if strategy not in ['cached_lp','cached_only','mip','mpc']:raise ValueError('unknown V2 strategy')
        if not np.isfinite(lp_time_limit_s) or lp_time_limit_s<=0:raise ValueError('positive LP time limit required')
        self.strategy=strategy;self.lp_time_limit_s=lp_time_limit_s;self.force_failure_steps=set(force_failure_steps)
        super().__init__(horizon_hours=24,persistent_belief=True,enable_ledger=True,**kwargs)

    def reset(self):
        super().reset();self.initial_admitted=None;self.last_solver_history=[]

    def action(self,nominal,*,proposal=None,previous_chp_electric_mw=None,previous_heat_pump_heat_mw_th=None):
        tic=time.perf_counter();step=nominal.current_step;remaining=nominal.episode_hours-step
        if not 1<=remaining<=24:raise ValueError('unfinished episode up to 24 hours required')
        information=self._information_hash(nominal)
        if self.step is None:
            if step!=0:raise ValueError('initialize at first decision')
            self.frozen_information=information
        elif step!=self.step+1:raise ValueError('skipped/repeated decision')
        elif information!=self.frozen_information:raise ValueError('frozen forecast/configuration changed')
        if step and (previous_chp_electric_mw is None or previous_heat_pump_heat_mw_th is None):raise ValueError('previous measured outputs required')
        if self.strategy in ['cached_lp','mip'] and proposal is None:raise ValueError('proposal required for correction')
        e=self.envelope
        for name,capacity,attr,loss,charge,discharge in [
            ('battery','energy_capacity_mwh','battery_soc_mwh','hourly_self_discharge','battery_charge_mw','battery_discharge_mw'),
            ('thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th','hourly_heat_loss','thermal_charge_mw_th','thermal_discharge_mw_th')]:
            s=nominal.system_config[name];reported=getattr(nominal,attr)
            if self.step is None:belief=initial_belief(s,capacity,reported,self.capacity_lower_factor,e.soc_measurement_relative_error_bound)
            else:
                first=self.last_plan.frame.iloc[0];ec=max(.5,s['charge_efficiency']*(1-e.storage_efficiency_error_lower));ed=max(.5,s['discharge_efficiency']*(1-e.storage_efficiency_error_lower))
                prediction=propagate_storage(self.beliefs[name],charge=max(0.,first[charge]),discharge=max(0.,first[discharge]),
                    retention=1-s[loss],eta_c_lower=ec,eta_c_upper=s['charge_efficiency'],eta_d_lower=ed,eta_d_upper=s['discharge_efficiency'],
                    energy_rounding_bound=self.power_rounding_bound/ed+1e-10)
                belief=condition_on_meter(prediction,reported,e.soc_measurement_relative_error_bound,
                    s['soc_min']*s[capacity],s['soc_max']*s[capacity],soc_min=s['soc_min'],soc_max=s['soc_max'])
            self.beliefs[name]=belief
        start=nominal._absolute_index()
        problem=build_credible_problem(nominal.frame.iloc[start:start+remaining],nominal.system_config,nominal.cost_config,
            reported_battery_mwh=nominal.battery_soc_mwh,reported_heat_mwh_th=nominal.thermal_soc_mwh_th,envelope=e,
            capacity_lower_factor=self.capacity_lower_factor,initial_state_vertices=self.beliefs,
            previous_chp_electric_mw=previous_chp_electric_mw,previous_heat_pump_heat_mw_th=previous_heat_pump_heat_mw_th,
            power_rounding_bound=self.power_rounding_bound)
        reference=None;cached=None if self.last_plan is None else self.last_plan.frame.iloc[1:].copy()
        if self.step is None or self.strategy=='mpc' or not self.initial_admitted:
            try:reference=economic_reference(problem)
            except PlanningFailure:
                if cached is None or not self.initial_admitted:raise
                # A previous hard certificate supplies the fallback, but its
                # current posterior/budget rows are re-evaluated below.
                reference=None
        if self.step is None:
            if reference is None:raise PlanningFailure('no initial reference')
            self.initial_admitted=reference.all_horizon_supply_certified
            if self.initial_admitted:
                j=reference.selected_upper_cost_eur
                self.initial_budget=j+self.relative_cost_budget*max(abs(j),1.)+remaining*self.numeric_reserve
                self.remaining_budget=self.initial_budget
        if self.initial_admitted:budget=self.remaining_budget-remaining*self.numeric_reserve
        else:
            if reference is None:raise PlanningFailure('unadmitted case has no emergency reference')
            j=reference.selected_upper_cost_eur;budget=j+self.relative_cost_budget*max(abs(j),1.)
        if reference is not None and not reference.all_horizon_supply_certified:
            if self.initial_admitted:raise PlanAuditFailure('admitted shrinking-horizon plan lost hard feasibility')
            selected=reference
        else:
            candidate=reference.frame if (cached is None or not self.initial_admitted) and reference is not None else cached
            if self.strategy=='mpc' and reference is not None:
                frame,report=canonical_certificate(problem,reference.frame,budget=budget)
                selected=package_plan(problem,frame,report,'hard_feasible_plan','MILP',reference.reference_upper_cost_eur,budget,
                    reference.solver_calls,reference.solver_ms)
            elif self.strategy=='cached_only' or (self.strategy=='mpc' and reference is None):
                frame,report=canonical_certificate(problem,candidate,budget=budget)
                status='verified_cached_only' if self.strategy=='cached_only' else 'verified_cached_fallback_reference_unavailable'
                selected=package_plan(problem,frame,report,status,'cached',None,budget,0,0.)
            elif self.strategy=='mip':
                try:selected=full_mip_correction(problem,proposal,reference,budget)
                except (PlanningFailure,PlanAuditFailure):
                    frame,report=canonical_certificate(problem,candidate,budget=budget)
                    selected=package_plan(problem,frame,report,'verified_cached_fallback_mip_failure','cached',None,budget,0,0.)
            else:
                selected=cached_sector_correction(problem,proposal,candidate,budget,time_limit_s=self.lp_time_limit_s,
                    force_failure='injected_failure' if step in self.force_failure_steps else None)
        selected=replace(selected,solver_calls=len(problem.assembly.history),
            solver_ms=float(sum(x['elapsed_ms'] for x in problem.assembly.history)))
        self.episode_certified &= selected.all_horizon_supply_certified
        action=encode_dispatch_action(selected.frame.iloc[0],nominal.system_config)
        first=selected.frame.iloc[0];s=nominal.system_config
        issued=np.array([(float(action[0])+1)*.5*s['chp']['electric_capacity_mw'],(float(action[1])+1)*.5*s['heat_pump']['heat_capacity_mw_th'],
            max(float(action[2]),0)*s['battery']['charge_power_mw']-max(-float(action[2]),0)*s['battery']['discharge_power_mw'],
            max(float(action[3]),0)*s['thermal_storage']['charge_power_mw_th']-max(-float(action[3]),0)*s['thermal_storage']['discharge_power_mw_th']])
        requested=np.array([first.chp_electric_mw,first.heat_pump_heat_mw_th,first.battery_charge_mw-first.battery_discharge_mw,first.thermal_charge_mw_th-first.thermal_discharge_mw_th])
        if np.max(np.abs(issued-requested))>self.power_rounding_bound+1e-10:raise PlanAuditFailure('encoding exceeded declared power guard')
        bill=float(first.stage_upper_cost_eur);self.spent_upper+=bill
        active=bool(self.initial_admitted and self.episode_certified)
        if active:
            self.remaining_budget-=bill
            # A negative intermediate allowance can be valid when the suffix
            # contains inventory credits. Only the completed ledger must close.
            if remaining==1 and self.remaining_budget < -1e-3:raise PlanAuditFailure('completed upper-cost ledger overspent')
        self.last_plan=selected;self.step=step;self.last_solver_history=problem.assembly.history
        return DecisionV21(action,selected,bool(self.initial_admitted),self.initial_budget,self.remaining_budget,self.spent_upper,active,
            (time.perf_counter()-tic)*1000,list(problem.assembly.history),'fallback' in selected.status)

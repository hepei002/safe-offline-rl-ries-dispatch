"""Explicit forecast/truth separation for the historical-forecast control study.

This is a new experiment, not a wrapper which generates truth from forecasts.
No hidden trajectory or device parameter is supplied to a controller.
"""
from copy import deepcopy
from dataclasses import asdict
import json
import time

import numpy as np
import pandas as pd

from src.envs.integrated_energy_env import IntegratedEnergyEnv, ACTION_NAMES
from src.safety.credible_controller_v21 import CredibleControllerV21
from src.safety.storage_belief import BeliefInconsistencyError
from src.safety.physical_backup import PhysicalBackupController, zero_envelope
from src.optimization.credible_storage_dispatch import CrediblePhysicalInfeasibility
from src.optimization.credible_planning_v2 import PlanningFailure, PlanAuditFailure
from src.experiments.causal_forecast_diagnostic import FIELDS, existing_box_coverage
from src.experiments.terminal_accounting import inventory_values, endpoint_settlement
from scripts.evaluate_credible_filter_screen import point_in_belief
from scripts.evaluate_physical_backup_development import regularizers


MODES = dict(raw_nominal_mpc='raw', robust_mpc='mpc', cached_only='cached_only',
             mip_correction='mip', cached_lp_correction='cached_lp')
STORES = [('battery', 'energy_capacity_mwh', 'battery_soc_mwh', 'mw'),
          ('thermal_storage', 'energy_capacity_mwh_th', 'thermal_soc_mwh_th', 'mw_th')]


def deployment_plant(system, condition):
    plant = deepcopy(system)
    for name, capacity, _, _ in STORES:
        plant[name][capacity] *= condition['storage_capacity_factor']
        for eta in ['charge_efficiency', 'discharge_efficiency']:
            plant[name][eta] *= condition['storage_efficiency_factor']
    return plant


def storage_contract(system, plant, envelope, capacity_lower):
    for name, capacity, _, suffix in STORES:
        s, p = system[name], plant[name]
        if not capacity_lower*s[capacity]-1e-10 <= p[capacity] <= s[capacity]+1e-10:
            return False
        for eta in ['charge_efficiency', 'discharge_efficiency']:
            if not max(.5, s[eta]*(1-envelope.storage_efficiency_error_lower))-1e-10 <= p[eta] <= s[eta]+1e-10:
                return False
        for power in ['charge_power_'+suffix, 'discharge_power_'+suffix]:
            if p[power] != s[power]:
                return False
        loss = 'hourly_self_discharge' if name == 'battery' else 'hourly_heat_loss'
        if p[loss] != s[loss]:
            return False
    return True


def requested_storage_power(action, system, index, name, suffix):
    a = float(np.clip(action[index], -1., 1.))
    return max(a, 0)*system[name]['charge_power_'+suffix] - max(-a, 0)*system[name]['discharge_power_'+suffix]


def run_episode(forecast, truth, system, plant, cost, controller_name, envelope,
                *, capacity_lower=.8, relative_budget=.05, lp_time_limit_s=10.):
    """24-hour execution with unchanged fixed-origin forecasts and zero sensor error.

    Past executed CHP/HP outputs and clipped current energy reports are visible.
    After an explicitly recognized certification failure, use the declared
    conservative emergency controller for the rest of the episode, labeling
    every such action uncertified. Unexpected/programming errors propagate.
    """
    if controller_name not in MODES:
        raise ValueError('undeclared controller')
    if not forecast.index.equals(truth.index) or len(forecast) != 24:
        raise ValueError('aligned 24-hour frames required')
    environment_fields = FIELDS + ['temperature_c']
    for frame in [forecast, truth]:
        if not frame.index.is_unique or str(frame.index.tz) != 'UTC':
            raise ValueError('unique UTC hours required')
        if not np.isfinite(frame[environment_fields].to_numpy(float)).all() or (frame[FIELDS] < 0).any().any():
            raise ValueError('invalid exogenous inputs')
    actual = IntegratedEnergyEnv(truth[environment_fields], plant, cost, episode_hours=24)
    known = IntegratedEnergyEnv(forecast[environment_fields], system, cost, episode_hours=24)
    actual.reset(seed=0)
    known.reset(seed=0)
    coverage = existing_box_coverage(forecast, truth, asdict(envelope))
    external_covered = bool(coverage.to_numpy().all())
    store_covered = storage_contract(system, plant, envelope, capacity_lower)
    covered = external_covered and store_covered
    mode = MODES[controller_name]
    controller = None if mode == 'raw' else CredibleControllerV21(
        strategy=mode, envelope=envelope, capacity_lower_factor=capacity_lower,
        relative_cost_budget=0. if mode in ['mpc', 'cached_only'] else relative_budget,
        lp_time_limit_s=lp_time_limit_s)
    nominal_proposal = PhysicalBackupController(horizon_hours=24, envelope=zero_envelope(),
                                               capacity_lower_factor=1.)
    emergency = PhysicalBackupController(horizon_hours=24, envelope=envelope,
                                         capacity_lower_factor=capacity_lower)
    values = inventory_values(system, cost)
    initial = (actual.battery_soc_mwh, actual.thermal_soc_mwh_th)
    previous = None
    rows, plans = [], []
    failure = ''
    initial_admitted = False
    b0 = None
    for step in range(24):
        known.current_step = step
        pre_b, pre_h = actual.battery_soc_mwh, actual.thermal_soc_mwh_th
        for name, capacity, attr, _ in STORES:
            s = system[name]
            setattr(known, attr, float(np.clip(getattr(actual, attr), s['soc_min']*s[capacity], s['soc_max']*s[capacity])))
        kwargs = dict(previous_chp_electric_mw=None if previous is None else previous['chp_electric_mw'],
                      previous_heat_pump_heat_mw_th=None if previous is None else previous['heat_pump_heat_mw_th'])
        proposal = None
        tic = time.perf_counter()
        if mode in ['raw', 'mip', 'cached_lp']:
            proposal = nominal_proposal.action(known, **kwargs).action
        proposal_ms = (time.perf_counter()-tic)*1000
        decision = plan = None
        belief_ok = False
        reason = 'unfiltered' if mode == 'raw' else failure
        if mode == 'raw':
            action = proposal
        elif failure:
            action = emergency.action(known, **kwargs).action
        else:
            try:
                decision = controller.action(known, proposal=proposal, **kwargs)
                action, plan = decision.action, decision.plan
                reason = plan.status
                if step == 0:
                    initial_admitted = decision.initial_admitted
                    b0 = decision.initial_upper_budget_eur
                belief_ok = all(point_in_belief(controller.beliefs[n], [plant[n][cap], getattr(actual, attr)])
                                for n, cap, attr, _ in STORES)
                pf = plan.frame.copy().reset_index(names='plan_utc')
                pf['decision_step'] = step
                pf['planned_step'] = range(len(pf))
                plans.append(pf)
            except (BeliefInconsistencyError, CrediblePhysicalInfeasibility, PlanningFailure, PlanAuditFailure) as error:
                if covered and controller.initial_admitted:
                    raise AssertionError('covered admitted case lost certification') from error
                failure = type(error).__name__ + '_uncertified'
                reason = failure
                decision = plan = None
                action = emergency.action(known, **kwargs).action
        if action is None or not np.isfinite(action).all():
            raise ValueError('no executable action; retain failure rather than inventing one')
        _, reward, _, _, info = actual.step(action)
        d = info['dispatch']
        reg = regularizers(d, cost)
        settlement = endpoint_settlement(pre_b, pre_h, actual.battery_soc_mwh, actual.thermal_soc_mwh_th, values)
        stage = -float(reward) + reg + settlement
        ramp = False
        if previous is not None:
            for col, n, suffix in [('chp_electric_mw', 'chp', 'mw_per_hour'),
                                    ('heat_pump_heat_mw_th', 'heat_pump', 'mw_th_per_hour')]:
                delta = d[col]-previous[col]
                ramp |= delta > plant[n]['ramp_up_'+suffix]+1e-6 or -delta > plant[n]['ramp_down_'+suffix]+1e-6
        supply = d['electric_shedding_mw'] > 1e-6 or d['heat_shedding_mw_th'] > 1e-6
        balance = abs(d['electric_balance_residual_mw']) > 1e-6 or abs(d['heat_balance_residual_mw_th']) > 1e-6
        soc = any(d[attr] < plant[n]['soc_min']*plant[n][cap]-1e-6 or
                  d[attr] > plant[n]['soc_max']*plant[n][cap]+1e-6 for n, cap, attr, _ in STORES)
        hard = plan is not None and plan.first_supply_certified
        if covered and hard and (supply or balance or ramp or soc):
            raise AssertionError('conditional full physical certificate contradicted')
        if covered and hard and stage > float(plan.frame.iloc[0].stage_upper_cost_eur)+1e-3:
            raise AssertionError('conditional stage upper cost contradicted')
        history = [] if decision is None else decision.solve_history
        row = dict(step=step, raw_cost_eur=-float(reward), regularizer_eur=reg,
            actual_settled_stage_eur=stage, supply_unsafe=float(supply),
            joint_unsafe=float(supply or balance or ramp or soc), ramp_violation=float(ramp),
            soc_violation=float(soc), balance_violation=float(balance),
            electric_unserved_mwh=d['electric_shedding_mw'], heat_unserved_mwh_th=d['heat_shedding_mw_th'],
            external_hour_covered=float(coverage.iloc[step].all()), external_episode_covered=float(external_covered),
            storage_parameters_covered=float(store_covered), posterior_contains_actual=float(belief_ok),
            plan_available=float(plan is not None), first_certificate=float(hard), initial_admitted=float(initial_admitted),
            ledger_active=float(decision is not None and decision.ledger_active),
            stage_upper_eur=None if plan is None else float(plan.frame.iloc[0].stage_upper_cost_eur),
            initial_upper_budget_eur=b0,
            remaining_upper_budget_eur=None if decision is None else decision.remaining_upper_budget_after_eur,
            pre_actual_battery_mwh=pre_b, pre_actual_heat_mwh_th=pre_h,
            reported_battery_mwh=known.battery_soc_mwh, reported_heat_mwh_th=known.thermal_soc_mwh_th,
            previous_output_available=float(previous is not None),
            previous_chp_mw=None if previous is None else previous['chp_electric_mw'],
            previous_hp_mw_th=None if previous is None else previous['heat_pump_heat_mw_th'],
            proposal_queried=float(proposal is not None), proposal_ms=proposal_ms,
            correction_l1=None if proposal is None else float(np.abs(action-proposal).sum()),
            intervention=None if proposal is None else float(np.linalg.norm(action-proposal)>1e-6),
            decision_ms=None if decision is None else decision.decision_ms,
            milp_calls=sum(x['kind']=='MILP' for x in history), lp_calls=sum(x['kind']=='LP' for x in history),
            refinement_lp_calls=sum(x.get('purpose')=='fixed_mode_primal_refinement' for x in history),
            solver_history_json=json.dumps(history, sort_keys=True),
            cached_fallback=float(decision is not None and decision.cached_fallback),
            uncertified_fallback=float(bool(failure)), status=reason,
            beliefs_json=json.dumps({} if plan is None else {n:v.tolist() for n,v in controller.beliefs.items()}, sort_keys=True),
            residuals_json=json.dumps({} if plan is None else plan.residuals, sort_keys=True))
        for i, n in enumerate(ACTION_NAMES):
            row['issued_'+n] = float(action[i])
            row['proposed_'+n] = None if proposal is None else float(proposal[i])
        for n, v in d.items():
            row['realized_'+n] = float(v)
        for index, (name, _, _, suffix) in zip([2, 3], STORES):
            tag = 'battery' if name == 'battery' else 'thermal'
            request = requested_storage_power(action, system, index, name, suffix)
            executed = d[tag+'_charge_'+suffix]-d[tag+'_discharge_'+suffix]
            row[tag+'_requested_'+suffix] = request
            row[tag+'_executed_'+suffix] = executed
            row[tag+'_command_gap_'+suffix] = abs(request-executed)
            if store_covered and hard and abs(request-executed)>1e-6:
                raise AssertionError('covered store command was clipped despite hard plan')
        rows.append(row)
        previous = d
    f = pd.DataFrame(rows)
    settlement = endpoint_settlement(*initial, actual.battery_soc_mwh, actual.thermal_soc_mwh_th, values)
    total = float(f.raw_cost_eur.sum()+f.regularizer_eur.sum()+settlement)
    ledger_complete = bool(f.ledger_active.all())
    if covered and ledger_complete and total>float(b0)+1e-3:
        raise AssertionError('conditional complete budget contradicted')
    summary = dict(status='executed', hours=24, full_settled_cost_eur=total,
        raw_episode_cost_eur=float(f.raw_cost_eur.sum()), inventory_settlement_eur=settlement,
        regularizer_eur=float(f.regularizer_eur.sum()),
        electric_unserved_mwh=float(f.electric_unserved_mwh.sum()), heat_unserved_mwh_th=float(f.heat_unserved_mwh_th.sum()),
        supply_unsafe_rate=float(f.supply_unsafe.mean()), joint_unsafe_rate=float(f.joint_unsafe.mean()),
        battery_max_command_gap_mw=float(f.battery_command_gap_mw.max()),
        thermal_max_command_gap_mw_th=float(f.thermal_command_gap_mw_th.max()),
        external_episode_covered=external_covered, storage_parameters_covered=store_covered,
        initial_admitted=initial_admitted, day_budget_available=ledger_complete,
        initial_upper_budget_eur=None if b0 is None else float(b0),
        actual_above_predicted_budget=None if not ledger_complete else bool(total>float(b0)+1e-3),
        posterior_containment_hours=int(f.posterior_contains_actual.sum()),
        cached_fallback_hours=int(f.cached_fallback.sum()), uncertified_fallback_hours=int(f.uncertified_fallback.sum()),
        milp_calls=int(f.milp_calls.sum()), online_milp_calls=int(f.loc[f.step>0, 'milp_calls'].sum()),
        lp_calls=int(f.lp_calls.sum()), refinement_lp_calls=int(f.refinement_lp_calls.sum()))
    return summary, f, pd.concat(plans, ignore_index=True) if plans else pd.DataFrame()

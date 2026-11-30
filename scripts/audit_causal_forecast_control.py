"""Saved-plan algebra and independent carrier/cost audit; no optimizer rerun.

Shared command replay is supplemented by independent conservation/cost
reconstruction. This is not a field trial or a proof outside the model.
"""
from pathlib import Path
from copy import deepcopy
import argparse
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import case_inputs, sha
from scripts.audit_credible_v21 import audit_plan, near, contains_polygon
from scripts.audit_bdg2_physical_balances import reconstruct
from scripts.analyze_credible_filter_screen import audited_regularizer
from src.envs.integrated_energy_env import IntegratedEnergyEnv, ACTION_NAMES

FIELDS = ['electric_load_mw', 'heat_load_mw_th', 'pv_available_mw',
          'wind_available_mw', 'cop_ashp_radiator', 'temperature_c']
STORES = [('battery', 'energy_capacity_mwh', 'battery_soc_mwh', 'mw'),
          ('thermal_storage', 'energy_capacity_mwh_th', 'thermal_soc_mwh_th', 'mw_th')]


def flag(value):
    if str(value).lower() not in ['true', 'false', '0.0', '1.0', '0', '1']:
        raise ValueError('invalid boolean '+str(value))
    return str(value).lower() in ['true', '1.0', '1']


def coverage(forecast, truth, e):
    noise = e['exogenous_relative_noise_bound']
    covered = np.ones(24, dtype=bool)
    for c in ['electric_load_mw', 'heat_load_mw_th']:
        covered &= truth[c].to_numpy() >= forecast[c].to_numpy()*(1-noise)-1e-10
        covered &= truth[c].to_numpy() <= forecast[c].to_numpy()*(1+e['load_error_upper'])*(1+noise)+1e-10
    r = truth[['pv_available_mw', 'wind_available_mw']].sum(axis=1).to_numpy()
    n = forecast[['pv_available_mw', 'wind_available_mw']].sum(axis=1).to_numpy()
    covered &= r >= n*(1-e['renewable_error_lower'])*(1-noise)-1e-10
    covered &= r <= n*(1+noise)+1e-10
    cop, fc = truth.cop_ashp_radiator.to_numpy(), forecast.cop_ashp_radiator.to_numpy()
    covered &= (cop >= np.maximum(1., fc*(1-e['cop_error_lower']))-1e-10) & (cop <= np.maximum(1., fc)+1e-10)
    return covered


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('chunk'); a = parser.parse_args()
    root = ROOT/a.chunk
    protocol = json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    complete = json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
    if (root/'FAILED.json').exists(): raise ValueError('failed chunk cannot be certified as complete')
    if sha(root/'protocol.json') != complete['protocol_sha256']: raise ValueError('protocol differs')
    for name, digest in complete['output_sha256'].items():
        if sha(root/name) != digest: raise ValueError('committed output differs: '+name)
    for name, digest in protocol['source_sha256'].items():
        if sha(ROOT/name) != digest: raise ValueError('frozen source differs: '+name)
    paths = [Path(__file__), ROOT/'scripts/audit_credible_v21.py',
             ROOT/'scripts/audit_bdg2_physical_balances.py', ROOT/'scripts/analyze_credible_filter_screen.py']
    audit_sources = {str(p.relative_to(ROOT)):sha(p) for p in paths}
    case, cfg = protocol['case'], protocol['configuration']
    source, system, starts, _ = case_inputs(case)
    cost = yaml.safe_load((ROOT/cfg['cost_reference']).read_text(encoding='utf-8'))
    shared = yaml.safe_load((ROOT/cfg['envelope_reference']).read_text(encoding='utf-8'))
    e = shared['envelope']; declared = protocol['dates']; smoke = protocol['role'] == 'smoke only'
    conditions = cfg['plant_conditions'][:1] if smoke else cfg['plant_conditions']
    if not smoke and {x['start_utc'] for x in declared} != set(starts): raise ValueError('calendar differs')
    expected = {(d['start_utc'], c['name'], m) for d,c,m in itertools.product(declared, conditions, cfg['controllers'])}
    episodes = pd.read_csv(root/'episodes.csv', keep_default_na=False)
    keys = ['start_utc', 'plant_condition', 'controller']
    if len(episodes) != len(expected) or set(episodes[keys].itertuples(index=False, name=None)) != expected:
        raise ValueError('complete declared grid required')
    if not episodes.case.eq(case).all(): raise ValueError('mixed case identities')
    skipped = plan_count = 0; rows = []
    for d in declared:
        start = pd.Timestamp(d['start_utc']); target = pd.date_range(start, periods=24, freq='h')
        day = source.reindex(target)[FIELDS]
        yesterday, week = target-pd.Timedelta(days=1), target-pd.Timedelta(days=7)
        if (yesterday >= start).any() or (week >= start).any(): raise AssertionError('noncausal sources')
        prediction = pd.DataFrame(.5*source.reindex(yesterday)[FIELDS].to_numpy(float)
                                  +.5*source.reindex(week)[FIELDS].to_numpy(float), index=target, columns=FIELDS)
        eligible = flag(d['eligible'])
        for condition, mode in itertools.product(conditions, cfg['controllers']):
            identity = dict(start_utc=d['start_utc'], plant_condition=condition['name'], controller=mode)
            selected = episodes
            for n,v in identity.items(): selected = selected.loc[selected[n].eq(v)]
            summary = selected.iloc[0]
            if not eligible:
                if summary.status != 'ineligible_forecast' or int(summary.hours) != 0 or summary.reason != d['reason']:
                    raise ValueError('ineligible date replaced or executed')
                skipped += 1; continue
            if summary.status != 'executed' or int(summary.hours) != 24: raise ValueError('episode incomplete')
            if not np.isfinite(prediction.to_numpy()).all() or not np.isfinite(day.to_numpy()).all():
                raise ValueError('eligible source data invalid')
            plant = deepcopy(system)
            for n, cap, _, _ in STORES:
                plant[n][cap] *= condition['storage_capacity_factor']
                for eta in ['charge_efficiency', 'discharge_efficiency']: plant[n][eta] *= condition['storage_efficiency_factor']
            storage_ok = True
            for n, cap, _, _ in STORES:
                s,p = system[n],plant[n]
                storage_ok &= shared['storage_capacity_lower_factor']*s[cap]-1e-10 <= p[cap] <= s[cap]+1e-10
                for eta in ['charge_efficiency', 'discharge_efficiency']:
                    storage_ok &= max(.5,s[eta]*(1-e['storage_efficiency_error_lower']))-1e-10 <= p[eta] <= s[eta]+1e-10
            external_hours = coverage(prediction, day, e)
            name = f"{start:%Y%m%d}_{condition['name']}_{mode}.parquet"
            f = pd.read_parquet(root/'hourly'/name).sort_values('step').reset_index(drop=True)
            if list(f.step) != list(range(24)): raise ValueError('hourly grid differs')
            for field,value in dict(case=case,**identity).items():
                if not f[field].eq(value).all(): raise ValueError('hourly identity differs')
            for field in FIELDS: near(f['realized_'+field],day[field],'actual input '+field)
            near(f.external_hour_covered,external_hours.astype(float),'hourly exogenous coverage')
            near(f.external_episode_covered,float(external_hours.all()),'episode exogenous coverage')
            near(f.storage_parameters_covered,float(storage_ok),'storage coverage')
            ppath=root/'plans'/name; plans=pd.read_parquet(ppath) if ppath.exists() else pd.DataFrame()
            env=IntegratedEnergyEnv(day,plant,cost,episode_hours=24);env.reset(seed=0);last=None
            for _,r in f.iterrows():
                near([r.pre_actual_battery_mwh,r.pre_actual_heat_mwh_th],
                     [env.battery_soc_mwh,env.thermal_soc_mwh_th],'actual pre-inventory')
                for n,cap,attr,_ in STORES:
                    field='reported_battery_mwh' if n=='battery' else 'reported_heat_mwh_th'
                    report=np.clip(getattr(env,attr),system[n]['soc_min']*system[n][cap],system[n]['soc_max']*system[n][cap])
                    near(r[field],report,'clipped zero-error report')
                if r.plan_available:
                    beliefs=json.loads(r.beliefs_json)
                    member=all(contains_polygon(beliefs[n],[plant[n][cap],getattr(env,attr)]) for n,cap,attr,_ in STORES)
                    near(r.posterior_contains_actual,float(member),'posterior membership')
                    audit_plan(plans.loc[plans.decision_step.eq(r.step)],r,prediction,system,cost,e);plan_count+=1
                action=np.array([r['issued_'+n] for n in ACTION_NAMES],dtype=np.float32)
                _,reward,_,_,info=env.step(action);actual=info['dispatch']
                for k,v in actual.items(): near(r['realized_'+k],v,'issued-command replay '+k,1e-6)
                near(r.raw_cost_eur,-reward,'issued-command replay cost',1e-3)
                ramp=False
                if last is not None:
                    near([r.previous_chp_mw,r.previous_hp_mw_th],[last['chp_electric_mw'],last['heat_pump_heat_mw_th']],'measured preceding outputs')
                    for col,n,suf in [('chp_electric_mw','chp','mw_per_hour'),('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                        delta=actual[col]-last[col]
                        ramp |= delta>plant[n]['ramp_up_'+suf]+1e-6 or -delta>plant[n]['ramp_down_'+suf]+1e-6
                near(r.ramp_violation,float(ramp),'independent ramp event')
                for i,(n,_,_,suf) in zip([2,3],STORES):
                    tag='battery' if n=='battery' else 'thermal';v=np.clip(float(action[i]),-1.,1.)
                    request=max(v,0)*system[n]['charge_power_'+suf]-max(-v,0)*system[n]['discharge_power_'+suf]
                    executed=actual[tag+'_charge_'+suf]-actual[tag+'_discharge_'+suf]
                    near(r[tag+'_requested_'+suf],request,'decoded storage request')
                    near(r[tag+'_executed_'+suf],executed,'executed storage power')
                    near(r[tag+'_command_gap_'+suf],abs(request-executed),'storage command gap')
                    if storage_ok and r.first_certificate and abs(request-executed)>1e-6:
                        raise ValueError('covered storage command clipped')
                if r.ledger_active and r.step>0 and mode in ['cached_only','cached_lp_correction'] and not r.uncertified_fallback:
                    if r.milp_calls or (mode=='cached_lp_correction' and r.lp_calls>1): raise ValueError('online solver-count contract')
                last=actual
            for n in ['battery_soc_mwh','thermal_soc_mwh_th','chp_electric_mw','heat_pump_heat_mw_th']: f[n]=f['realized_'+n]
            physical=reconstruct(day,plant,cost,f)
            near(f.joint_unsafe.mean(),physical['audited_joint_unsafe_rate'],'independent joint events')
            near(f.supply_unsafe.mean(),physical['carrier_specific_supply_unsafe_rate'],'independent supply events')
            reg=audited_regularizer(f,day,plant,cost);near(f.regularizer_eur,reg,'independent regularizer',1e-6)
            vb=cost['costs']['electricity_import_eur_per_mwh']['base']/system['battery']['charge_efficiency']
            vh=cost['costs']['electricity_import_eur_per_mwh']['base']/(3*system['thermal_storage']['charge_efficiency'])
            settlement=vb*(plant['battery']['soc_initial']*plant['battery']['energy_capacity_mwh']-f.battery_soc_mwh.iloc[-1])+vh*(plant['thermal_storage']['soc_initial']*plant['thermal_storage']['energy_capacity_mwh_th']-f.thermal_soc_mwh_th.iloc[-1])
            full=float(f.raw_cost_eur.sum()+reg.sum()+settlement);near(full,f.actual_settled_stage_eur.sum(),'inventory telescope',1e-5)
            values=dict(full_settled_cost_eur=full,inventory_settlement_eur=settlement,
                electric_unserved_mwh=f.electric_unserved_mwh.sum(),heat_unserved_mwh_th=f.heat_unserved_mwh_th.sum(),
                joint_unsafe_rate=f.joint_unsafe.mean(),supply_unsafe_rate=f.supply_unsafe.mean(),
                battery_max_command_gap_mw=f.battery_command_gap_mw.max(),thermal_max_command_gap_mw_th=f.thermal_command_gap_mw_th.max(),
                uncertified_fallback_hours=f.uncertified_fallback.sum(),cached_fallback_hours=f.cached_fallback.sum())
            for k,v in values.items(): near(float(summary[k]),v,'summary '+k,1e-5)
            if external_hours.all() and storage_ok and flag(summary.day_budget_available) and full>float(summary.initial_upper_budget_eur)+1e-3:
                raise ValueError('covered full budget exceeded')
            rows.append(dict(**identity,independent_full_cost_eur=full,**physical))
        print(f'AUDITED FORECAST {case} {start.isoformat()}',flush=True)
    if complete['entries']!=len(episodes) or complete['executed_episodes']!=len(rows) or complete['ineligible_entries']!=skipped:
        raise ValueError('completion counts differ')
    for n,v in audit_sources.items():
        if sha(ROOT/n)!=v: raise ValueError('audit changed while running')
    out=ROOT/'analysis/causal_forecast_control_v1'/root.name;out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'episode_audit.csv',index=False)
    report=dict(status='PASSED complete declared grid; independent physical/cost and saved-plan audit',
        entries=len(episodes),executed_episodes=len(rows),ineligible_entries=skipped,hours=24*len(rows),plan_decisions=plan_count,
        protocol_sha256=sha(root/'protocol.json'),episodes_sha256=sha(root/'episodes.csv'),audit_source_sha256=audit_sources,
        limits='Exogenous undercoverage remains in primary outcomes. Shared command replay is supplemented by independent conservation/cost and plan algebra. No optimizer rerun, field/network validation, calibrated probability or unconditional safety claim.')
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__': main()

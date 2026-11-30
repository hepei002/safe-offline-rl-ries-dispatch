"""Same-information backup comparison, corrected decoder, 2018 only.

Nominal future profiles are constructed forecasts, not real forecast archives.
Hidden plant data are used only by simulator/auditor, never by the controller.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.physical_backup import PhysicalBackupController,zero_envelope,common_inventory_window
from src.safety.robust_backup import RobustEnvelope
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model,nominal_controller_observation
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol


def regularizers(d,cost):
    c=cost['costs']
    return (c.get('battery_throughput_eur_per_mwh',.1)*(d['battery_charge_mw']+d['battery_discharge_mw'])
        +c.get('thermal_throughput_eur_per_mwh_th',.1)*(d['thermal_charge_mw_th']+d['thermal_discharge_mw_th'])
        +c.get('heat_dump_penalty_eur_per_mwh_th',1.)*d['heat_dump_mw_th'])


def covered_state_and_model(known,actual,controller):
    """Privileged AUDIT ONLY. Its boolean never enters the decision rule."""
    env=controller.envelope;e=env.exogenous_relative_noise_bound
    nominal=known._current_row();truth=actual._current_row();s=known.system_config;t=actual.system_config
    checks=[truth[c]<=nominal[c]*(1+env.load_error_upper)*(1+e)+1e-9
            for c in ['electric_load_mw','heat_load_mw_th']]
    checks += [truth[c]+1e-9>=nominal[c]*(1-env.renewable_error_lower)*(1-e)
               for c in ['pv_available_mw','wind_available_mw']]
    checks += [truth.cop_ashp_radiator+1e-9>=max(1.,nominal.cop_ashp_radiator*(1-env.cop_error_lower))]
    for key in ['electric_efficiency_lhv','heat_to_power_ratio','heat_capacity_mw_th']:
        checks.append(t['chp'][key]+1e-9>=s['chp'][key]*(1-env.chp_parameter_error_lower))
    for device,key in [('chp','electric_capacity_mw'),('heat_pump','heat_capacity_mw_th')]:
        checks.append(abs(t[device][key]-s[device][key])<=1e-9)
    for name,capacity_key,attr,loss in [('battery','energy_capacity_mwh','battery_soc_mwh','hourly_self_discharge'),
            ('thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th','hourly_heat_loss')]:
        n=s[name];a=t[name];cap=n[capacity_key]
        checks += [controller.capacity_lower_factor*cap-1e-9<=a[capacity_key]<=cap+1e-9,
                   abs(a[loss]-n[loss])<=1e-12]
        for key in ['charge_efficiency','discharge_efficiency']:
            checks.append(a[key]+1e-9>=max(.5,n[key]*(1-env.storage_efficiency_error_lower)))
        for key in (['charge_power_mw','discharge_power_mw'] if name=='battery' else ['charge_power_mw_th','discharge_power_mw_th']):
            checks.append(abs(a[key]-n[key])<=1e-9)
        low,high=common_inventory_window(n,capacity_key,controller.capacity_lower_factor)
        lower_usable=min(high-low,max(0.,getattr(known,attr)/(1+env.soc_measurement_relative_error_bound)-low))
        true_usable=getattr(actual,attr)-a['soc_min']*a[capacity_key]
        checks.append(lower_usable<=true_usable+1e-6)
    return bool(all(checks))


def run_episode(nominal,system,cost,spec,controller,seed):
    af,ac=make_deployment_model(nominal,system,spec,seed=seed)
    actual=IntegratedEnergyEnv(af,ac,cost,episode_hours=24);actual.reset(seed=seed)
    known=IntegratedEnergyEnv(nominal,system,cost,episode_hours=24);known.reset(seed=seed)
    initial=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th);rng=np.random.default_rng(seed+104729)
    previous=None;records=[]
    for step in range(24):
        nominal_controller_observation(known,actual,sensor_noise_relative_std=spec.sensor_noise_relative_std,rng=rng)
        tic=time.perf_counter()
        decision=controller.action(known,
            previous_chp_electric_mw=None if previous is None else previous['chp_electric_mw'],
            previous_heat_pump_heat_mw_th=None if previous is None else previous['heat_pump_heat_mw_th'])
        decision_ms=(time.perf_counter()-tic)*1000
        covered=covered_state_and_model(known,actual,controller)
        _,reward,_,_,info=actual.step(decision.action);d=info['dispatch']
        ramp=False
        if previous is not None:
            for column,name,suffix in [('chp_electric_mw','chp','mw_per_hour'),
                    ('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                delta=d[column]-previous[column]
                ramp |= delta>ac[name]['ramp_up_'+suffix]+1e-6 or -delta>ac[name]['ramp_down_'+suffix]+1e-6
        soc_violation=any(d[column]<ac[name]['soc_min']*ac[name][key]-1e-6
            or d[column]>ac[name]['soc_max']*ac[name][key]+1e-6
            for column,name,key in [('battery_soc_mwh','battery','energy_capacity_mwh'),
                                    ('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')])
        records.append(dict(step=step,raw_cost_eur=-reward,lp_regularizer_eur=regularizers(d,cost),
            electric_unserved_mwh=d['electric_shedding_mw'],heat_unserved_mwh_th=d['heat_shedding_mw_th'],
            actual_supply_unsafe=float(info['hard_safety_cost']>1e-6),
            modeled_supply_unsafe=float(decision.conservative_hard_shortfall>1e-6),
            covered_model_and_state=float(covered),
            covered_certificate_failure=float(covered and decision.conservative_hard_shortfall<=1e-6
                                              and info['hard_safety_cost']>1e-6),
            nominal_predicted_shortfall=decision.nominal_hard_shortfall,
            conservative_predicted_shortfall=decision.conservative_hard_shortfall,
            planned_horizon_hours=decision.planned_horizon_hours,
            predicted_horizon_heat_unserved_mwh_th=decision.planned_future_heat_unserved_mwh_th,
            predicted_horizon_electric_unserved_mwh=decision.planned_future_electric_unserved_mwh,
            battery_soc_mwh=d['battery_soc_mwh'],thermal_soc_mwh_th=d['thermal_soc_mwh_th'],
            chp_electric_mw=d['chp_electric_mw'],heat_pump_heat_mw_th=d['heat_pump_heat_mw_th'],
            ramp_violation=float(ramp),soc_violation=float(soc_violation),decision_ms=decision_ms))
        previous=d
    f=pd.DataFrame(records);v=inventory_values(system,cost)
    settlement=endpoint_settlement(*initial,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,v)
    summary=dict(raw_episode_cost_eur=f.raw_cost_eur.sum(),inventory_settlement_eur=settlement,
        settled_cost_eur=f.raw_cost_eur.sum()+settlement,
        full_settled_cost_eur=f.raw_cost_eur.sum()+f.lp_regularizer_eur.sum()+settlement,
        settled_cost_half_value_eur=f.raw_cost_eur.sum()+.5*settlement,
        settled_cost_one_and_half_value_eur=f.raw_cost_eur.sum()+1.5*settlement,
        unsafe_step_rate=f.actual_supply_unsafe.mean(),electric_unserved_mwh=f.electric_unserved_mwh.sum(),
        heat_unserved_mwh_th=f.heat_unserved_mwh_th.sum(),ramp_violation_hours=f.ramp_violation.sum(),
        soc_violation_hours=f.soc_violation.sum(),modeled_unsafe_step_rate=f.modeled_supply_unsafe.mean(),
        covered_step_rate=f.covered_model_and_state.mean(),covered_certificate_failures=f.covered_certificate_failure.sum(),
        final_battery_mwh=actual.battery_soc_mwh,final_heat_mwh_th=actual.thermal_soc_mwh_th,
        mean_decision_ms=f.decision_ms.mean())
    return summary,f


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    config_path=ROOT/'configs/physical_backup_development.yaml';cfg=yaml.safe_load(config_path.read_text())
    calendar_path=ROOT/cfg['dataset_calendar'];calendar=pd.read_csv(calendar_path)
    starts=sorted(calendar.loc[calendar.split=='validation','start_utc'].unique())
    if len(starts)!=36 or any(pd.Timestamp(x).year!=2018 for x in starts):raise ValueError('expected 36 annual holdout dates')
    specs=default_mismatch_specs();starts=starts[:1] if a.smoke else starts;specs=specs[:1] if a.smoke else specs
    envelope=RobustEnvelope(**cfg['envelope'])
    controls={name:PhysicalBackupController(horizon_hours=c['horizon_hours'],
        envelope=envelope if c['bounded'] else zero_envelope(),
        capacity_lower_factor=cfg['storage_capacity_lower_factor'] if c['bounded'] else 1.) for name,c in cfg['modes'].items()}
    out=ROOT/(cfg['results_dir']+('_smoke' if a.smoke else ''));out.mkdir(parents=True,exist_ok=True)
    source_names=['scripts/evaluate_physical_backup_development.py','src/safety/physical_backup.py',
        'src/safety/robust_backup.py','src/optimization/physical_dispatch_milp.py',
        'src/optimization/deterministic_dispatch.py','src/experiments/model_mismatch.py',
        'src/envs/integrated_energy_env.py','src/policies/common.py','src/safety/projection.py',
        'src/safety/costs.py','src/experiments/terminal_accounting.py',
        'configs/physical_backup_development.yaml','configs/shift_protocol.yaml','configs/system.yaml','configs/behavior_policies.yaml']
    protocol=dict(name=cfg['name'],configuration=cfg,starts=starts,mismatch_specs=[asdict(s) for s in specs],
        evidence_role='smoke test only' if a.smoke else 'single-seed annual development comparison; not blind confirmation',
        calendar_sha256=hashlib.sha256(calendar_path.read_bytes()).hexdigest(),
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in source_names})
    payload=json.dumps(protocol,indent=2,sort_keys=True);pp=out/'protocol.json'
    if pp.exists() and pp.read_text()!=payload:raise ValueError('frozen development protocol changed')
    path=out/'episodes.csv'
    if path.exists() and not a.resume:raise ValueError('existing experiment; pass --resume')
    pp.write_text(payload,encoding='utf-8')
    rows=pd.read_csv(path).to_dict('records') if path.exists() else [];keys=['seed','scenario','start_utc','mismatch','mode']
    expected={(seed,scenario,start,spec.name,mode) for seed in cfg['seeds'] for scenario in cfg['scenarios']
        for start in starts for spec in specs for mode in controls}
    seen={tuple(r[k] for k in keys) for r in rows}
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError('invalid existing episode grid')
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text());shift=load_shift_protocol()
    hourly_dir=out/'hourly';hourly_dir.mkdir(exist_ok=True)
    for seed in cfg['seeds']:
        for scenario in cfg['scenarios']:
            for start in starts:
                day_keys={(seed,scenario,start,spec.name,mode) for spec in specs for mode in controls}
                if day_keys.issubset(seen):continue
                if day_keys&seen:raise ValueError('partial committed day needs explicit recovery')
                s=pd.Timestamp(start);base=frame.loc[s:s+pd.Timedelta(hours=23)].copy()
                nominal,_=apply_shift_protocol(base,scenario_by_name(shift,scenario));day_traces=[]
                for spec in specs:
                    for mode,controller in controls.items():
                        key=(seed,scenario,start,spec.name,mode)
                        summary,trace=run_episode(nominal,system,cost,spec,controller,seed)
                        for field,value in zip(keys,key):trace[field]=value
                        day_traces.append(trace);rows.append(dict(zip(keys,key),**summary));seen.add(key)
                pd.concat(day_traces,ignore_index=True).to_parquet(hourly_dir/f'seed{seed:02d}_{scenario}_{s:%Y%m%d}.parquet',index=False)
                temporary=path.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temporary,index=False);temporary.replace(path)
                print(f'physical backup {len(rows)}/{len(expected)} seed={seed} {scenario} {start}',flush=True)
    if seen!=expected:raise ValueError('incomplete development grid')
    f=pd.DataFrame(rows);f.groupby(['scenario','mismatch','mode']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=len(f),hourly_rows=24*len(f),
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        outputs_sha256={str(x.relative_to(out)):hashlib.sha256(x.read_bytes()).hexdigest()
            for x in [path,out/'summary.csv',*sorted(hourly_dir.glob('*.parquet'))]}),indent=2),encoding='utf-8')

if __name__=='__main__':main()

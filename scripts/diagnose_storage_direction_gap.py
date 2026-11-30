"""Storage-direction LP relaxation versus a binary-mode physical comparator.

Uses privileged actual 24h information for diagnosis only. Not a deployable
controller, novelty claim, proof of field safety or fresh confirmation set.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import IntegratedEnergyEnv,encode_dispatch_action
from src.optimization.deterministic_dispatch import load_dispatch_inputs,solve_dispatch_day
from src.optimization.physical_dispatch_milp import solve_physical_dispatch
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model
from src.experiments.terminal_accounting import inventory_values
from src.shift.protocols import load_shift_protocol,apply_shift_protocol,scenario_by_name


def replay(plan,frame,system,cost,seed):
    env=IntegratedEnergyEnv(frame,system,cost,episode_hours=len(plan));env.reset(seed=seed)
    rows=[]
    for t,(_,r) in enumerate(plan.iterrows()):
        _,_,_,_,info=env.step(encode_dispatch_action(r,system));d=info['dispatch']
        rows.append(dict(step=t,heat_shortfall_mw_th=d['heat_shedding_mw_th'],
            electric_shortfall_mw=d['electric_shedding_mw'],hard_shortfall=info['hard_safety_cost'],
            planned_thermal_soc_mwh_th=r.thermal_soc_mwh_th,replayed_thermal_soc_mwh_th=env.thermal_soc_mwh_th,
            planned_battery_soc_mwh=r.battery_soc_mwh,replayed_battery_soc_mwh=env.battery_soc_mwh,
            planned_thermal_charge_mw_th=r.thermal_charge_mw_th,
            planned_thermal_discharge_mw_th=r.thermal_discharge_mw_th))
    return pd.DataFrame(rows)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--output-tag',default='post_boundary_fix')
    args=parser.parse_args()
    if not args.output_tag.replace('_','').isalnum():raise ValueError('invalid diagnostic tag')
    parent=ROOT/'results/epsr_rebuild/robust_backup_development_12days'
    completion=json.loads((parent/'COMPLETE.json').read_text())
    if completion['protocol_sha256']!=hashlib.sha256((parent/'protocol.json').read_bytes()).hexdigest():
        raise ValueError('parent protocol mismatch')
    cases=pd.read_csv(parent/'episodes.csv');cases=cases[cases['mode']=='fixed_robust_valued']
    keys=['seed','scenario','start_utc','mismatch']
    if len(cases)!=312 or cases.duplicated(keys).any():raise ValueError('expected complete 312-case diagnostic')
    out=parent/f'storage_direction_gap_{args.output_tag}';out.mkdir(exist_ok=True)
    source_names=['scripts/diagnose_storage_direction_gap.py','src/optimization/physical_dispatch_milp.py',
        'src/optimization/deterministic_dispatch.py','src/envs/integrated_energy_env.py',
        'src/experiments/model_mismatch.py','configs/system.yaml','configs/behavior_policies.yaml']
    protocol=dict(name='storage_direction_gap_'+args.output_tag,evidence_role='2018 privileged-information engineering diagnostic',
        parent_protocol_sha256=completion['protocol_sha256'],expected_cases=312,
        parent_role='fixed case identifiers only; legacy backup rates are quarantined historical fields, not current comparisons',
        same_inventory_values=True,safety_tolerance=1e-6,
        scope='aggregate feasibility; storage/grid direction binaries, not CHP commitment or AC/hydraulic constraints',
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in source_names})
    pp=out/'protocol.json';payload=json.dumps(protocol,indent=2,sort_keys=True)
    if pp.exists() and pp.read_text()!=payload:raise ValueError('diagnostic changed; use another version')
    pp.write_text(payload,encoding='utf-8')
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    shift=load_shift_protocol();specs={s.name:s for s in default_mismatch_specs()};v=inventory_values(system,cost)
    rows=[];hourly=[]
    for i,r in enumerate(cases.itertuples()):
        start=pd.Timestamp(r.start_utc)
        if start.year!=2018:raise ValueError('development only')
        nominal,_=apply_shift_protocol(frame.loc[start:start+pd.Timedelta(hours=23)],scenario_by_name(shift,r.scenario))
        af,ac=make_deployment_model(nominal,system,specs[r.mismatch],seed=r.seed)
        kw=dict(enforce_terminal_soc=False,terminal_inventory_values=(v.battery_eur_per_mwh,v.heat_eur_per_mwh_th))
        lp=solve_dispatch_day(af,ac,cost,**kw);mip=solve_physical_dispatch(af,ac,cost,**kw)
        if mip.objective_eur+1e-5<lp.objective_eur:raise ValueError('MILP objective below its LP relaxation')
        record={k:getattr(r,k) for k in keys};record['legacy_backup_unsafe_step_rate']=r.unsafe_step_rate
        record['lp_full_objective_eur']=lp.objective_eur;record['milp_full_objective_eur']=mip.objective_eur
        for label,result in [('lp',lp),('milp',mip)]:
            f=result.frame;trace=replay(f,af,ac,cost,r.seed)
            for k in keys:trace[k]=getattr(r,k)
            trace['solver']=label;hourly.append(trace)
            record[label+'_simultaneous_battery_mwh']=np.minimum(f.battery_charge_mw,f.battery_discharge_mw).sum()
            record[label+'_simultaneous_thermal_mwh_th']=np.minimum(f.thermal_charge_mw_th,f.thermal_discharge_mw_th).sum()
            record[label+'_planned_heat_unserved_mwh_th']=f.heat_shedding_mw_th.sum()
            record[label+'_replayed_heat_unserved_mwh_th']=trace.heat_shortfall_mw_th.sum()
            record[label+'_replayed_electric_unserved_mwh']=trace.electric_shortfall_mw.sum()
            record[label+'_replayed_unsafe_step_rate']=(trace.hard_shortfall>1e-6).mean()
            record[label+'_maximum_thermal_state_replay_gap_mwh_th']=np.abs(
                trace.planned_thermal_soc_mwh_th-trace.replayed_thermal_soc_mwh_th).max()
        rows.append(record)
        if (i+1)%26==0:
            pd.DataFrame(rows).to_csv(out/'episodes_partial.csv',index=False)
            print(f'storage-direction diagnostic {i+1}/312',flush=True)
    f=pd.DataFrame(rows);f.to_csv(out/'episodes.csv',index=False)
    pd.concat(hourly,ignore_index=True).to_csv(out/'hourly.csv',index=False)
    if f.duplicated(keys).any() or len(f)!=312:raise ValueError('incomplete diagnostic')
    f.groupby(['scenario','mismatch']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=312,hourly_rows=14976,
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        outputs_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['episodes.csv','hourly.csv','summary.csv']}),indent=2),encoding='utf-8')
    print(f.groupby('scenario')[['lp_replayed_unsafe_step_rate','milp_replayed_unsafe_step_rate',
        'lp_simultaneous_thermal_mwh_th','milp_simultaneous_thermal_mwh_th']].mean().to_string())

if __name__=='__main__':main()

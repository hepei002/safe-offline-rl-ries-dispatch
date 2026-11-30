"""Privileged adequacy witness on failed bounded-backup DEVELOPMENT cases.

Not a deployable controller or a fair economic competitor: it sees the actual
24h trajectory and hidden device parameters. Its objective is only normalized
electric/heat slack (unit weights), with every financial/regularizer term zero.
Zero optimum supplies a feasibility witness; positive optimum is confined to
this aggregate plant model, initial inventory and 24h horizon.
"""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import IntegratedEnergyEnv,encode_dispatch_action
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.optimization.physical_dispatch_milp import solve_physical_dispatch
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol


def adequacy_only_inputs(frame,system,cost):
    f=frame.copy();s=deepcopy(system);c=deepcopy(cost)
    f['electricity_import_price_eur_per_mwh']=0.
    for name,value in c['costs'].items():
        c['costs'][name]={k:0. for k in value} if isinstance(value,dict) else 0.
    # The solver has positive defaults for absent regularizer keys. Explicitly
    # override them too, including in miniature/legacy configurations.
    for name in ['battery_throughput_eur_per_mwh','thermal_throughput_eur_per_mwh_th',
                 'heat_dump_penalty_eur_per_mwh_th']:
        c['costs'][name]=0.
    s['reliability']['electricity_shedding_penalty_eur_per_mwh']=1.
    s['reliability']['heat_shedding_penalty_eur_per_mwh_th']=1.
    return f,s,c


def main():
    root=ROOT/'results/epsr_rebuild/physical_backup_annual_development_v1'
    complete=json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for source,digest in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError('source changed')
    ep=root/'episodes.csv'
    if hashlib.sha256(ep.read_bytes()).hexdigest()!=complete['outputs_sha256']['episodes.csv']:raise ValueError('input changed')
    f=pd.read_csv(ep);keys=['seed','scenario','start_utc','mismatch']
    failures=f[(f['mode'].str.startswith('bounded')) & (f.unsafe_step_rate>0)]
    selected=failures[keys].drop_duplicates().sort_values(keys)
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    shift=load_shift_protocol();specs={s.name:s for s in default_mismatch_specs()};rows=[];traces=[]
    for case,r in enumerate(selected.itertuples(index=False),1):
        start=pd.Timestamp(r.start_utc);day=frame.loc[start:start+pd.Timedelta(hours=23)].copy()
        nominal,_=apply_shift_protocol(day,scenario_by_name(shift,r.scenario))
        actual,plant=make_deployment_model(nominal,system,specs[r.mismatch],seed=r.seed)
        env=IntegratedEnergyEnv(actual,plant,cost,episode_hours=24);env.reset(seed=r.seed)
        af,ps,ac=adequacy_only_inputs(actual,plant,cost)
        optimum=solve_physical_dispatch(af,ps,ac,initial_battery_soc_mwh=env.battery_soc_mwh,
            initial_thermal_soc_mwh_th=env.thermal_soc_mwh_th,enforce_terminal_soc=False,
            terminal_inventory_values=(0.,0.))
        records=[]
        for step,(_,plan) in enumerate(optimum.frame.iterrows()):
            _,_,_,_,info=env.step(encode_dispatch_action(plan,plant));d=info['dispatch']
            records.append(dict(step=step,planned_electric_shortfall=plan.electric_shedding_mw,
                planned_heat_shortfall=plan.heat_shedding_mw_th,electric_shortfall=d['electric_shedding_mw'],
                heat_shortfall=d['heat_shedding_mw_th'],thermal_state_gap=abs(d['thermal_soc_mwh_th']-plan.thermal_soc_mwh_th),
                battery_state_gap=abs(d['battery_soc_mwh']-plan.battery_soc_mwh)))
        trace=pd.DataFrame(records);identity=dict(zip(keys,r));traces.append(trace.assign(**identity))
        gap=max(float(abs(trace.electric_shortfall-trace.planned_electric_shortfall).max()),
                float(abs(trace.heat_shortfall-trace.planned_heat_shortfall).max()))
        rows.append(dict(**identity,oracle_planned_electric_unserved_mwh=optimum.frame.electric_shedding_mw.sum(),
            oracle_planned_heat_unserved_mwh_th=optimum.frame.heat_shedding_mw_th.sum(),
            oracle_executed_electric_unserved_mwh=trace.electric_shortfall.sum(),
            oracle_executed_heat_unserved_mwh_th=trace.heat_shortfall.sum(),
            replay_shortfall_maxgap=gap,thermal_state_maxgap=trace.thermal_state_gap.max(),
            battery_state_maxgap=trace.battery_state_gap.max(),
            replay_unsafe_hours=int(((trace.electric_shortfall+trace.heat_shortfall)>1e-6).sum()),
            initial_state_role='same initial energy as controller episode; no terminal recharge requirement'))
        print(f'privileged adequacy witness {case}/{len(selected)} heat={trace.heat_shortfall.sum():.6g}',flush=True)
    out=root/'posthoc_perfect_information_adequacy';out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'cases.csv',index=False)
    pd.concat(traces,ignore_index=True).to_parquet(out/'hourly.parquet',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(role=__doc__,selected_cases=len(rows),
        selection='union of bounded_1h and bounded_6h episodes with an unsafe step, selected after development evaluation',
        episodes_sha256=hashlib.sha256(ep.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        original_protocol_sha256=complete['protocol_sha256'],
        outputs_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in ['cases.csv','hourly.parquet']}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

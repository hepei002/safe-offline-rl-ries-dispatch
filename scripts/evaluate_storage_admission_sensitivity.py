"""Initial robust admission sensitivity, not controller rollouts or field risk."""
from pathlib import Path
from copy import deepcopy
from dataclasses import replace
import argparse
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import case_inputs,sha
from src.safety.robust_backup import RobustEnvelope
from src.optimization.credible_problem_v21 import build_credible_problem
from src.optimization.credible_planning_v2 import economic_reference,PlanningFailure,PlanAuditFailure
from src.optimization.credible_storage_dispatch import CrediblePhysicalInfeasibility
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
KEYS=['case','scenario','start_utc','battery_factor','thermal_factor','meter_bound']


def resized_system(system,battery_factor,thermal_factor):
    if min(battery_factor,thermal_factor)<=0:raise ValueError('positive energy factors required')
    result=deepcopy(system)
    result['battery']['energy_capacity_mwh']*=float(battery_factor)
    result['thermal_storage']['energy_capacity_mwh_th']*=float(thermal_factor)
    return result


def declared_grid(case,starts,cfg,smoke=False):
    dates=[s for s in starts if pd.Timestamp(s).month in cfg['months']]
    if len(dates)!=len(cfg['months']):raise ValueError('incomplete seasonal calendar')
    axes=[cfg['scenarios'],dates,cfg['battery_energy_factors'],cfg['thermal_energy_factors'],cfg['relative_meter_error_bounds']]
    if smoke:axes=[a[:1] for a in axes]
    return [dict(zip(KEYS,[case,*values])) for values in itertools.product(*axes)]


def one_problem(nominal,base_system,cost,envelope,identity,cfg):
    system=resized_system(base_system,identity['battery_factor'],identity['thermal_factor'])
    e=replace(envelope,soc_measurement_relative_error_bound=identity['meter_bound'])
    fraction=cfg['reported_energy_fraction_of_nominal_capacity']
    problem=build_credible_problem(nominal,system,cost,
        reported_battery_mwh=fraction*system['battery']['energy_capacity_mwh'],
        reported_heat_mwh_th=fraction*system['thermal_storage']['energy_capacity_mwh_th'],
        capacity_lower_factor=cfg['capacity_lower_factor'],envelope=e)
    result=dict(identity,plan_available=False,hard_admitted=False,
        battery_energy_mwh=system['battery']['energy_capacity_mwh'],
        thermal_energy_mwh_th=system['thermal_storage']['energy_capacity_mwh_th'],
        battery_duration_h=system['battery']['energy_capacity_mwh']/system['battery']['discharge_power_mw'],
        thermal_duration_h=system['thermal_storage']['energy_capacity_mwh_th']/system['thermal_storage']['discharge_power_mw_th'],
        reported_battery_mwh=fraction*system['battery']['energy_capacity_mwh'],
        reported_heat_mwh_th=fraction*system['thermal_storage']['energy_capacity_mwh_th'],
        beliefs_json=json.dumps({n:v.tolist() for n,v in problem.vertices.items()}),
        status='not_solved',solver_failure=False,restoration_infeasible_reported=False)
    plan=None
    try:
        plan=economic_reference(problem)
        result.update(plan_available=True,hard_admitted=plan.status=='hard_feasible_plan' and plan.all_horizon_supply_certified,
            status=plan.status,reference_upper_cost_eur=plan.selected_upper_cost_eur,
            restoration_electric_unserved_upper_mwh=float(plan.frame.electric_unserved_upper_mw.sum()),
            restoration_heat_unserved_upper_mwh_th=float(plan.frame.heat_unserved_upper_mw_th.sum()),
            residuals_json=json.dumps(plan.residuals))
    except CrediblePhysicalInfeasibility as error:
        result.update(status=type(error).__name__+': '+str(error),restoration_infeasible_reported=True)
    except (PlanningFailure,PlanAuditFailure) as error:
        # Retain unavailable solves. They are not relabelled physical shortfall.
        result.update(status=type(error).__name__+': '+str(error),solver_failure=True)
    result.update(solve_history_json=json.dumps(problem.assembly.history),
        milp_calls=sum(s['kind']=='MILP' for s in problem.assembly.history),
        refinement_lp_calls=sum(s.get('purpose')=='fixed_mode_primal_refinement' for s in problem.assembly.history))
    return result,None if plan is None else plan.frame.rename_axis('plan_utc').reset_index()


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--tag',default='');args=p.parse_args()
    cp=ROOT/'configs/storage_admission_sensitivity_v1.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    if args.case not in cfg['cases']:raise ValueError('undeclared case')
    frame,system,starts,inputs=case_inputs(args.case)
    base=json.loads((ROOT/'results/jes_rebuild/credible_v21_expanded/germany_2018_noise00_smoke/protocol.json').read_text())
    sources=dict(base['source_sha256']);sources.update(inputs)
    for path in [Path(__file__),cp,ROOT/'src/optimization/credible_planning_v2.py',ROOT/cfg['cost_reference'],ROOT/cfg['envelope_reference']]:
        sources[str(path.relative_to(ROOT))]=sha(path)
    if args.case=='germany_2018':
        raw=ROOT/'data/raw/opsd/time_series_60min_singleindex.csv';sources[str(raw.relative_to(ROOT))]=sha(raw)
    for name,digest in sources.items():
        if sha(ROOT/name)!=digest:raise ValueError('changed dependency: '+name)
    cost=yaml.safe_load((ROOT/cfg['cost_reference']).read_text(encoding='utf-8'))
    envelope=RobustEnvelope(**yaml.safe_load((ROOT/cfg['envelope_reference']).read_text())['envelope'])
    grid=declared_grid(args.case,starts,cfg,args.smoke)
    expected={tuple(r[k] for k in KEYS) for r in grid}
    if args.tag and not args.tag.replace('_','').isalnum():raise ValueError('simple unique tag required')
    out=ROOT/cfg['output_dir']/(args.case+('_smoke' if args.smoke else '')+('_'+args.tag if args.tag else ''))
    out.mkdir(parents=True,exist_ok=True)
    protocol=dict(configuration=cfg,case=args.case,smoke=args.smoke,grid=grid,source_sha256=sources,
                  solve_time_limit_s=60.,role='initial robustness development, no rollout or empirical error calibration')
    payload=json.dumps(protocol,indent=2,sort_keys=True);pp=out/'protocol.json'
    if pp.exists() and pp.read_text(encoding='utf-8')!=payload:raise ValueError('immutable sensitivity protocol differs')
    path=out/'problems.csv'
    if path.exists() and not args.resume:raise ValueError('existing sensitivity outputs; resume explicitly')
    pp.write_text(payload,encoding='utf-8');(out/'plans').mkdir(exist_ok=True)
    frame[['electric_load_mw','heat_load_mw_th','pv_available_mw','wind_available_mw','cop_ashp_radiator']].to_parquet(out/'read_input.parquet')
    rows=pd.read_csv(path,keep_default_na=False).to_dict('records') if path.exists() else []
    seen={tuple(r[k] for k in KEYS) for r in rows}
    if len(seen)!=len(rows) or not seen<=expected:raise ValueError('foreign/duplicate sensitivity output')
    shifts=load_shift_protocol()
    for number,identity in enumerate(grid,1):
        key=tuple(identity[k] for k in KEYS)
        if key in seen:continue
        stamp=pd.Timestamp(identity['start_utc'])
        nominal,_=apply_shift_protocol(frame.loc[stamp:stamp+pd.Timedelta(hours=23)],scenario_by_name(shifts,identity['scenario']))
        try:record,plan=one_problem(nominal,system,cost,envelope,identity,cfg)
        except Exception as error:
            (out/'FAILED.json').write_text(json.dumps(dict(identity=identity,error=repr(error)),indent=2),encoding='utf-8');raise
        if plan is not None:plan.to_parquet(out/'plans'/f'plan_{number:04d}.parquet',index=False)
        rows.append(dict(problem_number=number,**record));seen.add(key)
        temp=path.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temp,index=False);temp.replace(path)
        if number%8==0 or args.smoke:print('ADMISSION',args.case,number,'/',len(grid),record['status'],flush=True)
    if seen!=expected:raise ValueError('incomplete sensitivity grid')
    for name,digest in sources.items():
        if sha(ROOT/name)!=digest:raise ValueError('source changed during sensitivity: '+name)
    outputs=[path,out/'read_input.parquet',*sorted((out/'plans').glob('*.parquet'))]
    (out/'COMPLETE.json').write_text(json.dumps(dict(problems=len(rows),protocol_sha256=sha(pp),
        output_sha256={str(p.relative_to(out)):sha(p) for p in outputs}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

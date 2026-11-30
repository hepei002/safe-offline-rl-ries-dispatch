"""Independent saved-plan algebra and exact-grid audit of initial admission."""
from pathlib import Path
import argparse
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import case_inputs,sha
from scripts.audit_credible_v21 import audit_plan,near,bounded
from scripts.audit_matched_correction_diagnostic import normalized_command,flag
from src.envs.integrated_energy_env import ACTION_NAMES
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
KEYS=['case','scenario','start_utc','battery_factor','thermal_factor','meter_bound']


def initial_vertices(cap,smin,smax,report,error,lower_factor=.8):
    """Independent line-intersection enumeration for the interior-report cases."""
    if not smin*cap<report<smax*cap:raise ValueError('audit assumes declared interior report')
    A=np.array([[-1,0],[1,0],[smin,-1],[-smax,1],[0,-1],[0,1]],float)
    b=np.array([-lower_factor*cap,cap,0,0,-report/(1+error),report/(1-error)])
    vertices=[]
    for i,j in itertools.combinations(range(6),2):
        if abs(np.linalg.det(A[[i,j]]))<1e-12:continue
        v=np.linalg.solve(A[[i,j]],b[[i,j]])
        if (A@v<=b+1e-9).all() and not any(np.allclose(v,w,rtol=0,atol=1e-9) for w in vertices):vertices.append(v)
    return np.asarray(vertices)


def check_vertices(logged,expected):
    a=np.asarray(logged,float);b=np.asarray(expected,float)
    if a.ndim!=2 or b.ndim!=2 or a.shape[1]!=2 or b.shape[1]!=2 or len(a)!=len(b):
        raise ValueError('initial geometry width/count differs')
    distance=np.linalg.norm(a[:,None,:]-b[None,:,:],axis=2)
    if max(float(distance.min(axis=1).max()),float(distance.min(axis=0).max()))>1e-7:
        raise ValueError('initial geometry differs from independent intersection')


def check_plan(plan,record,nominal,system,cost,envelope):
    p=plan.copy();p['planned_step']=range(len(p))
    row=pd.Series(dict(step=0,previous_chp_mw=0.,previous_hp_mw_th=0.,previous_output_available=False,
                       beliefs_json=record['beliefs_json'],stage_upper_eur=float(p.stage_upper_cost_eur.iloc[0]),
                       ledger_active=False,remaining_upper_budget_eur=0.,first_certificate=flag(record['hard_admitted'])))
    for name,v in zip(ACTION_NAMES,normalized_command(p,system)):row['issued_'+name]=v
    audit_plan(p,row,nominal,system,cost,envelope)
    if flag(record['hard_admitted']):
        bounded(p.electric_unserved_upper_mw,0.,1e-6,'admitted electric supply')
        bounded(p.heat_unserved_upper_mw_th,0.,1e-6,'admitted heat supply')
    near(float(record['reference_upper_cost_eur']),p.stage_upper_cost_eur.sum(),'reference cost',1e-5)
    near(float(record['restoration_electric_unserved_upper_mwh']),p.electric_unserved_upper_mw.sum(),'electric restoration',1e-7)
    near(float(record['restoration_heat_unserved_upper_mwh_th']),p.heat_unserved_upper_mw_th.sum(),'heat restoration',1e-7)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('chunk');args=parser.parse_args();root=ROOT/args.chunk
    protocol=json.loads((root/'protocol.json').read_text());complete=json.loads((root/'COMPLETE.json').read_text());cfg=protocol['configuration']
    if sha(root/'protocol.json')!=complete['protocol_sha256']:raise ValueError('changed sensitivity protocol')
    for name,digest in complete['output_sha256'].items():
        if sha(root/name)!=digest:raise ValueError('changed sensitivity result: '+name)
    for name,digest in protocol['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('changed experiment source: '+name)
    deps=[Path(__file__),ROOT/'scripts/audit_credible_v21.py',ROOT/'scripts/audit_matched_correction_diagnostic.py',ROOT/'scripts/credible_case_io.py',ROOT/'src/optimization/deterministic_dispatch.py']
    audit_sources={str(p.relative_to(ROOT)):sha(p) for p in deps}
    frame,base,starts,_=case_inputs(protocol['case']);dates=[s for s in starts if pd.Timestamp(s).month in cfg['months']]
    axes=[cfg['scenarios'],dates,cfg['battery_energy_factors'],cfg['thermal_energy_factors'],cfg['relative_meter_error_bounds']]
    if protocol['smoke']:axes=[x[:1] for x in axes]
    expected={(protocol['case'],*v) for v in itertools.product(*axes)}
    rows=pd.read_csv(root/'problems.csv',keep_default_na=False)
    keys=set(rows[KEYS].itertuples(index=False,name=None))
    if keys!=expected or len(rows)!=len(expected) or len(rows)!=complete['problems']:raise ValueError('sensitivity grid differs')
    saved=pd.read_parquet(root/'read_input.parquet')
    pd.testing.assert_frame_equal(saved,frame[saved.columns],check_freq=False)
    cost=yaml.safe_load((ROOT/cfg['cost_reference']).read_text(encoding='utf-8'))
    envelope=yaml.safe_load((ROOT/cfg['envelope_reference']).read_text())['envelope'];shifts=load_shift_protocol()
    checked=0;expected_plans=set()
    for _,record in rows.iterrows():
        number=int(record.problem_number);identity=protocol['grid'][number-1]
        if tuple(record[k] for k in KEYS)!=tuple(identity[k] for k in KEYS):raise ValueError('problem ordinal differs')
        system=__import__('copy').deepcopy(base)
        system['battery']['energy_capacity_mwh']*=record.battery_factor
        system['thermal_storage']['energy_capacity_mwh_th']*=record.thermal_factor
        e=dict(envelope,soc_measurement_relative_error_bound=record.meter_bound)
        beliefs=json.loads(record.beliefs_json)
        for n,capacity,power,stored_energy,stored_duration,stored_report in [
            ('battery','energy_capacity_mwh','discharge_power_mw','battery_energy_mwh','battery_duration_h','reported_battery_mwh'),
            ('thermal_storage','energy_capacity_mwh_th','discharge_power_mw_th','thermal_energy_mwh_th','thermal_duration_h','reported_heat_mwh_th')]:
            s=system[n];report=cfg['reported_energy_fraction_of_nominal_capacity']*s[capacity]
            near(record[stored_energy],s[capacity],'energy-size factor');near(record[stored_duration],s[capacity]/s[power],'duration')
            near(record[stored_report],report,'nominal report fraction')
            check_vertices(beliefs[n],initial_vertices(s[capacity],s['soc_min'],s['soc_max'],report,record.meter_bound,cfg['capacity_lower_factor']))
        history=json.loads(record.solve_history_json)
        near(record.milp_calls,sum(x['kind']=='MILP' for x in history),'MILP count')
        near(record.refinement_lp_calls,sum(x.get('purpose')=='fixed_mode_primal_refinement' for x in history),'refinement count')
        if flag(record.plan_available):
            if flag(record.solver_failure) or flag(record.restoration_infeasible_reported):raise ValueError('unavailable solve has a claimed plan')
            name=f'plan_{number:04d}.parquet';expected_plans.add(name)
            p=pd.read_parquet(root/'plans'/name);stamp=pd.Timestamp(record.start_utc)
            nominal,_=apply_shift_protocol(frame.loc[stamp:stamp+pd.Timedelta(hours=23)],scenario_by_name(shifts,record.scenario))
            check_plan(p,record,nominal,system,cost,e);checked+=1
        elif flag(record.hard_admitted):raise ValueError('hard admission without a plan')
        elif not (flag(record.solver_failure) or flag(record.restoration_infeasible_reported)):
            raise ValueError('unavailable result lacks its retained failure status')
    if {p.name for p in (root/'plans').glob('*.parquet')}!=expected_plans:raise ValueError('foreign/missing plans')
    for name,digest in {**protocol['source_sha256'],**audit_sources}.items():
        if sha(ROOT/name)!=digest:raise ValueError('dependency changed during audit: '+name)
    report=dict(status='PASSED complete initial-admission grid and independent saved-plan algebra',
                problems=len(rows),plans_checked=checked,smoke=protocol['smoke'],protocol_sha256=sha(root/'protocol.json'),
                problems_sha256=sha(root/'problems.csv'),audit_source_sha256=audit_sources,
                limits='No optimizer rerun, native infeasibility proof, field calibration or closed-loop controller evaluation.')
    (root/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

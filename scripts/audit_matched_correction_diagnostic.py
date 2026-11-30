"""Saved-plan paired audit without optimizer construction or optimization calls."""
from pathlib import Path
import argparse
import io
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import case_inputs, sha
from scripts.audit_credible_v21 import audit_plan, near, bounded
from src.optimization.deterministic_dispatch import make_import_price
from src.shift.protocols import load_shift_protocol, scenario_by_name, apply_shift_protocol
from src.envs.integrated_energy_env import ACTION_NAMES
KEYS = ['case','source_mode','actor_seed','scenario','start_utc','mismatch','step']
CONTROLS = ['chp_electric_mw','heat_pump_heat_mw_th','battery_charge_mw',
            'battery_discharge_mw','thermal_charge_mw_th','thermal_discharge_mw_th',
            'battery_charge_mode','thermal_storage_charge_mode']


def flag(value):
    if isinstance(value,(bool,np.bool_)):return bool(value)
    if value=='True':return True
    if value=='False' or value=='':return False
    raise ValueError('invalid recorded boolean: '+str(value))


def normalized_command(frame, system):
    r = frame.iloc[0]
    return np.array([2*r.chp_electric_mw/system['chp']['electric_capacity_mw']-1,
                     2*r.heat_pump_heat_mw_th/system['heat_pump']['heat_capacity_mw_th']-1,
                     (r.battery_charge_mw-r.battery_discharge_mw)/system['battery']['charge_power_mw'],
                     (r.thermal_charge_mw_th-r.thermal_discharge_mw_th)/system['thermal_storage']['charge_power_mw_th']])


def refresh_cached_auxiliaries(p, row, nominal, system, cost, envelope):
    """Recompute a raw prior cache's auxiliary columns at CURRENT information.

    Commands stay identical. The saved prior state's tube/cost is not a new
    certificate; the subsequent algebraic audit checks all physical bounds.
    This reconstruction does not use a model assembly or optimization solver.
    """
    p = p.copy(); n = nominal.iloc[int(row.step):]; e = envelope; c = cost['costs']
    belief = json.loads(row.beliefs_json); g = 1e-5; q = np.zeros(len(p))
    for name, charge, discharge, loss, value, fee in [
        ('battery','battery_charge_mw','battery_discharge_mw','hourly_self_discharge',
         c['electricity_import_eur_per_mwh']['base']/system['battery']['charge_efficiency'],'battery_throughput_eur_per_mwh'),
        ('thermal_storage','thermal_charge_mw_th','thermal_discharge_mw_th','hourly_heat_loss',
         c['electricity_import_eur_per_mwh']['base']/(3*system['thermal_storage']['charge_efficiency']),'thermal_throughput_eur_per_mwh_th')]:
        s = system[name]; low = np.asarray(belief[name],float)[:,1].copy(); high = low.copy()
        ec = max(.5,s['charge_efficiency']*(1-e['storage_efficiency_error_lower']))
        ed = max(.5,s['discharge_efficiency']*(1-e['storage_efficiency_error_lower']))
        rho = 1-s[loss]; eps = g/ed+1e-10; lower=[]; upper=[]
        for k, (ch, dis) in enumerate(zip(p[charge],p[discharge])):
            q[k] += value*((1-rho)*high.max()-ec*ch+dis/ed+eps)+c.get(fee,.1)*(ch+dis)
            low = rho*low+ec*ch-dis/ed-eps
            high = rho*high+s['charge_efficiency']*ch-dis/s['discharge_efficiency']+eps
            lower.append(low.min()); upper.append(high.max())
        p[name+'_energy_lower'] = lower; p[name+'_energy_upper'] = upper
    pc=p.chp_electric_mw.to_numpy(); hp=p.heat_pump_heat_mw_th.to_numpy(); r=system['chp']['heat_to_power_ratio']
    noise=e['exogenous_relative_noise_bound']; hi=n[['electric_load_mw','heat_load_mw_th']].to_numpy()*(1+e['load_error_upper'])*(1+noise)
    lo=n[['electric_load_mw','heat_load_mw_th']].to_numpy()*(1-noise); ren=n[['pv_available_mw','wind_available_mw']].sum(axis=1).to_numpy()
    coplo=np.maximum(1.,n.cop_ashp_radiator.clip(lower=1.).to_numpy()*(1-e['cop_error_lower']))
    net=hi[:,0]-ren*(1-e['renewable_error_lower'])*(1-noise)+3*g+hp/coplo+p.battery_charge_mw.to_numpy()-p.battery_discharge_mw.to_numpy()-pc
    p['grid_import_upper_mw']=np.minimum(np.maximum(net,0.),system['grid']['import_capacity_mw'])
    p['electric_unserved_upper_mw']=np.maximum(net-system['grid']['import_capacity_mw'],0.)
    p['heat_unserved_upper_mw_th']=np.maximum(hi[:,1]+(r+2)*g-r*(1-e['chp_parameter_error_lower'])*pc-hp-p.thermal_discharge_mw_th.to_numpy()+p.thermal_charge_mw_th.to_numpy(),0.)
    p['heat_dump_upper_mw_th']=np.maximum(r*pc+hp+p.thermal_discharge_mw_th.to_numpy()-p.thermal_charge_mw_th.to_numpy()-lo[:,1]+(r+2)*g,0.)
    gas=c['natural_gas_eur_per_mwh_lhv']/(system['chp']['electric_efficiency_lhv']*(1-e['chp_parameter_error_lower']))
    p['stage_upper_cost_eur']=(q+gas*pc+make_import_price(n.index,cost)*p.grid_import_upper_mw.to_numpy()
        +c.get('heat_dump_penalty_eur_per_mwh_th',1.)*p.heat_dump_upper_mw_th.to_numpy()
        +system['reliability']['electricity_shedding_penalty_eur_per_mwh']*p.electric_unserved_upper_mw.to_numpy()
        +system['reliability']['heat_shedding_penalty_eur_per_mwh_th']*p.heat_unserved_upper_mw_th.to_numpy()
        +c['renewable_curtailment_penalty_eur_per_mwh']*ren*(1+noise)
        +g*(gas+c.get('battery_throughput_eur_per_mwh',.1)+c.get('thermal_throughput_eur_per_mwh_th',.1)))
    return p


def check_saved_plan(p, source_row, nominal, system, cost, envelope, budget):
    p=p.copy(); p['planned_step']=range(len(p))
    r=source_row.copy(); r['stage_upper_eur']=float(p.stage_upper_cost_eur.iloc[0])
    r['remaining_upper_budget_eur']=budget+len(p)*.001-r.stage_upper_eur
    r['ledger_active']=True; r['first_certificate']=True
    action=normalized_command(p,system)
    for n,v in zip(ACTION_NAMES,action):r['issued_'+n]=v
    audit_plan(p,r,nominal,system,cost,envelope)
    bounded(p.electric_unserved_upper_mw,0.,1e-6,'all-horizon electric certificate')
    bounded(p.heat_unserved_upper_mw_th,0.,1e-6,'all-horizon heat certificate')
    return action


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--tag',default='full'); parser.add_argument('--partial',action='store_true'); args=parser.parse_args()
    if not args.tag.replace('_','').isalnum():raise ValueError('simple tag required')
    root=ROOT/'analysis/matched_correction_diagnostic_v1'/args.tag
    protocol=json.loads((root/'protocol.json').read_text()); cfg=protocol['configuration']
    audit_paths=[Path(__file__),ROOT/'scripts/audit_credible_v21.py',ROOT/'scripts/credible_case_io.py',ROOT/'src/optimization/deterministic_dispatch.py']
    audit_sources={str(p.relative_to(ROOT)):sha(p) for p in audit_paths}
    for name,digest in protocol['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('changed experiment dependency: '+name)
    if not args.partial:
        complete=json.loads((root/'COMPLETE.json').read_text())
        if sha(root/'protocol.json')!=complete['protocol_sha256']:raise ValueError('changed diagnostic protocol')
        for name,digest in complete['output_sha256'].items():
            if sha(root/name)!=digest:raise ValueError('changed diagnostic output: '+name)
    raw=(root/'states.csv').read_bytes(); states=pd.read_csv(io.BytesIO(raw),keep_default_na=False)
    source=ROOT/cfg['source_chunk']; original=json.loads((source/'protocol.json').read_text())
    case=original['chunk']['case']; frame,system,_,_=case_inputs(case)
    cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    envelope=yaml.safe_load((ROOT/original['configuration']['uncertainty_reference']).read_text())['envelope']
    expected={(case,m,s,scenario,start,spec['name'],step) for m,s,scenario,start,spec,step in itertools.product(
        cfg['source_trajectory_modes'],cfg['actor_seeds'],original['scenarios'],original['starts'],original['mismatch_specs'],cfg['decision_steps'])}
    keys=list(states[KEYS].itertuples(index=False,name=None))
    if len(set(keys))!=len(keys) or not set(keys)<=expected:raise ValueError('duplicate/foreign state grid')
    if not args.partial and not protocol['smoke'] and set(keys)!=expected:raise ValueError('incomplete state grid')
    shifts=load_shift_protocol(); checked=[]; cached_files={}
    for number,(_,row) in enumerate(states.iterrows(),1):
        name=f'{row.scenario}_{pd.Timestamp(row.start_utc):%Y%m%d}_{row.mismatch}.parquet'
        if name not in cached_files:
            cached_files[name]=(pd.read_parquet(source/'hourly'/name),pd.read_parquet(source/'plans'/name))
        hours,original_plans=cached_files[name]
        selected=hours.loc[hours.actor_seed.eq(row.actor_seed)&hours.proposal_source.eq('learned')&hours['mode'].eq(row.source_mode)&hours.step.eq(row.step)]
        if len(selected)!=1:raise ValueError('source state identity')
        r=selected.iloc[0]; eligible=bool(r.initial_admitted and r.ledger_active)
        if flag(row.eligible)!=eligible:raise ValueError('eligibility differs')
        if not eligible:continue
        step=int(row.step); stamp=pd.Timestamp(row.start_utc)
        nominal,_=apply_shift_protocol(frame.loc[stamp:stamp+pd.Timedelta(hours=23)],scenario_by_name(shifts,row.scenario))
        before=float(r.remaining_upper_budget_eur+r.stage_upper_eur); budget=before-(24-step)*cfg['numeric_reserve_eur_per_remaining_hour']
        near(float(row.allowed_upper_budget_eur),budget,'matched allowance',1e-7)
        saved=pd.read_parquet(root/f'plans_{number:05d}.parquet')
        roles={'source_cached'}|({'full_mip'} if flag(row.mip_success) else set())|({'sector_or_cached'} if flag(row.lp_success) else set())
        if set(saved.comparison_plan)!=roles:raise ValueError('saved accepted-plan roles differ')
        cache=original_plans.loc[original_plans.actor_seed.eq(row.actor_seed)&original_plans.proposal_source.eq('learned')&original_plans['mode'].eq(row.source_mode)&original_plans.decision_step.eq(step-1)].sort_values('planned_step').iloc[1:]
        proposal=np.array([r['proposed_'+n] for n in ACTION_NAMES],float); distances={}
        for role in roles:
            p=saved.loc[saved.comparison_plan.eq(role)].copy()
            if len(p)!=24-step:raise ValueError('saved plan length')
            if role=='source_cached':
                near(p[CONTROLS],cache[CONTROLS],'prior cache commands unchanged')
                p=refresh_cached_auxiliaries(p,r,nominal,system,cost,envelope)
            action=check_saved_plan(p,r,nominal,system,cost,envelope,budget)
            if role!='source_cached':
                metric='mip' if role=='full_mip' else 'lp'; distance=float(np.abs(action-proposal).sum())
                near(float(row[metric+'_distance_l1']),distance,'independent correction distance')
                distances[metric]=distance
            if role=='sector_or_cached' and not flag(row.lp_cached_fallback):
                for name,k in [('battery',2),('thermal_storage',3)]:
                    modes=p[name+'_charge_mode'].to_numpy()
                    near(modes[0],float(proposal[k]>=0.),'first direction from proposal')
                    near(modes[1:],cache[name+'_charge_mode'].to_numpy()[1:],'future directions from cache')
            if role=='sector_or_cached' and flag(row.lp_cached_fallback):
                near(p[CONTROLS],cache[CONTROLS],'fallback command identity')
        if len(distances)==2:near(float(row.paired_distance_difference),distances['lp']-distances['mip'],'paired difference')
        checked.append(dict(zip(KEYS,[row[k] for k in KEYS]),plans_checked=len(roles)))
        if number%100==0:print('PAIRED AUDIT',number,'/',len(states),flush=True)
    for name,digest in protocol['source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('experiment source changed during audit: '+name)
    for name,digest in audit_sources.items():
        if sha(ROOT/name)!=digest:raise ValueError('audit source changed during run: '+name)
    out=root/('audit_partial_'+str(len(states)) if args.partial else 'audit')
    out.mkdir(exist_ok=True); pd.DataFrame(checked).to_csv(out/'states_checked.csv',index=False)
    report=dict(status='PASSED independent saved-plan algebra and paired information checks',
                partial=args.partial,states=len(states),eligible_states=len(checked),
                protocol_sha256=sha(root/'protocol.json'),states_snapshot_sha256=__import__('hashlib').sha256(raw).hexdigest(),
                audit_source_sha256=audit_sources,
                limits='No optimization rerun or proof of the solver dual bound; retrospective states, not closed-loop outcomes. Original cache auxiliaries are refreshed at current beliefs without changing commands.')
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

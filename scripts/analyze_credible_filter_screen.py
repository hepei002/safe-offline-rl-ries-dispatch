"""Independent physical/cost and conditional-certificate audit of the screen."""
from pathlib import Path
import argparse
import hashlib
import io
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_credible_filter_screen import KEYS
from scripts.audit_bdg2_physical_balances import reconstruct
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.experiments.model_mismatch import MismatchSpec,make_deployment_model
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
CASE=['noise_seed','scenario','start_utc','mismatch']
METRICS=['supply_unsafe_rate','joint_unsafe_rate','settled_cost_eur','full_settled_cost_eur',
         'intervention_rate','mean_correction_l1','uncertified_fallback_hours']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_grid(f,protocol,complete):
    c=protocol['configuration']
    variants=[(-1,0,m) for m in c['baseline_modes']]+[(c['actor_seed'],p,m) for p in protocol['checkpoints'] for m in c['policy_modes']]
    expected={(noise,actor,p,scenario,start,s['name'],mode) for noise,scenario,start,s,(actor,p,mode)
        in itertools.product(c['noise_seeds'],protocol['scenarios'],protocol['starts'],protocol['mismatch_specs'],variants)}
    observed=set(f[KEYS].itertuples(index=False,name=None))
    if len(observed)!=len(f) or not observed.issubset(expected) or (complete and observed!=expected):raise ValueError('invalid credible-screen episode grid')
    if not f.groupby(CASE).size().eq(len(variants)).all():raise ValueError('partial committed physical case')


def audited_regularizer(f,truth,plant,cost):
    total=np.zeros(len(f));c=cost['costs'];thermal=None
    for n,cap,state,loss,fee in [('battery','energy_capacity_mwh','battery_soc_mwh','hourly_self_discharge','battery_throughput_eur_per_mwh'),
        ('thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th','hourly_heat_loss','thermal_throughput_eur_per_mwh_th')]:
        s=plant[n];energy=f[state].to_numpy(float);previous=np.r_[s['soc_initial']*s[cap],energy[:-1]]
        delta=energy-(1-s[loss])*previous;charge=np.maximum(delta,0.)/s['charge_efficiency'];discharge=np.maximum(-delta,0.)*s['discharge_efficiency']
        total+=c.get(fee,.1)*(charge+discharge)
        if n=='thermal_storage':thermal=(charge,discharge)
    hc,hd=thermal
    dump=np.maximum(f.chp_electric_mw.to_numpy()*plant['chp']['heat_to_power_ratio']+f.heat_pump_heat_mw_th.to_numpy()+hd-hc-truth.heat_load_mw_th.to_numpy(),0.)
    return total+c.get('heat_dump_penalty_eur_per_mwh_th',1.)*dump


def contrasts(episodes):
    left=episodes[episodes['mode'].eq('credible_filter')];rows=[]
    for mode in sorted(set(episodes['mode'])-{'credible_filter'}):
        right=episodes[episodes['mode'].eq(mode)]
        pair=CASE+(['actor_seed','checkpoint'] if mode not in ['upper_mpc_persistent','legacy_bounded_24h'] else [])
        j=left.merge(right,on=pair,suffixes=('_left','_right'),validate='many_to_one' if len(pair)==len(CASE) else 'one_to_one')
        if len(j)!=len(left):raise ValueError('unmatched comparison')
        checkpoint='checkpoint_left' if 'checkpoint_left' in j else 'checkpoint'
        for key,g in j.groupby([checkpoint,'scenario','mismatch']):
            r=dict(checkpoint=key[0],scenario=key[1],mismatch=key[2],contrast='credible_filter minus '+mode,paired_cases=len(g))
            for m in METRICS:
                # No actor is queried in standalone economic baselines. Their
                # stored zero is an unavailable intervention metric, not zero
                # intervention relative to a learned proposal.
                r[m+'_difference_mean']=(None if len(pair)==len(CASE) and m in ['intervention_rate','mean_correction_l1']
                    else float((g[m+'_left']-g[m+'_right']).mean()))
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--partial',action='store_true');a=p.parse_args()
    root=ROOT/('results/epsr_rebuild/credible_filter_screen_v1'+('_smoke' if a.smoke else ''))
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for section in ['source_sha256','checkpoint_sha256']:
        for n,v in protocol[section].items():
            if sha(ROOT/n)!=v:raise ValueError('frozen source/checkpoint changed: '+n)
    raw=(root/'episodes.csv').read_bytes();episodes=pd.read_csv(io.BytesIO(raw));validate_grid(episodes,protocol,not a.partial)
    if not a.partial:
        complete=json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
        if sha(root/'protocol.json')!=complete['protocol_sha256']:raise ValueError('protocol hash differs')
        for n,v in complete['output_sha256'].items():
            if sha(root/n)!=v:raise ValueError('output changed: '+n)
    names={f'noise{n:02d}_{s}_{pd.Timestamp(d):%Y%m%d}_{m}.parquet' for n,s,d,m in episodes[CASE].drop_duplicates().itertuples(index=False,name=None)}
    if not a.partial and names!={x.name for x in (root/'hourly').glob('*.parquet')}:raise ValueError('foreign/missing trace block')
    trace=pd.concat([pd.read_parquet(root/'hourly'/n) for n in sorted(names)],ignore_index=True)
    if len(trace)!=24*len(episodes) or trace.duplicated(KEYS+['step']).any():raise ValueError('bad hourly coverage')
    if not trace.groupby(KEYS).step.agg(lambda x:set(x)==set(range(24))).all():raise ValueError('bad hourly step grid')
    if not np.isfinite(trace.select_dtypes(include='number').to_numpy()).all():raise ValueError('nonfinite numeric traces')
    source,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    shift=load_shift_protocol();specs={x['name']:MismatchSpec(**x) for x in protocol['mismatch_specs']};audits=[]
    for case,block in trace.groupby(CASE):
        noise,scenario,start,mismatch=case;s=pd.Timestamp(start);day=source.loc[s:s+pd.Timedelta(hours=23)]
        nominal,_=apply_shift_protocol(day,scenario_by_name(shift,scenario));truth,plant=make_deployment_model(nominal,system,specs[mismatch],seed=noise)
        for (actor,checkpoint,mode),f in block.groupby(['actor_seed','checkpoint','mode']):
            f=f.sort_values('step');key=dict(zip(CASE,case),actor_seed=actor,checkpoint=checkpoint,mode=mode)
            physical=reconstruct(truth,plant,cost,f);reg=audited_regularizer(f,truth,plant,cost)
            if not np.allclose(f.regularizer_eur,reg,rtol=1e-9,atol=1e-5):raise ValueError('regularizer reconstruction differs')
            ramp=np.zeros(24,bool)
            for col,n,suffix in [('chp_electric_mw','chp','mw_per_hour'),('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                delta=np.diff(f[col]);ramp[1:]|=(delta>plant[n]['ramp_up_'+suffix]+1e-6)|(-delta>plant[n]['ramp_down_'+suffix]+1e-6)
            if not np.array_equal(f.ramp_violation.to_numpy(),ramp.astype(float)):raise ValueError('ramp flags differ')
            initial=[plant['battery']['soc_initial']*plant['battery']['energy_capacity_mwh'],plant['thermal_storage']['soc_initial']*plant['thermal_storage']['energy_capacity_mwh_th']]
            vb=cost['costs']['electricity_import_eur_per_mwh']['base']/system['battery']['charge_efficiency']
            vh=cost['costs']['electricity_import_eur_per_mwh']['base']/(3*system['thermal_storage']['charge_efficiency'])
            settlement=vb*(initial[0]-f.battery_soc_mwh.iloc[-1])+vh*(initial[1]-f.thermal_soc_mwh_th.iloc[-1])
            full=float(f.raw_cost_eur.sum()+reg.sum()+settlement)
            if not np.isclose(f.actual_settled_stage_eur.sum(),full,atol=1e-5,rtol=1e-9):raise ValueError('stage/end inventory telescope differs')
            audit=dict(key,independent_full_cost=full,independent_settlement=settlement,
                supply_unsafe_rate=f.supply_unsafe.mean(),joint_unsafe_rate=f.joint_unsafe.mean(),
                independent_joint_unsafe_rate=physical['audited_joint_unsafe_rate'],raw_episode_cost_eur=f.raw_cost_eur.sum(),
                mean_correction_l1=f.correction_l1.mean(),intervention_rate=f.intervened.mean(),
                uncertified_fallback_hours=f.uncertified_fallback.sum(),external_episode_covered=float(f.external_episode_covered.all()),
                conditional_stage_bound_failures=int(((f.external_episode_covered==1)&(f.first_certificate==1)&
                    (f.actual_settled_stage_eur>f.modeled_stage_upper_eur+1e-3)).sum()),
                conditional_first_certificate_failures=int(((f.external_episode_covered==1)&(f.first_certificate==1)&(f.joint_unsafe==1)).sum()),
                conditional_recursive_fallback=int(mode in ['credible_filter','upper_mpc_persistent','credible_filter_no_ledger']
                    and f.status.iloc[0]=='hard_feasible_plan' and f.external_episode_covered.all() and f.uncertified_fallback.any()))
            if not np.isclose(audit['joint_unsafe_rate'],audit['independent_joint_unsafe_rate'],atol=1e-12):raise ValueError('underreported joint physical failure')
            audits.append(audit)
    audited=pd.DataFrame(audits);j=episodes.merge(audited,on=KEYS,suffixes=('_summary','_audit'),validate='one_to_one')
    if len(j)!=len(episodes):raise ValueError('episode/audit keys differ')
    for m in ['supply_unsafe_rate','joint_unsafe_rate','mean_correction_l1','intervention_rate','raw_episode_cost_eur','uncertified_fallback_hours','external_episode_covered']:
        if not np.allclose(j[m+'_summary'],j[m+'_audit'],rtol=1e-10,atol=1e-7):raise ValueError('trace aggregate differs: '+m)
    if not np.allclose(j.full_settled_cost_eur,j.independent_full_cost,rtol=1e-9,atol=1e-5):raise ValueError('full cost differs')
    if not np.allclose(j.inventory_settlement_eur,j.independent_settlement,rtol=1e-9,atol=1e-5):raise ValueError('settlement differs')
    bound=j.day_budget_available.eq(1)
    if (j.loc[bound,'spent_upper_cost_eur']>j.loc[bound,'initial_upper_budget_eur']+1e-3).any():raise ValueError('modeled ledger exceeds budget')
    valid=bound&j.external_episode_covered_summary.eq(1)
    if (j.loc[valid,'full_settled_cost_eur']>j.loc[valid,'initial_upper_budget_eur']+1e-3).any():raise ValueError('covered full-day cost exceeds budget')
    failure_fields=['conditional_stage_bound_failures','conditional_first_certificate_failures','conditional_recursive_fallback']
    if (audited[failure_fields].sum()>0).any():raise ValueError('candidate conditional certificate falsified; retain failed results')
    tag=f'partial_{len(episodes):04d}' if a.partial else ('smoke' if a.smoke else 'complete')
    out=ROOT/'analysis'/protocol['name']/tag;out.mkdir(parents=True,exist_ok=True)
    audited.to_csv(out/'physical_audit.csv',index=False);contrasts(episodes).to_csv(out/'paired_effects.csv',index=False)
    aggregate=episodes.groupby(['checkpoint','scenario','mismatch','mode'])[METRICS].mean().reset_index()
    aggregate.loc[aggregate['mode'].isin(['upper_mpc_persistent','legacy_bounded_24h']),['intervention_rate','mean_correction_l1']]=np.nan
    aggregate.to_csv(out/'aggregate.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(status='PROVISIONAL partial seasonal snapshot' if a.partial else protocol['role'],
        episodes=len(episodes),hours=len(trace),protocol_sha256=sha(root/'protocol.json'),episode_snapshot_sha256=hashlib.sha256(raw).hexdigest(),
        analysis_dependencies_sha256={n:sha(ROOT/n) for n in ['scripts/analyze_credible_filter_screen.py','scripts/audit_bdg2_physical_balances.py']},
        conditional_event_counts=audited[failure_fields].sum().to_dict(),
        limits='single-noise/actor pilot; no novelty/adequacy conclusion. Standalone-baseline intervention metrics unavailable, not zero. L1 and command-gap fields remain runtime diagnostics; issued/planned controls must be logged in the expanded final protocol.'),indent=2),encoding='utf-8')
    print('INDEPENDENT SCREEN AUDIT PASSED',len(episodes),'episodes',len(trace),'hours')
    print(episodes.groupby('mode')[['joint_unsafe_rate','full_settled_cost_eur','uncertified_fallback_hours']].mean().round(4).to_string())


if __name__=='__main__':main()

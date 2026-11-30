"""Complete-only V2.1 aggregation with admission/coverage and call-scope guards.

Raw timing is retained but is not used to claim an isolated speedup. Proposal
MILPs are source-defined reconstructions, not correction-solver log entries.
"""
from pathlib import Path
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import case_inputs,sha

KEYS=['case','noise_seed','actor_seed','proposal_source','scenario','start_utc','mismatch','mode']
PHYSICAL=['case','noise_seed','scenario','start_utc','mismatch']
METRICS=['full_settled_cost_eur','supply_unsafe_rate','joint_unsafe_rate',
         'electric_unserved_mwh','heat_unserved_mwh_th','intervention_rate','mean_correction_l1',
         'cached_fallback_hours','uncertified_fallback_hours','external_episode_covered',
         'initial_admitted','day_budget_available','online_milp_calls','lp_calls']


def validate_grid(f,p):
    c=p['configuration'];chunk=p['chunk']
    variants=[(-1,'none',m) for m in c['baseline_modes']]+[(s,'learned',m) for s in c['actor_seeds'] for m in c['proposal_modes']]+[(-1,'nominal_mpc',m) for m in c['proposal_modes']]
    expected={(chunk['case'],chunk['noise_seed'],actor,source,scenario,date,spec['name'],mode)
              for scenario,date,spec,(actor,source,mode) in itertools.product(p['scenarios'],p['starts'],p['mismatch_specs'],variants)}
    actual=set(f[KEYS].itertuples(index=False,name=None))
    if len(actual)!=len(f) or actual!=expected:raise ValueError('incomplete, duplicate or foreign grid')
    return len(expected)


def prepare(f):
    f=f.copy()
    for c in METRICS:
        f[c]=pd.to_numeric(f[c],errors='coerce')
    if not np.isfinite(f[METRICS].to_numpy(float)).all():raise ValueError('nonfinite complete episode outcome')
    for c in ['external_episode_covered','initial_admitted','day_budget_available']:
        if not f[c].isin([0,1]).all():raise ValueError('invalid binary outcome '+c)
    protected=f['mode'].ne('raw')
    f['admission_status']=np.where(~protected,'not_applicable',np.where(f.initial_admitted.eq(1),'admitted','not_admitted'))
    f['coverage_status']=np.where(f.external_episode_covered.eq(1),'covered','uncovered')
    f.loc[f.proposal_source.eq('none'),['intervention_rate','mean_correction_l1']]=np.nan
    f['admitted_for_reporting']=np.where(protected,f.initial_admitted,np.nan)
    # Same physical world/sensor draw is used by all proposal/control variants.
    if f.groupby(PHYSICAL).external_episode_covered.nunique().gt(1).any():
        raise ValueError('physical information coverage depends on controller')
    return f


def hourly_statistics(f,system):
    if list(f.step.sort_values())!=list(range(24)):raise ValueError('24-hour trace required')
    result={}
    for name,prefix,action,suffix in [('battery','battery','battery_power_fraction','mw'),
                                     ('thermal_storage','thermal','thermal_power_fraction','mw_th')]:
        a=f['issued_'+action].clip(-1.,1.).to_numpy(float)
        request=np.maximum(a,0)*system[name]['charge_power_'+suffix]-np.maximum(-a,0)*system[name]['discharge_power_'+suffix]
        executed=f['realized_'+prefix+'_charge_'+suffix].to_numpy(float)-f['realized_'+prefix+'_discharge_'+suffix].to_numpy(float)
        gap=np.abs(request-executed)
        result[prefix+'_max_command_gap_'+suffix]=float(gap.max())
        result[prefix+'_command_gap_hours']=int((gap>1e-6).sum())
    scope=f.initial_admitted.eq(1)&f.external_episode_covered.eq(1)&f.uncertified_fallback.eq(0)&f.step.gt(0)
    mode=str(f['mode'].iloc[0]);source=str(f.proposal_source.iloc[0])
    checked=f.loc[scope]
    if mode in ['cached_only','cached_lp']:
        if checked.milp_calls.gt(0).any() or (mode=='cached_lp' and checked.lp_calls.gt(1).any()):
            raise ValueError('conditional correction-stage call contract contradicted')
    result['checked_postinitial_correction_decisions']=len(checked)
    result['max_checked_postinitial_correction_milp_calls']=None if checked.empty else int(checked.milp_calls.max())
    result['max_checked_postinitial_correction_lp_calls']=None if checked.empty else int(checked.lp_calls.max())
    result['nominal_mpc_proposal_milp_calls_reconstructed']=int(f.proposal_queried.sum()) if source=='nominal_mpc' else 0
    result['emergency_or_failed_call_history_unavailable_hours']=int(f.uncertified_fallback.sum())
    return result


def summary(f,keys):
    a=f.groupby(keys,dropna=False).agg(episodes=('mode','size'),
        mean_full_cost_eur=('full_settled_cost_eur','mean'),
        supply_event_percent=('supply_unsafe_rate',lambda x:100*x.mean()),
        joint_event_percent=('joint_unsafe_rate',lambda x:100*x.mean()),
        electric_unserved_mwh=('electric_unserved_mwh','sum'),heat_unserved_mwh_th=('heat_unserved_mwh_th','sum'),
        admission_fraction=('admitted_for_reporting','mean'),coverage_fraction=('external_episode_covered','mean'),
        intervention_fraction=('intervention_rate','mean'),mean_correction_l1=('mean_correction_l1','mean'),
        cached_fallback_hours=('cached_fallback_hours','sum'),uncertified_fallback_hours=('uncertified_fallback_hours','sum'),
        battery_max_command_gap_mw=('battery_max_command_gap_mw','max'),
        thermal_max_command_gap_mw_th=('thermal_max_command_gap_mw_th','max'),
        proposal_milp_calls_reconstructed=('nominal_mpc_proposal_milp_calls_reconstructed','sum'))
    return a.reset_index()


def main():
    cp=ROOT/'configs/credible_v21_expanded.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    frames=[];details=[];sources=[Path(__file__),cp,ROOT/'scripts/credible_case_io.py']
    for case,noise in itertools.product(cfg['cases'],cfg['noise_seeds']):
        root=ROOT/cfg['results_dir']/f'{case}_noise{noise:02d}'
        p=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
        done=json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
        ap=ROOT/'analysis/credible_v21_expanded'/root.name/'audit.json'
        audit=json.loads(ap.read_text(encoding='utf-8'))
        if (root/'FAILED.json').exists() or not audit['status'].startswith('PASSED complete grid;'):
            raise ValueError('failed or incomplete independent audit')
        if p['configuration']!=dict(cfg,storage_capacity_lower_factor=yaml.safe_load((ROOT/cfg['uncertainty_reference']).read_text(encoding='utf-8'))['storage_capacity_lower_factor']):
            raise ValueError('configuration differs from declared full rerun')
        if sha(root/'protocol.json')!=done['protocol_sha256'] or audit['protocol_sha256']!=done['protocol_sha256']:
            raise ValueError('protocol identity differs')
        if sha(root/'episodes.csv')!=audit['episode_snapshot_sha256']:raise ValueError('audited episode snapshot differs')
        for category in ['source_sha256','checkpoint_sha256']:
            for n,v in p[category].items():
                if sha(ROOT/n)!=v:raise ValueError('frozen input differs '+n)
        for n,v in done['output_sha256'].items():
            if sha(root/n)!=v:raise ValueError('frozen output differs '+n)
        for n,v in audit['audit_dependencies_sha256'].items():
            if sha(ROOT/n)!=v:raise ValueError('audit dependency differs '+n)
        f=pd.read_csv(root/'episodes.csv',keep_default_na=False)
        expected=validate_grid(f,p)
        if done['episodes']!=expected or audit['episodes']!=expected:raise ValueError('completion size differs')
        _,system,_,_=case_inputs(case)
        records=[]
        for path in sorted((root/'hourly').glob('*.parquet')):
            trace=pd.read_parquet(path)
            for identity,g in trace.groupby(KEYS,dropna=False):
                records.append(dict(zip(KEYS,identity),**hourly_statistics(g,system)))
        extra=pd.DataFrame(records)
        if extra.duplicated(KEYS).any() or len(extra)!=len(f):raise ValueError('trace outcome coverage differs')
        f=f.merge(extra,on=KEYS,validate='one_to_one')
        frames.append(f);sources += [root/'protocol.json',root/'COMPLETE.json',root/'episodes.csv',ap]
        details.append(dict(case=case,noise_seed=noise,episodes=len(f),hours=24*len(f)))
        print(f'READ COMPLETE {case} noise={noise} {len(f)}',flush=True)
    episodes=prepare(pd.concat(frames,ignore_index=True))
    if len(episodes)!=12672:raise ValueError('declared 12672-episode grid differs')
    out=ROOT/'analysis/credible_v21_expanded/full_analysis';out.mkdir(parents=True,exist_ok=True)
    episodes.to_csv(out/'episodes_with_command_checks.csv',index=False)
    primary=['case','proposal_source','actor_seed','mode']
    summary(episodes,primary).to_csv(out/'aggregate.csv',index=False)
    summary(episodes,primary+['coverage_status','admission_status']).to_csv(out/'coverage_admission_strata.csv',index=False)
    summary(episodes,primary+['scenario','mismatch']).to_csv(out/'scenario_mismatch.csv',index=False)
    summary(episodes,primary+['noise_seed']).to_csv(out/'noise_seed.csv',index=False)
    report=dict(episodes=len(episodes),hours=24*len(episodes),chunks=details,physical_demand_cases=2,clock_views=3,
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        output_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))},
        limits='Complete development grid, not final ten-seed confirmation or independent field trials. Robin clocks are one cluster. Intervention is unavailable for controls without proposals. Solver-count property is conditional and correction-stage only; nominal-MPC proposal MILPs are separately reconstructed from code, emergency/failed instrumentation may be unavailable. No concurrent-timing speedup or uniform superiority claim.')
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2))


if __name__=='__main__':main()

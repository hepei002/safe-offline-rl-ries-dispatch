"""Complete-grid descriptive results, not independent deployment probabilities."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import sha

NUMERIC=['full_settled_cost_eur','electric_unserved_mwh','heat_unserved_mwh_th',
         'supply_unsafe_rate','joint_unsafe_rate','battery_max_command_gap_mw',
         'thermal_max_command_gap_mw_th','uncertified_fallback_hours','cached_fallback_hours']


def prepare(episodes):
    if not set(episodes.status).issubset({'executed','ineligible_forecast'}):
        raise ValueError('failed/unknown status requires explicit analysis, not silent exclusion')
    keys=['case','start_utc','plant_condition','controller']
    if episodes.duplicated(keys).any():raise ValueError('duplicate episode identity')
    f=episodes.loc[episodes.status.eq('executed')].copy()
    for c in NUMERIC:
        f[c]=pd.to_numeric(f[c],errors='coerce')
    if not np.isfinite(f[NUMERIC].to_numpy(float)).all():raise ValueError('nonfinite executed outcome')
    if not pd.to_numeric(f.hours).eq(24).all():raise ValueError('partial executed episode')
    for c in ['initial_admitted','external_episode_covered','storage_parameters_covered']:
        f[c]=f[c].astype(str).str.lower().map({'true':True,'false':False})
        if f[c].isna().any():raise ValueError('invalid flag '+c)
    return f


def aggregates(f):
    rows=[]
    for (case,condition,controller),part in f.groupby(['case','plant_condition','controller']):
        r=dict(case=case,plant_condition=condition,controller=controller,episodes=len(part),
            date_conditions=len(part[['start_utc','plant_condition']].drop_duplicates()),
            mean_full_cost_eur=float(part.full_settled_cost_eur.mean()),
            electric_unserved_mwh=float(part.electric_unserved_mwh.sum()),
            heat_unserved_mwh_th=float(part.heat_unserved_mwh_th.sum()),
            supply_unsafe_rate=float(part.supply_unsafe_rate.mean()),joint_unsafe_rate=float(part.joint_unsafe_rate.mean()),
            battery_max_command_gap_mw=float(part.battery_max_command_gap_mw.max()),
            thermal_max_command_gap_mw_th=float(part.thermal_max_command_gap_mw_th.max()),
            initial_admitted=None if controller=='raw_nominal_mpc' else int(part.initial_admitted.sum()),
            uncovered_episodes=int((~part.external_episode_covered).sum()),
            storage_covered_episodes=int(part.storage_parameters_covered.sum()),
            uncertified_fallback_hours=int(part.uncertified_fallback_hours.sum()),cached_fallback_hours=int(part.cached_fallback_hours.sum()))
        rows.append(r)
    return pd.DataFrame(rows)


def paired_contrasts(f):
    keys=['case','start_utc','plant_condition'];rows=[]
    for correction in ['mip_correction','cached_lp_correction']:
        left=f.loc[f.controller.eq(correction)]
        for baseline in ['raw_nominal_mpc','robust_mpc','cached_only']:
            right=f.loc[f.controller.eq(baseline)]
            pair=left.merge(right,on=keys,suffixes=('_correction','_baseline'),validate='one_to_one')
            if len(pair)!=len(left) or len(pair)!=len(right):raise ValueError('unmatched physical conditions')
            for _,p in pair.iterrows():
                r={k:p[k] for k in keys};r.update(correction=correction,baseline=baseline)
                for c in NUMERIC:r[c+'_difference']=float(p[c+'_correction']-p[c+'_baseline'])
                denominator=abs(float(p.full_settled_cost_eur_baseline))
                r['relative_full_cost_difference_percent']=None if denominator<=1e-9 else 100*r['full_settled_cost_eur_difference']/denominator
                rows.append(r)
    return pd.DataFrame(rows)


def main():
    cfg=yaml.safe_load((ROOT/'configs/causal_forecast_control_v1.yaml').read_text(encoding='utf-8'))
    frames=[];sources=[Path(__file__),ROOT/'configs/causal_forecast_control_v1.yaml']
    for case in cfg['cases']:
        root=ROOT/cfg['results_dir']/case
        done=json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
        ap=ROOT/'analysis/causal_forecast_control_v1'/case/'audit.json'
        audit=json.loads(ap.read_text(encoding='utf-8'))
        if not audit['status'].startswith('PASSED') or audit['episodes_sha256']!=sha(root/'episodes.csv'):
            raise ValueError('complete independent audit required')
        if sha(root/'protocol.json')!=done['protocol_sha256'] or audit['protocol_sha256']!=done['protocol_sha256']:
            raise ValueError('protocol identity differs')
        for n,v in done['output_sha256'].items():
            if sha(root/n)!=v:raise ValueError('complete output differs '+n)
        for n,v in audit['audit_source_sha256'].items():
            if sha(ROOT/n)!=v:raise ValueError('audit source changed '+n)
        frames.append(pd.read_csv(root/'episodes.csv',keep_default_na=False))
        sources += [root/'protocol.json',root/'COMPLETE.json',root/'episodes.csv',ap]
    episodes=pd.concat(frames,ignore_index=True);f=prepare(episodes)
    skipped=int(episodes.status.eq('ineligible_forecast').sum())
    if len(episodes)!=cfg['expected_declared_entries'] or len(f)!=cfg['expected_executed_episodes'] or skipped!=cfg['expected_ineligible_entries']:
        raise ValueError('predeclared full experiment count differs')
    aggregate=aggregates(f);contrasts=paired_contrasts(f)
    out=ROOT/'analysis/causal_forecast_control_v1/full_analysis';out.mkdir(parents=True,exist_ok=True)
    aggregate.to_csv(out/'aggregate.csv',index=False);contrasts.to_csv(out/'paired_contrasts.csv',index=False)
    f.to_csv(out/'executed_outcomes.csv',index=False)
    rows=[]
    for k,p in contrasts.groupby(['case','plant_condition','correction','baseline']):
        v=p.relative_full_cost_difference_percent
        rows.append(dict(zip(['case','plant_condition','correction','baseline'],k),
            pairs=len(p),mean_cost_difference_eur=float(p.full_settled_cost_eur_difference.mean()),
            median_relative_cost_difference_percent=float(v.median()),
            min_relative_cost_difference_percent=float(v.min()),max_relative_cost_difference_percent=float(v.max()),
            mean_joint_event_rate_difference=float(p.joint_unsafe_rate_difference.mean())))
    pd.DataFrame(rows).to_csv(out/'paired_summary.csv',index=False)
    report=dict(declared_entries=len(episodes),executed_episodes=len(f),ineligible_entries=skipped,hours=24*len(f),
        case_views=len(cfg['cases']),physical_demand_cases=2,eligible_date_views=int(f[['case','start_utc']].drop_duplicates().shape[0]),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        output_sha256={p.name:sha(p) for p in sorted(out.glob('*.csv'))},
        limits='Descriptive paired constructed conditions, no independent-trial confidence intervals/p-values, no field risk. Two Robin clocks are one cluster. Corrections query the same nominal-MPC RULE at their own evolving states, not identical action vectors; only the separate matched-state study holds proposal vectors identical. Costs include the same fixed endpoint valuation, not physical replenishment. Complete skips/failures remain explicit.')
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(aggregate.to_string(index=False));print(json.dumps(report,indent=2))


if __name__=='__main__':main()

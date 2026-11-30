"""Integrity audit and paired 24h versus 1h/6h development comparisons."""
from pathlib import Path
import argparse
import hashlib
import io
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_physical_full_horizon import verify_manifest
from scripts.analyze_physical_backup_development import validate_grid,KEYS,PAIR_KEYS,METRICS


def validate_shared_information(base,new):
    for field in ['starts','mismatch_specs']:
        if base[field]!=new[field]:raise ValueError(f'unequal comparison {field}')
    for field in ['seeds','scenarios','envelope','storage_capacity_lower_factor',
                  'information_contract','forecast_provenance','dataset_calendar']:
        if base['configuration'][field]!=new['configuration'][field]:
            raise ValueError(f'unequal controller information/conditions: {field}')
    for field,digest in base['source_sha256'].items():
        if new['source_sha256'].get(field)!=digest:raise ValueError('common implementation changed')


def paired_contrast(frame,left,right):
    a=frame[frame['mode']==left];b=frame[frame['mode']==right]
    joined=a.merge(b,on=PAIR_KEYS,suffixes=('_left','_right'),validate='one_to_one')
    if len(joined)!=len(a) or len(joined)!=len(b):raise ValueError('unmatched horizon comparison')
    rows=[]
    for (scenario,mismatch),g in joined.groupby(['scenario','mismatch']):
        row=dict(contrast=f'{left} minus {right}',scenario=scenario,mismatch=mismatch,paired_episodes=len(g))
        for metric in METRICS:
            v=g[metric+'_left']-g[metric+'_right']
            row[metric+'_difference_mean']=v.mean()
            row[metric+'_difference_q10']=v.quantile(.1);row[metric+'_difference_q90']=v.quantile(.9)
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');a=p.parse_args()
    base=ROOT/'results/epsr_rebuild/physical_backup_annual_development_v1'
    root=ROOT/'results/epsr_rebuild/physical_full_horizon_development_v1'
    base_complete,bp=verify_manifest(base)
    pp=root/'protocol.json';np_=json.loads(pp.read_text(encoding='utf-8'))
    validate_shared_information(bp,np_)
    if np_['base_protocol_sha256']!=base_complete['protocol_sha256']:raise ValueError('wrong parent protocol')
    for source,digest in np_['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError('new frozen source changed')
    raw=(root/'episodes.csv').read_bytes();new=pd.read_csv(io.BytesIO(raw))
    validate_grid(new,np_,complete=not a.partial)
    if not a.partial:
        complete,_=verify_manifest(root)
        hourly=pd.concat([pd.read_parquet(x) for x in sorted((root/'hourly').glob('*.parquet'))],ignore_index=True)
        if len(hourly)!=24*len(new) or hourly.duplicated(KEYS+['step']).any():raise ValueError('bad hourly coverage')
        if not hourly.groupby(KEYS).step.agg(lambda s:set(s)==set(range(24))).all():raise ValueError('bad steps')
        traced=hourly.groupby(KEYS).agg(unsafe_step_rate=('actual_supply_unsafe','mean'),
            covered_certificate_failures=('covered_certificate_failure','sum'),
            ramp_violation_hours=('ramp_violation','sum'),soc_violation_hours=('soc_violation','sum')).reset_index()
        joined=new.merge(traced,on=KEYS,suffixes=('_episode','_trace'),validate='one_to_one')
        if len(joined)!=len(new):raise ValueError('missing hourly keys')
        for field in ['unsafe_step_rate','covered_certificate_failures','ramp_violation_hours','soc_violation_hours']:
            if not np.allclose(joined[field+'_episode'],joined[field+'_trace'],rtol=0,atol=1e-12):raise ValueError('hourly metric differs')
    old=pd.read_csv(base/'episodes.csv')
    # For a partial snapshot, restrict ALL modes to exactly the new cases.
    old=old.merge(new[PAIR_KEYS].drop_duplicates(),on=PAIR_KEYS,validate='many_to_one')
    frame=pd.concat([old,new],ignore_index=True)
    if frame.duplicated(KEYS).any():raise ValueError('duplicate combined keys')
    contrasts=pd.concat([paired_contrast(frame,f'{family}_24h',f'{family}_{h}h')
        for family in ['nominal','bounded'] for h in [1,6]],ignore_index=True)
    aggregate=frame.groupby(['scenario','mode'])[METRICS].mean().reset_index()
    tag=f'partial_{len(new):04d}' if a.partial else 'complete'
    out=ROOT/'analysis/physical_full_horizon_development_v1'/tag;out.mkdir(parents=True,exist_ok=True)
    aggregate.to_csv(out/'aggregate.csv',index=False);contrasts.to_csv(out/'paired_effects.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(status='PROVISIONAL calendar snapshot' if a.partial else 'complete single-seed development comparison',
        new_episodes=len(new),combined_episodes=len(frame),new_episodes_sha256=hashlib.sha256(raw).hexdigest(),
        base_episodes_sha256=base_complete['outputs_sha256']['episodes.csv'],
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        information_contract='same nominal episode trajectory, measured state and parameters; no hidden actual-model data',
        limitations='Constructed forecasts, seed 0 only, no recursive guarantee; latencies not isolated; mismatch conditions are not population frequencies.'),indent=2),encoding='utf-8')
    print(aggregate[['scenario','mode','unsafe_step_rate','settled_cost_eur','heat_unserved_mwh_th']].to_string(index=False))


if __name__=='__main__':main()

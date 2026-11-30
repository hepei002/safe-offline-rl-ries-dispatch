"""Audit same-information backup comparisons; never promote a partial grid.

Paired differences use identical dates, scenarios, mismatch and disturbance
seeds. Quantiles describe date variability, not independent-seed confidence.
"""
from pathlib import Path
import argparse
import hashlib
import io
import itertools
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
KEYS=['seed','scenario','start_utc','mismatch','mode']
PAIR_KEYS=KEYS[:-1]
METRICS=['unsafe_step_rate','settled_cost_eur','full_settled_cost_eur',
    'electric_unserved_mwh','heat_unserved_mwh_th','ramp_violation_hours',
    'soc_violation_hours','covered_step_rate','covered_certificate_failures',
    'mean_decision_ms','final_battery_mwh','final_heat_mwh_th']
CONTRASTS=[('bounded_1h','nominal_1h'),('bounded_6h','nominal_6h'),
           ('nominal_6h','nominal_1h'),('bounded_6h','bounded_1h')]


def expected_keys(protocol):
    c=protocol['configuration']
    return set(itertools.product(c['seeds'],c['scenarios'],protocol['starts'],
        [s['name'] for s in protocol['mismatch_specs']],c['modes']))


def validate_grid(frame,protocol,*,complete):
    if frame.duplicated(KEYS).any():raise ValueError('duplicate episode key')
    seen=set(frame[KEYS].itertuples(index=False,name=None));expected=expected_keys(protocol)
    if not seen.issubset(expected):raise ValueError('undeclared episode keys')
    if complete and seen!=expected:raise ValueError('incomplete experiment')
    # A runner commits all mismatches/modes of a date atomically. Accepting a
    # partial date would bias summaries toward modes processed first.
    c=protocol['configuration'];per_day=len(protocol['mismatch_specs'])*len(c['modes'])
    if not (frame.groupby(['seed','scenario','start_utc']).size()==per_day).all():
        raise ValueError('partial committed day')
    values=frame[METRICS].to_numpy(float)
    if not np.isfinite(values).all():raise ValueError('nonfinite metric')
    for col in ['unsafe_step_rate','covered_step_rate']:
        if not frame[col].between(0,1).all():raise ValueError('invalid rate')
    if (frame['covered_certificate_failures']<0).any():raise ValueError('negative event count')
    return len(expected)


def paired_effects(frame):
    rows=[]
    for left,right in CONTRASTS:
        a=frame[frame['mode']==left];b=frame[frame['mode']==right]
        joined=a.merge(b,on=PAIR_KEYS,suffixes=('_left','_right'),validate='one_to_one')
        if len(joined)!=len(a) or len(joined)!=len(b):raise ValueError('unmatched comparator keys')
        for (scenario,mismatch),g in joined.groupby(['scenario','mismatch']):
            row=dict(contrast=f'{left} minus {right}',scenario=scenario,mismatch=mismatch,
                     paired_episodes=len(g),disturbance_seeds=g.seed.nunique())
            for m in METRICS:
                d=g[m+'_left']-g[m+'_right']
                row[m+'_difference_mean']=d.mean()
                row[m+'_difference_median']=d.median()
                row[m+'_difference_q10']=d.quantile(.1)
                row[m+'_difference_q90']=d.quantile(.9)
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true',
        help='Produce explicitly provisional complete-day snapshots while runner continues')
    a=p.parse_args();root=ROOT/'results/epsr_rebuild/physical_backup_annual_development_v1'
    pp=root/'protocol.json';protocol=json.loads(pp.read_text(encoding='utf-8'))
    for name,digest in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'frozen source changed: {name}')
    # Read once: concurrent atomic commits must not give different tables and hash.
    raw=(root/'episodes.csv').read_bytes();frame=pd.read_csv(io.BytesIO(raw))
    count=validate_grid(frame,protocol,complete=not a.partial)
    manifest=root/'COMPLETE.json'
    if not a.partial:
        if not manifest.exists():raise ValueError('completion manifest missing')
        m=json.loads(manifest.read_text(encoding='utf-8'))
        if m['protocol_sha256']!=hashlib.sha256(pp.read_bytes()).hexdigest():raise ValueError('protocol hash mismatch')
        for name,digest in m['outputs_sha256'].items():
            if hashlib.sha256((root/name).read_bytes()).hexdigest()!=digest:raise ValueError(f'output hash mismatch: {name}')
        hourly=pd.concat([pd.read_parquet(x) for x in sorted((root/'hourly').glob('*.parquet'))],ignore_index=True)
        if len(hourly)!=24*count or hourly.duplicated(KEYS+['step']).any():raise ValueError('invalid hourly grid')
        if not (hourly.groupby(KEYS).step.agg(lambda x:set(x)==set(range(24)))).all():raise ValueError('invalid hourly steps')
        for _,g in hourly.groupby(KEYS):
            if len(g)!=24:raise ValueError('missing hourly rows')
        # Validate independent aggregation of key safety counters from traces.
        traced=hourly.groupby(KEYS).agg(unsafe_step_rate=('actual_supply_unsafe','mean'),
            covered_certificate_failures=('covered_certificate_failure','sum'),
            ramp_violation_hours=('ramp_violation','sum'),soc_violation_hours=('soc_violation','sum')).reset_index()
        joined=frame.merge(traced,on=KEYS,suffixes=('_episode','_trace'),validate='one_to_one')
        if len(joined)!=len(frame):raise ValueError('hourly/episode keys differ')
        for field in ['unsafe_step_rate','covered_certificate_failures','ramp_violation_hours','soc_violation_hours']:
            if not np.allclose(joined[field+'_episode'],joined[field+'_trace'],rtol=0,atol=1e-12):
                raise ValueError(f'hourly aggregation mismatch: {field}')
    tag=f'partial_{len(frame):04d}' if a.partial else 'complete'
    out=ROOT/'analysis/physical_backup_annual_development_v1'/tag;out.mkdir(parents=True,exist_ok=True)
    summary=frame.groupby(['scenario','mismatch','mode'])[METRICS].mean().reset_index()
    summary.to_csv(out/'summary.csv',index=False);paired_effects(frame).to_csv(out/'paired_effects.csv',index=False)
    aggregate=frame.groupby(['scenario','mode'])[METRICS].mean().reset_index()
    aggregate.to_csv(out/'aggregate.csv',index=False)
    status=dict(status='PROVISIONAL partial calendar snapshot' if a.partial else 'complete single-seed development only',
        episodes=len(frame),expected_episodes=count,disturbance_seeds=sorted(frame.seed.unique().tolist()),
        source_episodes_sha256=hashlib.sha256(raw).hexdigest(),protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        claimed_inference='descriptive paired development contrasts only; no blind confirmation or seed-level confidence',
        covered_certificate_failures=float(frame.covered_certificate_failures.sum()),
        limitations=protocol['configuration']['limitations'])
    (out/'audit.json').write_text(json.dumps(status,indent=2),encoding='utf-8')
    print(json.dumps(status,indent=2));print(aggregate[['scenario','mode','unsafe_step_rate','settled_cost_eur','covered_step_rate']].to_string(index=False))


if __name__=='__main__':main()

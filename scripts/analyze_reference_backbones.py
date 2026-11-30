"""Seed-level development summaries; immutable selection only after full grid."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
from scipy.stats import t
ROOT=Path(__file__).resolve().parents[1]


def check_checkpoint_grid(frame,protocol,*,complete=False):
    cfg=protocol['configuration'];keys=['seed','training_steps','start_utc']
    if frame.duplicated(keys).any():raise ValueError('duplicate checkpoint rows')
    if set(frame.algorithm)!={protocol['algorithm']} or set(frame.data_regime)!={protocol['data_regime']}:
        raise ValueError('wrong algorithm/data regime')
    expected_starts=set(protocol['development_starts'])
    expected_seeds=set(cfg['final_required_seeds']);expected_steps=set(cfg['checkpoints'])
    if not set(frame.seed).issubset(expected_seeds) or not set(frame.training_steps).issubset(expected_steps):
        raise ValueError('undeclared seed or checkpoint')
    if not (pd.to_datetime(frame.start_utc,utc=True).dt.year==2018).all():raise ValueError('foreign development year')
    for (seed,step),g in frame.groupby(['seed','training_steps']):
        if set(g.start_utc)!=expected_starts or len(g)!=len(expected_starts):
            raise ValueError(f'incomplete checkpoint seed={seed},step={step}')
    if complete:
        expected={(s,u,d) for s in expected_seeds for u in expected_steps for d in expected_starts}
        if set(frame[keys].itertuples(index=False,name=None))!=expected:raise ValueError('cannot freeze incomplete ten-seed grid')


def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true')
    p.add_argument('--config',default='configs/reference_yearround_v3.yaml');a=p.parse_args()
    config=yaml.safe_load((ROOT/a.config).read_text())
    root=ROOT/config['results_dir'];summaries=[];selections=[];missing=[]
    for regime in ['expert_mixed','expert_only']:
        for algorithm in ['bc','td3_bc','iql','cql']:
            directory=root/regime/algorithm;pp=directory/'protocol.json'
            if not pp.exists():
                if regime=='expert_mixed':missing.append(f'{regime}/{algorithm}: no protocol')
                continue
            protocol=json.loads(pp.read_text());cfg=protocol['configuration']
            for source,digest in protocol['source_sha256'].items():
                if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:
                    raise ValueError(f'frozen training source changed: {source}')
            paths=sorted(directory.glob('development_seed*.csv'))
            if not paths:
                if regime=='expert_mixed':missing.append(f'{regime}/{algorithm}: no checkpoints yet')
                continue
            frame=pd.concat([pd.read_csv(path) for path in paths],ignore_index=True)
            check_checkpoint_grid(frame,protocol)
            metrics=['unsafe_step_rate','settled_cost_eur','raw_episode_cost_eur','full_settled_cost_eur',
                'electric_unserved_mwh','heat_unserved_mwh_th','final_battery_mwh','final_heat_mwh_th']
            seed_means=frame.groupby(['seed','training_steps'])[metrics].mean().reset_index()
            for step,g in seed_means.groupby('training_steps'):
                row=dict(data_regime=regime,algorithm=algorithm,training_steps=int(step),seeds=len(g),
                    complete_required_seeds=set(g.seed)==set(cfg['final_required_seeds']))
                for metric in metrics:
                    v=g[metric].to_numpy();row[metric+'_mean']=v.mean()
                    half=float(t.ppf(.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else np.nan
                    row[metric+'_seed_ci95_low']=v.mean()-half
                    row[metric+'_seed_ci95_high']=v.mean()+half
                summaries.append(row)
            if a.freeze and regime=='expert_mixed':
                check_checkpoint_grid(frame,protocol,complete=True)
                candidates=[r for r in summaries if r['data_regime']==regime and r['algorithm']==algorithm]
                selected=min(candidates,key=lambda r:(r['unsafe_step_rate_mean'],r['settled_cost_eur_mean'],r['training_steps']))
                selections.append(dict(algorithm=algorithm,data_regime=regime,training_steps=selected['training_steps'],
                    required_seeds=cfg['final_required_seeds'],protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
                    criterion=cfg['checkpoint_selection'],adequate_learning='not established by checkpoint selection alone'))
    progress=pd.DataFrame(summaries)
    if not progress.empty:
        progress.to_csv(root/'development_progress.csv',index=False)
        print(progress[['data_regime','algorithm','training_steps','seeds','unsafe_step_rate_mean','settled_cost_eur_mean']].to_string(index=False))
    if missing:print('Pending: '+'; '.join(missing))
    if a.freeze:
        if missing or len(selections)!=4:raise ValueError('cannot freeze: incomplete primary reference coverage')
        payload=json.dumps(selections,indent=2,sort_keys=True);path=root/'frozen_checkpoints.json'
        if path.exists() and path.read_text()!=payload:raise ValueError('refusing to overwrite a different checkpoint freeze')
        path.write_text(payload,encoding='utf-8')

if __name__=='__main__':main()

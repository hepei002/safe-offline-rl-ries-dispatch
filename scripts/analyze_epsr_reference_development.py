"""Inspect development progress; refuse checkpoint freezing before seed coverage."""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true')
    p.add_argument('--required-seeds',default='0,1,2,3,4,5,6,7,8,9')
    args=p.parse_args();required={int(x) for x in args.required_seeds.split(',')}
    root=ROOT/'results/epsr_rebuild/reference_inventory_v1'
    all_rows=[];protocols={}
    for algorithm in ['bc','td3_bc','iql','cql']:
        directory=root/algorithm
        protocol=json.loads((directory/'protocol.json').read_text())
        protocols[algorithm]=protocol
        for path in directory.glob('development_seed*.csv'):
            frame=pd.read_csv(path)
            if not (pd.to_datetime(frame.start_utc,utc=True).dt.year==2018).all():
                raise ValueError('non-development year in checkpoint evaluation')
            if set(frame.algorithm)!={algorithm}:raise ValueError('algorithm mismatch')
            if frame.duplicated(['seed','training_steps','start_utc']).any():raise ValueError('duplicate development keys')
            for (_,step),g in frame.groupby(['seed','training_steps']):
                expected=set(protocol['development_starts'])
                if set(g.start_utc)!=expected:raise ValueError(f'incomplete development checkpoint {path} step {step}')
            all_rows.append(frame)
    if not all_rows:raise ValueError('no completed development checkpoints')
    episodes=pd.concat(all_rows,ignore_index=True)
    metrics=['raw_episode_cost_eur','settled_cost_eur','unsafe_step_rate',
             'final_battery_mwh','final_heat_mwh_th','electric_unserved_mwh','heat_unserved_mwh_th',
             'settled_cost_half_value_eur','settled_cost_one_and_half_value_eur']
    summary=episodes.groupby(['algorithm','training_steps'],as_index=False).agg(
        seeds=('seed','nunique'),episodes=('seed','size'),
        **{m+'_mean':(m,'mean') for m in metrics})
    summary['complete_required_seeds']=[
        set(episodes[(episodes.algorithm==r.algorithm)&(episodes.training_steps==r.training_steps)].seed)==required
        for r in summary.itertuples()]
    summary.to_csv(root/'development_progress.csv',index=False)
    print(summary[['algorithm','training_steps','seeds','episodes','unsafe_step_rate_mean',
                   'settled_cost_eur_mean','complete_required_seeds']].to_string(index=False))
    if args.freeze:
        selections=[]
        for alg,protocol in protocols.items():
            for step in protocol['checkpoints']:
                g=episodes[(episodes.algorithm==alg)&(episodes.training_steps==step)]
                if set(g.seed)!=required:
                    raise ValueError(f'cannot freeze: incomplete {alg} checkpoint {step}')
            candidates=summary[summary.algorithm==alg].sort_values(
                ['unsafe_step_rate_mean','settled_cost_eur_mean','training_steps'])
            selected=candidates.iloc[0].to_dict();selected['required_seeds']=sorted(required)
            selected['criterion']='2018 development unsafe rate, then settled cost, then fewer updates'
            selections.append(selected)
        (root/'frozen_checkpoints.json').write_text(json.dumps(selections,indent=2),encoding='utf-8')

if __name__=='__main__':main()

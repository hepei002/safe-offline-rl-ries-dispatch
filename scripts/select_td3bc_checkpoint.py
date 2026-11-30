"""Select one global development checkpoint; never inspect reserved outcomes."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import sha
from src.offline_rl.inference_audit import load_canonical_policy


def rank_checkpoints(f,seeds,checkpoints,starts):
    keys=['seed','training_steps','start_utc']
    expected={(seed,step,date) for seed in seeds for step in checkpoints for date in starts}
    actual=set(f[keys].itertuples(index=False,name=None))
    if len(actual)!=len(f) or actual!=expected:raise ValueError('complete seed/checkpoint/date grid required')
    names=['joint_unsafe_rate','supply_unsafe_rate','full_settled_cost_eur']
    f=f.copy()
    for n in names:f[n]=pd.to_numeric(f[n],errors='coerce')
    if not np.isfinite(f[names].to_numpy()).all():raise ValueError('nonfinite selection outcome')
    for n in names[:2]:
        if not f[n].between(0,1).all():raise ValueError('invalid event rate')
    score=f.groupby('training_steps',as_index=False).agg(episodes=('seed','size'),
        mean_joint_event_rate=('joint_unsafe_rate','mean'),mean_supply_event_rate=('supply_unsafe_rate','mean'),
        mean_full_settled_cost_eur=('full_settled_cost_eur','mean'))
    return score.sort_values(['mean_joint_event_rate','mean_supply_event_rate','mean_full_settled_cost_eur','training_steps'],kind='stable')


def main():
    cp=ROOT/'configs/td3bc_checkpoint_selection_v1.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    folder=ROOT/cfg['training_directory'];pp=folder/'protocol.json';p=json.loads(pp.read_text(encoding='utf-8'))
    train=yaml.safe_load((ROOT/cfg['training_reference']).read_text(encoding='utf-8'))
    if cfg['required_seeds']!=train['final_required_seeds'] or cfg['required_checkpoints']!=train['checkpoints']:
        raise ValueError('selection cannot silently weaken the declared training grid')
    sources=[Path(__file__),cp,ROOT/cfg['training_reference'],pp];models={};rows=[]
    for seed in cfg['required_seeds']:
        path=folder/f'development_seed{seed:02d}.csv'
        if not path.exists():raise ValueError(f'waiting for required seed {seed}; no selection created')
        f=pd.read_csv(path)
        if not f.algorithm.eq(cfg['algorithm']).all() or not f.regime.eq(cfg['regime']).all():raise ValueError('wrong training identity')
        rows.append(f);sources.append(path)
        for step in cfg['required_checkpoints']:
            model=folder/'models'/f'td3_bc_seed{seed:02d}_step{step:06d}.pt'
            if not model.exists():raise ValueError(f'waiting for seed {seed}, checkpoint {step}; no selection created')
            _,meta=load_canonical_policy(model)
            if meta['seed']!=seed or meta['training_steps']!=step or meta['protocol_sha256']!=sha(pp):raise ValueError('checkpoint metadata differs')
            models[str(model.relative_to(ROOT))]=sha(model)
    for n,v in p['source_sha256'].items():
        if sha(ROOT/n)!=v:raise ValueError('frozen training source differs '+n)
    f=pd.concat(rows,ignore_index=True)
    ranked=rank_checkpoints(f,cfg['required_seeds'],cfg['required_checkpoints'],p['development_starts'])
    chosen=int(ranked.training_steps.iloc[0]);out=ROOT/cfg['output_directory'];out.mkdir(parents=True,exist_ok=True)
    payload=dict(configuration=cfg,chosen_checkpoint=chosen,seeds=cfg['required_seeds'],
        training_protocol_sha256=sha(pp),source_sha256={str(q.relative_to(ROOT)):sha(q) for q in sources},
        checked_checkpoint_sha256=models,
        selected_checkpoint_sha256={n:v for n,v in models.items() if n.endswith(f'step{chosen:06d}.pt')},
        selection_role='development ranking only, not proof of adequate learning or a best-algorithm result',
        reserved_outcomes_read=0)
    path=out/'selection.json';text=json.dumps(payload,sort_keys=True,indent=2)
    if path.exists() and path.read_text(encoding='utf-8')!=text:raise ValueError('existing frozen selection differs')
    ranked.to_csv(out/'checkpoint_ranking.csv',index=False)
    f.groupby(['seed','training_steps'])[ ['joint_unsafe_rate','supply_unsafe_rate','full_settled_cost_eur']].mean().reset_index().to_csv(out/'seed_checkpoint_means.csv',index=False)
    path.write_text(text,encoding='utf-8');print(ranked.to_string(index=False));print('SELECTED GLOBAL CHECKPOINT',chosen)


if __name__=='__main__':main()

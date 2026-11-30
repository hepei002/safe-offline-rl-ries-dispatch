"""Reference-equation TD3+BC with disjoint-date 2018 development evaluation.

No 2019 row is used for fitting, validation, checkpoint choice or normalization.
Existing variant checkpoints/results are never overwritten.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.offline_rl.reference_td3bc import ReferenceTD3BC
from src.offline_rl.baselines import load_transition_arrays,TrainingResult,save_policy_bundle,action_mse
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs

def calendar_split(frame,seed=20261126):
    days=pd.to_datetime(frame.utc_timestamp,utc=True).dt.floor('D')
    if not (days.dt.year==2018).all():raise ValueError('reference development must use 2018 only')
    unique=np.array(sorted(days.unique()),dtype=object)
    rng=np.random.default_rng(seed);rng.shuffle(unique)
    valdays=set(unique[:max(1,round(.2*len(unique)))])
    val=days.isin(valdays)
    training=frame.loc[~val].copy();validation=frame.loc[val].copy()
    if set(pd.to_datetime(training.utc_timestamp,utc=True)).intersection(pd.to_datetime(validation.utc_timestamp,utc=True)):
        raise ValueError('calendar split leaked timestamps')
    return training,validation,sorted(valdays)

def evaluate(policy,starts,frame,system,cost,seed):
    rows=[]
    for start in starts:
        day=frame.loc[start:start+pd.Timedelta(hours=23)].copy()
        if len(day)!=24:raise ValueError('incomplete development day')
        env=IntegratedEnergyEnv(day,system,cost,episode_hours=24,start_index=0)
        obs,_=env.reset(seed=seed);total=0.;hard=0.;unsafe=0
        for _ in range(24):
            obs,reward,done,truncated,info=env.step(policy.predict(obs))
            total-=float(reward);h=float(info['hard_safety_cost']);hard+=h;unsafe+=h>1e-6
            if done or truncated:break
        rows.append(dict(seed=seed,start_utc=start.isoformat(),episode_cost_eur=total,
                         hard_unserved_energy=hard,unsafe_step_rate=unsafe/24))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',default='0,1');p.add_argument('--steps',type=int,default=20000)
    args=p.parse_args();torch.set_num_threads(1)
    seeds=[int(x) for x in args.seeds.split(',')];checkpoints=sorted(set([x for x in [1000,5000,10000,20000,50000] if x<=args.steps]+[args.steps]))
    paths=[ROOT/'data/processed/offline'/f'{name}.parquet' for name in ['expert','mixed']]
    raw=pd.concat([pd.read_parquet(x) for x in paths],ignore_index=True)
    train,val,valdays=calendar_split(raw)
    # Twelve evenly spread held-out calendar dates; no deployment data selection.
    starts=[pd.Timestamp(valdays[i]) for i in np.unique(np.linspace(0,len(valdays)-1,min(12,len(valdays))).astype(int))]
    data=load_transition_arrays(train);valdata=load_transition_arrays(val)
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    out=ROOT/'results/epsr_rebuild/reference_td3bc';out.mkdir(parents=True,exist_ok=True)
    manifest=dict(implementation='reference_equation_td3bc_v1',source='https://github.com/sfujim/TD3_BC',
        source_deviations=['reward scaled by .001 for energy costs','Q normalization guarded at 1e-8'],
        hidden_dim=256,alpha=2.5,policy_noise=.2,noise_clip=.5,policy_delay=2,
        batch_size=256,learning_rate=.0003,gamma=.99,tau=.005,split_seed=20261126,
        split='calendar date across all qualities',training_transitions=len(train),validation_transitions=len(val),
        validation_dates=[pd.Timestamp(x).isoformat() for x in valdays],
        development_episode_starts=[x.isoformat() for x in starts],
        no_2019_fitting_or_selection=True,checkpoints=checkpoints,
        datasets={str(x.relative_to(ROOT)):hashlib.sha256(x.read_bytes()).hexdigest() for x in paths})
    (out/'protocol.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for seed in seeds:
        learner=ReferenceTD3BC(data.observations,data.actions.shape[1],seed=seed)
        curve=[];evaluations=[];tic=time.perf_counter()
        for step in range(1,args.steps+1):
            row=learner.update(data)
            if step%25==0:curve.append(row)
            if step in checkpoints:
                policy=learner.policy();rows=evaluate(policy,starts,frame,system,cost,seed)
                for row in rows:row['training_steps']=step
                evaluations.extend(rows)
                metadata=dict(training_steps=step,implementation='reference_equation_td3bc_v1',
                    validation_action_mse=action_mse(policy,valdata),protocol_sha256=hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest())
                save_policy_bundle(out/'models'/f'td3_bc_reference_seed{seed:02d}_step{step:06d}.pt',
                    TrainingResult('td3_bc_reference',seed,policy,{}),obs_dim=data.observations.shape[1],
                    action_dim=data.actions.shape[1],hidden_dim=256,metadata=metadata)
                pd.DataFrame(evaluations).to_csv(out/f'development_seed{seed:02d}.csv',index=False)
                pd.DataFrame(curve).to_csv(out/f'curve_seed{seed:02d}.csv',index=False)
                print(f'reference TD3+BC seed={seed} steps={step} dev_cost={np.mean([r["episode_cost_eur"] for r in rows]):.2f} dev_unsafe={np.mean([r["unsafe_step_rate"] for r in rows]):.4f} elapsed={time.perf_counter()-tic:.1f}s',flush=True)

if __name__=='__main__':main()

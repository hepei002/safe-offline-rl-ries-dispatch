"""Common, calendar-disjoint, inventory-accounted offline baseline protocol.

The 2019 deployment table is never used for fitting, normalization, valuation
or checkpoint development. Existing v3 and unsettled TD3+BC runs are preserved.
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
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.train_epsr_reference_td3bc import calendar_split
from src.offline_rl.reference_td3bc import ReferenceTD3BC
from src.offline_rl.reference_stochastic import ReferenceBC,ReferenceIQL,ReferenceCQL,save_reference_bundle
from src.offline_rl.baselines import load_transition_arrays,action_mse
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement,adjusted_offline_rewards
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_development(policy,starts,frame,system,cost,seed):
    values=inventory_values(system,cost);rows=[]
    for start in starts:
        day=frame.loc[start:start+pd.Timedelta(hours=23)].copy()
        if len(day)!=24 or not (day.index.year==2018).all():
            raise ValueError('development must be a complete 2018 day')
        env=IntegratedEnergyEnv(day,system,cost,episode_hours=24,start_index=0)
        obs,_=env.reset(seed=seed)
        initial=(env.battery_soc_mwh,env.thermal_soc_mwh_th)
        total=0.;unsafe=0;electric=0.;heat=0.
        for _ in range(24):
            obs,reward,done,truncated,info=env.step(policy.predict(obs))
            total-=float(reward);unsafe+=float(info['hard_safety_cost'])>1e-6
            electric+=info['dispatch']['electric_shedding_mw']
            heat+=info['dispatch']['heat_shedding_mw_th']
            if done or truncated:break
        settlement=endpoint_settlement(*initial,env.battery_soc_mwh,env.thermal_soc_mwh_th,values)
        rows.append(dict(seed=seed,start_utc=start.isoformat(),raw_episode_cost_eur=total,
            inventory_settlement_eur=settlement,settled_cost_eur=total+settlement,
            settled_cost_half_value_eur=total+.5*settlement,
            settled_cost_one_and_half_value_eur=total+1.5*settlement,
            final_battery_mwh=env.battery_soc_mwh,final_heat_mwh_th=env.thermal_soc_mwh_th,
            electric_unserved_mwh=electric,heat_unserved_mwh_th=heat,unsafe_step_rate=unsafe/24))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--algorithm',required=True,choices=['bc','td3_bc','iql','cql'])
    p.add_argument('--seeds',default='0,1');p.add_argument('--steps',type=int,default=20000)
    p.add_argument('--resume',action='store_true');args=p.parse_args();torch.set_num_threads(1)
    seeds=[int(x) for x in args.seeds.split(',')]
    checkpoints=sorted(set([x for x in [1000,5000,10000,20000,50000] if x<=args.steps]+[args.steps]))
    paths=[ROOT/'data/processed/offline'/f'{x}.parquet' for x in ['expert','mixed']]
    raw=pd.concat([pd.read_parquet(x) for x in paths],ignore_index=True)
    train,val,days=calendar_split(raw)
    starts=[pd.Timestamp(days[i]) for i in np.unique(np.linspace(0,len(days)-1,min(12,len(days))).astype(int))]
    frame,system=load_dispatch_inputs()
    cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    data=load_transition_arrays(adjusted_offline_rewards(train,system,cost))
    valdata=load_transition_arrays(val);values=inventory_values(system,cost)
    out=ROOT/'results/epsr_rebuild/reference_inventory_v1'/args.algorithm;out.mkdir(parents=True,exist_ok=True)
    sources=['src/offline_rl/reference_td3bc.py','src/offline_rl/reference_stochastic.py',
        'src/offline_rl/baselines.py','src/experiments/terminal_accounting.py',
        'scripts/train_epsr_reference_inventory.py']
    protocol=dict(version='reference_inventory_v1',algorithm=args.algorithm,split_seed=20261126,
        training_transitions=len(train),validation_transitions=len(val),
        development_starts=[x.isoformat() for x in starts],
        all_validation_dates=[pd.Timestamp(x).isoformat() for x in days],
        hidden_dim=256,learning_rate=.0003,batch_size=256,reward_scale=.001,
        checkpoints=checkpoints,steps=args.steps,inventory_values=values.__dict__,
        inventory_value_sensitivity=[.5,1.,1.5],
        selection_rule='minimum mean development unsafe-step rate, then settled cost; not 2019 outcomes',
        observation_normalization='training mean / (std + .001), common across algorithms',
        deployment_policy='deterministic mean action',
        hyperparameters=dict(alpha_td3bc=2.5,policy_noise=.2,noise_clip=.5,policy_delay=2,
            cql_weight=1.,cql_samples_per_distribution=10,cql_lagrange=False,
            cql_deterministic_backup=True,cql_auto_entropy=True,
            iql_expectile=.7,iql_temperature=3.,iql_max_weight=100.,iql_cosine_actor_schedule=True),
        source_files={x:sha(ROOT/x) for x in sources},
        data_files={str(x.relative_to(ROOT)):sha(x) for x in paths})
    encoded=json.dumps(protocol,indent=2,sort_keys=True)
    path=out/'protocol.json'
    if path.exists() and path.read_text()!=encoded:raise ValueError('protocol changed; use a new versioned directory')
    path.write_text(encoded,encoding='utf-8');protocol_hash=sha(path)
    classes={'bc':ReferenceBC,'td3_bc':ReferenceTD3BC,'iql':ReferenceIQL,'cql':ReferenceCQL}
    for seed in seeds:
        state_path=out/f'training_state_seed{seed:02d}.pt'
        curve=[];evaluations=[]
        if args.resume and state_path.exists():
            try:state=torch.load(state_path,map_location='cpu',weights_only=False)
            except TypeError:state=torch.load(state_path,map_location='cpu')
            if state['protocol_sha256']!=protocol_hash:raise ValueError('resume protocol mismatch')
            learner=state['learner'];curve=state['curve'];evaluations=state['evaluations']
            torch.set_rng_state(state['torch_rng_state'])
        else:
            if state_path.exists():raise ValueError('existing training state; pass --resume')
            kwargs=dict(seed=seed,hidden_dim=256,reward_scale=.001)
            if args.algorithm=='iql':kwargs['max_steps']=args.steps
            learner=classes[args.algorithm](data.observations,data.actions.shape[1],**kwargs)
            # Uniform inference metadata interface, also for TD3+BC.
            learner.obs_dim=data.observations.shape[1];learner.action_dim=data.actions.shape[1];learner.hidden_dim=256
        tic=time.perf_counter()
        for step in range(learner.updates+1,args.steps+1):
            row=learner.update(data)
            if step%25==0:curve.append(row)
            if step in checkpoints:
                policy=learner.policy();rows=evaluate_development(policy,starts,frame,system,cost,seed)
                for r in rows:r.update(algorithm=args.algorithm,training_steps=step)
                evaluations.extend(rows)
                metadata=dict(training_steps=step,implementation='reference_inventory_v1',
                    validation_action_mse=action_mse(policy,valdata),protocol_sha256=protocol_hash)
                save_reference_bundle(out/'models'/f'{args.algorithm}_seed{seed:02d}_step{step:06d}.pt',
                    learner,args.algorithm,seed,metadata)
                pd.DataFrame(evaluations).to_csv(out/f'development_seed{seed:02d}.csv',index=False)
                pd.DataFrame(curve).to_csv(out/f'curve_seed{seed:02d}.csv',index=False)
                torch.save(dict(learner=learner,curve=curve,evaluations=evaluations,
                    torch_rng_state=torch.get_rng_state(),protocol_sha256=protocol_hash),state_path)
                print(f'{args.algorithm} inventory seed={seed} steps={step} '
                    f'dev_settled_cost={np.mean([r["settled_cost_eur"] for r in rows]):.2f} '
                    f'dev_unsafe={np.mean([r["unsafe_step_rate"] for r in rows]):.4f} '
                    f'elapsed={time.perf_counter()-tic:.1f}s',flush=True)

if __name__=='__main__':main()

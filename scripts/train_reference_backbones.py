"""Reference equations on a configuration-selected frozen annual dataset.

Older half-year training/checkpoints remain immutable development diagnostics.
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
from src.offline_rl.reference_td3bc import ReferenceTD3BC
from src.offline_rl.reference_stochastic import ReferenceBC,ReferenceIQL,ReferenceCQL,save_reference_bundle
from src.offline_rl.baselines import load_transition_arrays,action_mse
from src.offline_rl.inference_audit import load_canonical_policy
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement,adjusted_offline_rewards
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_split(frame,regime):
    if regime not in {'expert_mixed','expert_only'}:raise ValueError('invalid data regime')
    if not (pd.to_datetime(frame.utc_timestamp,utc=True).dt.year==2018).all():raise ValueError('foreign fitting year')
    if frame.duplicated(['quality','utc_timestamp']).any():raise ValueError('duplicate data keys')
    if set(frame.development_split)!={'training','validation'}:raise ValueError('invalid split labels')
    if regime=='expert_only':frame=frame[frame.quality=='expert'].copy()
    training=frame[frame.development_split=='training'].copy()
    validation=frame[frame.development_split=='validation'].copy()
    if set(training.utc_timestamp)&set(validation.utc_timestamp):raise ValueError('calendar leakage')
    starts=sorted(pd.to_datetime(validation.utc_timestamp,utc=True).dt.floor('D').unique())
    if len(starts)!=36 or set(pd.Timestamp(s).month for s in starts)!=set(range(1,13)):
        raise ValueError('expected three held-out dates per month')
    expected=(4608,1152) if regime=='expert_mixed' else (3456,864)
    if (len(training),len(validation))!=expected:raise ValueError('unexpected fixed-budget data split')
    return training,validation,[pd.Timestamp(s) for s in starts]


def evaluate(policy,starts,frame,system,cost,seed):
    values=inventory_values(system,cost);rows=[];c=cost['costs']
    for start in starts:
        day=frame.loc[start:start+pd.Timedelta(hours=23)].copy()
        if len(day)!=24 or not (day.index.year==2018).all():raise ValueError('invalid development day')
        env=IntegratedEnergyEnv(day,system,cost,episode_hours=24)
        obs,_=env.reset(seed=seed);initial=(env.battery_soc_mwh,env.thermal_soc_mwh_th)
        raw=0.;reg=0.;unsafe=0;electric=0.;heat=0.
        for step in range(24):
            obs,reward,_,_,info=env.step(policy.predict(obs));d=info['dispatch']
            raw-=float(reward);unsafe+=float(info['hard_safety_cost'])>1e-6
            electric+=d['electric_shedding_mw'];heat+=d['heat_shedding_mw_th']
            reg+=(c.get('battery_throughput_eur_per_mwh',.1)*(d['battery_charge_mw']+d['battery_discharge_mw'])
                +c.get('thermal_throughput_eur_per_mwh_th',.1)*(d['thermal_charge_mw_th']+d['thermal_discharge_mw_th'])
                +c.get('heat_dump_penalty_eur_per_mwh_th',1.)*d['heat_dump_mw_th'])
        settlement=endpoint_settlement(*initial,env.battery_soc_mwh,env.thermal_soc_mwh_th,values)
        rows.append(dict(seed=seed,start_utc=start.isoformat(),raw_episode_cost_eur=raw,
            lp_regularizers_eur=reg,inventory_settlement_eur=settlement,
            settled_cost_eur=raw+settlement,full_settled_cost_eur=raw+reg+settlement,
            settled_cost_half_value_eur=raw+.5*settlement,
            settled_cost_one_and_half_value_eur=raw+1.5*settlement,
            final_battery_mwh=env.battery_soc_mwh,final_heat_mwh_th=env.thermal_soc_mwh_th,
            electric_unserved_mwh=electric,heat_unserved_mwh_th=heat,unsafe_step_rate=unsafe/24))
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--algorithm',required=True,choices=['bc','td3_bc','iql','cql'])
    p.add_argument('--seeds',default='0,1');p.add_argument('--resume',action='store_true')
    p.add_argument('--regime',default='expert_mixed',choices=['expert_mixed','expert_only'])
    p.add_argument('--config',default='configs/reference_yearround_v3.yaml');a=p.parse_args()
    cp=ROOT/a.config;cfg=yaml.safe_load(cp.read_text())
    torch.set_num_threads(int(cfg['torch_threads']))
    seeds=[int(s) for s in a.seeds.split(',')]
    if not seeds or len(set(seeds))!=len(seeds) or not set(seeds).issubset(cfg['final_required_seeds']):
        raise ValueError('invalid declared seeds')
    dataset=ROOT/cfg['dataset_dir'];complete=json.loads((dataset/'COMPLETE.json').read_text())
    if complete['protocol_sha256']!=sha(dataset/'protocol.json'):raise ValueError('dataset protocol mismatch')
    for quality,digest in complete['outputs_sha256'].items():
        if sha(dataset/f'{quality}.parquet')!=digest:raise ValueError('dataset hash mismatch')
    raw=pd.concat([pd.read_parquet(dataset/f'{q}.parquet') for q in ['expert','mixed']],ignore_index=True)
    train,val,starts=validate_split(raw,a.regime)
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    data=load_transition_arrays(adjusted_offline_rewards(train,system,cost));vd=load_transition_arrays(val)
    source_names=['scripts/train_reference_backbones.py',str(cp.relative_to(ROOT)),
        'src/offline_rl/reference_td3bc.py','src/offline_rl/reference_stochastic.py',
        'src/offline_rl/baselines.py','src/offline_rl/inference_audit.py',
        'src/experiments/terminal_accounting.py','src/envs/integrated_energy_env.py',
        'src/policies/common.py','src/optimization/deterministic_dispatch.py',
        'src/safety/costs.py','configs/system.yaml','configs/behavior_policies.yaml',
        'data/processed/exogenous/germany_joint_hourly_2017_2019.csv']
    protocol=dict(version=cfg['name'],algorithm=a.algorithm,data_regime=a.regime,configuration=cfg,
        training_transitions=len(train),validation_transitions=len(val),
        development_starts=[s.isoformat() for s in starts],
        dataset_protocol_sha256=complete['protocol_sha256'],dataset_hashes=complete['outputs_sha256'],
        source_sha256={n:sha(ROOT/n) for n in source_names},inventory_values=inventory_values(system,cost).__dict__,
        hyperparameters=dict(gamma=.99,tau=.005,td3bc_alpha=2.5,policy_noise=.2,noise_clip=.5,policy_delay=2,
            cql_weight=1.,cql_samples_per_distribution=10,cql_auto_entropy=True,cql_deterministic_backup=True,
            cql_lagrange=False,cql_actor_behavior_warmup_updates=0,
            iql_expectile=.7,iql_temperature=3.,iql_max_weight=100.,iql_cosine_schedule=True),
        normalization='training float32 mean / (std + .001); canonical float32 inference round-trip audited')
    out=ROOT/cfg['results_dir']/a.regime/a.algorithm;out.mkdir(parents=True,exist_ok=True)
    payload=json.dumps(protocol,indent=2,sort_keys=True);pp=out/'protocol.json'
    if pp.exists() and pp.read_text()!=payload:raise ValueError('frozen protocol changed; create a new version')
    pp.write_text(payload,encoding='utf-8');ph=sha(pp)
    classes={'bc':ReferenceBC,'td3_bc':ReferenceTD3BC,'iql':ReferenceIQL,'cql':ReferenceCQL}
    for seed in seeds:
        state_path=out/f'training_state_seed{seed:02d}.pt';curve=[];evaluations=[]
        if state_path.exists():
            if not a.resume:raise ValueError('existing state; pass --resume')
            try:state=torch.load(state_path,map_location='cpu',weights_only=False)
            except TypeError:state=torch.load(state_path,map_location='cpu')
            if state['protocol_sha256']!=ph:raise ValueError('resume protocol mismatch')
            learner=state['learner'];curve=state['curve'];evaluations=state['evaluations']
            torch.set_rng_state(state['torch_rng_state'])
        else:
            kwargs=dict(seed=seed,hidden_dim=cfg['hidden_dim'],reward_scale=cfg['reward_scale'])
            if a.algorithm=='iql':kwargs['max_steps']=cfg['maximum_updates']
            learner=classes[a.algorithm](data.observations,data.actions.shape[1],**kwargs)
            learner.obs_dim=data.observations.shape[1];learner.action_dim=data.actions.shape[1];learner.hidden_dim=cfg['hidden_dim']
        tic=time.perf_counter()
        for step in range(learner.updates+1,cfg['maximum_updates']+1):
            row=learner.update(data,batch_size=cfg['batch_size'])
            if step%cfg['curve_stride']==0:curve.append(row)
            if step in cfg['checkpoints']:
                policy=learner.policy();rows=evaluate(policy,starts,frame,system,cost,seed)
                for r in rows:r.update(algorithm=a.algorithm,data_regime=a.regime,training_steps=step)
                evaluations.extend(rows)
                metadata=dict(training_steps=step,implementation=cfg['name'],data_regime=a.regime,
                    validation_action_mse=action_mse(policy,vd),training_action_mse=action_mse(policy,data),
                    protocol_sha256=ph)
                model=out/'models'/f'{a.algorithm}_seed{seed:02d}_step{step:06d}.pt'
                save_reference_bundle(model,learner,a.algorithm,seed,metadata)
                loaded,_=load_canonical_policy(model)
                maximum=max(float(np.max(np.abs(policy.predict(x)-loaded.predict(x)))) for x in vd.observations[:16])
                if maximum!=0:raise ValueError('serialized float32 inference differs from live policy')
                pd.DataFrame(evaluations).to_csv(out/f'development_seed{seed:02d}.csv',index=False)
                pd.DataFrame(curve).to_csv(out/f'curve_seed{seed:02d}.csv',index=False)
                torch.save(dict(learner=learner,curve=curve,evaluations=evaluations,
                    torch_rng_state=torch.get_rng_state(),protocol_sha256=ph),state_path)
                print(f'{a.algorithm} {a.regime} seed={seed} step={step} '
                    f'dev_unsafe={np.mean([r["unsafe_step_rate"] for r in rows]):.4f} '
                    f'dev_settled={np.mean([r["settled_cost_eur"] for r in rows]):.2f} '
                    f'serialize_maxdiff={maximum:.1e}',flush=True)
            if step%cfg['heartbeat_stride']==0:
                (out/f'heartbeat_seed{seed:02d}.json').write_text(json.dumps(dict(seed=seed,step=step,
                    elapsed_since_resume_s=time.perf_counter()-tic,protocol_sha256=ph),indent=2),encoding='utf-8')
                print(f'{a.algorithm} {a.regime} seed={seed} update={step} elapsed={time.perf_counter()-tic:.1f}s',flush=True)

if __name__=='__main__':main()

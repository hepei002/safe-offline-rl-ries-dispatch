"""Versioned reference learners with EXPLICIT feature ordering and causal context."""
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
from scripts.train_reference_backbones import validate_split
from src.offline_rl.reference_td3bc import ReferenceTD3BC
from src.offline_rl.reference_stochastic import ReferenceBC,ReferenceIQL,ReferenceCQL,save_reference_bundle
from src.offline_rl.baselines import OfflineTransitions,action_mse
from src.offline_rl.inference_audit import load_canonical_policy
from src.offline_rl.causal_context import CONTEXT_NAMES
from src.experiments.context_policy_evaluation import evaluate_context_policy
from src.experiments.terminal_accounting import adjusted_offline_rewards
from src.optimization.deterministic_dispatch import load_dispatch_inputs


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def explicit_context_arrays(frame,names):
    if list(names)!=CONTEXT_NAMES:raise ValueError('context feature order differs')
    action_names=['chp_electric_fraction','heat_pump_heat_fraction','battery_power_fraction','thermal_power_fraction']
    arrays=[frame[[prefix+n for n in names]].to_numpy(np.float32) for prefix in ['obs_','next_obs_']]
    if not all(np.isfinite(x).all() for x in arrays):raise ValueError('invalid context features')
    return OfflineTransitions(arrays[0],frame[['action_'+n for n in action_names]].to_numpy(np.float32),
        frame[['reward']].to_numpy(np.float32),arrays[1],frame[['terminal']].to_numpy(np.float32),frame[['safety_cost']].to_numpy(np.float32))


def main():
    p=argparse.ArgumentParser();p.add_argument('--algorithm',required=True,choices=['bc','td3_bc','iql','cql'])
    p.add_argument('--regime',default='expert_mixed',choices=['expert_mixed','expert_only']);p.add_argument('--seeds',default='0,1')
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    cp=ROOT/'configs/reference_causal_context_v1.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    torch.set_num_threads(cfg['torch_threads']);seeds=[int(x) for x in a.seeds.split(',')]
    if not seeds or len(seeds)!=len(set(seeds)) or not set(seeds).issubset(cfg['final_required_seeds']):raise ValueError('invalid seeds')
    directory=ROOT/cfg['dataset_dir'];mp=directory/'manifest.json';manifest=json.loads(mp.read_text(encoding='utf-8'))
    for n,v in manifest['source_sha256'].items():
        if sha(ROOT/n)!=v:raise ValueError('frozen data source changed: '+n)
    for q,v in manifest['output_sha256'].items():
        if sha(directory/f'{q}.parquet')!=v:raise ValueError('context data changed')
    raw=pd.concat([pd.read_parquet(directory/f'{q}.parquet') for q in ['expert','mixed']],ignore_index=True)
    train,val,starts=validate_split(raw,a.regime);frame,system=load_dispatch_inputs()
    cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    data=explicit_context_arrays(adjusted_offline_rewards(train,system,cost),manifest['feature_order'])
    heldout=explicit_context_arrays(val,manifest['feature_order'])
    sources=dict(manifest['source_sha256'])
    for n in ['scripts/train_causal_reference.py','scripts/train_reference_backbones.py','configs/reference_causal_context_v1.yaml',
        'src/experiments/context_policy_evaluation.py','src/offline_rl/reference_td3bc.py','src/offline_rl/reference_stochastic.py',
        'src/offline_rl/baselines.py','src/offline_rl/inference_audit.py','src/experiments/terminal_accounting.py']:
        sources[n]=sha(ROOT/n)
    protocol=dict(version=cfg['name'],algorithm=a.algorithm,regime=a.regime,configuration=cfg,feature_order=CONTEXT_NAMES,
        dataset_manifest_sha256=sha(mp),dataset_sha256=manifest['output_sha256'],source_sha256=sources,
        training_transitions=len(train),validation_transitions=len(val),development_starts=[s.isoformat() for s in starts],
        equations='same independent reference implementations as ten-channel pilots; only declared observation contract changes',
        warning='pilot development, not learning-adequacy/novelty confirmation; original reward has no separate ramp penalty')
    out=ROOT/cfg['results_dir']/a.regime/a.algorithm;out.mkdir(parents=True,exist_ok=True)
    pp=out/'protocol.json';payload=json.dumps(protocol,sort_keys=True,indent=2)
    if pp.exists() and pp.read_text(encoding='utf-8')!=payload:raise ValueError('frozen context training protocol changed')
    pp.write_text(payload,encoding='utf-8');ph=sha(pp)
    classes=dict(bc=ReferenceBC,td3_bc=ReferenceTD3BC,iql=ReferenceIQL,cql=ReferenceCQL)
    for seed in seeds:
        state_path=out/f'training_state_seed{seed:02d}.pt';curve=[];evaluations=[]
        if state_path.exists():
            if not a.resume:raise ValueError('existing state; pass --resume')
            saved=torch.load(state_path,map_location='cpu')
            if saved['protocol_sha256']!=ph:raise ValueError('resume protocol changed')
            learner=saved['learner'];curve=saved['curve'];evaluations=saved['evaluations'];torch.set_rng_state(saved['torch_rng_state'])
        else:
            kwargs=dict(seed=seed,hidden_dim=cfg['hidden_dim'],reward_scale=cfg['reward_scale'])
            if a.algorithm=='iql':kwargs['max_steps']=cfg['maximum_updates']
            learner=classes[a.algorithm](data.observations,data.actions.shape[1],**kwargs)
            learner.obs_dim=data.observations.shape[1];learner.action_dim=4;learner.hidden_dim=cfg['hidden_dim']
        tic=time.perf_counter()
        for step in range(learner.updates+1,cfg['maximum_updates']+1):
            row=learner.update(data,batch_size=cfg['batch_size'])
            if step%cfg['curve_stride']==0:curve.append(row)
            if step in cfg['checkpoints']:
                policy=learner.policy();model=out/'models'/f'{a.algorithm}_seed{seed:02d}_step{step:06d}.pt'
                save_reference_bundle(model,learner,a.algorithm,seed,dict(training_steps=step,protocol_sha256=ph,
                    implementation=cfg['name'],data_regime=a.regime,validation_action_mse=action_mse(policy,heldout),
                    training_action_mse=action_mse(policy,data),observation_contract=cfg['observation_contract']))
                loaded,_=load_canonical_policy(model)
                maximum=max(float(np.max(np.abs(policy.predict(x)-loaded.predict(x)))) for x in heldout.observations[:16])
                if maximum!=0:raise ValueError('canonical saved inference differs')
                episodes,traces=evaluate_context_policy(loaded,starts,frame,system,cost,seed)
                episodes=episodes.assign(algorithm=a.algorithm,regime=a.regime,training_steps=step)
                evaluations+=episodes.to_dict('records')
                traces.to_parquet(out/f'hourly_seed{seed:02d}_step{step:06d}.parquet',index=False)
                pd.DataFrame(evaluations).to_csv(out/f'development_seed{seed:02d}.csv',index=False)
                pd.DataFrame(curve).to_csv(out/f'curve_seed{seed:02d}.csv',index=False)
                torch.save(dict(learner=learner,curve=curve,evaluations=evaluations,torch_rng_state=torch.get_rng_state(),protocol_sha256=ph),state_path)
                print(f'context {a.algorithm} {a.regime} seed={seed} step={step} supply={episodes.supply_unsafe_rate.mean():.4f} '
                    f'joint={episodes.joint_unsafe_rate.mean():.4f} settled={episodes.settled_cost_eur.mean():.2f} saved_maxdiff={maximum}',flush=True)
            if step%cfg['heartbeat_stride']==0:
                (out/f'heartbeat_seed{seed:02d}.json').write_text(json.dumps(dict(seed=seed,step=step,elapsed_s=time.perf_counter()-tic,protocol_sha256=ph)),encoding='utf-8')
                print(f'context {a.algorithm} {a.regime} seed={seed} update={step}',flush=True)


if __name__=='__main__':main()

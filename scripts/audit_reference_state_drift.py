"""Separate logged-state action errors from closed-loop state drift.

This is a post-hoc development diagnostic, not a new selection rule. It uses
only saved checkpoints and 2018 expert holdouts, never deployment-year data.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import IntegratedEnergyEnv,OBSERVATION_NAMES,ACTION_NAMES
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.offline_rl.inference_audit import load_canonical_policy
from src.safety.projection import dispatch_split


def logged_state_comparison(policy,group,frame,system,cost,seed):
    group=group.sort_values('step')
    if list(group.step)!=list(range(24)):raise ValueError('requires a full expert episode')
    first=pd.Timestamp(group.iloc[0].utc_timestamp)
    day=frame.loc[first:first+pd.Timedelta(hours=23)].copy()
    env=IntegratedEnergyEnv(day,system,cost,episode_hours=24);env.reset(seed=seed)
    previous=None;rows=[]
    for _,r in group.iterrows():
        env.current_step=int(r.step)
        if previous is not None:
            env.battery_soc_mwh=float(previous.battery_soc_mwh)
            env.thermal_soc_mwh_th=float(previous.thermal_soc_mwh_th)
        observation=r[['obs_'+name for name in OBSERVATION_NAMES]].to_numpy(dtype=np.float32)
        mismatch=float(np.max(np.abs(env._observation()-observation)))
        if mismatch>2e-7:raise ValueError(f'logged-state reconstruction differs: {mismatch}')
        learned=dispatch_split(env,policy.predict(observation))
        logged=dispatch_split(env,r[['action_'+name for name in ACTION_NAMES]].to_numpy(dtype=np.float32))
        rows.append(dict(step=int(r.step),logged_hard=float(logged['hard_safety_cost']),
            learned_hard=float(learned['hard_safety_cost']),state_reconstruction_maxdiff=mismatch))
        previous=r
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--algorithm',default='bc',choices=['bc','td3_bc','iql','cql'])
    p.add_argument('--regime',default='expert_mixed',choices=['expert_mixed','expert_only']);a=p.parse_args()
    torch.set_num_threads(1)
    directory=ROOT/'results/epsr_rebuild/reference_yearround_v3'/a.regime/a.algorithm
    pp=directory/'protocol.json';protocol=json.loads(pp.read_text(encoding='utf-8'))
    for source,digest in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError('training source changed')
    dataset=ROOT/'data/processed/offline_yearround_v3/expert.parquet';data=pd.read_parquet(dataset)
    data=data[data.development_split=='validation'].copy()
    if len(data)!=864 or pd.to_datetime(data.utc_timestamp,utc=True).dt.year.unique().tolist()!=[2018]:
        raise ValueError('wrong diagnostic holdouts')
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    rows=[];hashes={}
    for model in sorted((directory/'models').glob('*.pt')):
        policy,metadata=load_canonical_policy(model);step=int(metadata['training_steps']);seed=int(metadata['seed'])
        development=directory/f'development_seed{seed:02d}.csv'
        if not development.exists():continue
        replay=pd.read_csv(development);replay=replay[replay.training_steps==step]
        if len(replay)!=36:continue # Do not use a model before its evaluation commits.
        audit=pd.concat([logged_state_comparison(policy,g,frame,system,cost,seed)
                         for _,g in data.groupby('episode_id')],ignore_index=True)
        if (audit.logged_hard>1e-6).any():raise ValueError('expert replay not physically consistent')
        rows.append(dict(algorithm=a.algorithm,data_regime=a.regime,seed=seed,training_steps=step,
            train_action_mse=metadata['training_action_mse'],validation_action_mse=metadata['validation_action_mse'],
            logged_state_unsafe_rate=float((audit.learned_hard>1e-6).mean()),
            logged_state_mean_hard_score=float(audit.learned_hard.mean()),
            logged_state_hard_score_q90=float(audit.learned_hard.quantile(.9)),
            closed_loop_unsafe_rate=float(replay.unsafe_step_rate.mean()),
            closed_loop_mean_electric_unserved_mw=float(replay.electric_unserved_mwh.mean()/24),
            closed_loop_mean_heat_unserved_mw_th=float(replay.heat_unserved_mwh_th.mean()/24),
            logged_state_expert_unsafe_rate=float((audit.logged_hard>1e-6).mean()),
            reconstruction_maxdiff=float(audit.state_reconstruction_maxdiff.max())))
        hashes[str(model.relative_to(ROOT))]=hashlib.sha256(model.read_bytes()).hexdigest()
        print(a.algorithm,a.regime,seed,step,rows[-1]['logged_state_unsafe_rate'],rows[-1]['closed_loop_unsafe_rate'],flush=True)
    out=ROOT/'analysis/reference_state_drift_v2'/a.regime/a.algorithm;out.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(out/'checkpoint_diagnostics.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(
        evidence='post-hoc development diagnostic, no final checkpoint selection or causal attribution',
        important_boundary='teacher forcing removes state drift but does not match the learner state distribution; a gap alone does not prove its cause',
        score_definition='hard_score is the legacy unweighted numerical supply-shortfall score, not a combined physical energy unit; closed-loop carrier shortfalls are separate',
        checkpoints=hashes,dataset_sha256=hashlib.sha256(dataset.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2),encoding='utf-8')


if __name__=='__main__':main()

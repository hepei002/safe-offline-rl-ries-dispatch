"""Audit available checkpoints on 2018 logged states, not a new test year.

Separates teacher-forced one-step feasibility from closed-loop validation;
neither observation-level rows nor calendar conditions are independent seeds.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.train_epsr_reference_td3bc import calendar_split
from src.offline_rl.baselines import load_transition_arrays,load_policy_bundle
from src.offline_rl.inference_audit import load_canonical_policy
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs


def main():
    torch.set_num_threads(1)
    raw=pd.concat([pd.read_parquet(ROOT/f'data/processed/offline/{n}.parquet') for n in ['expert','mixed']],ignore_index=True)
    train,val,_=calendar_split(raw)
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    root=ROOT/'results/epsr_rebuild/reference_inventory_v1';results=[];audits=[]
    # Cache exact logged states; no future observations enter candidate actions.
    validation=[]
    for quality,g in val.groupby('quality'):
        arrays=load_transition_arrays(g)
        for i,row in enumerate(g.itertuples()):
            timestamp=pd.Timestamp(row.utc_timestamp)
            if timestamp.year!=2018:raise ValueError('2018 validation only')
            env=IntegratedEnergyEnv(frame.loc[[timestamp]],system,cost,episode_hours=1)
            env.reset(seed=0)
            env.battery_soc_mwh=float(arrays.observations[i,6])*system['battery']['energy_capacity_mwh']
            env.thermal_soc_mwh_th=float(arrays.observations[i,7])*system['thermal_storage']['energy_capacity_mwh_th']
            validation.append((str(quality),arrays.observations[i],arrays.actions[i],env))
    for algorithm in ['bc','td3_bc','iql','cql']:
        directory=root/algorithm;protocol_path=directory/'protocol.json'
        protocol=json.loads(protocol_path.read_text());ph=hashlib.sha256(protocol_path.read_bytes()).hexdigest()
        for source,digest in protocol['source_files'].items():
            if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:
                raise ValueError(f'training source changed: {source}')
        for path in sorted((directory/'models').glob('*.pt')):
            policy,meta=load_canonical_policy(path);legacy,_=load_policy_bundle(path)
            if meta['protocol_sha256']!=ph:raise ValueError('bundle/protocol mismatch')
            seed=int(meta['seed']);step=int(meta['training_steps'])
            devpath=directory/f'development_seed{seed:02d}.csv'
            if not devpath.exists():continue
            dev=pd.read_csv(devpath);dev=dev[dev.training_steps==step]
            if len(dev)!=len(protocol['development_starts']):continue
            maximum_difference=0.;rows=[]
            for quality,obs,logged,env in validation:
                action=policy.predict(obs)
                maximum_difference=max(maximum_difference,float(np.max(np.abs(action-legacy.predict(obs)))))
                d=env._dispatch_from_action(env._current_row(),action).iloc[0]
                expert=env._dispatch_from_action(env._current_row(),logged).iloc[0]
                rows.append(dict(quality=quality,action_mse=float(np.mean((action-logged)**2)),
                    unsafe=float(d.electric_shedding_mw+d.heat_shedding_mw_th>1e-6),
                    electric=float(d.electric_shedding_mw),heat=float(d.heat_shedding_mw_th),
                    logged_unsafe=float(expert.electric_shedding_mw+expert.heat_shedding_mw_th>1e-6)))
            f=pd.DataFrame(rows)
            for quality,g in f.groupby('quality'):
                results.append(dict(algorithm=algorithm,seed=seed,training_steps=step,quality=quality,
                    validation_transitions=len(g),teacher_forced_action_mse=g.action_mse.mean(),
                    teacher_forced_unsafe_step_rate=g.unsafe.mean(),logged_unsafe_step_rate=g.logged_unsafe.mean(),
                    teacher_forced_electric_shortfall_mw=g.electric.mean(),teacher_forced_heat_shortfall_mw_th=g.heat.mean(),
                    closed_loop_development_unsafe_step_rate=dev.unsafe_step_rate.mean(),
                    closed_loop_development_settled_cost_eur=dev.settled_cost_eur.mean()))
            audits.append(dict(algorithm=algorithm,seed=seed,training_steps=step,
                checkpoint=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                maximum_action_difference_legacy_vs_float32=maximum_difference,
                validation_rows=len(validation),protocol_sha256=ph))
            print(f'audited {algorithm} seed={seed} step={step}',flush=True)
    pd.DataFrame(results).to_csv(root/'teacher_forced_validation.csv',index=False)
    pd.DataFrame(audits).to_csv(root/'inference_serialization_audit.csv',index=False)
    (root/'inference_audit_protocol.json').write_text(json.dumps(dict(
        version='reference_inference_audit_v1',validation_year=2018,
        normalization='float32 arrays matching live training; archived bundle untouched',
        metrics='one-step teacher-forced feasibility, not closed-loop safety or independent-seed evidence',
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
            ['scripts/audit_epsr_reference_inference.py','src/offline_rl/inference_audit.py']},
        checkpoint_count=len(audits)),indent=2),encoding='utf-8')

if __name__=='__main__':main()

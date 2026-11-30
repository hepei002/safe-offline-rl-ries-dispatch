"""Closed-loop 2018 evaluation of the fixed supervised diagnostic probes.

These are ExtraTrees behavior-cloning probes, not CQL/IQL or a new method.
Saved held-out predictions must reproduce before any rollout is accepted.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import ExtraTreesRegressor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.diagnose_behavior_context import context_features
from scripts.evaluate_physical_backup_development import regularizers
from src.envs.integrated_energy_env import IntegratedEnergyEnv,OBSERVATION_NAMES,ACTION_NAMES
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement


def require_identical_predictions(expected,estimated,rows):
    keys=['quality','episode_id','step','utc_timestamp']
    if expected[keys].to_dict('records')!=rows[keys].to_dict('records'):raise ValueError('probe row keys differ')
    target=expected[['predicted_'+n for n in ACTION_NAMES]].to_numpy()
    difference=float(np.max(np.abs(estimated-target)))
    if difference>1e-12:raise ValueError(f'probe fit does not reproduce saved heldout predictions: {difference}')
    return difference


def evaluate_probe(model,context,starts,frame,system,cost,seed,lookahead):
    values=inventory_values(system,cost);records=[];traces=[]
    for start in starts:
        s=pd.Timestamp(start);day=frame.loc[s:s+pd.Timedelta(hours=23)].copy()
        if len(day)!=24 or not (day.index.year==2018).all():raise ValueError('invalid development episode')
        times=pd.DataFrame({'utc_timestamp':day.index.astype(str),'step':range(24)})
        future,_=context_features(times,day,system,lookahead)
        env=IntegratedEnergyEnv(day,system,cost,episode_hours=24);obs,_=env.reset(seed=seed)
        initial=(env.battery_soc_mwh,env.thermal_soc_mwh_th);episode=[];previous=None
        for step in range(24):
            x=obs if context=='instantaneous' else np.concatenate([obs,future[step]])
            action=np.clip(model.predict(x[None,:])[0],-1,1).astype(np.float32)
            obs,reward,_,_,info=env.step(action);d=info['dispatch'];ramp=False
            if previous is not None:
                for column,name,suffix in [('chp_electric_mw','chp','mw_per_hour'),('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                    delta=d[column]-previous[column]
                    ramp |= delta>system[name]['ramp_up_'+suffix]+1e-6 or -delta>system[name]['ramp_down_'+suffix]+1e-6
            episode.append(dict(seed=seed,start_utc=s.isoformat(),step=step,operating_cost_eur=-float(reward),
                regularizers_eur=regularizers(d,cost),unsafe_step=float(info['hard_safety_cost']>1e-6),
                electric_unserved_mwh=d['electric_shedding_mw'],heat_unserved_mwh_th=d['heat_shedding_mw_th'],
                ramp_violation=float(ramp),battery_soc_mwh=d['battery_soc_mwh'],thermal_soc_mwh_th=d['thermal_soc_mwh_th']))
            previous=d
        trace=pd.DataFrame(episode);settlement=endpoint_settlement(*initial,env.battery_soc_mwh,env.thermal_soc_mwh_th,values)
        records.append(dict(seed=seed,start_utc=s.isoformat(),raw_episode_cost_eur=trace.operating_cost_eur.sum(),
            inventory_settlement_eur=settlement,settled_cost_eur=trace.operating_cost_eur.sum()+settlement,
            full_settled_cost_eur=trace.operating_cost_eur.sum()+trace.regularizers_eur.sum()+settlement,
            unsafe_step_rate=trace.unsafe_step.mean(),electric_unserved_mwh=trace.electric_unserved_mwh.sum(),
            heat_unserved_mwh_th=trace.heat_unserved_mwh_th.sum(),ramp_violation_hours=trace.ramp_violation.sum(),
            final_battery_mwh=env.battery_soc_mwh,final_heat_mwh_th=env.thermal_soc_mwh_th))
        traces.append(trace)
    return pd.DataFrame(records),pd.concat(traces,ignore_index=True)


def main():
    torch.set_num_threads(1)
    original=ROOT/'analysis/behavior_context_diagnostic_v1'
    manifest=json.loads((original/'manifest.json').read_text(encoding='utf-8'));cfg=manifest['configuration']
    for source,digest in manifest['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError('probe source changed')
    for name,digest in manifest['outputs_sha256'].items():
        if hashlib.sha256((original/name).read_bytes()).hexdigest()!=digest:raise ValueError('probe result changed')
    directory=ROOT/cfg['dataset_dir'];data=[]
    for q,digest in manifest['dataset_hashes'].items():
        if hashlib.sha256((directory/f'{q}.parquet').read_bytes()).hexdigest()!=digest:raise ValueError('data changed')
        data.append(pd.read_parquet(directory/f'{q}.parquet'))
    rows=pd.concat(data,ignore_index=True);heldout=rows.development_split=='validation'
    train=rows.development_split=='training';frame,system=load_dispatch_inputs()
    cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    future,_=context_features(rows,frame,system,cfg['lookahead_hours'])
    current=rows[['obs_'+n for n in OBSERVATION_NAMES]].to_numpy(dtype=np.float32)
    target=rows[['action_'+n for n in ACTION_NAMES]].to_numpy(dtype=np.float32)
    contexts={'instantaneous':current,'remaining_episode_nominal_forecast':np.column_stack([current,future])}
    cached=pd.read_parquet(original/'heldout_predictions.parquet');records=[];traces=[];roundtrips=[]
    starts=sorted(pd.to_datetime(rows.loc[heldout & (rows.quality=='expert'),'utc_timestamp'],utc=True).dt.floor('D').unique())
    if len(starts)!=36:raise ValueError('wrong nominal development dates')
    out=ROOT/'analysis/behavior_probe_rollout_v1';out.mkdir(parents=True,exist_ok=True)
    for regime in cfg['regimes']:
        fit=train.to_numpy() & ((rows.quality=='expert').to_numpy() if regime=='expert_only' else True)
        for context in cfg['contexts']:
            x=contexts[context]
            for seed in cfg['seeds']:
                model=ExtraTreesRegressor(random_state=seed,**cfg['estimator']);model.fit(x[fit],target[fit])
                expected=cached[(cached.regime==regime)&(cached.context==context)&(cached.seed==seed)]
                diff=require_identical_predictions(expected,model.predict(x[heldout]),rows[heldout])
                f,t=evaluate_probe(model,context,starts,frame,system,cost,seed,cfg['lookahead_hours'])
                records.append(f.assign(regime=regime,context=context));traces.append(t.assign(regime=regime,context=context))
                roundtrips.append(dict(regime=regime,context=context,seed=seed,max_prediction_difference=diff))
                pd.concat(records,ignore_index=True).to_csv(out/'episodes.csv',index=False)
                print(regime,context,seed,'unsafe',f.unsafe_step_rate.mean(),'settled',f.settled_cost_eur.mean(),flush=True)
    pd.concat(traces,ignore_index=True).to_parquet(out/'hourly.parquet',index=False)
    result=pd.concat(records,ignore_index=True)
    if len(result)!=288 or result.duplicated(['regime','context','seed','start_utc']).any():raise ValueError('incomplete/duplicate rollout grid')
    result.groupby(['regime','context']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'manifest.json').write_text(json.dumps(dict(evidence='nominal 2018 two-seed development diagnostic only; not a new RL algorithm or a final rank',
        probe_manifest_sha256=hashlib.sha256((original/'manifest.json').read_bytes()).hexdigest(),
        original_source_sha256=manifest['source_sha256'],prediction_reproduction=roundtrips,
        source_sha256={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in [
            'scripts/evaluate_behavior_probe.py','scripts/evaluate_physical_backup_development.py',
            'src/experiments/terminal_accounting.py','configs/system.yaml','configs/behavior_policies.yaml']},
        episodes=len(result),hourly_rows=len(pd.concat(traces,ignore_index=True)),
        outputs_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['episodes.csv','hourly.parquet','summary.csv']}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

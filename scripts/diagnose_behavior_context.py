"""Development-only supervised probe of behavior mixture and forecast context."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.ensemble import ExtraTreesRegressor
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import OBSERVATION_NAMES,ACTION_NAMES
from src.optimization.deterministic_dispatch import load_dispatch_inputs


def context_features(rows,nominal,system,lookahead=24):
    if not 1<=int(lookahead)<=24 or int(lookahead)!=lookahead:raise ValueError('invalid lookahead')
    times=pd.DatetimeIndex(pd.to_datetime(rows.utc_timestamp,utc=True))
    if not (times.year==2018).all():raise ValueError('development context must be 2018')
    steps=rows.step.to_numpy()
    if not np.equal(steps,np.floor(steps)).all() or not ((steps>=0)&(steps<24)).all():
        raise ValueError('invalid episode steps')
    if not np.array_equal(times.hour.to_numpy(),steps):raise ValueError('requires midnight-start episodes')
    columns=['electric_load_mw','heat_load_mw_th','pv_available_mw','wind_available_mw','cop_ashp_radiator']
    scales=np.array([system['data_scaling']['electricity']['target_peak_mw'],
        system['data_scaling']['heat']['target_peak_mw_th'],
        system['renewables']['photovoltaic']['capacity_mw'],system['renewables']['wind']['capacity_mw'],5.])
    if not (scales>0).all():raise ValueError('invalid feature scales')
    values=[];names=[]
    for h in range(int(lookahead)):
        allowed=steps+h<24
        # Blocked context is never looked up. Changing any next-day value
        # therefore cannot change the feature vector of the prior episode.
        block=np.zeros((len(rows),len(columns)),dtype=np.float32)
        relevant=times[allowed]+pd.Timedelta(hours=h)
        raw=nominal.reindex(relevant)[columns].to_numpy(float)
        if not np.isfinite(raw).all():raise ValueError('missing permitted nominal context')
        block[allowed]=raw/scales
        values += [block,allowed[:,None].astype(np.float32)]
        names += [f'forecast_h{h:02d}_{c}' for c in columns]+[f'forecast_h{h:02d}_valid']
    return np.concatenate(values,axis=1),names


def main():
    cp=ROOT/'configs/behavior_context_diagnostic.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    data_dir=ROOT/cfg['dataset_dir'];complete=json.loads((data_dir/'COMPLETE.json').read_text(encoding='utf-8'))
    protocol_path=data_dir/'protocol.json';protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    if hashlib.sha256(protocol_path.read_bytes()).hexdigest()!=complete['protocol_sha256']:raise ValueError('dataset protocol changed')
    for source,digest in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError(f'dataset source changed: {source}')
    for quality,digest in complete['outputs_sha256'].items():
        if hashlib.sha256((data_dir/f'{quality}.parquet').read_bytes()).hexdigest()!=digest:raise ValueError('dataset changed')
    rows=pd.concat([pd.read_parquet(data_dir/f'{q}.parquet') for q in ['expert','mixed']],ignore_index=True)
    fit=rows.development_split=='training';heldout=rows.development_split=='validation'
    if len(rows)!=5760 or int(fit.sum())!=4608 or int(heldout.sum())!=1152:raise ValueError('wrong common dataset')
    if set(rows.loc[fit,'utc_timestamp'])&set(rows.loc[heldout,'utc_timestamp']):raise ValueError('date leakage')
    source,system=load_dispatch_inputs();future,future_names=context_features(rows,source,system,cfg['lookahead_hours'])
    obs_names=['obs_'+n for n in OBSERVATION_NAMES];action_names=['action_'+n for n in ACTION_NAMES]
    current=rows[obs_names].to_numpy(dtype=np.float32);target=rows[action_names].to_numpy(dtype=np.float32)
    features={'instantaneous':current,'remaining_episode_nominal_forecast':np.column_stack([current,future])}
    out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True);summaries=[];predictions=[]
    for regime in cfg['regimes']:
        training=fit.to_numpy() & ((rows.quality=='expert').to_numpy() if regime=='expert_only' else True)
        for context in cfg['contexts']:
            x=features[context]
            for seed in cfg['seeds']:
                model=ExtraTreesRegressor(random_state=seed,**cfg['estimator']);tic=time.perf_counter()
                model.fit(x[training],target[training]);elapsed=time.perf_counter()-tic
                estimated=model.predict(x)
                for split,mask in [('training',training),('validation',heldout.to_numpy())]:
                    for quality in ['expert','mixed']:
                        chosen=mask & (rows.quality==quality).to_numpy()
                        if not chosen.any():continue
                        errors=(estimated[chosen]-target[chosen])**2
                        record=dict(regime=regime,context=context,seed=seed,split=split,quality=quality,
                            transitions=int(chosen.sum()),feature_dimensions=x.shape[1],action_mse=float(errors.mean()),fit_seconds=elapsed)
                        record.update({name+'_mse':float(errors[:,i].mean()) for i,name in enumerate(ACTION_NAMES)})
                        summaries.append(record)
                pred=rows.loc[heldout,['quality','episode_id','step','utc_timestamp']].copy()
                for i,name in enumerate(ACTION_NAMES):
                    pred['predicted_'+name]=estimated[heldout,i];pred['logged_'+name]=target[heldout,i]
                predictions.append(pred.assign(regime=regime,context=context,seed=seed))
                pd.DataFrame(summaries).to_csv(out/'mse.csv',index=False)
                print(regime,context,seed,'expert validation MSE',summaries[-2 if summaries[-1]['quality']=='mixed' else -1]['action_mse'],flush=True)
    pd.concat(predictions,ignore_index=True).to_parquet(out/'heldout_predictions.parquet',index=False)
    sources=['scripts/diagnose_behavior_context.py',str(cp.relative_to(ROOT)),
             'src/offline_rl/baselines.py','src/envs/integrated_energy_env.py']
    (out/'manifest.json').write_text(json.dumps(dict(configuration=cfg,sklearn_version=sklearn.__version__,
        dataset_protocol_sha256=complete['protocol_sha256'],dataset_hashes=complete['outputs_sha256'],
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in sources},
        future_feature_names=future_names,context_scope=cfg['scope'],
        limitation='Association under a fixed supervised probe, not proof of causality, physical feasibility, or RL superiority.',
        outputs_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in ['mse.csv','heldout_predictions.parquet']}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

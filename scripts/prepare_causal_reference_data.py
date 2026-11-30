"""Versioned 182-channel reference inputs, not new results or a new algorithm."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.offline_rl.causal_context import logged_episode_context,CONTEXT_NAMES
from src.envs.integrated_energy_env import OBSERVATION_NAMES
from src.optimization.deterministic_dispatch import load_dispatch_inputs


def main():
    source=ROOT/'data/processed/offline_yearround_v3'
    parent=json.loads((source/'COMPLETE.json').read_text(encoding='utf-8'))
    protocol=json.loads((source/'protocol.json').read_text(encoding='utf-8'))
    if hashlib.sha256((source/'protocol.json').read_bytes()).hexdigest()!=parent['protocol_sha256']:raise ValueError('parent protocol changed')
    for n,v in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=v:raise ValueError('parent source changed')
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    out=ROOT/'data/processed/offline_yearround_v3_causal_context';out.mkdir(parents=True,exist_ok=True)
    summaries=[]
    for quality in ['expert','mixed']:
        path=source/f'{quality}.parquet'
        if hashlib.sha256(path.read_bytes()).hexdigest()!=parent['outputs_sha256'][quality]:raise ValueError('parent data changed')
        rows=pd.read_parquet(path).reset_index(drop=True)
        times=pd.to_datetime(rows.utc_timestamp,utc=True)
        if set(times.dt.year)!={2018}:raise ValueError('only 2018 development inputs allowed')
        x=np.zeros((len(rows),len(CONTEXT_NAMES)),np.float32);nxt=np.zeros_like(x)
        for _,g in rows.groupby(['quality','policy','episode_id'],sort=False):
            g=g.sort_values('step');indices=g.index.to_numpy()
            day=frame.reindex(pd.DatetimeIndex(pd.to_datetime(g.utc_timestamp,utc=True)))
            current=logged_episode_context(g,day,system,cost)
            original_next=g[['next_obs_'+n for n in OBSERVATION_NAMES]].to_numpy(np.float32)
            if not np.array_equal(original_next[:-1],current[1:,:10]):raise ValueError('original next-state continuity differs')
            terminal=g.terminal.to_numpy(bool)
            if not np.array_equal(terminal,np.r_[np.zeros(23,bool),True]):raise ValueError('unexpected episode termination')
            x[indices]=current;nxt[indices[:-1]]=current[1:]
            # Terminal bootstrap is masked; use an explicit all-zero terminal
            # context instead of reading the next day's weather/load or outputs.
        old=[c for c in rows if c.startswith(('obs_','next_obs_'))]
        result=pd.concat([rows.drop(columns=old),pd.DataFrame(x,columns=['obs_'+n for n in CONTEXT_NAMES]),
                          pd.DataFrame(nxt,columns=['next_obs_'+n for n in CONTEXT_NAMES])],axis=1)
        if result.columns.has_duplicates:raise ValueError('duplicate context columns')
        result.to_parquet(out/f'{quality}.parquet',index=False)
        summaries.append(dict(quality=quality,rows=len(result),features=len(CONTEXT_NAMES),
            training=int(result.development_split.eq('training').sum()),validation=int(result.development_split.eq('validation').sum())))
    sources=dict(protocol['source_sha256'])
    for n in ['scripts/prepare_causal_reference_data.py','src/offline_rl/causal_context.py','configs/behavior_policies.yaml']:
        sources[n]=hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
    manifest=dict(name='yearround_v3_causal_context_inputs_v1',parent_protocol_sha256=parent['protocol_sha256'],
        parent_data_sha256=parent['outputs_sha256'],source_sha256=sources,feature_order=CONTEXT_NAMES,
        summaries=summaries,output_sha256={q:hashlib.sha256((out/f'{q}.parquet').read_bytes()).hexdigest() for q in ['expert','mixed']},
        contract='Ten current nominal/state channels, preceding measured CHP/HP outputs plus validity and time-to-go, same-episode 24x(six nominal covariates plus mask).',
        limits='Inputs only, not trained policies. Same historical reward, with no added ramp penalty. Context addition alone does not certify adequate learning or physical safety. No 2019 confirmation used.')
    (out/'manifest.json').write_text(json.dumps(manifest,sort_keys=True,indent=2),encoding='utf-8')
    print(summaries)


if __name__=='__main__':main()

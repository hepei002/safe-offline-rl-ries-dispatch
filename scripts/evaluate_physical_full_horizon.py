"""Full-information-permission planning comparator, not a privileged oracle."""
from pathlib import Path
from dataclasses import asdict
from copy import deepcopy
import argparse
import hashlib
import itertools
import json
import sys
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_physical_backup_development import run_episode
from scripts.analyze_physical_backup_development import validate_grid,KEYS
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.physical_backup import PhysicalBackupController,zero_envelope
from src.safety.robust_backup import RobustEnvelope
from src.experiments.model_mismatch import default_mismatch_specs
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol


def verify_manifest(directory):
    complete=json.loads((directory/'COMPLETE.json').read_text(encoding='utf-8'))
    pp=directory/'protocol.json'
    if hashlib.sha256(pp.read_bytes()).hexdigest()!=complete['protocol_sha256']:
        raise ValueError('base protocol hash mismatch')
    for name,digest in complete['outputs_sha256'].items():
        if hashlib.sha256((directory/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'base output changed: {name}')
    protocol=json.loads(pp.read_text(encoding='utf-8'))
    for name,digest in protocol['source_sha256'].items():
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'base frozen source changed: {name}')
    return complete,protocol


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    cp=ROOT/'configs/physical_full_horizon_development.yaml';extra=yaml.safe_load(cp.read_text(encoding='utf-8'))
    base=ROOT/extra['base_results_dir'];completed,original=verify_manifest(base)
    specs=default_mismatch_specs()
    if [asdict(x) for x in specs]!=original['mismatch_specs']:raise ValueError('model conditions changed')
    cfg=deepcopy(original['configuration']);cfg.update(name=extra['name'],modes=extra['modes'],results_dir=extra['results_dir'])
    cfg['limitations']+=extra['limitations'];starts=original['starts']
    if a.smoke:starts=starts[:1];specs=specs[:1];cfg['scenarios']=cfg['scenarios'][:1]
    if any(pd.Timestamp(x).year!=2018 for x in starts):raise ValueError('foreign development year')
    out=ROOT/(extra['results_dir']+('_smoke' if a.smoke else ''));out.mkdir(parents=True,exist_ok=True)
    sources=dict(original['source_sha256'])
    for name in [str(cp.relative_to(ROOT)),str(Path(__file__).relative_to(ROOT)),
                 'scripts/analyze_physical_backup_development.py']:
        sources[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    protocol=dict(name=extra['name'],configuration=cfg,starts=starts,mismatch_specs=[asdict(x) for x in specs],
        source_sha256=sources,base_protocol_sha256=completed['protocol_sha256'],
        base_episodes_sha256=completed['outputs_sha256']['episodes.csv'],
        evidence_role='smoke only' if a.smoke else extra['scope'])
    payload=json.dumps(protocol,indent=2,sort_keys=True);pp=out/'protocol.json'
    if pp.exists() and pp.read_text(encoding='utf-8')!=payload:raise ValueError('full-horizon protocol changed')
    path=out/'episodes.csv'
    if path.exists() and not a.resume:raise ValueError('existing experiment; pass --resume')
    pp.write_text(payload,encoding='utf-8')
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    if rows:validate_grid(pd.DataFrame(rows),protocol,complete=False)
    seen={tuple(r[k] for k in KEYS) for r in rows}
    expected=set(itertools.product(cfg['seeds'],cfg['scenarios'],starts,[x.name for x in specs],cfg['modes']))
    envelope=RobustEnvelope(**cfg['envelope'])
    controllers={name:PhysicalBackupController(horizon_hours=c['horizon_hours'],
        envelope=envelope if c['bounded'] else zero_envelope(),
        capacity_lower_factor=cfg['storage_capacity_lower_factor'] if c['bounded'] else 1.) for name,c in cfg['modes'].items()}
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    shift=load_shift_protocol();hourly=out/'hourly';hourly.mkdir(exist_ok=True)
    for seed in cfg['seeds']:
        for scenario in cfg['scenarios']:
            for start in starts:
                day_keys={(seed,scenario,start,s.name,mode) for s in specs for mode in controllers}
                if day_keys.issubset(seen):continue
                if day_keys&seen:raise ValueError('partial committed day')
                s=pd.Timestamp(start);day=frame.loc[s:s+pd.Timedelta(hours=23)].copy()
                nominal,_=apply_shift_protocol(day,scenario_by_name(shift,scenario));traces=[]
                for spec in specs:
                    for mode,control in controllers.items():
                        key=(seed,scenario,start,spec.name,mode)
                        summary,trace=run_episode(nominal,system,cost,spec,control,seed)
                        trace=trace.assign(**dict(zip(KEYS,key)));traces.append(trace)
                        rows.append(dict(zip(KEYS,key),**summary));seen.add(key)
                pd.concat(traces,ignore_index=True).to_parquet(hourly/f'seed{seed:02d}_{scenario}_{s:%Y%m%d}.parquet',index=False)
                temporary=path.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temporary,index=False);temporary.replace(path)
                print(f'full-horizon {len(rows)}/{len(expected)} {scenario} {start}',flush=True)
    validate_grid(pd.DataFrame(rows),protocol,complete=True)
    if seen!=expected:raise ValueError('incomplete full-horizon comparison')
    pd.DataFrame(rows).groupby(['scenario','mismatch','mode']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=len(rows),hourly_rows=24*len(rows),
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        outputs_sha256={str(x.relative_to(out)):hashlib.sha256(x.read_bytes()).hexdigest()
            for x in [path,out/'summary.csv',*sorted(hourly.glob('*.parquet'))]}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

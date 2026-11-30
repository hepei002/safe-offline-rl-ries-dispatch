"""Same-information physical comparators on independently measured demand.

2016 development only; no 2017 policy selection. Clock interpretations are
paired sensitivity conditions, not distinct independent physical systems.
"""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import itertools
import json
import sys
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_physical_backup_development import run_episode
from scripts.evaluate_physical_full_horizon import verify_manifest
from src.safety.physical_backup import PhysicalBackupController,zero_envelope
from src.safety.robust_backup import RobustEnvelope
from src.experiments.model_mismatch import default_mismatch_specs
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
KEYS=['clock','seed','scenario','start_utc','mismatch','mode']


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    cp=ROOT/'configs/bdg2_case_development.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    data=ROOT/cfg['output_dir'];prep_path=data/'preparation.json';prep=json.loads(prep_path.read_text(encoding='utf-8'))
    if prep['configuration']!=cfg:raise ValueError('prepared equipment configuration changed')
    for n,v in prep['outputs_sha256'].items():
        if hashlib.sha256((data/n).read_bytes()).hexdigest()!=v:raise ValueError('prepared case input changed')
    for n,v in prep['source_sha256'].items():
        if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=v:raise ValueError('prepared case implementation changed')
    _,base=verify_manifest(ROOT/'results/epsr_rebuild/physical_backup_annual_development_v1')
    shared=yaml.safe_load((ROOT/cfg['uncertainty_reference']).read_text(encoding='utf-8'))
    cost=yaml.safe_load((ROOT/cfg['cost_reference']).read_text(encoding='utf-8'))
    system=yaml.safe_load((data/'system.yaml').read_text(encoding='utf-8'))
    clocks=['fixed_standard_GMT','civil_Europe_London'];starts=prep['starts'];scenarios=cfg['scenarios']
    specs=[s for s in default_mismatch_specs() if s.name in cfg['mismatches']]
    if len(specs)!=len(cfg['mismatches']):raise ValueError('unknown model condition')
    if a.smoke:clocks=clocks[:1];starts=starts[:1];scenarios=scenarios[:1];specs=specs[:1]
    controls={m:PhysicalBackupController(horizon_hours=c['horizon_hours'],
        envelope=RobustEnvelope(**shared['envelope']) if c['bounded'] else zero_envelope(),
        capacity_lower_factor=shared['storage_capacity_lower_factor'] if c['bounded'] else 1.) for m,c in cfg['modes'].items()}
    sources=dict(base['source_sha256']);sources.update(prep['source_sha256'])
    for n in ['scripts/evaluate_bdg2_physical_development.py','scripts/evaluate_physical_full_horizon.py']:
        sources[n]=hashlib.sha256((ROOT/n).read_bytes()).hexdigest()
    protocol=dict(name=cfg['name'],configuration=cfg,clocks=clocks,starts=starts,scenarios=scenarios,
        seeds=cfg['seeds'],mismatch_specs=[asdict(s) for s in specs],source_sha256=sources,
        preparation_sha256=hashlib.sha256(prep_path.read_bytes()).hexdigest(),
        input_sha256={str((data/n).relative_to(ROOT)):v for n,v in prep['outputs_sha256'].items()},
        scope='smoke only' if a.smoke else '2016 independent measured-demand development comparison; 2017 performance reserved',
        information='same nominal remaining 24h profiles, nominal devices, measured SOC and previous output; actual plant hidden',
        limitations=cfg['limits'])
    out=ROOT/(cfg['results_dir']+('_smoke' if a.smoke else ''));out.mkdir(parents=True,exist_ok=True)
    pp=out/'protocol.json';payload=json.dumps(protocol,sort_keys=True,indent=2)
    if pp.exists() and pp.read_text(encoding='utf-8')!=payload:raise ValueError('frozen second-case protocol changed')
    ep=out/'episodes.csv'
    if ep.exists() and not a.resume:raise ValueError('existing case run; pass --resume')
    pp.write_text(payload,encoding='utf-8');hourly=out/'hourly';hourly.mkdir(exist_ok=True)
    rows=pd.read_csv(ep).to_dict('records') if ep.exists() else [];seen={tuple(r[k] for k in KEYS) for r in rows}
    expected=set(itertools.product(clocks,cfg['seeds'],scenarios,starts,[s.name for s in specs],controls))
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError('invalid committed case grid')
    shift=load_shift_protocol()
    for clock in clocks:
        frame=pd.read_parquet(data/f'{clock}_development_2016.parquet')
        if set(frame.index.year)!={2016}:raise ValueError('reserved year leakage')
        for seed,scenario,start in itertools.product(cfg['seeds'],scenarios,starts):
            block={(clock,seed,scenario,start,s.name,m) for s in specs for m in controls}
            if block.issubset(seen):continue
            if seen&block:raise ValueError('partial committed case block')
            stamp=pd.Timestamp(start);day=frame.loc[stamp:stamp+pd.Timedelta(hours=23)].copy()
            if len(day)!=24 or not day.input_complete.all():raise ValueError('incomplete declared input day')
            nominal,_=apply_shift_protocol(day,scenario_by_name(shift,scenario));traces=[]
            for spec,mode in itertools.product(specs,controls):
                key=(clock,seed,scenario,start,spec.name,mode)
                summary,trace=run_episode(nominal,system,cost,spec,controls[mode],seed)
                traces.append(trace.assign(**dict(zip(KEYS,key))));rows.append(dict(zip(KEYS,key),**summary));seen.add(key)
            pd.concat(traces,ignore_index=True).to_parquet(hourly/f'{clock}_seed{seed:02d}_{scenario}_{stamp:%Y%m%d}.parquet',index=False)
            tmp=ep.with_suffix('.tmp');pd.DataFrame(rows).to_csv(tmp,index=False);tmp.replace(ep)
            print(f'BDG2 development {len(rows)}/{len(expected)} {clock} {scenario} {start}',flush=True)
    if seen!=expected:raise ValueError('incomplete independent-case grid')
    pd.DataFrame(rows).groupby(['clock','scenario','mismatch','mode']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=len(rows),hourly_rows=len(rows)*24,
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        outputs_sha256={str(x.relative_to(out)):hashlib.sha256(x.read_bytes()).hexdigest() for x in [ep,out/'summary.csv',*sorted(hourly.glob('*.parquet'))]}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

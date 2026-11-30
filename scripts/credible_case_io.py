"""Versioned development case input loading, without reserved-year outcomes."""
from pathlib import Path
import hashlib
import json
import pandas as pd
import yaml
from src.optimization.deterministic_dispatch import load_dispatch_inputs
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def case_inputs(case):
    if case=='germany_2018':
        frame,system=load_dispatch_inputs();calendar=ROOT/'data/processed/offline_yearround_v3/calendar_plan.csv'
        f=pd.read_csv(calendar);candidates=f.loc[f.split.eq('validation'),'start_utc'];year=2018
        provenance={str(calendar.relative_to(ROOT)):sha(calendar),
            'data/processed/exogenous/germany_joint_hourly_2017_2019.csv':sha(ROOT/'data/processed/exogenous/germany_joint_hourly_2017_2019.csv'),
            'configs/system.yaml':sha(ROOT/'configs/system.yaml')}
    elif case in ['robin_gmt_2016','robin_civil_2016']:
        root=ROOT/'data/processed/bdg2_case_v1';pp=root/'preparation.json';p=json.loads(pp.read_text(encoding='utf-8'))
        for n,v in p['source_sha256'].items():
            if sha(ROOT/n)!=v:raise ValueError('prepared case source differs')
        for n,v in p['outputs_sha256'].items():
            if sha(root/n)!=v:raise ValueError('prepared case input differs')
        view='fixed_standard_GMT' if case=='robin_gmt_2016' else 'civil_Europe_London'
        path=root/f'{view}_development_2016.parquet';frame=pd.read_parquet(path)
        system=yaml.safe_load((root/'system.yaml').read_text(encoding='utf-8'));calendar=root/'development_calendar.csv'
        candidates=pd.read_csv(calendar).start_utc;year=2016
        provenance={str(x.relative_to(ROOT)):sha(x) for x in [pp,path,root/'system.yaml',calendar]}
    else:raise ValueError('unknown case')
    times=pd.to_datetime(candidates,utc=True)
    if set(times.dt.year)!={year}:raise ValueError('reserved/foreign calendar year')
    starts=[pd.Timestamp(times[times.dt.month.eq(m)].min()).isoformat() for m in range(1,13)]
    for start in starts:
        t=pd.Timestamp(start);day=frame.loc[t:t+pd.Timedelta(hours=23)]
        if len(day)!=24 or (case!='germany_2018' and not day.input_complete.all()):raise ValueError('incomplete declared development day')
    return frame,system,starts,provenance

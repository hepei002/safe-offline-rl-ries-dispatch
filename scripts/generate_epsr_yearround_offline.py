"""New, versioned 2018 data; never overwrites the old or live-training inputs."""
from pathlib import Path
import argparse
import calendar
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.offline.dataset import run_policy_dispatch,build_transition_frame,HARD_SAFETY_TOLERANCE
from src.optimization.deterministic_dispatch import load_dispatch_inputs


def calendar_plan(config):
    year=int(config['year']);n=int(config['expert_days_per_month'])
    mixed=set(config['mixed_positions_within_month']);validation=set(config['validation_positions_within_month'])
    if year!=2018 or n!=15:raise ValueError('versioned protocol requires 2018 and 15 dates/month')
    if not mixed.issubset(range(n)) or not validation.issubset(range(n)):
        raise ValueError('invalid monthly positions')
    records=[];slot=0
    for month in range(1,13):
        days=np.linspace(1,calendar.monthrange(year,month)[1]-2,n).astype(int)
        if len(set(days))!=n:raise ValueError('duplicate monthly date')
        for position,day in enumerate(days):
            start=pd.Timestamp(year=year,month=month,day=int(day),tz='UTC')
            split='validation' if position in validation else 'training'
            records.append(dict(quality='expert',policy=config['expert_policy'],
                start_utc=start.isoformat(),split=split,month=month,position=position,
                generation_seed=int(config['generation_seed'])+month*100+position))
            if position in mixed:
                records.append(dict(quality='mixed',policy=config['mixed_policies'][slot%4],
                    start_utc=start.isoformat(),split=split,month=month,position=position,
                    generation_seed=int(config['generation_seed'])+10000+slot))
                slot+=1
    return pd.DataFrame(records)


def main():
    p=argparse.ArgumentParser();p.add_argument('--resume',action='store_true')
    p.add_argument('--config',default='configs/offline_yearround_v2.yaml');a=p.parse_args()
    cp=ROOT/a.config;config=yaml.safe_load(cp.read_text())
    plan=calendar_plan(config);out=ROOT/config['output_dir'];out.mkdir(parents=True,exist_ok=True)
    files=[str(cp.relative_to(ROOT)),'scripts/generate_epsr_yearround_offline.py',
        'src/offline/dataset.py','src/envs/integrated_energy_env.py','src/policies/common.py',
        'src/optimization/deterministic_dispatch.py','configs/system.yaml','configs/behavior_policies.yaml',
        'data/processed/exogenous/germany_joint_hourly_2017_2019.csv']
    protocol=dict(name=config['name'],config=config,plan=plan.to_dict('records'),
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in files},
        raw_renewable_sha256=hashlib.sha256((ROOT/'data/raw/opsd/time_series_60min_singleindex.csv').read_bytes()).hexdigest(),
        explicit_scope='development-data correction, not a new blind test',
        expected=dict(expert_episodes=180,mixed_episodes=60,training_transitions=4608,validation_transitions=1152))
    encoded=json.dumps(protocol,indent=2,sort_keys=True);pp=out/'protocol.json'
    if pp.exists() and pp.read_text()!=encoded:raise ValueError('protocol changed; create another version')
    if pp.exists() and not a.resume:raise ValueError('existing data version; pass --resume')
    pp.write_text(encoded,encoding='utf-8');plan.to_csv(out/'calendar_plan.csv',index=False)
    episodes=out/'episodes';episodes.mkdir(exist_ok=True)
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    for i,row in enumerate(plan.itertuples()):
        start=pd.Timestamp(row.start_utc);day=start.strftime('%Y%m%d');path=episodes/f'{row.quality}_{day}.parquet'
        if path.exists() and a.resume:continue
        available=frame.loc[start:start+pd.Timedelta(hours=config['lookahead_hours']-1)].copy()
        if len(available)!=47 or not (available.index.year==2018).all():raise ValueError('incomplete/foreign-year lookahead')
        dispatch=run_policy_dispatch(row.policy,available,system,cost,episode_hours=24,seed=row.generation_seed)
        data=build_transition_frame(available.iloc[:24],dispatch.iloc[:24],system,cost,
            quality=row.quality,policy_name=row.policy,episode_id=f'{row.quality}_{day}',start_index=0,
            include_storage_flows=True)
        data['development_split']=row.split
        c=cost['costs'];data['lp_regularizer_eur']=(
            c.get('battery_throughput_eur_per_mwh',.1)*(data.battery_charge_mw+data.battery_discharge_mw)
            +c.get('thermal_throughput_eur_per_mwh_th',.1)*(data.thermal_charge_mw_th+data.thermal_discharge_mw_th)
            +c.get('heat_dump_penalty_eur_per_mwh_th',1.)*data.heat_dump_mw_th)
        data['full_dispatch_cost_eur']=data.cost+data.lp_regularizer_eur
        if row.quality=='expert' and (data.hard_safety_cost>HARD_SAFETY_TOLERANCE).any():
            # Do not discard infeasible days to manufacture a safe expert set.
            print(f'NOTICE: expert replay has physical shortfall on {day}; retained',flush=True)
        data.to_parquet(path,index=False)
        print(f'yearround data {i+1}/{len(plan)} {row.quality} {day} {row.policy}',flush=True)
    data=pd.concat([pd.read_parquet(episodes/f'{r.quality}_{pd.Timestamp(r.start_utc).strftime("%Y%m%d")}.parquet')
        for r in plan.itertuples()],ignore_index=True)
    if len(data)!=5760 or data.duplicated(['quality','utc_timestamp']).any():raise ValueError('bad episode grid')
    train=set(data.loc[data.development_split=='training','utc_timestamp'])
    val=set(data.loc[data.development_split=='validation','utc_timestamp'])
    if train.intersection(val):raise ValueError('calendar leakage')
    if len(data[data.development_split=='training'])!=4608 or len(data[data.development_split=='validation'])!=1152:
        raise ValueError('unexpected common-budget split')
    for quality,g in data.groupby('quality'):g.to_parquet(out/f'{quality}.parquet',index=False)
    data['month']=pd.to_datetime(data.utc_timestamp,utc=True).dt.month
    data.groupby(['quality','development_split','month']).agg(transitions=('reward','size'),
        unsafe_steps=('hard_safety_cost',lambda x:int((x>HARD_SAFETY_TOLERANCE).sum())),
        mean_operating_cost_eur=('cost','mean')).reset_index().to_csv(out/'coverage_audit.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(transitions=len(data),
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest(),
        outputs_sha256={q:hashlib.sha256((out/f'{q}.parquet').read_bytes()).hexdigest() for q in ['expert','mixed']}),indent=2),encoding='utf-8')

if __name__=='__main__':main()

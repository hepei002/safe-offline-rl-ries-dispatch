"""2018-only development screen: fixed conservative versus nominal backup.

Not a proposed algorithm, not a new confirmatory test, and not a field-safety
certificate. All decisions receive the same nominal exogenous data and measured
SOC. Hidden plant parameters are used only by the simulator and audit logger.
"""
from pathlib import Path
import argparse
from dataclasses import asdict
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.robust_backup import RobustEnvelope,FixedRobustBackup
from src.safety.backup_controller import OneStepModelBackupController
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model,nominal_controller_observation
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol


def dispatch_regularizers(d,cost):
    c=cost['costs']
    return float(c.get('battery_throughput_eur_per_mwh',.1)*(d['battery_charge_mw']+d['battery_discharge_mw'])
        +c.get('thermal_throughput_eur_per_mwh_th',.1)*(d['thermal_charge_mw_th']+d['thermal_discharge_mw_th'])
        +c.get('heat_dump_penalty_eur_per_mwh_th',1.)*d['heat_dump_mw_th'])


def run_episode(nominal,system,cost,spec,controller,seed):
    af,ac=make_deployment_model(nominal,system,spec,seed=seed)
    actual=IntegratedEnergyEnv(af,ac,cost,episode_hours=24)
    known=IntegratedEnergyEnv(nominal,system,cost,episode_hours=24)
    actual.reset(seed=seed);known.reset(seed=seed)
    initial=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th)
    rng=np.random.default_rng(seed+104729);records=[]
    for step in range(24):
        nominal_controller_observation(known,actual,sensor_noise_relative_std=spec.sensor_noise_relative_std,rng=rng)
        tic=time.perf_counter();decision=controller.action(known)
        latency=(time.perf_counter()-tic)*1000
        _,reward,_,_,info=actual.step(decision.action);d=info['dispatch']
        records.append(dict(step=step,raw_cost_eur=-reward,regularizer_eur=dispatch_regularizers(d,cost),
            hard=info['hard_safety_cost'],electric=d['electric_shedding_mw'],heat=d['heat_shedding_mw_th'],
            predicted_conservative_hard=getattr(decision,'conservative_hard_shortfall',np.nan),
            predicted_nominal_hard=getattr(decision,'nominal_hard_shortfall',getattr(decision,'hard_safety_cost',np.nan)),
            status=decision.status,decision_ms=latency))
    f=pd.DataFrame(records);values=inventory_values(system,cost)
    settlement=endpoint_settlement(*initial,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,values)
    raw=float(f.raw_cost_eur.sum());reg=float(f.regularizer_eur.sum())
    return dict(raw_episode_cost_eur=raw,lp_regularizers_eur=reg,inventory_settlement_eur=settlement,
        settled_cost_eur=raw+settlement,full_settled_cost_eur=raw+reg+settlement,
        settled_cost_half_value_eur=raw+.5*settlement,settled_cost_one_and_half_value_eur=raw+1.5*settlement,
        initial_battery_mwh=initial[0],initial_heat_mwh_th=initial[1],
        final_battery_mwh=actual.battery_soc_mwh,final_heat_mwh_th=actual.thermal_soc_mwh_th,
        unsafe_step_rate=float((f.hard>1e-6).mean()),electric_unserved_mwh=float(f.electric.sum()),
        heat_unserved_mwh_th=float(f.heat.sum()),
        nominal_predicted_unsafe_step_rate=float((f.predicted_nominal_hard>1e-6).mean()),
        conservative_predicted_unsafe_step_rate=float((f.predicted_conservative_hard>1e-6).mean())
            if f.predicted_conservative_hard.notna().all() else np.nan,
        mean_decision_ms=float(f.decision_ms.mean()),
        nonoptimized_step_rate=float((f.status!='optimized').mean()),
        audit_failures=int(((f.hard>1e-6)&(f.predicted_conservative_hard<=1e-6)).sum()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',default='0');p.add_argument('--days',type=int,default=12)
    p.add_argument('--resume',action='store_true');a=p.parse_args()
    if a.days<1 or a.days>12:raise ValueError('days must be 1..12')
    base_protocol=ROOT/'results/epsr_rebuild/reference_inventory_v1/bc/protocol.json'
    starts=json.loads(base_protocol.read_text())['development_starts']
    starts=[starts[i] for i in np.unique(np.linspace(0,len(starts)-1,a.days).astype(int))]
    if any(pd.Timestamp(s).year!=2018 for s in starts):raise ValueError('2018 development only')
    config_path=ROOT/'configs/fixed_robust_backup.yaml';config=yaml.safe_load(config_path.read_text())
    env_fields=RobustEnvelope.__dataclass_fields__
    envelope=RobustEnvelope(**{k:v for k,v in config['envelope'].items() if k in env_fields})
    zero=RobustEnvelope(**{k:0. for k in env_fields})
    controllers={'nominal_unvalued':OneStepModelBackupController(),
        'nominal_valued':FixedRobustBackup(zero),'fixed_robust_valued':FixedRobustBackup(envelope)}
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    shift=load_shift_protocol();specs=default_mismatch_specs()
    seeds=[int(s) for s in a.seeds.split(',')];scenarios=['in_distribution','compound_stress']
    out=ROOT/f'results/epsr_rebuild/robust_backup_development_{a.days}days';out.mkdir(parents=True,exist_ok=True)
    source_names=['scripts/screen_epsr_robust_backup.py','src/safety/robust_backup.py',
        'src/experiments/model_mismatch.py','src/experiments/terminal_accounting.py',
        'src/optimization/deterministic_dispatch.py','src/envs/integrated_energy_env.py',
        'src/policies/common.py','configs/fixed_robust_backup.yaml','configs/system.yaml',
        'configs/behavior_policies.yaml','configs/shift_protocol.yaml']
    protocol=dict(version='robust_backup_development_v1',seeds=seeds,starts=starts,scenarios=scenarios,
        mismatch_specs=[asdict(s) for s in specs],modes=list(controllers),envelope=asdict(envelope),
        capacity_assumption=config['envelope']['storage_capacity_assumption'],
        evidence_role='2018 development screening, not untouched confirmation',
        information_contract='nominal_shared_v2',
        accounting='environment reward + common endpoint settlement; LP tie-breakers additionally reported separately',
        gaussian_noise='unbounded; the assumed 9% envelope is conditional, not a probability guarantee',
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in source_names},
        development_protocol_sha256=hashlib.sha256(base_protocol.read_bytes()).hexdigest())
    payload=json.dumps(protocol,indent=2,sort_keys=True);pp=out/'protocol.json'
    if pp.exists() and pp.read_text()!=payload:raise ValueError('frozen screen changed: use a new version')
    pp.write_text(payload,encoding='utf-8');path=out/'episodes.csv'
    if path.exists() and not a.resume:raise ValueError('existing screen: use --resume')
    rows=pd.read_csv(path).to_dict('records') if path.exists() else []
    keys=['seed','scenario','start_utc','mismatch','mode']
    seen={tuple(r[k] for k in keys) for r in rows}
    expected={(seed,scenario,start,spec.name,mode) for seed in seeds for scenario in scenarios
        for start in starts for spec in specs for mode in controllers}
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError('invalid existing episode keys')
    for seed in seeds:
        for scenario in scenarios:
            for start in starts:
                s=pd.Timestamp(start);base=frame.loc[s:s+pd.Timedelta(hours=23)].copy()
                nominal,_=apply_shift_protocol(base,scenario_by_name(shift,scenario))
                for spec in specs:
                    for mode,controller in controllers.items():
                        key=(seed,scenario,start,spec.name,mode)
                        if key in seen:continue
                        result=run_episode(nominal,system,cost,spec,controller,seed)
                        rows.append(dict(zip(keys,key),**result));seen.add(key)
                    pd.DataFrame(rows).to_csv(path,index=False)
                print(f'backup development seed={seed} scenario={scenario} start={start} {len(rows)}/{len(expected)}',flush=True)
    if seen!=expected:raise ValueError('incomplete screen')
    df=pd.DataFrame(rows)
    df.groupby(['scenario','mismatch','mode']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=len(rows),hours=24*len(rows),
        protocol_sha256=hashlib.sha256(pp.read_bytes()).hexdigest()),indent=2),encoding='utf-8')

if __name__=='__main__':main()

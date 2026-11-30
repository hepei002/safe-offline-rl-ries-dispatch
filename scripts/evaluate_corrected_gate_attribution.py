"""Corrected reference-policy gate attribution under declared common information."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import itertools
import json
import sys
import time
import numpy as np
import pandas as pd
import torch
import yaml
import scipy
import sklearn
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.evaluate_epsr_runtime_assurance import fit_risk_estimator
from scripts.evaluate_physical_backup_development import regularizers
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model,nominal_controller_observation
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from src.offline_rl.inference_audit import load_canonical_policy
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.physical_backup import PhysicalBackupController
from src.safety.fixed_projection import FixedSafetyProjectionLayer,FixedProjectionConfig
from src.safety.runtime_assurance import RuntimeAssuranceController,RuntimeAssuranceConfig
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
KEYS=['seed','checkpoint','scenario','start_utc','mismatch','mode']


def monthly_starts(calendar):
    starts=sorted(calendar.loc[calendar.split=='validation','start_utc'].unique())
    if len(starts)!=36 or any(pd.Timestamp(s).year!=2018 for s in starts):raise ValueError('wrong corrected calendar')
    chosen=[min(s for s in starts if pd.Timestamp(s).month==month) for month in range(1,13)]
    if len(set(chosen))!=12:raise ValueError('monthly starts invalid')
    return chosen


def risk_training_reference(expert):
    result=expert.loc[expert.development_split=='training'].copy()
    if len(result)!=3456 or not (pd.to_datetime(result.utc_timestamp,utc=True).dt.year==2018).all():
        raise ValueError('wrong risk training reference')
    if not result.quality.eq('expert').all() or (result.hard_safety_cost>1e-6).any():
        raise ValueError('unsafe/nonexpert risk reference; do not silently drop cases')
    return result


class MeasuredRampBackup:
    def __init__(self,horizon):
        self.controller=PhysicalBackupController(horizon_hours=horizon);self.previous=None
    def action(self,env):
        p=self.previous
        return self.controller.action(env,previous_chp_electric_mw=None if p is None else p['chp_electric_mw'],
            previous_heat_pump_heat_mw_th=None if p is None else p['heat_pump_heat_mw_th'])


def run_gate_episode(policy,behavior,nominal,system,cost,spec,estimator,reference_scores,mode,seed,cfg):
    truth,plant=make_deployment_model(nominal,system,spec,seed=seed)
    actual=IntegratedEnergyEnv(truth,plant,cost,episode_hours=24);actual.reset(seed=seed)
    known=IntegratedEnergyEnv(nominal,system,cost,episode_hours=24);known.reset(seed=seed)
    initial=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th)
    sensing=np.random.default_rng(seed+104729);allocation=np.random.default_rng(seed+43001)
    backup=MeasuredRampBackup(cfg['backup_horizon_hours']);low,high=estimator.pre_action_thresholds()
    controller=RuntimeAssuranceController(FixedSafetyProjectionLayer(FixedProjectionConfig(prefer_fast_fallback=True,use_mpc_fallback=False)),
        RuntimeAssuranceConfig(low,high,fixed_alpha=cfg['fixed_alpha']),backup_controller=backup)
    records=[];previous=None
    for step in range(24):
        obs=nominal_controller_observation(known,actual,sensor_noise_relative_std=spec.sensor_noise_relative_std,rng=sensing)
        tic=time.perf_counter();raw=policy.predict(obs);policy_ms=(time.perf_counter()-tic)*1000
        tic=time.perf_counter();risk=estimator.score_pre_action_array(obs,raw);risk_ms=(time.perf_counter()-tic)*1000
        # Privileged audit ONLY: this label is never passed to the controller.
        counterfactual=actual._dispatch_from_action(actual._current_row(),raw).iloc[0]
        tic=time.perf_counter();backup.previous=previous
        behavior_action=behavior.predict(obs) if mode=='behavior_fallback' else None
        random_score=float(allocation.choice(reference_scores)) if mode=='random_reference_score' else None
        code_mode='random_matched_budget' if mode=='random_reference_score' else mode
        decision=controller.decide(known,raw,mode=code_mode,risk_score=risk,
            behavior_action=behavior_action,random_score=random_score)
        assurance_ms=(time.perf_counter()-tic)*1000
        _,reward,_,_,info=actual.step(decision.action);d=info['dispatch'];ramp=False
        if previous is not None:
            for column,name,suffix in [('chp_electric_mw','chp','mw_per_hour'),('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                delta=d[column]-previous[column]
                ramp |= delta>plant[name]['ramp_up_'+suffix]+1e-6 or -delta>plant[name]['ramp_down_'+suffix]+1e-6
        soc=any(d[column]<plant[name]['soc_min']*plant[name][capacity]-1e-6
            or d[column]>plant[name]['soc_max']*plant[name][capacity]+1e-6
            for column,name,capacity in [('battery_soc_mwh','battery','energy_capacity_mwh'),
                                        ('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')])
        uses_risk=mode in ['simplex_switch','behavior_fallback','support_aware','random_reference_score']
        records.append(dict(step=step,raw_cost_eur=-float(reward),lp_regularizer_eur=regularizers(d,cost),
            electric_unserved_mwh=d['electric_shedding_mw'],heat_unserved_mwh_th=d['heat_shedding_mw_th'],
            unsafe_step=float(info['hard_safety_cost']>1e-6),modeled_raw_hard_score=decision.raw_hard_safety_cost,
            modeled_final_hard_score=decision.corrected_hard_safety_cost,
            unmodeled_unsafe=float(info['hard_safety_cost']>1e-6 and decision.corrected_hard_safety_cost<=1e-6),
            counterfactual_raw_electric_unserved_mwh=float(counterfactual.electric_shedding_mw),
            counterfactual_raw_heat_unserved_mwh_th=float(counterfactual.heat_shedding_mw_th),
            pre_action_support_score=risk,gate_weight_reported=decision.risk_weight,
            intervened=float(decision.intervened),correction_l2=decision.projection_distance_l2,
            ramp_violation=float(ramp),soc_violation=float(soc),policy_ms=policy_ms,risk_ms=risk_ms,
            assurance_ms=assurance_ms,deployed_decision_ms=policy_ms+assurance_ms+(risk_ms if uses_risk else 0.),
            battery_soc_mwh=d['battery_soc_mwh'],thermal_soc_mwh_th=d['thermal_soc_mwh_th']))
        previous=d
    f=pd.DataFrame(records);settlement=endpoint_settlement(*initial,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,inventory_values(system,cost))
    summary=dict(raw_episode_cost_eur=f.raw_cost_eur.sum(),inventory_settlement_eur=settlement,
        settled_cost_eur=f.raw_cost_eur.sum()+settlement,full_settled_cost_eur=f.raw_cost_eur.sum()+f.lp_regularizer_eur.sum()+settlement,
        unsafe_step_rate=f.unsafe_step.mean(),electric_unserved_mwh=f.electric_unserved_mwh.sum(),
        heat_unserved_mwh_th=f.heat_unserved_mwh_th.sum(),unmodeled_unsafe_rate=f.unmodeled_unsafe.mean(),
        modeled_unsafe_rate=float((f.modeled_final_hard_score>1e-6).mean()),intervention_rate=f.intervened.mean(),
        mean_correction_l2=f.correction_l2.mean(),ramp_violation_hours=f.ramp_violation.sum(),soc_violation_hours=f.soc_violation.sum(),
        mean_deployed_decision_ms=f.deployed_decision_ms.mean(),final_battery_mwh=actual.battery_soc_mwh,final_heat_mwh_th=actual.thermal_soc_mwh_th)
    return summary,f


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);cp=ROOT/'configs/corrected_gate_attribution.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    data=ROOT/cfg['dataset_dir'];dc=json.loads((data/'COMPLETE.json').read_text(encoding='utf-8'))
    dp=json.loads((data/'protocol.json').read_text(encoding='utf-8'))
    if dc['protocol_sha256']!=hashlib.sha256((data/'protocol.json').read_bytes()).hexdigest():raise ValueError('data protocol differs')
    for source,digest in dp['source_sha256'].items():
        if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError('frozen dataset source changed')
    if hashlib.sha256((data/'expert.parquet').read_bytes()).hexdigest()!=dc['outputs_sha256']['expert']:raise ValueError('data changed')
    reference=risk_training_reference(pd.read_parquet(data/'expert.parquet'))
    starts=monthly_starts(pd.read_csv(data/'calendar_plan.csv'))
    if a.smoke:starts=starts[:1]
    seeds=cfg['seeds'][:1] if a.smoke else cfg['seeds'];steps=cfg['checkpoints'][:1] if a.smoke else cfg['checkpoints']
    scenarios=cfg['scenarios'][:1] if a.smoke else cfg['scenarios']
    specs=[s for s in default_mismatch_specs() if s.name in cfg['mismatches']]
    if a.smoke:specs=specs[:1]
    policies={};behaviors={};models={};training_protocols={};learner_sources={}
    for algorithm in [cfg['algorithm'],'bc']:
        directory=ROOT/cfg['policy_dir']/algorithm;tp=directory/'protocol.json'
        training=json.loads(tp.read_text(encoding='utf-8'));training_protocols[algorithm]=hashlib.sha256(tp.read_bytes()).hexdigest()
        for source,digest in training['source_sha256'].items():
            if hashlib.sha256((ROOT/source).read_bytes()).hexdigest()!=digest:raise ValueError('frozen learner source changed')
            if source in learner_sources and learner_sources[source]!=digest:raise ValueError('learner source versions differ')
            learner_sources[source]=digest
        for seed in seeds:
            for step in (steps if algorithm==cfg['algorithm'] else [cfg['behavior_checkpoint']]):
                path=directory/'models'/f'{algorithm}_seed{seed:02d}_step{step:06d}.pt'
                policy,meta=load_canonical_policy(path)
                if meta['protocol_sha256']!=training_protocols[algorithm] or meta['seed']!=seed or meta['training_steps']!=step:
                    raise ValueError('wrong saved checkpoint identity')
                models[str(path.relative_to(ROOT))]=hashlib.sha256(path.read_bytes()).hexdigest()
                if algorithm=='bc':behaviors[seed]=policy
                else:policies[seed,step]=policy
    out=ROOT/(cfg['output_dir']+('_smoke_v3' if a.smoke else ''));out.mkdir(parents=True,exist_ok=True)
    sources=dict(dp['source_sha256'])
    for source,digest in learner_sources.items():
        if source in sources and sources[source]!=digest:raise ValueError('data/learner source versions differ')
        sources[source]=digest
    for name in [str(cp.relative_to(ROOT)),str(Path(__file__).relative_to(ROOT)),
        'scripts/evaluate_epsr_runtime_assurance.py','scripts/evaluate_physical_backup_development.py',
        'src/ood/ensemble.py','src/ood/risk.py','src/safety/runtime_assurance.py','src/safety/fixed_projection.py','src/safety/projection.py',
        'src/safety/physical_backup.py','src/safety/backup_controller.py','src/optimization/physical_dispatch_milp.py',
        'src/offline_rl/inference_audit.py','src/experiments/terminal_accounting.py','src/experiments/model_mismatch.py',
        'configs/shift_protocol.yaml']:
        sources[name]=hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
    protocol=dict(name=cfg['name'],configuration=cfg,seeds=seeds,checkpoints=steps,starts=starts,scenarios=scenarios,
        mismatch_specs=[asdict(s) for s in specs],source_sha256=sources,checkpoint_sha256=models,
        training_protocol_sha256=training_protocols,data_protocol_sha256=dc['protocol_sha256'],
        software_versions=dict(numpy=np.__version__,pandas=pd.__version__,torch=torch.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
        risk_training_rows=len(reference),role='smoke only' if a.smoke else cfg['scope'],
        caveat='runtime assurance gate/veto is nominal supply-only; physical ramps are independently audited; random reference scores are not budget matched')
    payload=json.dumps(protocol,sort_keys=True,indent=2);pp=out/'protocol.json'
    if pp.exists() and pp.read_text(encoding='utf-8')!=payload:raise ValueError('frozen gate protocol changed')
    ep=out/'episodes.csv'
    if ep.exists() and not a.resume:raise ValueError('existing run; pass --resume')
    pp.write_text(payload,encoding='utf-8');ph=hashlib.sha256(pp.read_bytes()).hexdigest()
    risk_path=out/'risk_estimator.pt'
    if risk_path.exists():
        cached=torch.load(risk_path,map_location='cpu');estimator=cached['estimator']
        if cached['protocol_sha256']!=ph:raise ValueError('risk cache from different protocol')
    else:
        estimator=fit_risk_estimator(reference,load_shift_protocol());torch.save(dict(protocol_sha256=ph,estimator=estimator),risk_path)
    reference_scores=np.asarray(estimator.score_pre_action(reference),dtype=float)
    (out/'risk_calibration.json').write_text(json.dumps(dict(reference_rows=len(reference),
        thresholds=estimator.pre_action_thresholds(),score='normalized pre-action Mahalanobis distance; ensemble prediction error not used by gate',
        risk_estimator_sha256=hashlib.sha256(risk_path.read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    rows=pd.read_csv(ep).to_dict('records') if ep.exists() else [];seen={tuple(r[k] for k in KEYS) for r in rows}
    expected=set(itertools.product(seeds,steps,scenarios,starts,[s.name for s in specs],cfg['modes']))
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError('invalid existing episode grid')
    hourly=out/'hourly';hourly.mkdir(exist_ok=True);frame,system=load_dispatch_inputs()
    cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'));shift=load_shift_protocol()
    for seed,step,scenario,start in itertools.product(seeds,steps,scenarios,starts):
        block={(seed,step,scenario,start,s.name,mode) for s in specs for mode in cfg['modes']}
        if block.issubset(seen):continue
        if seen&block:raise ValueError('partial committed gate block')
        s=pd.Timestamp(start);day=frame.loc[s:s+pd.Timedelta(hours=23)].copy()
        nominal,_=apply_shift_protocol(day,scenario_by_name(shift,scenario));traces=[]
        for spec,mode in itertools.product(specs,cfg['modes']):
            key=(seed,step,scenario,start,spec.name,mode)
            summary,trace=run_gate_episode(policies[seed,step],behaviors[seed],nominal,system,cost,spec,
                estimator,reference_scores,mode,seed,cfg)
            traces.append(trace.assign(**dict(zip(KEYS,key))));rows.append(dict(zip(KEYS,key),**summary));seen.add(key)
        pd.concat(traces,ignore_index=True).to_parquet(hourly/f'seed{seed:02d}_step{step}_{scenario}_{s:%Y%m%d}.parquet',index=False)
        temp=ep.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temp,index=False);temp.replace(ep)
        print(f'corrected gate {len(rows)}/{len(expected)} seed={seed} step={step} {scenario} {start}',flush=True)
    if seen!=expected:raise ValueError('incomplete gate grid')
    pd.DataFrame(rows).groupby(['checkpoint','scenario','mismatch','mode']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=len(rows),hourly_rows=24*len(rows),protocol_sha256=ph,
        outputs_sha256={str(x.relative_to(out)):hashlib.sha256(x.read_bytes()).hexdigest()
            for x in [ep,out/'summary.csv',out/'risk_calibration.json',risk_path,*sorted(hourly.glob('*.parquet'))]}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

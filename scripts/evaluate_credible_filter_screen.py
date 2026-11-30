"""Controlled, small seasonal falsification of the new conditional controller."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import itertools
import json
import sys
import numpy as np
import pandas as pd
import torch
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.optimization.credible_storage_dispatch import CrediblePhysicalInfeasibility
from src.safety.credible_predictive import CrediblePredictiveController
from src.safety.storage_belief import BeliefInconsistencyError,intersect_halfplane
from src.safety.physical_backup import PhysicalBackupController,zero_envelope
from src.safety.robust_backup import RobustEnvelope
from src.offline_rl.inference_audit import load_canonical_policy
from src.offline_rl.causal_context import dispatch_context,CONTEXT_NAMES
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
from scripts.evaluate_physical_backup_development import regularizers
KEYS=['noise_seed','actor_seed','checkpoint','scenario','start_utc','mismatch','mode']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def point_in_belief(points,point,tol=1e-7):
    # Intersection with a tiny point box tests membership even for a line/point.
    p=points
    try:
        for normal,upper in [([1.,0.],point[0]+tol),([-1.,0.],-point[0]+tol),
                             ([0.,1.],point[1]+tol),([0.,-1.],-point[1]+tol)]:
            p=intersect_halfplane(p,normal,upper)
        return True
    except BeliefInconsistencyError:return False


def covered_external(nominal,truth,system,plant,spec,sensor,e,capacity_lower):
    noise=e.exogenous_relative_noise_bound
    for c in ['electric_load_mw','heat_load_mw_th']:
        if not ((truth[c]>=nominal[c]*(1-noise)-1e-9)&(truth[c]<=nominal[c]*(1+e.load_error_upper)*(1+noise)+1e-9)).all():return False
    for c in ['pv_available_mw','wind_available_mw']:
        if not ((truth[c]>=nominal[c]*(1-e.renewable_error_lower)*(1-noise)-1e-9)&(truth[c]<=nominal[c]*(1+noise)+1e-9)).all():return False
    if not ((truth.cop_ashp_radiator>=np.maximum(1.,nominal.cop_ashp_radiator*(1-e.cop_error_lower))-1e-9)&(truth.cop_ashp_radiator<=nominal.cop_ashp_radiator.clip(lower=1.)+1e-9)).all():return False
    if not 1-e.chp_parameter_error_lower-1e-9<=spec.chp_parameter_multiplier<=1+1e-9:return False
    if not capacity_lower-1e-9<=spec.storage_parameter_multiplier<=1+1e-9:return False
    for name in ['battery','thermal_storage']:
        for c in ['charge_efficiency','discharge_efficiency']:
            if not max(.5,system[name][c]*(1-e.storage_efficiency_error_lower))-1e-9<=plant[name][c]<=system[name][c]+1e-9:return False
    return bool((np.abs(sensor)<=e.soc_measurement_relative_error_bound+1e-12).all())


def run_episode(nominal,system,cost,spec,mode,policy,noise_seed,envelope,cfg):
    truth,plant=make_deployment_model(nominal,system,spec,seed=noise_seed)
    actual=IntegratedEnergyEnv(truth,plant,cost,episode_hours=24);actual.reset(seed=noise_seed)
    known=IntegratedEnergyEnv(nominal,system,cost,episode_hours=24);known.reset(seed=noise_seed)
    sensor=np.random.default_rng(noise_seed+104729).normal(0.,spec.sensor_noise_relative_std,(24,2))
    capacity_lower=cfg['storage_capacity_lower_factor']
    covered=covered_external(nominal,truth,system,plant,spec,sensor,envelope,capacity_lower)
    initial=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th);values=inventory_values(system,cost)
    legacy=PhysicalBackupController(horizon_hours=24,envelope=envelope,capacity_lower_factor=capacity_lower)
    credible=None
    if mode not in ['raw_context','legacy_bounded_24h']:
        nominal_mode=mode=='nominal_filter_24h';short=mode=='credible_filter_1h';reset=mode in ['credible_filter_reset','nominal_filter_24h']
        ledger=mode in ['credible_filter','upper_mpc_persistent']
        credible=CrediblePredictiveController(horizon_hours=1 if short else 24,
            envelope=zero_envelope() if nominal_mode else envelope,capacity_lower_factor=1. if nominal_mode else capacity_lower,
            relative_cost_budget=0. if mode=='upper_mpc_persistent' else cfg['relative_cost_budget'],persistent_belief=not reset,enable_ledger=ledger)
    previous=None;traces=[];fallback_reason='';budget0=0.;eligible_budget=False
    for step in range(24):
        known.current_step=step
        for k,(attr,name,cap) in enumerate([('battery_soc_mwh','battery','energy_capacity_mwh'),('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')]):
            setattr(known,attr,float(np.clip(getattr(actual,attr)*(1+sensor[step,k]),system[name]['soc_min']*system[name][cap],system[name]['soc_max']*system[name][cap])))
        past=None if previous is None else [previous['chp_electric_mw'],previous['heat_pump_heat_mw_th']]
        proposal=None if policy is None else policy.predict(dispatch_context(known._observation(),nominal.iloc[step:],system,cost,step=step,previous_outputs=past))
        kwargs=dict(previous_chp_electric_mw=None if past is None else past[0],previous_heat_pump_heat_mw_th=None if past is None else past[1])
        plan=None;stage_upper=0.;ledger_active=False;belief_ok=False
        if mode=='raw_context':action=proposal;status='unfiltered'
        elif mode=='legacy_bounded_24h' or fallback_reason:
            decision=legacy.action(known,**kwargs);action=decision.action;status=fallback_reason or decision.status
        else:
            try:
                decision=credible.action(known,proposal=proposal,**kwargs);action=decision.action;plan=decision.plan;status=plan.status
                stage_upper=float(plan.frame.iloc[0].stage_upper_cost_eur);ledger_active=decision.ledger_active
                if step==0 and ledger_active:budget0=float(decision.initial_upper_budget_eur);eligible_budget=True
                belief_ok=all(point_in_belief(credible.beliefs[n],np.array([plant[n][cap],getattr(actual,attr)]))
                    for n,cap,attr in [('battery','energy_capacity_mwh','battery_soc_mwh'),('thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th')])
                if covered and mode!='nominal_filter_24h' and not belief_ok:raise AssertionError('covered actual state excluded from credible belief')
            except (BeliefInconsistencyError,CrediblePhysicalInfeasibility) as error:
                # No silent reset to a larger prior or concealed case removal.
                # This is an uncertified emergency fallback, retained in metrics.
                fallback_reason=type(error).__name__+'_uncertified_fallback';eligible_budget=False
                action=legacy.action(known,**kwargs).action;status=fallback_reason
        before=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th)
        _,reward,_,_,info=actual.step(action);d=info['dispatch'];reg=regularizers(d,cost)
        stage_actual=-reward+reg+endpoint_settlement(*before,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,values)
        supply=d['electric_shedding_mw']>1e-6 or d['heat_shedding_mw_th']>1e-6
        balance=abs(d['electric_balance_residual_mw'])>1e-6 or abs(d['heat_balance_residual_mw_th'])>1e-6
        ramp=False
        if previous is not None:
            for col,n,suffix in [('chp_electric_mw','chp','mw_per_hour'),('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                delta=d[col]-previous[col];ramp|=delta>plant[n]['ramp_up_'+suffix]+1e-6 or -delta>plant[n]['ramp_down_'+suffix]+1e-6
        soc=any(d[col]<plant[n]['soc_min']*plant[n][cap]-1e-6 or d[col]>plant[n]['soc_max']*plant[n][cap]+1e-6
            for col,n,cap in [('battery_soc_mwh','battery','energy_capacity_mwh'),('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')])
        joint=supply or balance or ramp or soc
        certified=plan is not None and plan.first_supply_certified and mode!='nominal_filter_24h'
        if covered and certified and joint:raise AssertionError('covered first-step joint certificate contradicted')
        if covered and certified and stage_actual>stage_upper+1e-3:raise AssertionError('covered upper stage cost contradicted')
        gap=0.
        for slot,n,pc,pd_,charge,discharge in [(2,'battery','charge_power_mw','discharge_power_mw','battery_charge_mw','battery_discharge_mw'),(3,'thermal_storage','charge_power_mw_th','discharge_power_mw_th','thermal_charge_mw_th','thermal_discharge_mw_th')]:
            requested=max(float(action[slot]),0)*plant[n][pc]-max(-float(action[slot]),0)*plant[n][pd_]
            gap=max(gap,abs(requested-d[charge]+d[discharge]))
        if covered and certified and gap>1e-6:raise AssertionError('covered command decoder changed certified storage power')
        traces.append(dict(step=step,raw_cost_eur=-float(reward),regularizer_eur=reg,actual_settled_stage_eur=stage_actual,
            modeled_stage_upper_eur=stage_upper,external_episode_covered=float(covered),posterior_contains_actual=float(belief_ok),
            first_certificate=float(certified),ledger_active=float(ledger_active),supply_unsafe=float(supply),joint_unsafe=float(joint),
            ramp_violation=float(ramp),soc_violation=float(soc),balance_violation=float(balance),storage_command_gap=gap,
            electric_unserved_mwh=d['electric_shedding_mw'],heat_unserved_mwh_th=d['heat_shedding_mw_th'],
            correction_l1=0. if proposal is None else float(np.abs(action-proposal).sum()),
            intervened=float(proposal is not None and np.linalg.norm(action-proposal)>1e-6),
            uncertified_fallback=float(bool(fallback_reason)),status=status,
            battery_soc_mwh=d['battery_soc_mwh'],thermal_soc_mwh_th=d['thermal_soc_mwh_th'],
            chp_electric_mw=d['chp_electric_mw'],heat_pump_heat_mw_th=d['heat_pump_heat_mw_th']))
        previous=d
    f=pd.DataFrame(traces);settlement=endpoint_settlement(*initial,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,values)
    full=float(f.raw_cost_eur.sum()+f.regularizer_eur.sum()+settlement)
    eligible_budget &=bool(f.ledger_active.all())
    if covered and eligible_budget and full>budget0+1e-3:raise AssertionError('covered realized full-day upper budget contradicted')
    return dict(raw_episode_cost_eur=f.raw_cost_eur.sum(),inventory_settlement_eur=settlement,
        settled_cost_eur=f.raw_cost_eur.sum()+settlement,full_settled_cost_eur=full,
        supply_unsafe_rate=f.supply_unsafe.mean(),joint_unsafe_rate=f.joint_unsafe.mean(),
        electric_unserved_mwh=f.electric_unserved_mwh.sum(),heat_unserved_mwh_th=f.heat_unserved_mwh_th.sum(),
        intervention_rate=f.intervened.mean(),mean_correction_l1=f.correction_l1.mean(),
        ramp_violation_hours=f.ramp_violation.sum(),soc_violation_hours=f.soc_violation.sum(),balance_violation_hours=f.balance_violation.sum(),
        uncertified_fallback_hours=f.uncertified_fallback.sum(),external_episode_covered=float(covered),
        day_budget_available=float(eligible_budget),initial_upper_budget_eur=budget0,
        spent_upper_cost_eur=f.modeled_stage_upper_eur.sum()),f


def main():
    p=argparse.ArgumentParser();p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);cp=ROOT/'configs/credible_filter_screen_v1.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    cal=pd.read_csv(ROOT/cfg['calendar']);starts=[min(cal.loc[(cal.split=='validation')&(pd.to_datetime(cal.start_utc,utc=True).dt.month==m),'start_utc']) for m in cfg['quarter_months']]
    scenarios=cfg['scenarios'];specs=[s for s in default_mismatch_specs() if s.name in cfg['mismatches']];checkpoints=cfg['checkpoints']
    if a.smoke:starts=starts[:1];scenarios=scenarios[:1];specs=specs[:1];checkpoints=checkpoints[:1]
    shared=yaml.safe_load((ROOT/cfg['uncertainty_reference']).read_text(encoding='utf-8'));cfg['storage_capacity_lower_factor']=shared['storage_capacity_lower_factor']
    envelope=RobustEnvelope(**shared['envelope']);tp=ROOT/cfg['policy_dir']/'protocol.json';training=json.loads(tp.read_text(encoding='utf-8'))
    if training['feature_order']!=CONTEXT_NAMES:raise ValueError('wrong policy observation contract')
    sources=dict(training['source_sha256']);policies={};models={}
    for n,v in sources.items():
        if sha(ROOT/n)!=v:raise ValueError('frozen learner dependency changed')
    for checkpoint in checkpoints:
        path=ROOT/cfg['policy_dir']/'models'/f'{cfg["algorithm"]}_seed{cfg["actor_seed"]:02d}_step{checkpoint:06d}.pt'
        policy,meta=load_canonical_policy(path)
        if meta['protocol_sha256']!=sha(tp) or meta['training_steps']!=checkpoint or meta['seed']!=cfg['actor_seed']:raise ValueError('wrong checkpoint')
        policies[checkpoint]=policy;models[str(path.relative_to(ROOT))]=sha(path)
    for n in [str(cp.relative_to(ROOT)),'scripts/evaluate_credible_filter_screen.py','src/optimization/credible_storage_dispatch.py',
        'src/safety/credible_predictive.py','src/safety/storage_belief.py','src/safety/storage_realizability.py',
        'src/safety/robust_backup.py','src/safety/physical_backup.py','src/optimization/physical_dispatch_milp.py',
        'src/experiments/model_mismatch.py','scripts/evaluate_physical_backup_development.py','configs/physical_backup_development.yaml',
        'src/shift/protocols.py','configs/shift_protocol.yaml']:
        sources[n]=sha(ROOT/n)
    protocol=dict(name=cfg['name'],configuration=cfg,starts=starts,scenarios=scenarios,mismatch_specs=[asdict(s) for s in specs],
        checkpoints=checkpoints,source_sha256=sources,checkpoint_sha256=models,training_protocol_sha256=sha(tp),
        role='smoke only' if a.smoke else cfg['scope'])
    out=ROOT/(cfg['results_dir']+('_smoke' if a.smoke else ''));out.mkdir(parents=True,exist_ok=True)
    pp=out/'protocol.json';payload=json.dumps(protocol,sort_keys=True,indent=2)
    if pp.exists() and pp.read_text(encoding='utf-8')!=payload:raise ValueError('frozen credible screen changed')
    ep=out/'episodes.csv'
    if ep.exists() and not a.resume:raise ValueError('existing screen; resume explicitly')
    pp.write_text(payload,encoding='utf-8');hourly=out/'hourly';hourly.mkdir(exist_ok=True)
    variants=[(-1,0,m) for m in cfg['baseline_modes']]+[(cfg['actor_seed'],c,m) for c in checkpoints for m in cfg['policy_modes']]
    expected={(n,actor,c,s,d,x.name,m) for n,s,d,x,(actor,c,m) in itertools.product(cfg['noise_seeds'],scenarios,starts,specs,variants)}
    rows=pd.read_csv(ep).to_dict('records') if ep.exists() else [];seen={tuple(r[k] for k in KEYS) for r in rows}
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError('invalid committed screen grid')
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'));shift=load_shift_protocol()
    for noise,scenario,start,spec in itertools.product(cfg['noise_seeds'],scenarios,starts,specs):
        block={(noise,actor,c,scenario,start,spec.name,m) for actor,c,m in variants}
        if block.issubset(seen):continue
        if block&seen:raise ValueError('partial committed physical case')
        stamp=pd.Timestamp(start);day=frame.loc[stamp:stamp+pd.Timedelta(hours=23)];nominal,_=apply_shift_protocol(day,scenario_by_name(shift,scenario));traces=[]
        for actor,checkpoint,mode in variants:
            key=(noise,actor,checkpoint,scenario,start,spec.name,mode)
            summary,trace=run_episode(nominal,system,cost,spec,mode,policies.get(checkpoint),noise,envelope,cfg)
            rows.append(dict(zip(KEYS,key),**summary));traces.append(trace.assign(**dict(zip(KEYS,key))));seen.add(key)
        pd.concat(traces,ignore_index=True).to_parquet(hourly/f'noise{noise:02d}_{scenario}_{stamp:%Y%m%d}_{spec.name}.parquet',index=False)
        temp=ep.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temp,index=False);temp.replace(ep)
        print(f'credible screen {len(rows)}/{len(expected)} {scenario} {start} {spec.name}',flush=True)
    if seen!=expected:raise ValueError('incomplete credible screen')
    pd.DataFrame(rows).groupby(['checkpoint','scenario','mismatch','mode']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=len(rows),hours=24*len(rows),protocol_sha256=sha(pp),
        output_sha256={str(x.relative_to(out)):sha(x) for x in [ep,out/'summary.csv',*sorted(hourly.glob('*.parquet'))]}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

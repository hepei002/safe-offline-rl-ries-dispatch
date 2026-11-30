"""V2.1 expanded rerun: same plant/control constraints, explicit numeric refinement."""
from pathlib import Path
from dataclasses import asdict
import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
import numpy as np
import pandas as pd
import scipy
import torch
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import case_inputs,sha
from scripts.evaluate_credible_filter_screen import covered_external,point_in_belief
from scripts.evaluate_physical_backup_development import regularizers
from src.envs.integrated_energy_env import IntegratedEnergyEnv,ACTION_NAMES
from src.safety.credible_controller_v21 import CredibleControllerV21 as CredibleControllerV2
from src.safety.storage_belief import BeliefInconsistencyError
from src.safety.physical_backup import PhysicalBackupController,zero_envelope
from src.safety.robust_backup import RobustEnvelope
from src.optimization.credible_storage_dispatch import CrediblePhysicalInfeasibility
from src.offline_rl.causal_context import dispatch_context,CONTEXT_NAMES
from src.offline_rl.inference_audit import load_canonical_policy
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model
from src.experiments.terminal_accounting import endpoint_settlement,inventory_values
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
KEYS=['case','noise_seed','actor_seed','proposal_source','scenario','start_utc','mismatch','mode']


def variants(cfg):
    return [(-1,'none',m) for m in cfg['baseline_modes']]+[(seed,'learned',m) for seed in cfg['actor_seeds'] for m in cfg['proposal_modes']]+[(-1,'nominal_mpc',m) for m in cfg['proposal_modes']]


def run_episode(nominal,system,cost,spec,mode,proposal_source,policy,noise_seed,envelope,cfg):
    truth,plant=make_deployment_model(nominal,system,spec,seed=noise_seed)
    actual=IntegratedEnergyEnv(truth,plant,cost,episode_hours=24);actual.reset(seed=noise_seed)
    known=IntegratedEnergyEnv(nominal,system,cost,episode_hours=24);known.reset(seed=noise_seed)
    sensor=np.random.default_rng(noise_seed+104729).normal(0.,spec.sensor_noise_relative_std,(24,2))
    covered=covered_external(nominal,truth,system,plant,spec,sensor,envelope,cfg['storage_capacity_lower_factor'])
    initial=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th);value=inventory_values(system,cost)
    controller=None if mode=='raw' else CredibleControllerV2(strategy=mode,envelope=envelope,
        capacity_lower_factor=cfg['storage_capacity_lower_factor'],relative_cost_budget=0. if mode in ['mpc','cached_only'] else cfg['relative_cost_budget'],
        lp_time_limit_s=cfg['lp_time_limit_s'])
    nominal_proposal=PhysicalBackupController(horizon_hours=24,envelope=zero_envelope(),capacity_lower_factor=1.)
    emergency=PhysicalBackupController(horizon_hours=24,envelope=envelope,capacity_lower_factor=cfg['storage_capacity_lower_factor'])
    previous=None;rows=[];plans=[];failure='';b0=0.;initial_admitted=False
    for step in range(24):
        known.current_step=step;pre_b=actual.battery_soc_mwh;pre_h=actual.thermal_soc_mwh_th
        for k,(attr,n,cap) in enumerate([('battery_soc_mwh','battery','energy_capacity_mwh'),('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')]):
            setattr(known,attr,float(np.clip(getattr(actual,attr)*(1+sensor[step,k]),system[n]['soc_min']*system[n][cap],system[n]['soc_max']*system[n][cap])))
        kwargs=dict(previous_chp_electric_mw=None if previous is None else previous['chp_electric_mw'],
                    previous_heat_pump_heat_mw_th=None if previous is None else previous['heat_pump_heat_mw_th'])
        tic=time.perf_counter();proposal=None
        if proposal_source=='learned':
            past=None if previous is None else [previous['chp_electric_mw'],previous['heat_pump_heat_mw_th']]
            proposal=policy.predict(dispatch_context(known._observation(),nominal.iloc[step:],system,cost,step=step,previous_outputs=past))
        elif proposal_source=='nominal_mpc':proposal=nominal_proposal.action(known,**kwargs).action
        proposal_ms=(time.perf_counter()-tic)*1000
        decision=None;plan=None;belief_ok=False;reason='unfiltered' if mode=='raw' else failure
        if mode=='raw':action=proposal
        elif failure:action=emergency.action(known,**kwargs).action
        else:
            try:
                decision=controller.action(known,proposal=proposal,**kwargs);action=decision.action;plan=decision.plan;reason=plan.status
                if step==0:
                    initial_admitted=decision.initial_admitted;b0=0. if decision.initial_upper_budget_eur is None else float(decision.initial_upper_budget_eur)
                belief_ok=all(point_in_belief(controller.beliefs[n],[plant[n][cap],getattr(actual,attr)]) for n,cap,attr in
                    [('battery','energy_capacity_mwh','battery_soc_mwh'),('thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th')])
                if covered and not belief_ok:raise AssertionError('covered state excluded from posterior')
                pf=plan.frame.copy().reset_index(names='plan_utc');pf['decision_step']=step;pf['planned_step']=range(len(pf));plans.append(pf)
            except (BeliefInconsistencyError,CrediblePhysicalInfeasibility) as error:
                if covered and controller.initial_admitted:raise AssertionError('covered admitted case lost its feasible set') from error
                failure=type(error).__name__+'_uncertified';reason=failure;action=emergency.action(known,**kwargs).action
        _,reward,_,_,info=actual.step(action);d=info['dispatch'];reg=regularizers(d,cost)
        stage=-float(reward)+reg+endpoint_settlement(pre_b,pre_h,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,value)
        ramp=False
        if previous is not None:
            for col,n,suf in [('chp_electric_mw','chp','mw_per_hour'),('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                delta=d[col]-previous[col];ramp|=delta>plant[n]['ramp_up_'+suf]+1e-6 or -delta>plant[n]['ramp_down_'+suf]+1e-6
        supply=d['electric_shedding_mw']>1e-6 or d['heat_shedding_mw_th']>1e-6
        balance=abs(d['electric_balance_residual_mw'])>1e-6 or abs(d['heat_balance_residual_mw_th'])>1e-6
        soc=any(d[col]<plant[n]['soc_min']*plant[n][cap]-1e-6 or d[col]>plant[n]['soc_max']*plant[n][cap]+1e-6 for col,n,cap in
            [('battery_soc_mwh','battery','energy_capacity_mwh'),('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')])
        hard=plan is not None and plan.first_supply_certified
        if covered and hard and (supply or balance or ramp or soc):raise AssertionError('conditional physical certificate contradicted')
        if covered and hard and stage>float(plan.frame.iloc[0].stage_upper_cost_eur)+1e-3:raise AssertionError('conditional cost bound contradicted')
        history=[] if decision is None else decision.solve_history
        row=dict(step=step,raw_cost_eur=-float(reward),regularizer_eur=reg,actual_settled_stage_eur=stage,
            supply_unsafe=float(supply),joint_unsafe=float(supply or balance or ramp or soc),ramp_violation=float(ramp),soc_violation=float(soc),balance_violation=float(balance),
            electric_unserved_mwh=d['electric_shedding_mw'],heat_unserved_mwh_th=d['heat_shedding_mw_th'],
            external_episode_covered=float(covered),posterior_contains_actual=float(belief_ok),plan_available=float(plan is not None),
            initial_admitted=float(initial_admitted),first_certificate=float(hard),ledger_active=float(decision is not None and decision.ledger_active),
            stage_upper_eur=0. if plan is None else float(plan.frame.iloc[0].stage_upper_cost_eur),
            initial_upper_budget_eur=b0,remaining_upper_budget_eur=0. if decision is None or decision.remaining_upper_budget_after_eur is None else decision.remaining_upper_budget_after_eur,
            pre_actual_battery_mwh=pre_b,pre_actual_heat_mwh_th=pre_h,reported_battery_mwh=known.battery_soc_mwh,reported_heat_mwh_th=known.thermal_soc_mwh_th,
            battery_meter_error=float(sensor[step,0]),thermal_meter_error=float(sensor[step,1]),
            previous_output_available=float(previous is not None),previous_chp_mw=0. if previous is None else previous['chp_electric_mw'],previous_hp_mw_th=0. if previous is None else previous['heat_pump_heat_mw_th'],
            proposal_queried=float(proposal is not None),proposal_ms=proposal_ms,correction_l1=0. if proposal is None else float(np.abs(action-proposal).sum()),
            intervention=float(proposal is not None and np.linalg.norm(action-proposal)>1e-6),
            decision_ms=0. if decision is None else decision.decision_ms,milp_calls=sum(x['kind']=='MILP' for x in history),lp_calls=sum(x['kind']=='LP' for x in history),
            refinement_lp_calls=sum(x.get('purpose')=='fixed_mode_primal_refinement' for x in history),
            solver_history_json=json.dumps(history,sort_keys=True),cached_fallback=float(decision is not None and decision.cached_fallback),
            uncertified_fallback=float(bool(failure)),status=reason,
            beliefs_json=json.dumps({} if controller is None or plan is None else {n:v.tolist() for n,v in controller.beliefs.items()},sort_keys=True),
            residuals_json=json.dumps({} if plan is None else plan.residuals,sort_keys=True))
        for i,n in enumerate(ACTION_NAMES):row['issued_'+n]=float(action[i]);row['proposed_'+n]=0. if proposal is None else float(proposal[i])
        for n,v in d.items():row['realized_'+n]=float(v)
        for n in ['battery_soc_mwh','thermal_soc_mwh_th','chp_electric_mw','heat_pump_heat_mw_th']:row[n]=d[n]
        rows.append(row);previous=d
    f=pd.DataFrame(rows);settlement=endpoint_settlement(*initial,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,value)
    total=float(f.raw_cost_eur.sum()+f.regularizer_eur.sum()+settlement);eligible=bool(f.ledger_active.all())
    if covered and eligible and total>b0+1e-3:raise AssertionError('conditional full-episode budget exceeded')
    summary=dict(raw_episode_cost_eur=f.raw_cost_eur.sum(),inventory_settlement_eur=settlement,full_settled_cost_eur=total,
        settled_cost_eur=f.raw_cost_eur.sum()+settlement,supply_unsafe_rate=f.supply_unsafe.mean(),joint_unsafe_rate=f.joint_unsafe.mean(),
        electric_unserved_mwh=f.electric_unserved_mwh.sum(),heat_unserved_mwh_th=f.heat_unserved_mwh_th.sum(),
        intervention_rate=f.intervention.mean(),mean_correction_l1=f.correction_l1.mean(),cached_fallback_hours=f.cached_fallback.sum(),uncertified_fallback_hours=f.uncertified_fallback.sum(),
        external_episode_covered=float(covered),initial_admitted=float(initial_admitted),day_budget_available=float(eligible),initial_upper_budget_eur=b0,
        spent_upper_eur=f.stage_upper_eur.sum(),milp_calls=f.milp_calls.sum(),online_milp_calls=f.loc[f.step>0,'milp_calls'].sum(),lp_calls=f.lp_calls.sum(),
        refinement_lp_calls=f.refinement_lp_calls.sum(),
        mean_decision_ms=f.decision_ms.mean(),mean_total_ms=(f.decision_ms+f.proposal_ms).mean())
    return summary,f,pd.concat(plans,ignore_index=True) if plans else pd.DataFrame()


def main():
    p=argparse.ArgumentParser();p.add_argument('--case',required=True);p.add_argument('--noise',type=int,default=0);p.add_argument('--smoke',action='store_true');p.add_argument('--resume',action='store_true');p.add_argument('--regression',action='store_true');a=p.parse_args()
    torch.set_num_threads(1);cp=ROOT/'configs/credible_v21_expanded.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    if a.case not in cfg['cases'] or a.noise not in cfg['noise_seeds']:raise ValueError('undeclared chunk')
    frame,system,starts,inputs=case_inputs(a.case);scenarios=cfg['cases'][a.case]['scenarios'];specs=[s for s in default_mismatch_specs() if s.name in cfg['mismatches']]
    if a.smoke and a.regression:raise ValueError('choose smoke OR failed-case regression')
    if a.smoke:starts=starts[:1];scenarios=scenarios[:1];specs=specs[:1]
    if a.regression:
        if a.case!='germany_2018' or a.noise!=0:raise ValueError('regression has a fixed declared case')
        starts=['2018-02-09T00:00:00+00:00'];scenarios=['cold_wave'];specs=[s for s in specs if s.name=='compound_mismatch']
    shared=yaml.safe_load((ROOT/cfg['uncertainty_reference']).read_text(encoding='utf-8'));cfg['storage_capacity_lower_factor']=shared['storage_capacity_lower_factor'];envelope=RobustEnvelope(**shared['envelope'])
    tp=ROOT/cfg['policy_dir']/'protocol.json';training=json.loads(tp.read_text(encoding='utf-8'));sources=dict(training['source_sha256']);sources.update(inputs)
    if training['feature_order']!=CONTEXT_NAMES:raise ValueError('wrong frozen observation contract')
    for n,v in sources.items():
        if sha(ROOT/n)!=v:raise ValueError('frozen dependency changed: '+n)
    policies={};models={}
    for seed in cfg['actor_seeds']:
        path=ROOT/cfg['policy_dir']/'models'/f'{cfg["algorithm"]}_seed{seed:02d}_step{cfg["checkpoint"]:06d}.pt';policy,meta=load_canonical_policy(path)
        if meta['seed']!=seed or meta['training_steps']!=cfg['checkpoint'] or meta['protocol_sha256']!=sha(tp):raise ValueError('wrong checkpoint identity')
        policies[seed]=policy;models[str(path.relative_to(ROOT))]=sha(path)
    names=['scripts/evaluate_credible_v21.py','scripts/credible_case_io.py','scripts/evaluate_credible_filter_screen.py','scripts/evaluate_physical_backup_development.py',
        'src/safety/credible_controller_v21.py','src/safety/credible_predictive.py','src/safety/storage_belief.py','src/safety/storage_realizability.py',
        'src/optimization/credible_problem_v2.py','src/optimization/credible_planning_v2.py','src/optimization/audited_assembly.py','src/optimization/credible_storage_dispatch.py',
        'src/safety/physical_backup.py','src/safety/robust_backup.py','src/optimization/physical_dispatch_milp.py','src/experiments/model_mismatch.py',
        'src/shift/protocols.py','configs/shift_protocol.yaml',str(cp.relative_to(ROOT)),cfg['uncertainty_reference']]
    names+=['src/optimization/refining_assembly_v21.py','src/optimization/credible_problem_v21.py']
    for n in names:sources[n]=sha(ROOT/n)
    protocol=dict(name=cfg['name'],configuration=cfg,chunk=dict(case=a.case,noise_seed=a.noise),starts=starts,scenarios=scenarios,mismatch_specs=[asdict(s) for s in specs],
        source_sha256=sources,checkpoint_sha256=models,training_protocol_sha256=sha(tp),
        software_runtime=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,torch=torch.__version__),
        role='frozen V2 failing-case regression, not expanded results' if a.regression else ('smoke only' if a.smoke else cfg['scope']))
    out=ROOT/cfg['results_dir']/(a.case+f'_noise{a.noise:02d}'+('_regression' if a.regression else ('_smoke' if a.smoke else '')));out.mkdir(parents=True,exist_ok=True)
    pp=out/'protocol.json';payload=json.dumps(protocol,sort_keys=True,indent=2)
    if pp.exists() and pp.read_text(encoding='utf-8')!=payload:raise ValueError('frozen V2.1 protocol changed')
    ep=out/'episodes.csv'
    if ep.exists() and not a.resume:raise ValueError('existing chunk; resume explicitly')
    pp.write_text(payload,encoding='utf-8');hourly=out/'hourly';longplans=out/'plans';hourly.mkdir(exist_ok=True);longplans.mkdir(exist_ok=True)
    vv=variants(cfg);expected={(a.case,a.noise,actor,proposal,scenario,start,spec.name,mode) for scenario,start,spec,(actor,proposal,mode) in itertools.product(scenarios,starts,specs,vv)}
    rows=pd.read_csv(ep,keep_default_na=False).to_dict('records') if ep.exists() else [];seen={tuple(r[k] for k in KEYS) for r in rows}
    if len(seen)!=len(rows) or not seen.issubset(expected):raise ValueError('invalid committed chunk grid')
    cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'));shift=load_shift_protocol()
    for scenario,start,spec in itertools.product(scenarios,starts,specs):
        block={(a.case,a.noise,actor,proposal,scenario,start,spec.name,mode) for actor,proposal,mode in vv}
        if block.issubset(seen):continue
        if block&seen:raise ValueError('partial committed V2.1 physical case')
        stamp=pd.Timestamp(start);nominal,_=apply_shift_protocol(frame.loc[stamp:stamp+pd.Timedelta(hours=23)],scenario_by_name(shift,scenario));traces=[];future=[]
        for actor,proposal,mode in vv:
            key=(a.case,a.noise,actor,proposal,scenario,start,spec.name,mode)
            try:summary,trace,plan=run_episode(nominal,system,cost,spec,mode,proposal,policies.get(actor),a.noise,envelope,cfg)
            except Exception as error:
                (out/'FAILED.json').write_text(json.dumps(dict(key=dict(zip(KEYS,key)),error_type=type(error).__name__,error=str(error),protocol_sha256=sha(pp),notice='Failed case retained; no rejected command relabelled as accepted.'),indent=2),encoding='utf-8')
                raise
            rows.append(dict(zip(KEYS,key),**summary));traces.append(trace.assign(**dict(zip(KEYS,key))))
            if not plan.empty:future.append(plan.assign(**dict(zip(KEYS,key))))
            seen.add(key)
        name=f'{scenario}_{stamp:%Y%m%d}_{spec.name}.parquet'
        pd.concat(traces,ignore_index=True).to_parquet(hourly/name,index=False)
        pd.concat(future,ignore_index=True).to_parquet(longplans/name,index=False)
        temp=ep.with_suffix('.tmp');pd.DataFrame(rows).to_csv(temp,index=False);temp.replace(ep)
        print(f'V2.1 {a.case} noise={a.noise} {len(rows)}/{len(expected)} {scenario} {start} {spec.name}',flush=True)
    if seen!=expected:raise ValueError('incomplete V2.1 chunk')
    pd.DataFrame(rows).groupby(['proposal_source','actor_seed','mode','scenario','mismatch']).mean(numeric_only=True).reset_index().to_csv(out/'summary.csv',index=False)
    outputs=[ep,out/'summary.csv',*sorted(hourly.glob('*.parquet')),*sorted(longplans.glob('*.parquet'))]
    for section in ['source_sha256','checkpoint_sha256']:
        for name,digest in protocol[section].items():
            if sha(ROOT/name)!=digest:raise ValueError('source/checkpoint changed during run: '+name)
    (out/'COMPLETE.json').write_text(json.dumps(dict(episodes=len(rows),hours=24*len(rows),protocol_sha256=sha(pp),output_sha256={str(x.relative_to(out)):sha(x) for x in outputs}),indent=2),encoding='utf-8')


if __name__=='__main__':main()

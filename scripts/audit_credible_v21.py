"""Post-hoc independent algebra, command replay and complete-grid V2 audit.

No optimization is run. In particular, this does not establish optimality of
the admission reference or a global minimum of the fixed-sector LP.
"""
from pathlib import Path
import argparse
import hashlib
import io
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import case_inputs,sha
from scripts.audit_bdg2_physical_balances import reconstruct
from scripts.analyze_credible_filter_screen import audited_regularizer
from src.envs.integrated_energy_env import IntegratedEnergyEnv,ACTION_NAMES
from src.experiments.model_mismatch import MismatchSpec,make_deployment_model
from src.optimization.deterministic_dispatch import make_import_price
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
KEYS=['case','noise_seed','actor_seed','proposal_source','scenario','start_utc','mismatch','mode']
CASE=['case','noise_seed','scenario','start_utc','mismatch']


def near(a,b,label,tol=1e-7):
    if not np.allclose(a,b,atol=tol,rtol=1e-10):raise ValueError(label)


def bounded(value,lo,hi,label,tol=1e-7):
    if not np.isfinite(value).all() or (np.asarray(value)<np.asarray(lo)-tol).any() or (np.asarray(value)>np.asarray(hi)+tol).any():raise ValueError(label)


def contains_polygon(vertices,point,tol=1e-7):
    """Independent convex-polygon membership, including point/line posteriors."""
    v=np.asarray(vertices,float);p=np.asarray(point,float)
    if len(v)==1:return bool(np.linalg.norm(v[0]-p)<=tol)
    if len(v)==2:
        edge=v[1]-v[0];length=float(np.linalg.norm(edge));cross=abs(np.cross(edge,p-v[0]))
        return bool(cross<=tol*max(length,1e-12) and np.dot(p-v[0],p-v[1])<=tol*max(length,1e-12))
    edge=np.roll(v,-1,axis=0)-v;distance=np.cross(edge,p-v)/np.maximum(np.linalg.norm(edge,axis=1),1e-12)
    return bool((distance>=-tol).all() or (distance<=tol).all())


def actual_covered(nominal,truth,system,plant,envelope,sensor_error,capacity_lower):
    """Privileged audit only; no hidden parameter is passed to the controller."""
    e=envelope;noise=e['exogenous_relative_noise_bound'];ok=True
    for name in ['electric_load_mw','heat_load_mw_th']:
        x=truth[name].to_numpy();n=nominal[name].to_numpy();ok &= bool(((x>=n*(1-noise)-1e-8)&(x<=n*(1+e['load_error_upper'])*(1+noise)+1e-8)).all())
    for name in ['pv_available_mw','wind_available_mw']:
        x=truth[name].to_numpy();n=nominal[name].to_numpy();ok &= bool(((x>=n*(1-e['renewable_error_lower'])*(1-noise)-1e-8)&(x<=n*(1+noise)+1e-8)).all())
    cop=truth.cop_ashp_radiator.clip(lower=1.).to_numpy();n=nominal.cop_ashp_radiator.clip(lower=1.).to_numpy();ok &= bool(((cop>=np.maximum(1.,n*(1-e['cop_error_lower']))-1e-8)&(cop<=n+1e-8)).all())
    ratios=[plant['chp'][k]/system['chp'][k] for k in ['electric_efficiency_lhv','heat_to_power_ratio','heat_capacity_mw_th']]
    ok &= bool(np.allclose(ratios,ratios[0],atol=1e-8,rtol=0) and 1-e['chp_parameter_error_lower']-1e-8<=ratios[0]<=1+1e-8)
    ok &= bool((np.abs(sensor_error)<=e['soc_measurement_relative_error_bound']+1e-8).all())
    for name,capacity,loss,suffix in [('battery','energy_capacity_mwh','hourly_self_discharge','mw'),('thermal_storage','energy_capacity_mwh_th','hourly_heat_loss','mw_th')]:
        s=system[name];p=plant[name];ok &= capacity_lower*s[capacity]-1e-8<=p[capacity]<=s[capacity]+1e-8
        for eta in ['charge_efficiency','discharge_efficiency']:ok &= max(.5,s[eta]*(1-e['storage_efficiency_error_lower']))-1e-8<=p[eta]<=s[eta]+1e-8
        for k in [loss,'charge_power_'+suffix,'discharge_power_'+suffix,'soc_min','soc_max']:ok &= abs(p[k]-s[k])<=1e-8
    return bool(ok)


def audit_plan(future,row,nominal,system,cost,envelope):
    """Rebuild vertex tubes, balances, modes, ramp and cost from six commands."""
    p=future.sort_values('planned_step');step=int(row.step);h=24-step;n=nominal.iloc[step:]
    if list(p.planned_step)!=list(range(h)):raise ValueError('plan suffix grid')
    if not pd.DatetimeIndex(pd.to_datetime(p.plan_utc,utc=True)).equals(n.index):raise ValueError('plan timestamps')
    g=1e-5;e=envelope;c=cost['costs'];pc=p.chp_electric_mw.to_numpy();hp=p.heat_pump_heat_mw_th.to_numpy()
    chp=system['chp'];pump=system['heat_pump'];r=chp['heat_to_power_ratio']
    bounded(pc,chp['minimum_electric_output_mw']+g,min(chp['electric_capacity_mw'],chp['heat_capacity_mw_th']/r)-g,'CHP bounds')
    bounded(hp,pump['minimum_heat_output_mw_th']+g,pump['heat_capacity_mw_th']-g,'HP bounds')
    for x,device,previous,suffix in [(pc,chp,row.previous_chp_mw,'mw_per_hour'),(hp,pump,row.previous_hp_mw_th,'mw_th_per_hour')]:
        difference=np.diff(x);bounded(difference,-device['ramp_down_'+suffix]+2*g,device['ramp_up_'+suffix]-2*g,'future ramp')
        if row.previous_output_available:bounded(x[0]-previous,-device['ramp_down_'+suffix]+g,device['ramp_up_'+suffix]-g,'first ramp')
    qsum=np.zeros(h);belief=json.loads(row.beliefs_json)
    for name,charge,discharge,capacity,loss,fee,value in [
        ('battery','battery_charge_mw','battery_discharge_mw','energy_capacity_mwh','hourly_self_discharge','battery_throughput_eur_per_mwh',c['electricity_import_eur_per_mwh']['base']/system['battery']['charge_efficiency']),
        ('thermal_storage','thermal_charge_mw_th','thermal_discharge_mw_th','energy_capacity_mwh_th','hourly_heat_loss','thermal_throughput_eur_per_mwh_th',c['electricity_import_eur_per_mwh']['base']/(3*system['thermal_storage']['charge_efficiency']))]:
        s=system[name];cv=p[charge].to_numpy();dv=p[discharge].to_numpy();m=p[name+'_charge_mode'].to_numpy()
        if not np.isin(m,[0.,1.]).all():raise ValueError('plan nonbinary direction')
        power_suffix='mw' if name=='battery' else 'mw_th'
        bounded(cv,0.,s['charge_power_'+power_suffix]*m,'charge direction/power')
        bounded(dv,0.,s['discharge_power_'+power_suffix]*(1-m),'discharge direction/power')
        vs=np.asarray(belief[name],float)
        if vs.ndim!=2 or vs.shape[1]!=2 or not len(vs):raise ValueError('belief geometry')
        bounded(vs[:,0],.8*s[capacity],s[capacity],'belief capacity prior')
        low=vs[:,1].copy();high=low.copy();rho=1-s[loss];ec=max(.5,s['charge_efficiency']*(1-e['storage_efficiency_error_lower']));ed=max(.5,s['discharge_efficiency']*(1-e['storage_efficiency_error_lower']));eps=g/ed+1e-10
        lower=[];upper=[]
        for t in range(h):
            qsum[t]+=value*((1-rho)*high.max()-ec*cv[t]+dv[t]/ed+eps)
            low=rho*low+ec*cv[t]-dv[t]/ed-eps;high=rho*high+s['charge_efficiency']*cv[t]-dv[t]/s['discharge_efficiency']+eps
            bounded(low,s['soc_min']*vs[:,0],s['soc_max']*vs[:,0],'lower vertex state')
            bounded(high,s['soc_min']*vs[:,0],s['soc_max']*vs[:,0],'upper vertex state')
            if (low>high+1e-7).any():raise ValueError('crossed state tube')
            lower.append(low.min());upper.append(high.max())
        near(p[name+'_energy_lower'],lower,'reported lower tube');near(p[name+'_energy_upper'],upper,'reported upper tube')
        qsum+=c.get(fee,.1)*(cv+dv)
    noise=e['exogenous_relative_noise_bound'];hi=n[['electric_load_mw','heat_load_mw_th']].to_numpy()*(1+e['load_error_upper'])*(1+noise);lo=n[['electric_load_mw','heat_load_mw_th']].to_numpy()*(1-noise)
    ren=n[['pv_available_mw','wind_available_mw']].sum(axis=1).to_numpy();cop=n.cop_ashp_radiator.clip(lower=1.).to_numpy();coplo=np.maximum(1.,cop*(1-e['cop_error_lower']))
    net=hi[:,0]-ren*(1-e['renewable_error_lower'])*(1-noise)+3*g+hp/coplo+p.battery_charge_mw.to_numpy()-p.battery_discharge_mw.to_numpy()-pc
    buy=np.minimum(np.maximum(net,0.),system['grid']['import_capacity_mw']);ze=np.maximum(net-system['grid']['import_capacity_mw'],0.)
    zh=np.maximum(hi[:,1]+(r+2)*g-r*(1-e['chp_parameter_error_lower'])*pc-hp-p.thermal_discharge_mw_th.to_numpy()+p.thermal_charge_mw_th.to_numpy(),0.)
    dump=np.maximum(r*pc+hp+p.thermal_discharge_mw_th.to_numpy()-p.thermal_charge_mw_th.to_numpy()-lo[:,1]+(r+2)*g,0.)
    surplus=pc+p.battery_discharge_mw.to_numpy()-p.battery_charge_mw.to_numpy()-hp/cop
    bounded(surplus,-np.inf,lo[:,0]+system['grid']['export_capacity_mw']-3*g,'noncurtailable surplus')
    for field,value in [('grid_import_upper_mw',buy),('electric_unserved_upper_mw',ze),('heat_unserved_upper_mw_th',zh),('heat_dump_upper_mw_th',dump)]:near(p[field],value,'automatic recourse '+field)
    eta=chp['electric_efficiency_lhv']*(1-e['chp_parameter_error_lower']);gas=c['natural_gas_eur_per_mwh_lhv']/eta
    uppercost=qsum+gas*pc+make_import_price(n.index,cost)*buy+c.get('heat_dump_penalty_eur_per_mwh_th',1.)*dump+system['reliability']['electricity_shedding_penalty_eur_per_mwh']*ze+system['reliability']['heat_shedding_penalty_eur_per_mwh_th']*zh+c['renewable_curtailment_penalty_eur_per_mwh']*ren*(1+noise)+g*(gas+c.get('battery_throughput_eur_per_mwh',.1)+c.get('thermal_throughput_eur_per_mwh_th',.1))
    near(p.stage_upper_cost_eur,uppercost,'independent upper stage cost',1e-5);near(row.stage_upper_eur,uppercost[0],'committed upper stage cost',1e-5)
    if row.ledger_active:
        before=row.remaining_upper_budget_eur+row.stage_upper_eur;bounded(uppercost.sum(),-np.inf,before-h*.001,'remaining ledger certificate',1e-4)
    if row.first_certificate and max(ze[0],zh[0])>1e-6:raise ValueError('false first supply certificate')
    issued=np.array([row['issued_'+n] for n in ACTION_NAMES]);requested=np.array([pc[0],hp[0],p.battery_charge_mw.iloc[0]-p.battery_discharge_mw.iloc[0],p.thermal_charge_mw_th.iloc[0]-p.thermal_discharge_mw_th.iloc[0]])
    decoded=np.array([(issued[0]+1)*.5*chp['electric_capacity_mw'],(issued[1]+1)*.5*pump['heat_capacity_mw_th'],max(issued[2],0)*system['battery']['charge_power_mw']-max(-issued[2],0)*system['battery']['discharge_power_mw'],max(issued[3],0)*system['thermal_storage']['charge_power_mw_th']-max(-issued[3],0)*system['thermal_storage']['discharge_power_mw_th']])
    bounded(np.abs(decoded-requested),0.,g+1e-10,'issued command differs from plan')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('chunk');parser.add_argument('--partial',action='store_true');a=parser.parse_args();root=ROOT/a.chunk
    audit_dependencies=['scripts/audit_credible_v21.py','scripts/credible_case_io.py','scripts/audit_bdg2_physical_balances.py','scripts/analyze_credible_filter_screen.py']
    audit_hashes={n:sha(ROOT/n) for n in audit_dependencies}
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    if not a.partial:
        complete=json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
        if sha(root/'protocol.json')!=complete['protocol_sha256']:raise ValueError('changed protocol')
    for section in ['source_sha256','checkpoint_sha256']:
        for n,v in protocol[section].items():
            if sha(ROOT/n)!=v:raise ValueError('changed dependency '+n)
    if not a.partial:
        for n,v in complete['output_sha256'].items():
            if sha(root/n)!=v:raise ValueError('changed output '+n)
    cfg=protocol['configuration'];chunk=protocol['chunk'];variants=[(-1,'none',m) for m in cfg['baseline_modes']]+[(s,'learned',m) for s in cfg['actor_seeds'] for m in cfg['proposal_modes']]+[(-1,'nominal_mpc',m) for m in cfg['proposal_modes']]
    expected={(chunk['case'],chunk['noise_seed'],actor,source,scenario,start,spec['name'],mode) for scenario,start,spec,(actor,source,mode) in itertools.product(protocol['scenarios'],protocol['starts'],protocol['mismatch_specs'],variants)}
    raw=(root/'episodes.csv').read_bytes();episodes=pd.read_csv(io.BytesIO(raw),keep_default_na=False);observed=set(episodes[KEYS].itertuples(index=False,name=None))
    if len(observed)!=len(episodes) or not observed.issubset(expected) or (not a.partial and observed!=expected):raise ValueError('episode grid differs')
    if not episodes.groupby(CASE).size().eq(len(variants)).all():raise ValueError('partial committed physical block')
    source,system,_,_=case_inputs(chunk['case']);cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'));shift=load_shift_protocol();specs={s['name']:MismatchSpec(**s) for s in protocol['mismatch_specs']}
    envelope=yaml.safe_load((ROOT/cfg['uncertainty_reference']).read_text(encoding='utf-8'))['envelope'];audits=[];plan_count=0
    blocks=episodes[CASE].drop_duplicates()
    expected_names={f'{s}_{pd.Timestamp(d):%Y%m%d}_{m}.parquet' for s,d,m in blocks[['scenario','start_utc','mismatch']].itertuples(index=False,name=None)}
    for folder in ['hourly','plans']:
        actual_names={x.name for x in (root/folder).glob('*.parquet')}
        if not expected_names.issubset(actual_names) or (not a.partial and actual_names!=expected_names):raise ValueError('foreign/missing trace block')
    for _,key in blocks.iterrows():
        stamp=pd.Timestamp(key.start_utc);nominal,_=apply_shift_protocol(source.loc[stamp:stamp+pd.Timedelta(hours=23)],scenario_by_name(shift,key.scenario));truth,plant=make_deployment_model(nominal,system,specs[key.mismatch],seed=int(key.noise_seed))
        name=f'{key.scenario}_{stamp:%Y%m%d}_{key.mismatch}.parquet';hours=pd.read_parquet(root/'hourly'/name);plans=pd.read_parquet(root/'plans'/name)
        if len(hours)!=24*len(variants) or hours.duplicated(KEYS+['step']).any():raise ValueError('hourly coverage')
        if not np.isfinite(hours.select_dtypes(include='number').to_numpy()).all():raise ValueError('nonfinite trace')
        for identity,f in hours.groupby(['actor_seed','proposal_source','mode']):
            f=f.sort_values('step');actor,proposal,mode=identity
            if list(f.step)!=list(range(24)):raise ValueError('hourly step grid')
            covered=actual_covered(nominal,truth,system,plant,envelope,f[['battery_meter_error','thermal_meter_error']].to_numpy(),cfg['storage_capacity_lower_factor'])
            near(f.external_episode_covered,float(covered),'independent envelope coverage')
            env=IntegratedEnergyEnv(truth,plant,cost,episode_hours=24);env.reset(seed=int(key.noise_seed));last=None
            for _,row in f.iterrows():
                near([row.pre_actual_battery_mwh,row.pre_actual_heat_mwh_th],[env.battery_soc_mwh,env.thermal_soc_mwh_th],'pre-state')
                for name,cap,reported,pre,err in [('battery','energy_capacity_mwh',row.reported_battery_mwh,row.pre_actual_battery_mwh,row.battery_meter_error),('thermal_storage','energy_capacity_mwh_th',row.reported_heat_mwh_th,row.pre_actual_heat_mwh_th,row.thermal_meter_error)]:
                    near(reported,np.clip(pre*(1+err),system[name]['soc_min']*system[name][cap],system[name]['soc_max']*system[name][cap]),'clipped sensor replay')
                action=np.array([row['issued_'+n] for n in ACTION_NAMES]);bounded(action,-1.,1.,'issued action bounds')
                _,reward,_,_,info=env.step(action)
                for n,v in info['dispatch'].items():near(row['realized_'+n],v,'issued/executed replay '+n,1e-6)
                near(row.raw_cost_eur,-reward,'reward replay',1e-5)
                if row.proposal_queried:
                    # The environment and policy issue float32 actions. Match
                    # their arithmetic rather than silently relaxing precision.
                    delta=np.abs(action.astype(np.float32)-np.array([row['proposed_'+n] for n in ACTION_NAMES],dtype=np.float32));near(row.correction_l1,float(delta.sum()),'correction distance');near(row.intervention,float(np.linalg.norm(delta)>1e-6),'intervention')
                history=json.loads(row.solver_history_json)
                near(row.milp_calls,sum(s['kind']=='MILP' for s in history),'MILP call log');near(row.lp_calls,sum(s['kind']=='LP' for s in history),'LP call log')
                near(row.refinement_lp_calls,sum(s.get('purpose')=='fixed_mode_primal_refinement' for s in history),'refinement call log')
                if row.initial_admitted and mode in ['cached_lp','cached_only'] and row.step>0 and row.milp_calls:raise ValueError('online MILP contradicts claimed architecture')
                if mode=='cached_lp' and row.initial_admitted and row.step>0 and row.lp_calls>1:raise ValueError('more than one online LP')
                if row.ledger_active:
                    near(row.remaining_upper_budget_eur,row.initial_upper_budget_eur-f.loc[f.step<=row.step,'stage_upper_eur'].sum(),'ledger update',1e-5)
                if row.plan_available:
                    if covered:
                        belief=json.loads(row.beliefs_json)
                        for name,capacity,energy in [('battery','energy_capacity_mwh',row.pre_actual_battery_mwh),('thermal_storage','energy_capacity_mwh_th',row.pre_actual_heat_mwh_th)]:
                            if not contains_polygon(belief[name],[plant[name][capacity],energy]):raise ValueError('covered actual state excluded from logged posterior')
                    p=plans.loc[plans.actor_seed.eq(actor)&plans.proposal_source.eq(proposal)&plans['mode'].eq(mode)&plans.decision_step.eq(row.step)]
                    audit_plan(p,row,nominal,system,cost,envelope);plan_count+=1
                    if row.external_episode_covered and row.first_certificate:
                        if row.joint_unsafe or row.actual_settled_stage_eur>row.stage_upper_eur+1e-3:raise ValueError('conditional certificate contradicted')
                last=row
            physical=reconstruct(truth,plant,cost,f);reg=audited_regularizer(f,truth,plant,cost);near(reg,f.regularizer_eur,'regularizer replay',1e-5)
            near(f.joint_unsafe.mean(),physical['audited_joint_unsafe_rate'],'joint safety independently reconstructed')
            vb=cost['costs']['electricity_import_eur_per_mwh']['base']/system['battery']['charge_efficiency'];vh=cost['costs']['electricity_import_eur_per_mwh']['base']/(3*system['thermal_storage']['charge_efficiency'])
            settlement=vb*(plant['battery']['soc_initial']*plant['battery']['energy_capacity_mwh']-f.battery_soc_mwh.iloc[-1])+vh*(plant['thermal_storage']['soc_initial']*plant['thermal_storage']['energy_capacity_mwh_th']-f.thermal_soc_mwh_th.iloc[-1])
            full=f.raw_cost_eur.sum()+reg.sum()+settlement;near(full,f.actual_settled_stage_eur.sum(),'stage/end telescope',1e-5)
            selected=episodes
            for n,v in dict(key,actor_seed=actor,proposal_source=proposal,mode=mode).items():selected=selected.loc[selected[n].eq(v)]
            if len(selected)!=1:raise ValueError('summary key')
            summary=selected.iloc[0];near(summary.full_settled_cost_eur,full,'full cost summary',1e-5)
            near(summary.refinement_lp_calls,f.refinement_lp_calls.sum(),'refinement calls summary')
            for field,column in [('joint_unsafe_rate','joint_unsafe'),('supply_unsafe_rate','supply_unsafe'),('intervention_rate','intervention'),('mean_correction_l1','correction_l1')]:near(summary[field],f[column].mean(),'summary '+field)
            if summary.day_budget_available:
                bounded(f.stage_upper_eur.sum(),-np.inf,summary.initial_upper_budget_eur,'completed upper ledger',1e-3)
                if summary.external_episode_covered:bounded(full,-np.inf,summary.initial_upper_budget_eur,'covered realized day budget',1e-3)
            audits.append(dict(key,actor_seed=actor,proposal_source=proposal,mode=mode,**physical,independent_full_cost_eur=float(full),plan_decisions=int(f.plan_available.sum())))
        print('AUDITED',chunk['case'],key.scenario,key.start_utc,key.mismatch,flush=True)
    out=ROOT/'analysis/credible_v21_expanded'/root.name
    if a.partial:out=out/f'partial_{len(episodes):05d}'
    out.mkdir(parents=True,exist_ok=True);pd.DataFrame(audits).to_csv(out/'episode_audit.csv',index=False)
    agg=episodes.groupby(['proposal_source','actor_seed','mode']).mean(numeric_only=True).reset_index();agg.loc[agg.proposal_source.eq('none'),['intervention_rate','mean_correction_l1']]=np.nan;agg.to_csv(out/'aggregate.csv',index=False)
    for n,v in audit_hashes.items():
        if sha(ROOT/n)!=v:raise ValueError('audit source changed while running: '+n)
    report=dict(status=('PROVISIONAL partial snapshot; ' if a.partial else 'PASSED complete grid; ')+'independent algebra and issued-command replay; '+protocol['role'],episodes=len(episodes),hours=len(episodes)*24,plan_decisions=plan_count,protocol_sha256=sha(root/'protocol.json'),episode_snapshot_sha256=hashlib.sha256(raw).hexdigest(),audit_dependencies_sha256=audit_hashes,limits='No optimizer rerun or admission optimality test. Shared simulator command replay is complemented by separate conservation/cost reconstruction and algebraic plan checks. Development clocks are not independent systems; no runtime speedup or final learning adequacy claim.')
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(json.dumps(report,indent=2));print(agg[['proposal_source','actor_seed','mode','full_settled_cost_eur','joint_unsafe_rate','online_milp_calls','lp_calls','cached_fallback_hours']].round(4).to_string(index=False))


if __name__=='__main__':main()

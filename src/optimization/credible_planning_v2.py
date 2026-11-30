"""Canonical certificates and audited full-MIP / cached-sector LP planning.

The LP is minimum correction WITHIN its fixed direction schedule, not globally
over all storage modes. Cached fallback is rechecked against the new posterior
and budget without solving a second optimization problem.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.optimization.credible_storage_dispatch import CONTROLS,CrediblePhysicalInfeasibility
from src.experiments.terminal_accounting import inventory_values


class PlanAuditFailure(RuntimeError):pass
class PlanningFailure(RuntimeError):pass


@dataclass(frozen=True)
class AuditedPlan:
    frame: pd.DataFrame
    status: str
    solver_kind: str
    reference_upper_cost_eur: object
    selected_upper_cost_eur: float
    allowed_upper_cost_eur: float
    first_correction_l1: float
    first_supply_certified: bool
    all_horizon_supply_certified: bool
    initial_vertices: dict
    solver_calls: int
    power_rounding_bound: float
    residuals: dict
    solver_ms: float


def normalized_first(frame,system):
    r=frame.iloc[0]
    return np.array([2*r.chp_electric_mw/system['chp']['electric_capacity_mw']-1.,
        2*r.heat_pump_heat_mw_th/system['heat_pump']['heat_capacity_mw_th']-1.,
        r.battery_charge_mw/system['battery']['charge_power_mw']-r.battery_discharge_mw/system['battery']['discharge_power_mw'],
        r.thermal_charge_mw_th/system['thermal_storage']['charge_power_mw_th']-r.thermal_discharge_mw_th/system['thermal_storage']['discharge_power_mw_th']])


def add_distance(problem,proposal):
    if proposal is None:return {}
    if hasattr(problem,'distance_indices'):raise ValueError('attach proposal objective only once')
    p=np.asarray(proposal,float)
    if p.shape!=(4,) or not np.isfinite(p).all() or (np.abs(p)>1+1e-6).any():raise ValueError('four bounded proposal channels required')
    r=problem.indices[0];s=problem.system
    expressions=[({r['chp_electric_mw']:2/s['chp']['electric_capacity_mw']},-1.),
        ({r['heat_pump_heat_mw_th']:2/s['heat_pump']['heat_capacity_mw_th']},-1.),
        ({r['battery_charge_mw']:1/s['battery']['charge_power_mw'],r['battery_discharge_mw']:-1/s['battery']['discharge_power_mw']},0.),
        ({r['thermal_charge_mw_th']:1/s['thermal_storage']['charge_power_mw_th'],r['thermal_discharge_mw_th']:-1/s['thermal_storage']['discharge_power_mw_th']},0.)]
    ids=[]
    for target,(expression,offset) in zip(p,expressions):
        i=problem.assembly.variable(0.);ids.append(i)
        problem.assembly.add(expression|{i:-1.},up=float(target-offset))
        problem.assembly.add({j:-v for j,v in expression.items()}|{i:-1.},up=float(offset-target))
    problem.distance_indices=ids;problem.proposal=p
    return {i:1. for i in ids}


def commands_from_solution(problem,result):
    f=pd.DataFrame([{n:float(result.x[i]) for n,i in r.items()} for r in problem.indices],index=problem.nominal.index)
    for n,ids in problem.directions.items():f[n+'_charge_mode']=[float(np.rint(result.x[i])) for i in ids]
    return f


def canonical_certificate(problem,commands,*,budget=None,hard=True,fixed=None):
    """Reconstruct every row from physical controls, with minimal recourse cost."""
    if not commands.index.equals(problem.nominal.index):raise PlanAuditFailure('cached/selected horizon timestamps differ')
    a=problem.assembly;x=np.zeros(len(a.lo));f=commands.copy();s=problem.system;e=problem.envelope;n=problem.nominal;h=len(n)
    for c in ['chp_electric_mw','heat_pump_heat_mw_th','battery_charge_mw','battery_discharge_mw','thermal_charge_mw_th','thermal_discharge_mw_th']:
        if not np.isfinite(f[c]).all() or (f[c]<-1e-7).any():raise PlanAuditFailure('invalid physical control')
        f[c]=f[c].clip(lower=0.)
    for name,charge,discharge in [('battery','battery_charge_mw','battery_discharge_mw'),('thermal_storage','thermal_charge_mw_th','thermal_discharge_mw_th')]:
        modes=f[name+'_charge_mode'].to_numpy(float)
        if not np.isin(modes,[0.,1.]).all():raise PlanAuditFailure('nonbinary storage direction')
        for t in range(h):
            forbidden=discharge if modes[t] else charge
            if f.iloc[t][forbidden]>1e-7:raise PlanAuditFailure('direction and exchange disagree')
            f.iat[t,f.columns.get_loc(forbidden)]=0.
            x[problem.directions[name][t]]=modes[t]
    noise=e.exogenous_relative_noise_bound;demand_hi=n[['electric_load_mw','heat_load_mw_th']].to_numpy()*(1+e.load_error_upper)*(1+noise)
    demand_lo=n[['electric_load_mw','heat_load_mw_th']].to_numpy()*(1-noise)
    ren_lo=n[['pv_available_mw','wind_available_mw']].sum(axis=1).to_numpy()*(1-e.renewable_error_lower)*(1-noise)
    cop_lo=np.maximum(1.,n.cop_ashp_radiator.clip(lower=1.).to_numpy()*(1-e.cop_error_lower));rhi=s['chp']['heat_to_power_ratio'];rlo=rhi*(1-e.chp_parameter_error_lower)
    for t,row in enumerate(f.itertuples()):
        net=demand_hi[t,0]-ren_lo[t]+3*problem.guard+row.heat_pump_heat_mw_th/cop_lo[t]+row.battery_charge_mw-row.battery_discharge_mw-row.chp_electric_mw
        f.loc[f.index[t],'grid_import_upper_mw']=min(max(net,0.),s['grid']['import_capacity_mw'])
        f.loc[f.index[t],'electric_unserved_upper_mw']=max(net-s['grid']['import_capacity_mw'],0.)
        f.loc[f.index[t],'heat_unserved_upper_mw_th']=max(demand_hi[t,1]+(rhi+2)*problem.guard-rlo*row.chp_electric_mw-row.heat_pump_heat_mw_th-row.thermal_discharge_mw_th+row.thermal_charge_mw_th,0.)
        f.loc[f.index[t],'heat_dump_upper_mw_th']=max(rhi*row.chp_electric_mw+row.heat_pump_heat_mw_th+row.thermal_discharge_mw_th-row.thermal_charge_mw_th-demand_lo[t,1]+(rhi+2)*problem.guard,0.)
    for t,row in enumerate(problem.indices):
        for name,i in row.items():x[i]=float(f.iloc[t][name])
    values=inventory_values(s,problem.cost)
    for name,charge,discharge,loss,value in [
        ('battery','battery_charge_mw','battery_discharge_mw','hourly_self_discharge',values.battery_eur_per_mwh),
        ('thermal_storage','thermal_charge_mw_th','thermal_discharge_mw_th','hourly_heat_loss',values.heat_eur_per_mwh_th)]:
        spec=s[name];vs=problem.vertices[name];rho=1-spec[loss]
        ec=max(.5,spec['charge_efficiency']*(1-e.storage_efficiency_error_lower));ed=max(.5,spec['discharge_efficiency']*(1-e.storage_efficiency_error_lower));rounding=problem.guard/ed+1e-10
        low=vs[:,1].copy();high=low.copy()
        for t in range(h):
            c=float(f.iloc[t][charge]);d=float(f.iloc[t][discharge])
            q=value*((1-rho)*high.max()-ec*c+d/ed+rounding)
            x[problem.inventory_indices[name][t]]=q
            low=rho*low+ec*c-d/ed-rounding;high=rho*high+spec['charge_efficiency']*c-d/spec['discharge_efficiency']+rounding
            for v,(loi,hii) in enumerate(path[t] for path in problem.state_indices[name]):x[loi]=low[v];x[hii]=high[v]
            f.loc[f.index[t],name+'_energy_lower']=float(low.min());f.loc[f.index[t],name+'_energy_upper']=float(high.max())
    if hasattr(problem,'distance_indices'):
        delta=np.abs(normalized_first(f,s)-problem.proposal)
        for i,d in zip(problem.distance_indices,delta):x[i]=d
    extra=[] if budget is None else [(problem.objective,-np.inf,float(budget)-problem.constant,'cost')]
    residuals=a.residuals(x,extra,fixed,problem.hard if hard else None)
    if not residuals['valid']:raise PlanAuditFailure('canonical physical/budget rows rejected: '+str(residuals))
    f['stage_upper_cost_eur']=[sum(v*x[i] for i,v in o.items())+problem.stage_constants[t] for t,o in enumerate(problem.stage_objectives)]
    f['row_audit_valid']=1.
    return f,residuals


def package_plan(problem,frame,residuals,status,kind,reference,budget,calls,ms):
    safe=(frame.electric_unserved_upper_mw<=1e-6)&(frame.heat_unserved_upper_mw_th<=1e-6)
    distance=0. if not hasattr(problem,'proposal') else float(np.abs(normalized_first(frame,problem.system)-problem.proposal).sum())
    return AuditedPlan(frame,status,kind,reference,float(frame.stage_upper_cost_eur.sum()),float(budget),distance,
        bool(safe.iloc[0]),bool(safe.all()),problem.vertices,calls,problem.guard,residuals,ms)


def economic_reference(problem,time_limit_s=60.):
    a=problem.assembly;result=a.solve(problem.objective,upper_overrides=problem.hard,time_limit_s=time_limit_s);calls=1;ms=result.elapsed_ms
    hard=bool(result.success)
    if not hard:
        if result.status!=2:raise PlanningFailure('initial/reference optimization unavailable: '+result.message)
        slack={row[n]:1/problem.system['data_scaling'][carrier][scale] for row in problem.indices
            for n,carrier,scale in [('electric_unserved_upper_mw','electricity','target_peak_mw'),('heat_unserved_upper_mw_th','heat','target_peak_mw_th')]}
        restored=a.solve(slack,time_limit_s=time_limit_s);calls+=1;ms+=restored.elapsed_ms
        if not restored.success:
            if restored.status==2:raise CrediblePhysicalInfeasibility('even supply restoration cannot satisfy physical state/ramp set')
            raise PlanningFailure('restoration solve unavailable: '+restored.message)
        result=a.solve(problem.objective,[(slack,-np.inf,float(restored.fun)+1e-8)],time_limit_s=time_limit_s);calls+=1;ms+=result.elapsed_ms
        if not result.success:raise PlanningFailure('restored economic solve unavailable: '+result.message)
    commands=commands_from_solution(problem,result)
    frame,residuals=canonical_certificate(problem,commands,hard=hard)
    cost=float(frame.stage_upper_cost_eur.sum())
    return package_plan(problem,frame,residuals,'hard_feasible_plan' if hard else 'emergency_plan_with_shortfall',
        'MILP',cost,cost,calls,ms)


def full_mip_correction(problem,proposal,reference,budget,time_limit_s=60.):
    objective=add_distance(problem,proposal);extra=[(problem.objective,-np.inf,budget-problem.constant,'cost')]
    result=problem.assembly.solve(objective,extra,upper_overrides=problem.hard,time_limit_s=time_limit_s)
    if not result.success:raise PlanningFailure('full correction unavailable: '+result.message)
    frame,residuals=canonical_certificate(problem,commands_from_solution(problem,result),budget=budget,hard=True)
    return package_plan(problem,frame,residuals,'hard_feasible_plan','MILP',
        None if reference is None else reference.reference_upper_cost_eur,budget,
        (0 if reference is None else reference.solver_calls)+1,(0. if reference is None else reference.solver_ms)+result.elapsed_ms)


def cached_sector_correction(problem,proposal,cached_frame,budget,*,time_limit_s=10.,force_failure=None):
    objective=add_distance(problem,proposal);fixed={}
    for slot,name in [(2,'battery'),(3,'thermal_storage')]:
        for t,i in enumerate(problem.directions[name]):fixed[i]=float(proposal[slot]>=0.) if t==0 else float(cached_frame.iloc[t][name+'_charge_mode'])
    extra=[(problem.objective,-np.inf,budget-problem.constant,'cost')]
    result=None;reason=force_failure
    if force_failure is None:
        result=problem.assembly.solve(objective,extra,upper_overrides=problem.hard,fixed=fixed,continuous=True,time_limit_s=time_limit_s)
        if result.success:
            try:
                frame,residuals=canonical_certificate(problem,commands_from_solution(problem,result),budget=budget,hard=True,fixed=fixed)
                return package_plan(problem,frame,residuals,'sector_lp_corrected','LP',None,budget,1,result.elapsed_ms)
            except PlanAuditFailure:reason='canonical_rejected'
        else:reason='infeasible' if result.status==2 else 'solver_unavailable'
    # Recompute all state, supply, budget and ramp rows at the CURRENT posterior.
    # The old cached numerical states are never blindly reused as a certificate.
    frame,residuals=canonical_certificate(problem,cached_frame,budget=budget,hard=True)
    return package_plan(problem,frame,residuals,'verified_cached_fallback_'+str(reason),'cached',None,budget,
        0 if result is None else 1,0. if result is None else result.elapsed_ms)

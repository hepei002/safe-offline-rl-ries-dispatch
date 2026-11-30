"""V2 model builder: V1 physical inequalities, audited solver and exposed layout.

The V1 source remains immutable. This is an explicit versioned refactor;
new results require their own protocols, not relabelled V1 numbers.
"""
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.optimization.audited_assembly import AuditedAssembly
from src.safety.storage_realizability import capacity_energy_vertices
from src.safety.robust_backup import RobustEnvelope
from src.optimization.deterministic_dispatch import make_import_price
from src.experiments.terminal_accounting import inventory_values
from src.safety.storage_belief import condition_on_meter,canonical_vertices
from src.optimization.credible_storage_dispatch import CONTROLS,CrediblePhysicalInfeasibility


@dataclass
class BuiltProblem:
    assembly: object
    indices: list
    objective: dict
    stage_objectives: list
    stage_constants: object
    vertices: dict
    directions: dict
    inventory_indices: dict
    state_indices: dict
    nominal: object
    system: dict
    cost: dict
    envelope: object
    guard: float
    previous: tuple

    @property
    def constant(self):return float(np.sum(self.stage_constants))

    @property
    def hard(self):return {r[n]:0. for r in self.indices for n in ["electric_unserved_upper_mw","heat_unserved_upper_mw_th"]}

def build_credible_problem(nominal,system,cost,*,reported_battery_mwh,reported_heat_mwh_th,
        envelope=None,capacity_lower_factor=.8,previous_chp_electric_mw=None,
        previous_heat_pump_heat_mw_th=None,proposal=None,relative_cost_budget=.05,
        initial_state_vertices=None,absolute_upper_budget_eur=None,power_rounding_bound=1e-5,time_limit_s=60.):
    e=envelope if envelope is not None else RobustEnvelope()
    h=len(nominal)
    if not 1<=h<=24 or str(nominal.index.tz)!='UTC' or (h>1 and not (np.diff(nominal.index.asi8)==3_600_000_000_000).all()):
        raise ValueError('one to 24 consecutive UTC hours required')
    if not 0<capacity_lower_factor<=1 or not np.isfinite(relative_cost_budget) or relative_cost_budget<0:
        raise ValueError('invalid capacity/budget bounds')
    if not np.isfinite(power_rounding_bound) or power_rounding_bound<0:raise ValueError('finite nonnegative power rounding bound required')
    if absolute_upper_budget_eur is not None and not np.isfinite(absolute_upper_budget_eur):raise ValueError('finite absolute budget required')
    if system.get('system',{}).get('timestep_hours',1)!=1:raise ValueError('this implementation uses hourly energy/power conversion')
    for name,value in e.__dict__.items():
        if not np.isfinite(value) or not 0<=value<1:raise ValueError('finite relative uncertainty bounds below one required: '+name)
    p=np.asarray(proposal,float) if proposal is not None else None
    if p is not None and (p.shape!=(4,) or not np.isfinite(p).all() or (np.abs(p)>1+1e-6).any()):raise ValueError('four bounded proposal channels required')
    required=['electric_load_mw','heat_load_mw_th','pv_available_mw','wind_available_mw','cop_ashp_radiator']
    raw=nominal[required].to_numpy(float)
    if not np.isfinite(raw).all() or (raw<0).any():raise ValueError('invalid nominal covariates')
    prices=(nominal.electricity_import_price_eur_per_mwh.to_numpy(float) if 'electricity_import_price_eur_per_mwh' in nominal
        else make_import_price(nominal.index,cost))
    c=cost['costs'];chp=system['chp'];hp=system['heat_pump']
    if not np.isfinite(prices).all() or (prices<0).any():raise ValueError('upper-cost certificate assumes nonnegative import prices')
    pe=system['reliability']['electricity_shedding_penalty_eur_per_mwh'];ph=system['reliability']['heat_shedding_penalty_eur_per_mwh_th']
    if pe<max(prices) or min(pe,ph)<=0 or c['electricity_export_eur_per_mwh']<0:raise ValueError('penalty/export assumptions violated')
    fees=[c['natural_gas_eur_per_mwh_lhv'],c['renewable_curtailment_penalty_eur_per_mwh'],
          c.get('battery_throughput_eur_per_mwh',.1),c.get('thermal_throughput_eur_per_mwh_th',.1),c.get('heat_dump_penalty_eur_per_mwh_th',1.)]
    if not np.isfinite(fees).all() or min(fees)<0:raise ValueError('nonnegative cost coefficients required')
    noise=e.exogenous_relative_noise_bound
    demand_hi=nominal[['electric_load_mw','heat_load_mw_th']].to_numpy(float)*(1+e.load_error_upper)*(1+noise)
    demand_lo=nominal[['electric_load_mw','heat_load_mw_th']].to_numpy(float)*(1-noise)
    ren=nominal[['pv_available_mw','wind_available_mw']].sum(axis=1).to_numpy(float)
    ren_lo=ren*(1-e.renewable_error_lower)*(1-noise);ren_hi=ren*(1+noise)
    cop_hi=nominal.cop_ashp_radiator.clip(lower=1.).to_numpy(float)
    cop_lo=np.maximum(1.,cop_hi*(1-e.cop_error_lower))
    ratio_hi=float(chp['heat_to_power_ratio']);ratio_lo=ratio_hi*(1-e.chp_parameter_error_lower)
    eta_gas_lo=chp['electric_efficiency_lhv']*(1-e.chp_parameter_error_lower)
    if min(ratio_lo,eta_gas_lo)<=0:raise ValueError('invalid CHP lower conversion')
    # CHP ratio, heat nameplate and efficiency scale by the same factor in
    # the declared plant family. Heat-nameplate/ratio therefore stays constant.
    chp_limit=min(chp['electric_capacity_mw'],chp['heat_capacity_mw_th']/ratio_hi)
    a=AuditedAssembly();indices=[];objective={};slacks=[];stage_objectives=[]
    guard=power_rounding_bound;electric_guard=3*guard;heat_guard=(ratio_hi+2)*guard
    for t in range(h):
        limits=[(chp['minimum_electric_output_mw']+guard,chp_limit-guard),
            (hp['minimum_heat_output_mw_th']+guard,hp['heat_capacity_mw_th']-guard),
            (0.,system['battery']['charge_power_mw']),(0.,system['battery']['discharge_power_mw']),
            (0.,system['thermal_storage']['charge_power_mw_th']),(0.,system['thermal_storage']['discharge_power_mw_th']),
            (0.,system['grid']['import_capacity_mw']),(0.,np.inf),(0.,np.inf),(0.,np.inf)]
        row={name:a.variable(lo,up) for name,(lo,up) in zip(CONTROLS,limits)};indices.append(row)
        pc,hp_,bc,bd,hc,hd,buy,dump,ze,zh=[row[n] for n in CONTROLS]
        objective.update({pc:c['natural_gas_eur_per_mwh_lhv']/eta_gas_lo,buy:prices[t],dump:fees[-1],ze:pe,zh:ph})
        for i,fee in [(bc,fees[2]),(bd,fees[2]),(hc,fees[3]),(hd,fees[3])]:objective[i]=fee
        stage_objectives.append({i:objective[i] for i in row.values() if i in objective})
        slacks += [ze,zh]
        # Grid/renewable dispatch is automatic recourse in the plant decoder.
        # Worst net demand is coverable; excess renewables may be curtailed.
        a.add({buy:1.,ze:1.,pc:1.,bd:1.,bc:-1.,hp_:-1/cop_lo[t]},lo=demand_hi[t,0]-ren_lo[t]+electric_guard)
        a.add({pc:ratio_lo,hp_:1.,hd:1.,hc:-1.,zh:1.},lo=demand_hi[t,1]+heat_guard)
        # Noncurtailable generation must fit low load + max export even at
        # highest COP; a shedding-only check would miss this surplus failure.
        a.add({pc:1.,bd:1.,bc:-1.,hp_:-1/cop_hi[t]},up=demand_lo[t,0]+system['grid']['export_capacity_mw']-electric_guard)
        a.add({dump:1.,pc:-ratio_hi,hp_:-1.,hd:-1.,hc:1.},lo=-demand_lo[t,1]+heat_guard)
    vertices={};directions={};inventory_indices={};state_indices={};values=inventory_values(system,cost)
    for name,capacity,reported,charge,discharge,loss,pcap,dcap,value in [
        ('battery','energy_capacity_mwh',reported_battery_mwh,'battery_charge_mw','battery_discharge_mw','hourly_self_discharge','charge_power_mw','discharge_power_mw',values.battery_eur_per_mwh),
        ('thermal_storage','energy_capacity_mwh_th',reported_heat_mwh_th,'thermal_charge_mw_th','thermal_discharge_mw_th','hourly_heat_loss','charge_power_mw_th','discharge_power_mw_th',values.heat_eur_per_mwh_th)]:
        s=system[name];cap=s[capacity]
        vs=capacity_energy_vertices(cap*capacity_lower_factor,cap,s['soc_min'],s['soc_max'],reported,
            e.soc_measurement_relative_error_bound,s['soc_min']*cap,s['soc_max']*cap);vertices[name]=vs
        if initial_state_vertices is not None:
            vs=canonical_vertices(initial_state_vertices[name])
            if ((vs[:,0]<cap*capacity_lower_factor-1e-8)|(vs[:,0]>cap+1e-8)).any():raise ValueError('posterior capacity outside prior')
            conditioned=condition_on_meter(vs,reported,e.soc_measurement_relative_error_bound,
                s['soc_min']*cap,s['soc_max']*cap,soc_min=s['soc_min'],soc_max=s['soc_max'])
            # A supplied posterior must already be conditioned; no silent use
            # of inconsistent points in the subsequent robust optimization.
            if len(conditioned)!=len(vs) or not all(any(np.allclose(v,w,atol=1e-8,rtol=0) for w in conditioned) for v in vs):
                raise ValueError('posterior not consistent with current meter/SOC')
            vertices[name]=vs
        eta_c_lo=max(.5,s['charge_efficiency']*(1-e.storage_efficiency_error_lower));eta_c_hi=s['charge_efficiency']
        eta_d_lo=max(.5,s['discharge_efficiency']*(1-e.storage_efficiency_error_lower));eta_d_hi=s['discharge_efficiency']
        rho=1-s[loss]
        energy_rounding=guard/eta_d_lo+1e-10
        if not 0<eta_c_lo<=eta_c_hi<=1 or not 0<eta_d_lo<=eta_d_hi<=1 or not 0<rho<=1:
            raise ValueError('invalid storage conversion envelope')
        directions[name]=[];state_indices[name]=[]
        for t in range(h):
            binary=a.variable(0.,1.,1);directions[name].append(binary);ci=indices[t][charge];di=indices[t][discharge]
            a.add({ci:1.,binary:-s[pcap]},up=0.);a.add({di:1.,binary:s[dcap]},up=s[dcap])
        inventory_costs=[a.variable(-cap*value,cap*value) for _ in range(h)]
        inventory_indices[name]=inventory_costs
        for t,q in enumerate(inventory_costs):objective[q]=1.;stage_objectives[t][q]=1.
        for physical_cap,initial in vs:
            low_previous=high_previous=None;paths=[];state_indices[name].append(paths)
            for t in range(h):
                low=a.variable(s['soc_min']*physical_cap,s['soc_max']*physical_cap)
                high=a.variable(s['soc_min']*physical_cap,s['soc_max']*physical_cap)
                paths.append((low,high))
                ci,di=indices[t][charge],indices[t][discharge]
                low_eq={low:1.,ci:-eta_c_lo,di:1/eta_d_lo};high_eq={high:1.,ci:-eta_c_hi,di:1/eta_d_hi}
                if t:low_eq[low_previous]=-rho;high_eq[high_previous]=-rho
                rhs=rho*initial if t==0 else 0.
                a.add(low_eq,rhs-energy_rounding,rhs-energy_rounding)
                a.add(high_eq,rhs+energy_rounding,rhs+energy_rounding);a.add({low:1.,high:-1.},up=0.)
                # Stagewise inventory-decline bound is decomposable for a
                # causal remaining-cost ledger. Future loss uses the upper
                # pre-step energy, current exchange the adverse efficiencies.
                qrow={inventory_costs[t]:1.,ci:value*eta_c_lo,di:-value/eta_d_lo}
                if t:qrow[high_previous]=-value*(1-rho);qrhs=value*energy_rounding
                else:qrhs=value*((1-rho)*initial+energy_rounding)
                a.add(qrow,lo=qrhs)
                low_previous,high_previous=low,high
    for control,device,previous,suffix in [
        ('chp_electric_mw',chp,previous_chp_electric_mw,'mw_per_hour'),
        ('heat_pump_heat_mw_th',hp,previous_heat_pump_heat_mw_th,'mw_th_per_hour')]:
        for t in range(h):
            coeff={indices[t][control]:1.}
            if t:coeff[indices[t-1][control]]=-1.;center=0.
            elif previous is not None:
                if not np.isfinite(previous):raise ValueError('finite previous measured output required')
                center=float(previous)
            else:continue
            margin=guard if t==0 else 2*guard
            a.add(coeff,center-device['ramp_down_'+suffix]+margin,center+device['ramp_up_'+suffix]-margin)
    stage_constants=fees[1]*ren_hi+guard*(fees[0]/eta_gas_lo+fees[2]+fees[3])
    return BuiltProblem(a,indices,objective,stage_objectives,stage_constants,vertices,directions,inventory_indices,state_indices,nominal,system,cost,e,power_rounding_bound,(previous_chp_electric_mw,previous_heat_pump_heat_mw_th))


"""Hourly aggregate dispatch with explicit storage/grid direction binaries.

Unlike positive cycling penalties, these constraints remain valid when storage
efficiencies change. This is an engineering comparator, not a novel algorithm,
unit-commitment model, hydraulic model or AC optimal-power-flow certificate.
The older LP remains intact so archived experiments keep their exact source.
"""
import numpy as np
import pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from scipy.sparse import coo_matrix
from src.optimization.deterministic_dispatch import VARIABLES,VAR,DispatchResult,make_import_price


def solve_physical_dispatch(day_frame,system,cost_config,*,
        initial_battery_soc_mwh=None,initial_thermal_soc_mwh_th=None,
        enforce_terminal_soc=True,terminal_inventory_values=None,
        previous_chp_electric_mw=None,previous_heat_pump_heat_mw_th=None,
        time_limit_s=60.):
    h=len(day_frame);width=len(VARIABLES);continuous=h*width;n=continuous+3*h
    if h<1:raise ValueError('nonempty hourly horizon required')
    if not isinstance(day_frame.index,pd.DatetimeIndex) or (h>1 and
            not (np.diff(day_frame.index.asi8)==3_600_000_000_000).all()):
        raise ValueError('dispatch requires a consecutive hourly DatetimeIndex')
    values=np.asarray((0.,0.) if terminal_inventory_values is None else terminal_inventory_values,dtype=float)
    if values.shape!=(2,) or not np.isfinite(values).all() or (values<0).any():
        raise ValueError('two finite nonnegative inventory values required')
    def ix(t,name):return t*width+VAR[name]
    def mode(t,store):return continuous+3*t+store
    c=np.zeros(n);lo=np.zeros(n);up=np.full(n,np.inf);integrality=np.zeros(n,int)
    integrality[continuous:]=1;up[continuous:]=1
    costs=cost_config['costs'];chp=system['chp'];hp=system['heat_pump']
    ratio=float(chp['heat_to_power_ratio'])
    if ratio<=0 or chp['electric_efficiency_lhv']<=0:raise ValueError('invalid CHP conversion')
    chp_max=min(float(chp['electric_capacity_mw']),float(chp.get('heat_capacity_mw_th',np.inf))/ratio)
    prices=(day_frame.electricity_import_price_eur_per_mwh.to_numpy(dtype=float)
        if 'electricity_import_price_eur_per_mwh' in day_frame else make_import_price(day_frame.index,cost_config))
    for t in range(h):
        row=day_frame.iloc[t]
        for name,low,high in [
            ('grid_import_mw',0,system['grid']['import_capacity_mw']),
            ('grid_export_mw',0,system['grid']['export_capacity_mw']),
            ('chp_electric_mw',chp['minimum_electric_output_mw'],chp_max),
            ('heat_pump_heat_mw_th',hp['minimum_heat_output_mw_th'],hp['heat_capacity_mw_th']),
            ('pv_curtailment_mw',0,row.pv_available_mw),('wind_curtailment_mw',0,row.wind_available_mw)]:
            lo[ix(t,name)]=low;up[ix(t,name)]=high
        c[ix(t,'grid_import_mw')]=prices[t];c[ix(t,'grid_export_mw')]=-costs['electricity_export_eur_per_mwh']
        c[ix(t,'chp_electric_mw')]=costs['natural_gas_eur_per_mwh_lhv']/chp['electric_efficiency_lhv']
        for name in ['pv_curtailment_mw','wind_curtailment_mw']:
            c[ix(t,name)]=costs['renewable_curtailment_penalty_eur_per_mwh']
        c[ix(t,'heat_dump_mw_th')]=costs.get('heat_dump_penalty_eur_per_mwh_th',1.)
        c[ix(t,'electric_shedding_mw')]=system['reliability']['electricity_shedding_penalty_eur_per_mwh']
        c[ix(t,'heat_shedding_mw_th')]=system['reliability']['heat_shedding_penalty_eur_per_mwh_th']
    rows=[];lower=[];upper=[]
    def add(coefficients,low=-np.inf,high=np.inf):
        rows.append(coefficients);lower.append(low);upper.append(high)
    def equality(coefficients,value):add(coefficients,value,value)
    for t in range(h):
        row=day_frame.iloc[t];cop=max(float(row.cop_ashp_radiator),1.)
        equality({ix(t,'grid_import_mw'):1,ix(t,'grid_export_mw'):-1,ix(t,'chp_electric_mw'):1,
            ix(t,'heat_pump_heat_mw_th'):-1/cop,ix(t,'battery_charge_mw'):-1,
            ix(t,'battery_discharge_mw'):1,ix(t,'electric_shedding_mw'):1,
            ix(t,'pv_curtailment_mw'):-1,ix(t,'wind_curtailment_mw'):-1},
            float(row.electric_load_mw-row.pv_available_mw-row.wind_available_mw))
        equality({ix(t,'chp_electric_mw'):ratio,ix(t,'heat_pump_heat_mw_th'):1,
            ix(t,'thermal_charge_mw_th'):-1,ix(t,'thermal_discharge_mw_th'):1,
            ix(t,'heat_shedding_mw_th'):1,ix(t,'heat_dump_mw_th'):-1},float(row.heat_load_mw_th))
        gi=float(system['grid']['import_capacity_mw']);ge=float(system['grid']['export_capacity_mw'])
        add({ix(t,'grid_import_mw'):1,mode(t,2):-gi},high=0)
        add({ix(t,'grid_export_mw'):1,mode(t,2):ge},high=ge)
    initials=[]
    storage_specs=[('battery','energy_capacity_mwh','charge_power_mw','discharge_power_mw',
        'battery_charge_mw','battery_discharge_mw','battery_soc_mwh','hourly_self_discharge',
        'battery_throughput_eur_per_mwh',initial_battery_soc_mwh),
        ('thermal_storage','energy_capacity_mwh_th','charge_power_mw_th','discharge_power_mw_th',
        'thermal_charge_mw_th','thermal_discharge_mw_th','thermal_soc_mwh_th','hourly_heat_loss',
        'thermal_throughput_eur_per_mwh_th',initial_thermal_soc_mwh_th)]
    for j,(name,capacity,pc,pd_,charge,discharge,state,loss,throughput,initial) in enumerate(storage_specs):
        s=system[name];energy=float(s[capacity]);retention=1-float(s[loss])
        eta_c=float(s['charge_efficiency']);eta_d=float(s['discharge_efficiency'])
        if not (0<eta_c<=1 and 0<eta_d<=1 and 0<retention<=1):raise ValueError('invalid storage conversion')
        initial=float(s['soc_initial'])*energy if initial is None else float(initial);initials.append(initial)
        charge_max=float(s[pc]);discharge_max=float(s[pd_])
        for t in range(h):
            up[ix(t,charge)]=charge_max;up[ix(t,discharge)]=discharge_max
            lo[ix(t,state)]=float(s['soc_min'])*energy;up[ix(t,state)]=float(s['soc_max'])*energy
            c[ix(t,charge)]=costs.get(throughput,.1);c[ix(t,discharge)]=costs.get(throughput,.1)
            add({ix(t,charge):1,mode(t,j):-charge_max},high=0)
            add({ix(t,discharge):1,mode(t,j):discharge_max},high=discharge_max)
            equation={ix(t,state):1,ix(t,charge):-eta_c,ix(t,discharge):1/eta_d}
            if t>0:equation[ix(t-1,state)]=-retention
            equality(equation,retention*initial if t==0 else 0.)
        if enforce_terminal_soc:equality({ix(h-1,state):1},initial)
        c[ix(h-1,state)]-=values[j]
    for name,device,previous in [('chp_electric_mw',chp,previous_chp_electric_mw),
            ('heat_pump_heat_mw_th',hp,previous_heat_pump_heat_mw_th)]:
        suffix='mw_per_hour' if name=='chp_electric_mw' else 'mw_th_per_hour'
        ramp_up=float(device['ramp_up_'+suffix]);ramp_down=float(device['ramp_down_'+suffix])
        for t in range(h):
            if t==0:
                if previous is not None:add({ix(0,name):1},float(previous)-ramp_down,float(previous)+ramp_up)
            else:add({ix(t,name):1,ix(t-1,name):-1},-ramp_down,ramp_up)
    ri=[];ci=[];av=[]
    for i,row in enumerate(rows):
        for j,v in row.items():ri.append(i);ci.append(j);av.append(v)
    matrix=coo_matrix((av,(ri,ci)),shape=(len(rows),n)).tocsc()
    result=milp(c,integrality=integrality,bounds=Bounds(lo,up),
        constraints=LinearConstraint(matrix,np.asarray(lower),np.asarray(upper)),
        options=dict(time_limit=float(time_limit_s),mip_rel_gap=1e-8))
    if not result.success:raise RuntimeError(f'physical dispatch MILP did not reach optimum: {result.message}')
    dispatch=pd.DataFrame(result.x[:continuous].reshape(h,width),columns=VARIABLES,index=day_frame.index)
    required=['electric_load_mw','heat_load_mw_th','pv_available_mw','wind_available_mw','cop_ashp_radiator','temperature_c']
    dispatch=pd.concat([day_frame[required],dispatch],axis=1)
    dispatch['chp_heat_mw_th']=dispatch.chp_electric_mw*ratio
    dispatch['heat_pump_electric_mw']=dispatch.heat_pump_heat_mw_th/dispatch.cop_ashp_radiator.clip(lower=1)
    dispatch['pv_used_mw']=dispatch.pv_available_mw-dispatch.pv_curtailment_mw
    dispatch['wind_used_mw']=dispatch.wind_available_mw-dispatch.wind_curtailment_mw
    dispatch['electricity_import_price_eur_per_mwh']=prices
    dispatch['objective_eur']=float(result.fun+np.dot(values,initials))
    return DispatchResult('optimal',float(result.fun+np.dot(values,initials)),dispatch)

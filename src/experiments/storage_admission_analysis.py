"""Paired conservative-reference contrasts; not realized cost or sizing advice."""
import numpy as np
import pandas as pd


def paired_cost_contrasts(frame):
    keys=['case','scenario','start_utc','battery_factor','thermal_factor','meter_bound']
    if frame.duplicated(keys).any():raise ValueError('duplicate sensitivity condition')
    result=frame.copy()
    valid=result.plan_available & result.hard_admitted & ~result.solver_failure & ~result.restoration_infeasible_reported
    result['valid_cost_pair_member']=valid
    result.loc[~valid,'reference_upper_cost_eur']=np.nan
    capacity_key=['case','scenario','start_utc','meter_bound']
    capacity=result.loc[result.battery_factor.eq(1.) & result.thermal_factor.eq(1.),capacity_key+['reference_upper_cost_eur']]
    capacity=capacity.rename(columns={'reference_upper_cost_eur':'same_meter_base_size_cost_eur'})
    result=result.merge(capacity,on=capacity_key,how='left',validate='many_to_one')
    meter_key=['case','scenario','start_utc','battery_factor','thermal_factor']
    meter=result.loc[result.meter_bound.eq(0.),meter_key+['reference_upper_cost_eur']]
    meter=meter.rename(columns={'reference_upper_cost_eur':'same_size_zero_meter_cost_eur'})
    result=result.merge(meter,on=meter_key,how='left',validate='many_to_one')
    for name,denominator in [('size_change_percent','same_meter_base_size_cost_eur'),
                             ('meter_change_percent','same_size_zero_meter_cost_eur')]:
        d=result[denominator]
        result[name]=100*(result.reference_upper_cost_eur-d)/d.abs().where(d.abs()>1e-9)
    return result


def descriptive_summary(frame):
    rows=[]
    for case,f in frame.groupby('case'):
        size=f.loc[f.meter_bound.eq(.09),'size_change_percent'].dropna()
        r=dict(case=case,problems=len(f),hard_admitted=int(f.hard_admitted.sum()),
               solver_failures=int(f.solver_failure.sum()),
               restoration_infeasible_reported=int(f.restoration_infeasible_reported.sum()),
               size_contrasts=len(size),size_change_min_percent=None if size.empty else float(size.min()),
               size_change_max_percent=None if size.empty else float(size.max()))
        for bound in [.09,.18]:
            d=f.loc[f.meter_bound.eq(bound),'meter_change_percent'].dropna();tag=f'meter{round(bound*100):02d}'
            for suffix,q in [('min',0.),('q25',.25),('median',.5),('q75',.75),('max',1.)]:
                r[tag+'_'+suffix+'_percent']=None if d.empty else float(d.quantile(q))
        rows.append(r)
    return rows

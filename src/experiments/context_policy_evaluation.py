"""Matched nominal development rollout under the explicit 182-channel contract."""
import numpy as np
import pandas as pd
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.offline_rl.causal_context import dispatch_context
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement


def evaluate_context_policy(policy,starts,frame,system,cost,seed):
    summaries=[];traces=[];values=inventory_values(system,cost);c=cost['costs']
    for start in starts:
        start=pd.Timestamp(start);day=frame.loc[start:start+pd.Timedelta(hours=23)].copy()
        if len(day)!=24 or set(day.index.year)!={2018}:raise ValueError('2018 development dates only')
        env=IntegratedEnergyEnv(day,system,cost,episode_hours=24);obs,_=env.reset(seed=seed)
        initial=(env.battery_soc_mwh,env.thermal_soc_mwh_th);previous=None;rows=[]
        for step in range(24):
            past=None if previous is None else [previous['chp_electric_mw'],previous['heat_pump_heat_mw_th']]
            x=dispatch_context(obs,day.iloc[step:],system,cost,step=step,previous_outputs=past)
            action=policy.predict(x);obs,reward,_,_,info=env.step(action);d=info['dispatch']
            ramp=False
            if previous is not None:
                for col,name,suffix in [('chp_electric_mw','chp','mw_per_hour'),('heat_pump_heat_mw_th','heat_pump','mw_th_per_hour')]:
                    delta=d[col]-previous[col]
                    ramp|=delta>system[name]['ramp_up_'+suffix]+1e-6 or -delta>system[name]['ramp_down_'+suffix]+1e-6
            soc=False;command_gap=0.
            for slot,name,capacity,state,pc,pd_,charge,discharge in [
                (2,'battery','energy_capacity_mwh','battery_soc_mwh','charge_power_mw','discharge_power_mw','battery_charge_mw','battery_discharge_mw'),
                (3,'thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th','charge_power_mw_th','discharge_power_mw_th','thermal_charge_mw_th','thermal_discharge_mw_th')]:
                s=system[name];energy=d[state]
                soc|=energy<s['soc_min']*s[capacity]-1e-6 or energy>s['soc_max']*s[capacity]+1e-6
                requested=max(float(action[slot]),0.)*s[pc]-max(-float(action[slot]),0.)*s[pd_]
                command_gap=max(command_gap,abs(requested-d[charge]+d[discharge]))
            supply=d['electric_shedding_mw']>1e-6 or d['heat_shedding_mw_th']>1e-6
            balance=abs(d['electric_balance_residual_mw'])>1e-6 or abs(d['heat_balance_residual_mw_th'])>1e-6
            reg=(c.get('battery_throughput_eur_per_mwh',.1)*(d['battery_charge_mw']+d['battery_discharge_mw'])
                +c.get('thermal_throughput_eur_per_mwh_th',.1)*(d['thermal_charge_mw_th']+d['thermal_discharge_mw_th'])
                +c.get('heat_dump_penalty_eur_per_mwh_th',1.)*d['heat_dump_mw_th'])
            rows.append(dict(seed=seed,start_utc=start.isoformat(),step=step,raw_cost_eur=-float(reward),
                regularizer_eur=reg,supply_unsafe=float(supply),joint_unsafe=float(supply or ramp or soc or balance),
                legacy_supply_unsafe=float(info['hard_safety_cost']>1e-6),ramp_violation=float(ramp),soc_violation=float(soc),
                balance_violation=float(balance),storage_command_changed=float(command_gap>1e-6),storage_command_gap_max=command_gap,
                electric_unserved_mwh=d['electric_shedding_mw'],heat_unserved_mwh_th=d['heat_shedding_mw_th'],
                battery_soc_mwh=d['battery_soc_mwh'],thermal_soc_mwh_th=d['thermal_soc_mwh_th'],
                chp_electric_mw=d['chp_electric_mw'],heat_pump_heat_mw_th=d['heat_pump_heat_mw_th']))
            previous=d
        f=pd.DataFrame(rows);settlement=endpoint_settlement(*initial,env.battery_soc_mwh,env.thermal_soc_mwh_th,values)
        summaries.append(dict(seed=seed,start_utc=start.isoformat(),raw_episode_cost_eur=f.raw_cost_eur.sum(),
            inventory_settlement_eur=settlement,settled_cost_eur=f.raw_cost_eur.sum()+settlement,
            full_settled_cost_eur=f.raw_cost_eur.sum()+f.regularizer_eur.sum()+settlement,
            supply_unsafe_rate=f.supply_unsafe.mean(),joint_unsafe_rate=f.joint_unsafe.mean(),
            legacy_supply_unsafe_rate=f.legacy_supply_unsafe.mean(),ramp_violation_hours=f.ramp_violation.sum(),
            soc_violation_hours=f.soc_violation.sum(),balance_violation_hours=f.balance_violation.sum(),
            storage_command_changed_rate=f.storage_command_changed.mean(),
            electric_unserved_mwh=f.electric_unserved_mwh.sum(),heat_unserved_mwh_th=f.heat_unserved_mwh_th.sum(),
            final_battery_mwh=env.battery_soc_mwh,final_heat_mwh_th=env.thermal_soc_mwh_th))
        traces.append(f)
    return pd.DataFrame(summaries),pd.concat(traces,ignore_index=True)

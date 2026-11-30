"""Privileged post-hoc conservation/cost replay; never a controller input."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.analyze_bdg2_physical_development import KEYS,validate_case_grid
from src.experiments.model_mismatch import MismatchSpec,make_deployment_model
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol
from src.optimization.deterministic_dispatch import make_import_price


def reconstruct(truth,system,cost,trace):
    f=trace.sort_values('step').copy()
    if len(f)!=24 or list(f.step)!=list(range(24)) or len(truth)!=24:raise ValueError('24-hour ordered replay required')
    flows={};capacity_violation=np.zeros(24,dtype=bool)
    for name,cap,state,loss,power_suffix in [
        ('battery','energy_capacity_mwh','battery_soc_mwh','hourly_self_discharge','mw'),
        ('thermal_storage','energy_capacity_mwh_th','thermal_soc_mwh_th','hourly_heat_loss','mw_th')]:
        p=system[name];energy=f[state].to_numpy(float)
        previous=np.r_[p['soc_initial']*p[cap],energy[:-1]]
        delta=energy-(1-p[loss])*previous
        charge=np.maximum(delta,0.)/p['charge_efficiency'];discharge=np.maximum(-delta,0.)*p['discharge_efficiency']
        flows[name]=(charge,discharge)
        capacity_violation|=(charge>p['charge_power_'+power_suffix]+1e-6)|(discharge>p['discharge_power_'+power_suffix]+1e-6)
        capacity_violation|=(energy<p['soc_min']*p[cap]-1e-6)|(energy>p['soc_max']*p[cap]+1e-6)
    chp=f.chp_electric_mw.to_numpy(float);hp=f.heat_pump_heat_mw_th.to_numpy(float)
    bc,bd=flows['battery'];hc,hd=flows['thermal_storage'];t=truth
    net=t.electric_load_mw.to_numpy()+hp/t.cop_ashp_radiator.clip(lower=1.).to_numpy()+bc-chp-bd-t.pv_available_mw.to_numpy()-t.wind_available_mw.to_numpy()
    grid_import=np.minimum(np.maximum(net,0.),system['grid']['import_capacity_mw'])
    export=np.minimum(np.maximum(-net,0.),system['grid']['export_capacity_mw'])
    curtailment=np.minimum(np.maximum(-net-export,0.),t.pv_available_mw.to_numpy()+t.wind_available_mw.to_numpy())
    electric_unserved=np.maximum(net-grid_import,0.)
    # This is excess noncurtailable production left after export/renewable
    # curtailment. A zero shedding score does not detect this imbalance.
    electric_excess=np.maximum(-net-export-curtailment,0.)
    heat_net=t.heat_load_mw_th.to_numpy()-chp*system['chp']['heat_to_power_ratio']-hp-hd+hc
    heat_unserved=np.maximum(heat_net,0.);heat_dump=np.maximum(-heat_net,0.)
    reconstructed_cost=(grid_import*make_import_price(t.index,cost)-export*cost['costs']['electricity_export_eur_per_mwh']
        +chp*cost['costs']['natural_gas_eur_per_mwh_lhv']/system['chp']['electric_efficiency_lhv']
        +curtailment*cost['costs']['renewable_curtailment_penalty_eur_per_mwh']
        +electric_unserved*system['reliability']['electricity_shedding_penalty_eur_per_mwh']
        +heat_unserved*system['reliability']['heat_shedding_penalty_eur_per_mwh_th'])
    electric_gap=float(np.max(np.abs(electric_unserved-f.electric_unserved_mwh)))
    heat_gap=float(np.max(np.abs(heat_unserved-f.heat_unserved_mwh_th)))
    cost_gap=float(np.max(np.abs(reconstructed_cost-f.raw_cost_eur)))
    if max(electric_gap,heat_gap)>1e-6 or cost_gap>1e-2:raise ValueError('independent physical/cost reconstruction differs')
    chp_max=min(system['chp']['electric_capacity_mw'],system['chp']['heat_capacity_mw_th']/system['chp']['heat_to_power_ratio'])
    capacity_violation|=(chp<system['chp']['minimum_electric_output_mw']-1e-6)|(chp>chp_max+1e-6)
    capacity_violation|=(hp<system['heat_pump']['minimum_heat_output_mw_th']-1e-6)|(hp>system['heat_pump']['heat_capacity_mw_th']+1e-6)
    carrier_event=(electric_unserved>1e-6)|(heat_unserved>1e-6)
    joint=carrier_event|(electric_excess>1e-6)|capacity_violation|f.ramp_violation.astype(bool).to_numpy()
    return dict(electric_replay_max_error_mwh=electric_gap,heat_replay_max_error_mwh_th=heat_gap,
        hourly_cost_replay_max_error_eur=cost_gap,electric_excess_max_mw=float(electric_excess.max()),
        electric_excess_hours=int((electric_excess>1e-6).sum()),capacity_violation_hours=int(capacity_violation.sum()),
        carrier_specific_supply_unsafe_rate=float(carrier_event.mean()),audited_joint_unsafe_rate=float(joint.mean()))


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    root=ROOT/('results/epsr_rebuild/bdg2_physical_development_v1'+('_smoke' if a.smoke else ''))
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for section in ['source_sha256','input_sha256']:
        for n,v in protocol[section].items():
            if hashlib.sha256((ROOT/n).read_bytes()).hexdigest()!=v:raise ValueError('frozen dependency changed')
    raw=(root/'episodes.csv').read_bytes();episodes=pd.read_csv(root/'episodes.csv');validate_case_grid(episodes,protocol,not a.partial)
    if not a.partial:
        complete=json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
        if hashlib.sha256((root/'protocol.json').read_bytes()).hexdigest()!=complete['protocol_sha256']:raise ValueError('protocol hash differs')
        for n,v in complete['outputs_sha256'].items():
            if hashlib.sha256((root/n).read_bytes()).hexdigest()!=v:raise ValueError('frozen output differs')
    data=ROOT/protocol['configuration']['output_dir'];system=yaml.safe_load((data/'system.yaml').read_text(encoding='utf-8'))
    cost=yaml.safe_load((ROOT/protocol['configuration']['cost_reference']).read_text(encoding='utf-8'))
    frames={c:pd.read_parquet(data/f'{c}_development_2016.parquet') for c in protocol['clocks']}
    shift=load_shift_protocol();specs={x['name']:MismatchSpec(**x) for x in protocol['mismatch_specs']};rows=[]
    for (clock,seed,scenario,start),committed in episodes.groupby(KEYS[:4]):
        stamp=pd.Timestamp(start);day=frames[clock].loc[stamp:stamp+pd.Timedelta(hours=23)]
        nominal,_=apply_shift_protocol(day,scenario_by_name(shift,scenario))
        trace=pd.read_parquet(root/'hourly'/f'{clock}_seed{seed:02d}_{scenario}_{stamp:%Y%m%d}.parquet')
        for mismatch,g in trace.groupby('mismatch'):
            truth,actual=make_deployment_model(nominal,system,specs[mismatch],seed=seed)
            for mode,f in g.groupby('mode'):
                rows.append(dict(clock=clock,seed=seed,scenario=scenario,start_utc=start,mismatch=mismatch,mode=mode,
                    **reconstruct(truth,actual,cost,f)))
    results=pd.DataFrame(rows)
    if set(results[KEYS].itertuples(index=False,name=None))!=set(episodes[KEYS].itertuples(index=False,name=None)):
        raise ValueError('reconstructed trace keys differ from committed summary')
    out=ROOT/'analysis'/protocol['name']/(f'balances_partial_{len(episodes):04d}' if a.partial else ('balances_smoke' if a.smoke else 'balances_complete'))
    out.mkdir(parents=True,exist_ok=True);results.to_csv(out/'physical_reconstruction.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(status='PROVISIONAL partial calendar' if a.partial else protocol['scope'],
        episodes=len(results),hours=len(results)*24,episode_snapshot_sha256=hashlib.sha256(raw).hexdigest(),
        analysis_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        maxima={c:float(results[c].max()) for c in results if c.endswith(('_max_mw','_max_error_mwh','_max_error_mwh_th','_max_error_eur'))},
        limits='Privileged post-hoc reconstruction, never supplied to controllers. Not a recursive/AC/hydraulic guarantee.'),indent=2),encoding='utf-8')
    print('PHYSICAL RECONSTRUCTION PASSED',len(results),'episodes')
    print(results[['electric_excess_hours','capacity_violation_hours']].sum().to_string())


if __name__=='__main__':main()

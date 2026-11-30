"""Freeze modeled equipment from training-year source readings, not outcomes."""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def training_peaks(original,year=2016):
    if year!=2016:raise ValueError('calibration year is frozen at 2016')
    f=original.loc[original.index.year==year]
    peaks=[]
    for prefix in ['electric_kwh__','heat_kwh__']:
        values=f[[c for c in f if c.startswith(prefix)]].to_numpy(float)
        if values.shape[1]!=3:raise ValueError('three buildings required')
        valid=np.isfinite(values).all(axis=1)&(values>=0).all(axis=1)
        if not valid.any():raise ValueError('no complete training aggregate')
        peaks.append(float(values[valid].sum(axis=1).max()/1000.))
    if min(peaks)<=0:raise ValueError('nonpositive calibration peak')
    return tuple(peaks)


def modeled_system(template,peaks,sizing):
    system=deepcopy(template);e,h=peaks;s=sizing
    system['system'].update(id='bdg2_robin_modeled_cluster',name='Robin measured-demand, modeled-equipment cluster',
        country='GB',timezone='UTC',description='Conditional UTC clock views; measured energy demand, counterfactual modeled devices. Not an installed park.')
    system['data_scaling']=dict(electricity=dict(target_peak_mw=e),heat=dict(target_peak_mw_th=h),
        description='Observation normalization only; 2016 original-source peaks; NO rescaling of meter demands.')
    system['grid'].update(import_capacity_mw=e*s['grid_import_times_electric_peak'],export_capacity_mw=e*s['grid_export_times_electric_peak'])
    heat_capacity=h*s['chp_heat_times_heat_peak'];ratio=s['chp_heat_to_power_ratio']
    system['chp'].update(electric_capacity_mw=heat_capacity/ratio,heat_capacity_mw_th=heat_capacity,
        heat_to_power_ratio=ratio,electric_efficiency_lhv=s['chp_electric_efficiency_lhv'],
        thermal_efficiency_lhv=s['chp_electric_efficiency_lhv']*ratio,
        total_efficiency_lhv=s['chp_electric_efficiency_lhv']*(1+ratio),
        ramp_up_mw_per_hour=heat_capacity/ratio*.5,ramp_down_mw_per_hour=heat_capacity/ratio*.5)
    hp=h*s['heat_pump_heat_times_heat_peak']
    system['heat_pump'].update(heat_capacity_mw_th=hp,ramp_up_mw_th_per_hour=hp,ramp_down_mw_th_per_hour=hp,
        observed_cop_range=[s['fixed_cop'],s['fixed_cop']],cop_source_column='cop_ashp_radiator')
    for name,capacity,power,peak,power_fraction,hours in [
        ('battery','energy_capacity_mwh','power_mw',e,s['battery_power_times_electric_peak'],s['battery_energy_hours_at_electric_peak']),
        ('thermal_storage','energy_capacity_mwh_th','power_mw_th',h,s['thermal_power_times_heat_peak'],s['thermal_energy_hours_at_heat_peak'])]:
        t=system[name];t[capacity]=peak*hours
        t['charge_'+power]=t['discharge_'+power]=peak*power_fraction
        kind='battery' if name=='battery' else 'thermal'
        t['charge_efficiency']=t['discharge_efficiency']=s[kind+'_charge_discharge_efficiency']
        for key in ['soc_min','soc_max','soc_initial']:t[key]=s[key]
        t['soc_terminal']=s['soc_initial']
    system['battery']['round_trip_efficiency']=s['battery_charge_discharge_efficiency']**2
    system['battery']['hourly_self_discharge']=s['battery_hourly_self_discharge']
    system['thermal_storage']['hourly_heat_loss']=s['thermal_hourly_heat_loss']
    for name,key in [('photovoltaic','pv_capacity_mw'),('wind','wind_capacity_mw')]:
        system['renewables'][name].update(capacity_mw=s[key],availability_source='no corresponding measurements; zero modeled installation')
    system.pop('distribution_shift_levels',None)
    system['references']=dict(demand='https://doi.org/10.1038/s41597-020-00712-x',
        equipment='Explicit engineering assumptions in configs/bdg2_case_development.yaml; not measured installed-device parameters')
    return system


def development_calendar(common):
    f=common[(common.year_utc==2016)&common.eligible_under_both].copy()
    f['date']=pd.to_datetime(f.start_utc,utc=True)
    starts=[]
    for month in range(1,13):
        for low,high in [(1,10),(11,20),(21,31)]:
            choices=f[(f.date.dt.month==month)&f.date.dt.day.between(low,high)]
            if choices.empty:raise ValueError('no common complete development date in month/bin')
            starts.append(choices.date.min().isoformat())
    return starts


def main():
    cp=ROOT/'configs/bdg2_case_development.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    data=ROOT/cfg['clock_data'];auditpath=ROOT/cfg['clock_audit'];audit=json.loads(auditpath.read_text(encoding='utf-8'))
    for name,value in audit['output_sha256'].items():
        if hashlib.sha256((data/name).read_bytes()).hexdigest()!=value:raise ValueError('clock input changed')
    original=pd.read_parquet(data/'selected_source_readings.parquet')
    peaks=training_peaks(original)
    system=modeled_system(yaml.safe_load((ROOT/'configs/system.yaml').read_text(encoding='utf-8')),peaks,cfg['modeled_equipment'])
    starts=development_calendar(pd.read_csv(data/'common_daily_input_eligibility.csv'))
    out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    sp=out/'system.yaml';sp.write_text(yaml.safe_dump(system,sort_keys=False,allow_unicode=True),encoding='utf-8')
    pd.DataFrame(dict(start_utc=starts,role='2016 development only')).to_csv(out/'development_calendar.csv',index=False)
    for interpretation in audit['configuration']['views']:
        f=pd.read_parquet(data/f'{interpretation}.parquet')
        # Store ONLY the 2016 case used by the development runner; no 2017
        # controls, rewards, peaks or performance are computed here.
        f=f[f.index.year==2016]
        f=f[['electric_load_mw','heat_load_mw_th','airTemperature','input_complete']].rename(columns={'airTemperature':'temperature_c'})
        f['cop_ashp_radiator']=cfg['modeled_equipment']['fixed_cop'];f['pv_available_mw']=0.;f['wind_available_mw']=0.
        f.to_parquet(out/f'{interpretation}_development_2016.parquet')
    outputs=[x for x in out.iterdir() if x.is_file() and x.name!='preparation.json']
    (out/'preparation.json').write_text(json.dumps(dict(configuration=cfg,starts=starts,
        source_local_training_peaks=dict(electric_mw=peaks[0],heat_mw_th=peaks[1]),clock_audit_sha256=hashlib.sha256(auditpath.read_bytes()).hexdigest(),
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['scripts/prepare_bdg2_case.py','configs/bdg2_case_development.yaml','configs/system.yaml']},
        outputs_sha256={x.name:hashlib.sha256(x.read_bytes()).hexdigest() for x in outputs},
        claims='Independent measured-demand development inputs with modeled equipment; no dispatch or novel-controller result yet.'),indent=2),encoding='utf-8')
    print('2016 source peaks',peaks,'development days',len(starts))


if __name__=='__main__':main()

"""Shared nominal-forecast/past-output observation contract for a NEW baseline.

No hidden plant data or current executed action/outcome enter the context.
This addresses an observation-design deficiency, not a proven cause of all
previous learning failures or a novel representation-learning method.
"""
import numpy as np
import pandas as pd
from src.envs.integrated_energy_env import OBSERVATION_NAMES
from src.optimization.deterministic_dispatch import make_import_price

FORECAST_COLUMNS=['electric_load_mw','heat_load_mw_th','pv_available_mw',
                  'wind_available_mw','cop_ashp_radiator','electricity_import_price_eur_per_mwh']
CONTEXT_NAMES=(OBSERVATION_NAMES+['previous_chp_electric_norm','previous_heat_pump_heat_norm',
    'previous_output_valid','remaining_episode_fraction']+
    [f'nominal_h{h:02d}_{name}' for h in range(24) for name in FORECAST_COLUMNS+['valid']])


def dispatch_context(observation,nominal_remaining,system,cost,*,step,previous_outputs):
    if not isinstance(step,(int,np.integer)) or not 0<=step<24:raise ValueError('integer episode step 0..23 required')
    base=np.asarray(observation,dtype=np.float32)
    if base.shape!=(10,) or not np.isfinite(base).all():raise ValueError('finite ten-channel base observation required')
    f=nominal_remaining
    if len(f)!=24-step or not isinstance(f.index,pd.DatetimeIndex) or str(f.index.tz)!='UTC':
        raise ValueError('exact remaining same-episode UTC nominal forecast required')
    if len(f)>1 and not (np.diff(f.index.asi8)==3_600_000_000_000).all():raise ValueError('consecutive hourly forecast required')
    if step==0:
        if previous_outputs is not None:raise ValueError('initial previous output is undefined, not silently carried from another episode')
        past=np.array([0.,0.,0.,1.],dtype=np.float32)
    else:
        prev=np.asarray(previous_outputs,dtype=float)
        if prev.shape!=(2,) or not np.isfinite(prev).all():raise ValueError('measured preceding CHP/HP outputs required')
        past=np.array([prev[0]/system['chp']['electric_capacity_mw'],prev[1]/system['heat_pump']['heat_capacity_mw_th'],
                       1.,(24-step)/24.],dtype=np.float32)
    future=f[FORECAST_COLUMNS[:-1]].to_numpy(float)
    price=(f.electricity_import_price_eur_per_mwh.to_numpy(float) if FORECAST_COLUMNS[-1] in f
           else make_import_price(f.index,cost))
    raw=np.column_stack([future,price])
    if not np.isfinite(raw).all() or (future<0).any():raise ValueError('invalid permitted nominal covariates')
    scales=np.asarray([system['data_scaling']['electricity']['target_peak_mw'],system['data_scaling']['heat']['target_peak_mw_th'],
        max(system['renewables']['photovoltaic']['capacity_mw'],1e-9),max(system['renewables']['wind']['capacity_mw'],1e-9),5.,200.])
    if (scales<=0).any():raise ValueError('positive nominal normalization scales required')
    block=np.zeros((24,7),dtype=np.float32);block[:len(f),:6]=raw/scales;block[:len(f),6]=1.
    result=np.concatenate([base,past,block.ravel()]).astype(np.float32)
    if len(result)!=len(CONTEXT_NAMES):raise AssertionError('context order/width differs')
    return result


def logged_episode_context(rows,nominal_episode,system,cost):
    if len(rows)!=24 or list(rows.step)!=list(range(24)):raise ValueError('ordered full 24-hour logged episode required')
    times=pd.DatetimeIndex(pd.to_datetime(rows.utc_timestamp,utc=True))
    if not times.equals(nominal_episode.index):raise ValueError('logged/nominal episode timestamps differ')
    base=rows[['obs_'+n for n in OBSERVATION_NAMES]].to_numpy(np.float32)
    executed=rows[['chp_electric_mw','heat_pump_heat_mw_th']].to_numpy(float)
    # Current executed outputs are NEVER used at their own decision time.
    return np.stack([dispatch_context(base[t],nominal_episode.iloc[t:],system,cost,step=t,
        previous_outputs=None if t==0 else executed[t-1]) for t in range(24)])

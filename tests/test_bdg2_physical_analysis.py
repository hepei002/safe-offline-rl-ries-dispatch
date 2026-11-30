import unittest
import numpy as np
import pandas as pd
from scripts.audit_bdg2_physical_balances import reconstruct
from scripts.analyze_bdg2_physical_development import validate_case_grid
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


def direct_trace(frame,system,cost,action):
    env=IntegratedEnergyEnv(frame,system,cost,episode_hours=24);env.reset(seed=0);rows=[]
    for step in range(24):
        _,reward,_,_,info=env.step(action);d=info['dispatch']
        rows.append(dict(step=step,raw_cost_eur=-reward,electric_unserved_mwh=d['electric_shedding_mw'],
            heat_unserved_mwh_th=d['heat_shedding_mw_th'],battery_soc_mwh=d['battery_soc_mwh'],
            thermal_soc_mwh_th=d['thermal_soc_mwh_th'],chp_electric_mw=d['chp_electric_mw'],
            heat_pump_heat_mw_th=d['heat_pump_heat_mw_th'],ramp_violation=0.))
    return pd.DataFrame(rows)


class BDG2PhysicalAnalysisTests(unittest.TestCase):
    def test_conservation_and_cost_reconstruction_with_storage_flows(self):
        f=synthetic_frame(24);s=tiny_system_config();c=cost_config()
        trace=direct_trace(f,s,c,np.array([0.,.2,-.3,.4],dtype=np.float32))
        r=reconstruct(f,s,c,trace)
        self.assertLess(r['hourly_cost_replay_max_error_eur'],1e-5)
        self.assertLess(r['heat_replay_max_error_mwh_th'],1e-8)
        self.assertEqual(r['electric_excess_hours'],0)
        trace.loc[0,'heat_unserved_mwh_th']+=.1
        with self.assertRaises(ValueError):reconstruct(f,s,c,trace)

    def test_zero_shedding_does_not_hide_noncurtailable_surplus(self):
        f=synthetic_frame(24);f['electric_load_mw']=.1;f[['pv_available_mw','wind_available_mw']]=0.
        s=tiny_system_config();s['grid']['export_capacity_mw']=0.;c=cost_config()
        trace=direct_trace(f,s,c,np.array([1.,-1.,0.,0.],dtype=np.float32))
        self.assertEqual(trace.electric_unserved_mwh.sum()+trace.heat_unserved_mwh_th.sum(),0.)
        r=reconstruct(f,s,c,trace)
        self.assertEqual(r['electric_excess_hours'],24)
        self.assertAlmostEqual(r['electric_excess_max_mw'],1.9)
        self.assertEqual(r['audited_joint_unsafe_rate'],1.)

    def test_partial_grid_requires_whole_blocks(self):
        protocol=dict(clocks=['fixed','civil'],seeds=[0],scenarios=['id'],starts=['2016-01-01'],
            mismatch_specs=[dict(name='matched')],configuration=dict(modes=['a','b']))
        f=pd.DataFrame([dict(clock='fixed',seed=0,scenario='id',start_utc='2016-01-01',mismatch='matched',mode=m) for m in ['a','b']])
        validate_case_grid(f,protocol,False)
        with self.assertRaises(ValueError):validate_case_grid(f,protocol,True)
        with self.assertRaises(ValueError):validate_case_grid(f.iloc[:1],protocol,False)


if __name__=='__main__':unittest.main()

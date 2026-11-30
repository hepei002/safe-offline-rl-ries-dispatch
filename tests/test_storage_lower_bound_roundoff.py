import unittest
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from tests.test_integrated_energy_env import tiny_system_config,cost_config,synthetic_frame


class StorageLowerBoundRoundoffTests(unittest.TestCase):
    def test_tiny_thermal_roundoff_must_not_cancel_a_real_discharge(self):
        system=tiny_system_config();system['thermal_storage']['charge_efficiency']=.855
        system['thermal_storage']['discharge_efficiency']=.855
        system['thermal_storage']['hourly_heat_loss']=.002
        frame=synthetic_frame(1);frame['heat_load_mw_th']=.5
        env=IntegratedEnergyEnv(frame,system,cost_config(),episode_hours=1);env.reset(seed=0)
        env.thermal_soc_mwh_th=.908
        _,_,_,_,info=env.step(np.array([-1,-1,0,-1],np.float32))
        self.assertAlmostEqual(info['dispatch']['thermal_discharge_mw_th'],.51828732,places=7)
        self.assertLessEqual(info['hard_safety_cost'],1e-6)
        self.assertAlmostEqual(env.thermal_soc_mwh_th,.3,places=12)

    def test_tiny_battery_roundoff_must_not_cancel_a_real_discharge(self):
        system=tiny_system_config();system['battery']['charge_efficiency']=.855
        system['battery']['discharge_efficiency']=.855
        system['battery']['hourly_self_discharge']=.0005
        frame=synthetic_frame(1);frame['electric_load_mw']=6.2
        frame['pv_available_mw']=0.;frame['wind_available_mw']=0.
        frame['heat_load_mw_th']=0.
        env=IntegratedEnergyEnv(frame,system,cost_config(),episode_hours=1);env.reset(seed=0)
        env.battery_soc_mwh=.9
        _,_,_,_,info=env.step(np.array([-1,-1,-1,0],np.float32))
        self.assertAlmostEqual(info['dispatch']['battery_discharge_mw'],.59811525,places=7)
        self.assertLessEqual(info['hard_safety_cost'],1e-6)
        self.assertAlmostEqual(env.battery_soc_mwh,.2,places=12)

    def test_real_standing_loss_below_lower_bound_still_requires_maintenance(self):
        system=tiny_system_config();system['thermal_storage']['hourly_heat_loss']=.01
        env=IntegratedEnergyEnv(synthetic_frame(1),system,cost_config(),episode_hours=1);env.reset(seed=0)
        env.thermal_soc_mwh_th=.3
        _,_,_,_,info=env.step(np.array([1,1,0,-1],np.float32))
        self.assertEqual(info['dispatch']['thermal_discharge_mw_th'],0.)
        self.assertAlmostEqual(info['dispatch']['thermal_charge_mw_th'],.003/.95,places=10)
        self.assertAlmostEqual(env.thermal_soc_mwh_th,.3,places=12)

if __name__=='__main__':unittest.main()

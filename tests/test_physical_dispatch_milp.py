from copy import deepcopy
import unittest
import numpy as np
from src.optimization.physical_dispatch_milp import solve_physical_dispatch
from src.optimization.deterministic_dispatch import solve_dispatch_day
from src.envs.integrated_energy_env import IntegratedEnergyEnv,encode_dispatch_action
from src.policies.common import policy_cost
from tests.test_integrated_energy_env import tiny_system_config,cost_config,synthetic_frame


class PhysicalDispatchMilpTests(unittest.TestCase):
    def test_matches_lp_when_optimum_already_has_no_direction_conflict(self):
        frame=synthetic_frame();system=tiny_system_config();cost=cost_config()
        lp=solve_dispatch_day(frame,system,cost)
        mip=solve_physical_dispatch(frame,system,cost)
        self.assertAlmostEqual(lp.objective_eur,mip.objective_eur,places=4)
        for c,d in [('battery_charge_mw','battery_discharge_mw'),('thermal_charge_mw_th','thermal_discharge_mw_th'),
                    ('grid_import_mw','grid_export_mw')]:
            self.assertLess(np.minimum(mip.frame[c],mip.frame[d]).max(),1e-7)

    def test_low_efficiency_cycling_counterexample_and_physical_replay(self):
        frame=synthetic_frame(4);frame['electric_load_mw']=2.;frame['heat_load_mw_th']=.1
        frame['pv_available_mw']=0.;frame['wind_available_mw']=0.
        system=tiny_system_config();system['chp']['minimum_electric_output_mw']=1.
        system['thermal_storage']['charge_efficiency']=.76
        system['thermal_storage']['discharge_efficiency']=.76
        system['thermal_storage']['soc_initial']=.9
        cost=cost_config()
        lp=solve_dispatch_day(frame,system,cost)
        self.assertGreater(np.minimum(lp.frame.thermal_charge_mw_th,lp.frame.thermal_discharge_mw_th).max(),.01)
        mip=solve_physical_dispatch(frame,system,cost)
        self.assertLess(np.minimum(mip.frame.thermal_charge_mw_th,mip.frame.thermal_discharge_mw_th).max(),1e-7)
        env=IntegratedEnergyEnv(frame,system,cost,episode_hours=4);env.reset(seed=0)
        for _,row in mip.frame.iterrows():
            _,_,_,_,info=env.step(encode_dispatch_action(row,system))
            self.assertLessEqual(info['hard_safety_cost'],1e-6)
            self.assertAlmostEqual(info['dispatch']['thermal_soc_mwh_th'],row.thermal_soc_mwh_th,places=5)

    def test_previous_output_ramp_and_endpoint_inventory_are_enforced(self):
        frame=synthetic_frame(2);system=tiny_system_config();cost=cost_config()
        system['chp']['ramp_up_mw_per_hour']=.1
        mip=solve_physical_dispatch(frame,system,cost,previous_chp_electric_mw=0.,
            terminal_inventory_values=(100,40))
        self.assertLessEqual(mip.frame.chp_electric_mw.iloc[0],.1+1e-7)
        self.assertAlmostEqual(mip.frame.battery_soc_mwh.iloc[-1],1.,places=6)
        self.assertAlmostEqual(mip.frame.thermal_soc_mwh_th.iloc[-1],1.5,places=6)

    def test_rejects_non_hourly_input_and_bad_inventory_values(self):
        frame=synthetic_frame(3).iloc[[0,2]]
        with self.assertRaises(ValueError):solve_physical_dispatch(frame,tiny_system_config(),cost_config())
        with self.assertRaises(ValueError):solve_physical_dispatch(synthetic_frame(1),tiny_system_config(),cost_config(),
            terminal_inventory_values=(-1,0))

    def test_full_objective_contains_common_inventory_settlement(self):
        system=tiny_system_config();cost=cost_config()
        result=solve_physical_dispatch(synthetic_frame(8),system,cost,enforce_terminal_soc=False,
            terminal_inventory_values=(100,40))
        f=result.frame
        regularizers=.1*(f.battery_charge_mw+f.battery_discharge_mw).sum()
        regularizers+=.1*(f.thermal_charge_mw_th+f.thermal_discharge_mw_th).sum()+f.heat_dump_mw_th.sum()
        settlement=100*(1-f.battery_soc_mwh.iloc[-1])+40*(1.5-f.thermal_soc_mwh_th.iloc[-1])
        self.assertAlmostEqual(result.objective_eur,policy_cost(f,system,cost)+regularizers+settlement,places=5)

    def test_sampled_low_efficiency_models_replay_the_binary_mode_plan(self):
        rng=np.random.default_rng(73)
        for case in range(24):
            system=tiny_system_config();frame=synthetic_frame(8)
            for name,key in [('battery','energy_capacity_mwh'),('thermal_storage','energy_capacity_mwh_th')]:
                system[name][key]*=rng.uniform(.6,1.)
                system[name]['soc_initial']=rng.uniform(.1,.9)
                for efficiency in ['charge_efficiency','discharge_efficiency']:
                    system[name][efficiency]=rng.uniform(.5,.95)
            system['battery']['hourly_self_discharge']=.0005
            system['thermal_storage']['hourly_heat_loss']=.002
            frame['electric_load_mw']=rng.uniform(1,3,8)
            frame['heat_load_mw_th']=rng.uniform(.1,4,8)
            frame['cop_ashp_radiator']=rng.uniform(1,4,8)
            result=solve_physical_dispatch(frame,system,cost_config(),enforce_terminal_soc=False,
                terminal_inventory_values=(100,40))
            env=IntegratedEnergyEnv(frame,system,cost_config(),episode_hours=8);env.reset(seed=0)
            for _,row in result.frame.iterrows():
                _,_,_,_,info=env.step(encode_dispatch_action(row,system))
                self.assertLessEqual(info['hard_safety_cost'],1e-6,msg=f'case={case}')
                self.assertAlmostEqual(env.thermal_soc_mwh_th,row.thermal_soc_mwh_th,delta=2e-6)
                self.assertAlmostEqual(env.battery_soc_mwh,row.battery_soc_mwh,delta=2e-6)

if __name__=='__main__':unittest.main()

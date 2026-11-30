from copy import deepcopy
import unittest
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.safety.physical_backup import PhysicalBackupController,planning_environment,common_inventory_window,zero_envelope
from src.safety.robust_backup import RobustEnvelope
from src.optimization.physical_dispatch_milp import solve_physical_dispatch
from src.envs.integrated_energy_env import encode_dispatch_action
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class PhysicalBackupTests(unittest.TestCase):
    def test_shadow_has_common_window_and_does_not_advance_or_modify_input(self):
        env=IntegratedEnergyEnv(synthetic_frame(8),tiny_system_config(),cost_config(),episode_hours=8)
        env.reset(seed=0);original=deepcopy(env.system_config)
        shadow=planning_environment(env,RobustEnvelope(),.8,6)
        self.assertEqual(len(shadow.frame),6);self.assertEqual(env.current_step,0)
        self.assertEqual(original,env.system_config)
        self.assertAlmostEqual(shadow.system_config['thermal_storage']['soc_max'],.72)
        self.assertLessEqual(shadow.thermal_soc_mwh_th,.72*3)

    def test_empty_common_window_is_not_called_feasible(self):
        with self.assertRaises(ValueError):common_inventory_window(tiny_system_config()['battery'],'energy_capacity_mwh',.05)

    def test_nominal_six_hour_plan_and_previous_ramp_input(self):
        system=tiny_system_config();system['chp']['ramp_up_mw_per_hour']=.1
        env=IntegratedEnergyEnv(synthetic_frame(8),system,cost_config(),episode_hours=8);env.reset(seed=0)
        decision=PhysicalBackupController(horizon_hours=6).action(env,previous_chp_electric_mw=0.)
        self.assertEqual(decision.planned_horizon_hours,6)
        chp=(float(decision.action[0])+1)*.5*2
        self.assertLessEqual(chp,.1+1e-6)
        self.assertLessEqual(decision.conservative_hard_shortfall,1e-6)

    def test_planned_action_is_safe_on_sampled_covered_actual_plants(self):
        rng=np.random.default_rng(49)
        accepted=0
        for case in range(40):
            frame=synthetic_frame(6);system=tiny_system_config()
            known=IntegratedEnergyEnv(frame,system,cost_config(),episode_hours=6);known.reset(seed=0)
            actual_system=deepcopy(system);actual_frame=frame.copy()
            for c in ['electric_load_mw','heat_load_mw_th']:actual_frame[c]*=rng.uniform(.95,1.308)
            for c in ['pv_available_mw','wind_available_mw']:actual_frame[c]*=rng.uniform(.637,1.05)
            actual_frame['cop_ashp_radiator']*=rng.uniform(.8,1.)
            factor=rng.uniform(.9,1.)
            for key in ['electric_efficiency_lhv','heat_to_power_ratio','heat_capacity_mw_th']:
                actual_system['chp'][key]*=factor
            for name,key in [('battery','energy_capacity_mwh'),('thermal_storage','energy_capacity_mwh_th')]:
                actual_system[name][key]*=rng.uniform(.8,1.)
                for eff in ['charge_efficiency','discharge_efficiency']:actual_system[name][eff]*=rng.uniform(.8,1.)
            actual=IntegratedEnergyEnv(actual_frame,actual_system,cost_config(),episode_hours=6);actual.reset(seed=0)
            for attr,name,key in [('battery_soc_mwh','battery','energy_capacity_mwh'),
                    ('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')]:
                energy=actual_system[name][key]*rng.choice([.1,.9,rng.uniform(.1,.9)])
                setattr(actual,attr,energy)
                measured=energy*rng.uniform(.91,1.09)
                setattr(known,attr,np.clip(measured,.1*system[name][key],.9*system[name][key]))
            decision=PhysicalBackupController(horizon_hours=6,envelope=RobustEnvelope(),capacity_lower_factor=.8).action(known)
            if decision.conservative_hard_shortfall<=1e-6:
                accepted+=1
                _,_,_,_,info=actual.step(decision.action)
                self.assertLessEqual(info['hard_safety_cost'],1e-6,msg=f'covered sample {case}')
                for name,key,state,planned in [('battery','energy_capacity_mwh',actual.battery_soc_mwh,decision.planned_first_battery_mwh),
                        ('thermal_storage','energy_capacity_mwh_th',actual.thermal_soc_mwh_th,decision.planned_first_heat_mwh_th)]:
                    true_usable=state-.1*actual_system[name][key]
                    planned_usable=planned-.1*system[name][key]
                    self.assertGreaterEqual(true_usable+1e-6,planned_usable)
        self.assertEqual(accepted,40,'sampling test must not pass vacuously')

    def test_complete_lookahead_plan_preserves_usable_inventory_lower_bound(self):
        rng=np.random.default_rng(11)
        for case in range(20):
            frame=synthetic_frame(6);system=tiny_system_config()
            system['battery']['hourly_self_discharge']=.0005
            system['thermal_storage']['hourly_heat_loss']=.002
            actual_system=deepcopy(system)
            known=IntegratedEnergyEnv(frame,system,cost_config(),episode_hours=6);known.reset(seed=0)
            for name,key in [('battery','energy_capacity_mwh'),('thermal_storage','energy_capacity_mwh_th')]:
                actual_system[name][key]*=rng.uniform(.8,1.)
                for eff in ['charge_efficiency','discharge_efficiency']:actual_system[name][eff]*=rng.uniform(.8,1.)
            actual=IntegratedEnergyEnv(frame,actual_system,cost_config(),episode_hours=6);actual.reset(seed=0)
            for attr,name,key in [('battery_soc_mwh','battery','energy_capacity_mwh'),
                    ('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')]:
                energy=actual_system[name][key]*rng.choice([.1,.9,rng.uniform(.1,.9)])
                setattr(actual,attr,energy)
                setattr(known,attr,np.clip(energy*rng.uniform(.91,1.09),.1*system[name][key],.9*system[name][key]))
            shadow=planning_environment(known,RobustEnvelope(),.8,6)
            plan=solve_physical_dispatch(shadow.frame,shadow.system_config,shadow.cost_config,
                initial_battery_soc_mwh=shadow.battery_soc_mwh,initial_thermal_soc_mwh_th=shadow.thermal_soc_mwh_th,
                enforce_terminal_soc=False,terminal_inventory_values=(100,40))
            for _,row in plan.frame.iterrows():
                _,_,_,_,info=actual.step(encode_dispatch_action(row,shadow.system_config))
                self.assertLessEqual(info['hard_safety_cost'],1e-6,msg=f'case={case}')
                self.assertGreaterEqual(actual.battery_soc_mwh-.1*actual_system['battery']['energy_capacity_mwh']+1e-6,
                    row.battery_soc_mwh-.1*system['battery']['energy_capacity_mwh'])
                self.assertGreaterEqual(actual.thermal_soc_mwh_th-.1*actual_system['thermal_storage']['energy_capacity_mwh_th']+1e-6,
                    row.thermal_soc_mwh_th-.1*system['thermal_storage']['energy_capacity_mwh_th'])

if __name__=='__main__':unittest.main()

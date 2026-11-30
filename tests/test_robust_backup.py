from copy import deepcopy
import unittest
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.safety.robust_backup import RobustEnvelope,FixedRobustBackup,conservative_environment
from src.experiments.model_mismatch import synchronize_nominal_safety_state
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config

class RobustBackupTests(unittest.TestCase):
    def test_adverse_model_does_not_mutate_or_advance_nominal_state(self):
        env=IntegratedEnergyEnv(synthetic_frame(1),tiny_system_config(),cost_config(),episode_hours=1)
        obs,_=env.reset(seed=0);system=deepcopy(env.system_config)
        worst=conservative_environment(env,RobustEnvelope())
        self.assertGreater(worst.frame.heat_load_mw_th.iloc[0],env.frame.heat_load_mw_th.iloc[0])
        self.assertEqual(system,env.system_config)
        np.testing.assert_array_equal(obs,env._observation())
        self.assertEqual(env.current_step,0)

    def test_lower_bounds_need_valid_fractions(self):
        with self.assertRaises(ValueError):RobustEnvelope(cop_error_lower=1.1)

    def test_tiny_case_is_supply_feasible_in_conservative_decoder(self):
        env=IntegratedEnergyEnv(synthetic_frame(1),tiny_system_config(),cost_config(),episode_hours=1)
        env.reset(seed=0);decision=FixedRobustBackup().action(env)
        self.assertLessEqual(decision.conservative_hard_shortfall,1e-6)
        self.assertTrue(np.isfinite(decision.action).all())
        self.assertEqual(env.current_step,0)

    def test_infeasible_supply_is_reported_not_certified(self):
        frame=synthetic_frame(1);frame['heat_load_mw_th']=100.
        env=IntegratedEnergyEnv(frame,tiny_system_config(),cost_config(),episode_hours=1)
        env.reset(seed=0);decision=FixedRobustBackup().action(env)
        self.assertGreater(decision.conservative_hard_shortfall,1e-6)
        self.assertIn('conservative_shortfall',decision.status)

    def test_sampled_interior_plants_have_no_more_shortfall_than_bound_model(self):
        # Regression evidence, not a proof of continuous-box robustness.
        rng=np.random.default_rng(12)
        for i in range(60):
            frame=synthetic_frame(1);frame['electric_load_mw']=rng.uniform(2,10)
            frame['heat_load_mw_th']=rng.uniform(2,10)
            system=tiny_system_config()
            system['battery']['hourly_self_discharge']=.0005
            system['thermal_storage']['hourly_heat_loss']=.002
            actual_frame=frame.copy()
            for c in ['electric_load_mw','heat_load_mw_th']:
                actual_frame[c]*=rng.uniform(1,1.2)*rng.uniform(.91,1.09)
            for c in ['pv_available_mw','wind_available_mw']:
                actual_frame[c]*=rng.uniform(.7,1)*rng.uniform(.91,1.09)
            actual_frame['cop_ashp_radiator']=(frame.cop_ashp_radiator*rng.uniform(.8,1)).clip(lower=1)
            actual_system=deepcopy(system)
            actual_system['chp']['heat_to_power_ratio']*=rng.uniform(.9,1)
            for name,key in [('battery','energy_capacity_mwh'),('thermal_storage','energy_capacity_mwh_th')]:
                actual_system[name][key]*=rng.uniform(.8,1)
                for eff in ['charge_efficiency','discharge_efficiency']:
                    actual_system[name][eff]*=rng.uniform(.8,1)
            nominal=IntegratedEnergyEnv(frame,system,cost_config(),episode_hours=1)
            actual=IntegratedEnergyEnv(actual_frame,actual_system,cost_config(),episode_hours=1)
            nominal.reset(seed=0);actual.reset(seed=0)
            for attr,name,key in [('battery_soc_mwh','battery','energy_capacity_mwh'),
                                   ('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')]:
                energy=actual_system[name][key]*rng.choice([.1,.9,rng.uniform(.1,.9)])
                setattr(actual,attr,energy)
            synchronize_nominal_safety_state(nominal,actual)
            nominal.battery_soc_mwh=np.clip(actual.battery_soc_mwh*rng.uniform(.91,1.09),.2,1.8)
            nominal.thermal_soc_mwh_th=np.clip(actual.thermal_soc_mwh_th*rng.uniform(.91,1.09),.3,2.7)
            worst=conservative_environment(nominal,RobustEnvelope())
            action=rng.uniform(-1,1,4).astype(np.float32)
            a=actual._dispatch_from_action(actual._current_row(),action).iloc[0]
            w=worst._dispatch_from_action(worst._current_row(),action).iloc[0]
            for c in ['electric_shedding_mw','heat_shedding_mw_th']:
                self.assertGreaterEqual(w[c]+1e-6,a[c],msg=f'case {i}: {c}')

if __name__=='__main__':unittest.main()

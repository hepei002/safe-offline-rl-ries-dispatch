from copy import deepcopy
import unittest
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.safety.credible_predictive import CrediblePredictiveController
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class CrediblePredictiveTests(unittest.TestCase):
    def test_full_episode_causal_belief_and_realized_cost_budget(self):
        rng=np.random.default_rng(789)
        for case in range(5):
            f=synthetic_frame(24);s=tiny_system_config();cost=cost_config();a=deepcopy(s);truth=f.copy()
            truth[['electric_load_mw','heat_load_mw_th']]*=rng.uniform(.91,1.308,(24,2))
            truth[['pv_available_mw','wind_available_mw']]*=rng.uniform(.637,1.09,(24,2))
            truth['cop_ashp_radiator']*=rng.uniform(.8,1.,24)
            factor=rng.uniform(.9,1.)
            for key in ['heat_to_power_ratio','heat_capacity_mw_th','electric_efficiency_lhv']:a['chp'][key]*=factor
            for name,cap in [('battery','energy_capacity_mwh'),('thermal_storage','energy_capacity_mwh_th')]:
                a[name][cap]*=rng.uniform(.8,1.)
                for key in ['charge_efficiency','discharge_efficiency']:a[name][key]*=rng.uniform(.8,1.)
            actual=IntegratedEnergyEnv(truth,a,cost,episode_hours=24);actual.reset(seed=case)
            initial=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th)
            known=IntegratedEnergyEnv(f,s,cost,episode_hours=24);known.reset(seed=case)
            controller=CrediblePredictiveController();previous=None;total=0.
            for step in range(24):
                known.current_step=step
                for attr,name,cap in [('battery_soc_mwh','battery','energy_capacity_mwh'),('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')]:
                    reported=getattr(actual,attr)*rng.uniform(.91,1.09)
                    setattr(known,attr,float(np.clip(reported,s[name]['soc_min']*s[name][cap],s[name]['soc_max']*s[name][cap])))
                decision=controller.action(known,proposal=rng.uniform(-1,1,4),
                    previous_chp_electric_mw=None if previous is None else previous['chp_electric_mw'],
                    previous_heat_pump_heat_mw_th=None if previous is None else previous['heat_pump_heat_mw_th'])
                self.assertTrue(decision.ledger_active);self.assertTrue(decision.plan.all_horizon_supply_certified)
                old=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th)
                _,reward,_,_,info=actual.step(decision.action);d=info['dispatch']
                self.assertLessEqual(d['electric_shedding_mw'],1e-6);self.assertLessEqual(d['heat_shedding_mw_th'],1e-6)
                self.assertLessEqual(abs(d['electric_balance_residual_mw']),1e-6)
                reg=.1*(d['battery_charge_mw']+d['battery_discharge_mw']+d['thermal_charge_mw_th']+d['thermal_discharge_mw_th'])+d['heat_dump_mw_th']
                stage=-reward+reg+endpoint_settlement(*old,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,inventory_values(s,cost))
                self.assertLessEqual(stage,decision.plan.frame.iloc[0].stage_upper_cost_eur+1e-3)
                total+=-reward+reg;previous=d
            total+=endpoint_settlement(*initial,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,inventory_values(s,cost))
            self.assertLessEqual(total,controller.spent_upper+1e-3)
            self.assertLessEqual(controller.spent_upper,controller.initial_budget+1e-3)

    def test_contract_rejects_repeated_step_changing_forecast_and_omitted_ramp_state(self):
        f=synthetic_frame(24);s=tiny_system_config();c=cost_config();known=IntegratedEnergyEnv(f,s,c,episode_hours=24);known.reset(seed=0)
        controller=CrediblePredictiveController();controller.action(known)
        with self.assertRaises(ValueError):controller.action(known)
        known.current_step=1
        with self.assertRaises(ValueError):controller.action(known)
        known.frame.loc[known.frame.index[-1],'heat_load_mw_th']+=1.
        with self.assertRaises(ValueError):controller.action(known,previous_chp_electric_mw=1.,previous_heat_pump_heat_mw_th=1.)

    def test_no_full_episode_ledger_claim_for_short_horizon_or_reset_prior(self):
        with self.assertRaises(ValueError):CrediblePredictiveController(horizon_hours=1)
        with self.assertRaises(ValueError):CrediblePredictiveController(persistent_belief=False)


if __name__=='__main__':unittest.main()

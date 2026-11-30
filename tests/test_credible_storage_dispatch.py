from copy import deepcopy
import unittest
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv,encode_dispatch_action
from src.optimization.credible_storage_dispatch import solve_credible_dispatch
from src.safety.physical_backup import zero_envelope
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class CredibleStorageDispatchTests(unittest.TestCase):
    def inputs(self,n=3):return synthetic_frame(n),tiny_system_config(),cost_config()

    def test_nominal_feasible_proposal_can_pass_without_scalar_blending(self):
        f,s,c=self.inputs()
        r=solve_credible_dispatch(f,s,c,reported_battery_mwh=1.,reported_heat_mwh_th=1.5,
            envelope=zero_envelope(),capacity_lower_factor=1.,proposal=np.zeros(4),relative_cost_budget=100.)
        self.assertTrue(r.all_horizon_supply_certified)
        self.assertEqual(r.status,'hard_feasible_plan');self.assertLess(r.first_correction_l1,1e-7)
        np.testing.assert_allclose(encode_dispatch_action(r.frame.iloc[0],s),0.,atol=1e-6)
        self.assertLessEqual(r.selected_upper_cost_eur,r.allowed_upper_cost_eur+1e-5)

    def test_previous_measured_ramp_and_cost_budget_enforced(self):
        f,s,c=self.inputs();s['chp']['ramp_up_mw_per_hour']=.1
        r=solve_credible_dispatch(f,s,c,reported_battery_mwh=1.,reported_heat_mwh_th=1.5,
            envelope=zero_envelope(),capacity_lower_factor=1.,previous_chp_electric_mw=0.,
            previous_heat_pump_heat_mw_th=2.,proposal=np.ones(4),relative_cost_budget=.05)
        self.assertLessEqual(r.frame.iloc[0].chp_electric_mw,.1+1e-6)
        self.assertLessEqual(r.selected_upper_cost_eur,r.allowed_upper_cost_eur+1e-5)
        self.assertTrue(r.first_supply_certified)

    def test_infeasible_supply_is_restored_explicitly_not_certified(self):
        f,s,c=self.inputs();f['heat_load_mw_th']=100.
        r=solve_credible_dispatch(f,s,c,reported_battery_mwh=1.,reported_heat_mwh_th=1.5,
            envelope=zero_envelope(),capacity_lower_factor=1.,proposal=np.zeros(4))
        self.assertEqual(r.status,'emergency_plan_with_shortfall');self.assertFalse(r.first_supply_certified)
        self.assertFalse(r.all_horizon_supply_certified);self.assertGreater(r.frame.heat_unserved_upper_mw_th.sum(),200.)

    def test_covered_plant_openloop_replay_and_upper_cost(self):
        rng=np.random.default_rng(456)
        for case in range(20):
            nominal,s,c=self.inputs();actual=deepcopy(s);truth=nominal.copy()
            truth[['electric_load_mw','heat_load_mw_th']]*=rng.uniform(.91,1.308,(len(truth),2))
            truth[['pv_available_mw','wind_available_mw']]*=rng.uniform(.637,1.09,(len(truth),2))
            truth['cop_ashp_radiator']*=rng.uniform(.8,1.,len(truth))
            chp_factor=rng.uniform(.9,1.)
            for key in ['heat_to_power_ratio','heat_capacity_mw_th','electric_efficiency_lhv']:actual['chp'][key]*=chp_factor
            initial=[];reported=[]
            for name,cap in [('battery','energy_capacity_mwh'),('thermal_storage','energy_capacity_mwh_th')]:
                a=actual[name];n=s[name];a[cap]*=rng.uniform(.8,1.)
                a['charge_efficiency']=rng.uniform(n['charge_efficiency']*.8,n['charge_efficiency'])
                a['discharge_efficiency']=rng.uniform(n['discharge_efficiency']*.8,n['discharge_efficiency'])
                energy=a[cap]*rng.uniform(.2,.8);initial.append(energy)
                reported.append(float(np.clip(energy*rng.uniform(.91,1.09),n['soc_min']*n[cap],n['soc_max']*n[cap])))
            result=solve_credible_dispatch(nominal,s,c,reported_battery_mwh=reported[0],reported_heat_mwh_th=reported[1],
                proposal=rng.uniform(-1,1,4),relative_cost_budget=.05)
            self.assertTrue(result.all_horizon_supply_certified)
            env=IntegratedEnergyEnv(truth,actual,c,episode_hours=len(truth));env.reset(seed=0)
            env.battery_soc_mwh,env.thermal_soc_mwh_th=initial
            operating=regularizer=0.
            for t in range(len(truth)):
                plan=result.frame.iloc[t];action=encode_dispatch_action(plan,s)
                _,reward,_,_,info=env.step(action);d=info['dispatch'];operating-=reward
                self.assertLessEqual(d['electric_shedding_mw'],1e-6);self.assertLessEqual(d['heat_shedding_mw_th'],1e-6)
                self.assertLessEqual(abs(d['electric_balance_residual_mw']),1e-6)
                for col in ['battery_charge_mw','battery_discharge_mw','thermal_charge_mw_th','thermal_discharge_mw_th']:
                    self.assertAlmostEqual(d[col],plan[col],places=5)
                regularizer+=(c['costs'].get('battery_throughput_eur_per_mwh',.1)*(d['battery_charge_mw']+d['battery_discharge_mw'])
                    +c['costs'].get('thermal_throughput_eur_per_mwh_th',.1)*(d['thermal_charge_mw_th']+d['thermal_discharge_mw_th'])
                    +c['costs'].get('heat_dump_penalty_eur_per_mwh_th',1.)*d['heat_dump_mw_th'])
            settlement=endpoint_settlement(*initial,env.battery_soc_mwh,env.thermal_soc_mwh_th,inventory_values(s,c))
            self.assertLessEqual(operating+regularizer+settlement,result.selected_upper_cost_eur+1e-3)

    def test_no_hidden_inputs_negative_prices_or_out_of_range_proposal(self):
        f,s,c=self.inputs();f['electricity_import_price_eur_per_mwh']=-1.
        with self.assertRaises(ValueError):solve_credible_dispatch(f,s,c,reported_battery_mwh=1.,reported_heat_mwh_th=1.5)
        f=f.drop(columns='electricity_import_price_eur_per_mwh')
        with self.assertRaises(ValueError):solve_credible_dispatch(f,s,c,reported_battery_mwh=1.,reported_heat_mwh_th=1.5,proposal=[2,0,0,0])


if __name__=='__main__':unittest.main()

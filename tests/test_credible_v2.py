from copy import deepcopy
import unittest
import numpy as np
from src.optimization.audited_assembly import AuditedAssembly
from src.optimization.credible_problem_v2 import build_credible_problem
from src.optimization.credible_planning_v2 import economic_reference,cached_sector_correction,canonical_certificate,PlanAuditFailure
from src.safety.credible_controller_v2 import CredibleControllerV2
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class CredibleV2Tests(unittest.TestCase):
    def test_solver_checks_every_row_and_never_relaxes_unfixed_modes(self):
        a=AuditedAssembly();x=a.variable(0.,1.);b=a.variable(0.,1.,1);a.add({x:1.},lo=.7)
        self.assertFalse(a.residuals([.6,0.])['valid'])
        with self.assertRaises(ValueError):a.solve({x:1.},continuous=True)
        r=a.solve({x:1.},fixed={b:0.},continuous=True)
        self.assertTrue(r.success);self.assertEqual(r.solver_kind,'LP');self.assertTrue(r.residuals['valid'])
        self.assertAlmostEqual(r.x[x],.7)

    def problem(self,n=3):
        return build_credible_problem(synthetic_frame(n),tiny_system_config(),cost_config(),reported_battery_mwh=1.,reported_heat_mwh_th=1.5)

    def test_economic_solution_has_canonical_tight_cost_and_rows(self):
        p=self.problem();r=economic_reference(p)
        self.assertTrue(r.all_horizon_supply_certified);self.assertTrue(r.residuals['valid'])
        self.assertAlmostEqual(r.selected_upper_cost_eur,r.frame.stage_upper_cost_eur.sum())
        self.assertEqual(len(p.assembly.history),1)

    def test_sector_lp_fixes_all_binary_variables(self):
        p=self.problem();r=economic_reference(p);budget=r.selected_upper_cost_eur*1.2
        result=cached_sector_correction(p,np.zeros(4),r.frame,budget)
        self.assertTrue(result.all_horizon_supply_certified);self.assertTrue(result.residuals['valid'])
        self.assertEqual(p.assembly.history[-1]['kind'],'LP')
        self.assertLessEqual(result.selected_upper_cost_eur,budget+1e-4)

    def test_cached_fallback_is_recertified_without_second_solver(self):
        p=self.problem();r=economic_reference(p);before=len(p.assembly.history)
        fallback=cached_sector_correction(p,np.ones(4),r.frame,r.selected_upper_cost_eur+.1,force_failure='test_timeout')
        self.assertEqual(len(p.assembly.history),before)
        self.assertTrue(fallback.residuals['valid']);self.assertIn('fallback',fallback.status)
        bad=r.frame.copy();bad.loc[bad.index[0],'battery_discharge_mw']=100.
        with self.assertRaises(PlanAuditFailure):canonical_certificate(p,bad,budget=r.selected_upper_cost_eur+.1)

    def test_whole_episode_bound_and_no_online_milp_after_admission(self):
        rng=np.random.default_rng(20261128)
        for strategy in ['cached_lp','mip','mpc','cached_only']:
            f=synthetic_frame(24);s=tiny_system_config();c=cost_config();plant=deepcopy(s);truth=f.copy()
            truth[['electric_load_mw','heat_load_mw_th']]*=rng.uniform(.91,1.308,(24,2))
            truth[['pv_available_mw','wind_available_mw']]*=rng.uniform(.637,1.09,(24,2));truth['cop_ashp_radiator']*=rng.uniform(.8,1.,24)
            factor=.9
            for key in ['heat_to_power_ratio','heat_capacity_mw_th','electric_efficiency_lhv']:plant['chp'][key]*=factor
            for n,k in [('battery','energy_capacity_mwh'),('thermal_storage','energy_capacity_mwh_th')]:
                plant[n][k]*=.85;plant[n]['charge_efficiency']*=.85;plant[n]['discharge_efficiency']*=.85
            actual=IntegratedEnergyEnv(truth,plant,c,episode_hours=24);actual.reset(seed=0)
            initial=(actual.battery_soc_mwh,actual.thermal_soc_mwh_th)
            known=IntegratedEnergyEnv(f,s,c,episode_hours=24);known.reset(seed=0)
            controller=CredibleControllerV2(strategy=strategy,relative_cost_budget=.05 if strategy in ['cached_lp','mip'] else 0.,
                force_failure_steps=[3,11] if strategy=='cached_lp' else [])
            previous=None;cost=0.
            for step in range(24):
                known.current_step=step
                for attr,n,k in [('battery_soc_mwh','battery','energy_capacity_mwh'),('thermal_soc_mwh_th','thermal_storage','energy_capacity_mwh_th')]:
                    y=getattr(actual,attr)*rng.uniform(.91,1.09)
                    setattr(known,attr,float(np.clip(y,s[n]['soc_min']*s[n][k],s[n]['soc_max']*s[n][k])))
                decision=controller.action(known,proposal=rng.uniform(-1,1,4) if strategy in ['cached_lp','mip'] else None,
                    previous_chp_electric_mw=None if previous is None else previous['chp_electric_mw'],
                    previous_heat_pump_heat_mw_th=None if previous is None else previous['heat_pump_heat_mw_th'])
                self.assertTrue(decision.initial_admitted);self.assertTrue(decision.ledger_active)
                self.assertTrue(decision.plan.residuals['valid'])
                if strategy in ['cached_lp','cached_only'] and step:
                    self.assertFalse(any(x['kind']=='MILP' for x in decision.solve_history))
                if strategy=='cached_lp' and step in [3,11]:self.assertTrue(decision.cached_fallback)
                _,reward,_,_,info=actual.step(decision.action);d=info['dispatch']
                self.assertLessEqual(d['electric_shedding_mw'],1e-6);self.assertLessEqual(d['heat_shedding_mw_th'],1e-6)
                self.assertLessEqual(abs(d['electric_balance_residual_mw']),1e-6)
                cost+=-reward+.1*(d['battery_charge_mw']+d['battery_discharge_mw']+d['thermal_charge_mw_th']+d['thermal_discharge_mw_th'])+d['heat_dump_mw_th']
                previous=d
            cost+=endpoint_settlement(*initial,actual.battery_soc_mwh,actual.thermal_soc_mwh_th,inventory_values(s,c))
            self.assertLessEqual(cost,controller.spent_upper+1e-3);self.assertLessEqual(controller.spent_upper,controller.initial_budget+1e-3)

    def test_lost_budget_is_not_silently_accepted_by_cached_fallback(self):
        p=self.problem();r=economic_reference(p)
        with self.assertRaises(PlanAuditFailure):canonical_certificate(p,r.frame,budget=-1e6)


if __name__=='__main__':unittest.main()

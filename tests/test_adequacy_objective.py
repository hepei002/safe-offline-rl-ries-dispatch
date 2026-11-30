from copy import deepcopy
import unittest
from scripts.diagnose_physical_backup_residuals import adequacy_only_inputs
from src.optimization.physical_dispatch_milp import solve_physical_dispatch
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class AdequacyObjectiveTests(unittest.TestCase):
    def test_financial_terms_zero_and_inputs_unchanged(self):
        frame=synthetic_frame(6);system=tiny_system_config();cost=cost_config();original=deepcopy(cost)
        f,s,c=adequacy_only_inputs(frame,system,cost)
        self.assertEqual(cost,original);self.assertNotIn('electricity_import_price_eur_per_mwh',frame)
        self.assertEqual(s['reliability']['electricity_shedding_penalty_eur_per_mwh'],1.)
        for v in c['costs'].values():
            self.assertTrue(all(x==0 for x in v.values()) if isinstance(v,dict) else v==0)
        result=solve_physical_dispatch(f,s,c,enforce_terminal_soc=False,terminal_inventory_values=(0,0))
        self.assertAlmostEqual(result.objective_eur,0.,places=7)

    def test_positive_optimum_is_only_normalized_supply_slack(self):
        frame=synthetic_frame(6);frame[['electric_load_mw','heat_load_mw_th']]=100.
        f,s,c=adequacy_only_inputs(frame,tiny_system_config(),cost_config())
        result=solve_physical_dispatch(f,s,c,enforce_terminal_soc=False,terminal_inventory_values=(0,0))
        score=result.frame.electric_shedding_mw.sum()+result.frame.heat_shedding_mw_th.sum()
        self.assertGreater(score,0.)
        self.assertAlmostEqual(result.objective_eur,score,places=7)


if __name__=='__main__':unittest.main()

import unittest
import pandas as pd
import numpy as np
from src.experiments.terminal_accounting import InventoryValues,endpoint_settlement,adjusted_offline_rewards
from src.optimization.deterministic_dispatch import solve_dispatch_day
from src.policies.common import policy_cost
from tests.test_integrated_energy_env import tiny_system_config,cost_config
from tests.test_integrated_energy_env import synthetic_frame

class TerminalAccountingTests(unittest.TestCase):
    def test_deficit_cost_and_surplus_credit_are_symmetric(self):
        v=InventoryValues(100,40)
        self.assertEqual(endpoint_settlement(4,10,3,8,v),180)
        self.assertEqual(endpoint_settlement(4,10,5,12,v),-180)
        self.assertEqual(endpoint_settlement(4,10,4,10,v),0)

    def test_only_terminal_reward_changes_and_input_is_immutable(self):
        system=tiny_system_config();cost=cost_config()
        f=pd.DataFrame(dict(reward=[-5.,-5.],terminal=[False,True],
                            battery_soc_mwh=[0.,0.],thermal_soc_mwh_th=[0.,0.]))
        adjusted=adjusted_offline_rewards(f,system,cost)
        self.assertEqual(adjusted.reward.iloc[0],-5)
        self.assertLess(adjusted.reward.iloc[1],-5)
        self.assertEqual(f.reward.tolist(),[-5.,-5.])

    def test_lp_inventory_objective_equals_energy_cost_plus_regularizers_and_settlement(self):
        system=tiny_system_config();cost=cost_config();frame=synthetic_frame(8)
        values=InventoryValues(100,40)
        result=solve_dispatch_day(frame,system,cost,enforce_terminal_soc=False,
                                 terminal_inventory_values=(100,40))
        f=result.frame;c=cost['costs']
        # The LP includes dispatch tie-breakers, whereas historical environment
        # reward excludes them. Audit this distinction explicitly, not by
        # pretending that LP objective and environment reward are identical.
        regularizer=(c.get('battery_throughput_eur_per_mwh',.1)
            *(f.battery_charge_mw+f.battery_discharge_mw).sum()
            +c.get('thermal_throughput_eur_per_mwh_th',.1)
            *(f.thermal_charge_mw_th+f.thermal_discharge_mw_th).sum()
            +c.get('heat_dump_penalty_eur_per_mwh_th',1.)*f.heat_dump_mw_th.sum())
        settlement=endpoint_settlement(system['battery']['energy_capacity_mwh']*.5,
            system['thermal_storage']['energy_capacity_mwh_th']*.5,
            f.battery_soc_mwh.iloc[-1],f.thermal_soc_mwh_th.iloc[-1],values)
        self.assertAlmostEqual(result.objective_eur,
            policy_cost(f,system,cost)+regularizer+settlement,places=6)
        unvalued=solve_dispatch_day(frame,system,cost,enforce_terminal_soc=False)
        zero=solve_dispatch_day(frame,system,cost,enforce_terminal_soc=False,
                                terminal_inventory_values=(0,0))
        self.assertAlmostEqual(unvalued.objective_eur,zero.objective_eur,places=8)
        np.testing.assert_allclose(unvalued.frame,zero.frame)

    def test_lp_rejects_invalid_inventory_values(self):
        for values in [(-1,2),(1,float('nan')),(1,2,3)]:
            with self.assertRaises(ValueError):
                solve_dispatch_day(synthetic_frame(1),tiny_system_config(),cost_config(),
                                   terminal_inventory_values=values)

if __name__=='__main__':unittest.main()

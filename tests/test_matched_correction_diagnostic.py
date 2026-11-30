import json
import unittest
import numpy as np
import pandas as pd
from scripts.evaluate_matched_correction_diagnostic import matched_arguments
from src.envs.integrated_energy_env import ACTION_NAMES


class MatchedInformationTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(index=pd.date_range('2016-02-01 04:00',periods=20,freq='h',tz='UTC'))
        self.row = dict(step=4, initial_admitted=True, ledger_active=True,
                        remaining_upper_budget_eur=90., stage_upper_eur=7.,
                        beliefs_json=json.dumps({'battery':[[1., .5]],'thermal_storage':[[2., 1.]]}),
                        reported_battery_mwh=.4, reported_heat_mwh_th=.8,
                        previous_chp_mw=.2, previous_hp_mw_th=.3,
                        **{'proposed_'+name:.1 for name in ACTION_NAMES})

    def test_reconstruct_before_stage_allowance_and_use_logged_proposal(self):
        kwargs, budget, proposal = matched_arguments(self.frame,{}, {},None,self.row,self.frame,.001)
        self.assertAlmostEqual(budget,96.98)
        self.assertAlmostEqual(kwargs['reported_battery_mwh'],.4)
        np.testing.assert_equal(proposal,.1)

    def test_truth_fields_do_not_enter_inputs(self):
        before = matched_arguments(self.frame,{}, {},None,self.row,self.frame,.001)
        for field in ['pre_actual_battery_mwh','pre_actual_heat_mwh_th','actual_capacity','actual_load']:
            self.row[field] = object()
        after = matched_arguments(self.frame,{}, {},None,self.row,self.frame,.001)
        self.assertEqual(before[1],after[1])
        self.assertEqual(set(before[0]),set(after[0]))
        np.testing.assert_equal(before[2],after[2])

    def test_unadmitted_and_wrong_clock_are_retained_as_ineligible(self):
        self.row['initial_admitted'] = False
        with self.assertRaises(ValueError):
            matched_arguments(self.frame,{}, {},None,self.row,self.frame,.001)
        self.row['initial_admitted'] = True
        with self.assertRaises(ValueError):
            matched_arguments(self.frame,{}, {},None,self.row,self.frame.iloc[:-1],.001)


if __name__ == '__main__':
    unittest.main()

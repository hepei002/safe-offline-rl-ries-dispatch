import json
import unittest
import numpy as np
import pandas as pd
from scripts.audit_matched_correction_diagnostic import (
    check_saved_plan, refresh_cached_auxiliaries, flag, CONTROLS)
from src.optimization.credible_problem_v21 import build_credible_problem
from src.optimization.credible_planning_v2 import economic_reference
from src.safety.robust_backup import RobustEnvelope
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class MatchedPlanAuditTests(unittest.TestCase):
    def setUp(self):
        self.nominal=synthetic_frame(24); self.system=tiny_system_config(); self.cost=cost_config()
        self.envelope=RobustEnvelope().__dict__
        problem=build_credible_problem(self.nominal.iloc[21:],self.system,self.cost,
                                       reported_battery_mwh=1.,reported_heat_mwh_th=1.5)
        reference=economic_reference(problem)
        self.plan=reference.frame.rename_axis('plan_utc').reset_index()
        self.row=pd.Series(dict(step=21,previous_chp_mw=0.,previous_hp_mw_th=0.,
                               previous_output_available=False,
                               beliefs_json=json.dumps({n:v.tolist() for n,v in problem.vertices.items()})))
        self.budget=reference.selected_upper_cost_eur+1.

    def check(self,p):
        return check_saved_plan(p,self.row,self.nominal,self.system,self.cost,self.envelope,self.budget)

    def test_valid_plan_and_auxiliary_refresh_preserve_commands(self):
        self.check(self.plan)
        stale=self.plan.copy()
        for n in ['battery_energy_lower','thermal_storage_energy_upper','stage_upper_cost_eur']:
            stale[n]=-999.
        refreshed=refresh_cached_auxiliaries(stale,self.row,self.nominal,self.system,self.cost,self.envelope)
        np.testing.assert_allclose(refreshed[CONTROLS],self.plan[CONTROLS])
        self.check(refreshed)

    def test_simultaneous_storage_exchange_is_rejected(self):
        bad=self.plan.copy(); bad.loc[0,'battery_charge_mw']=1.; bad.loc[0,'battery_discharge_mw']=1.
        with self.assertRaises(ValueError):self.check(bad)

    def test_wrong_cost_or_state_tube_is_rejected(self):
        for column in ['stage_upper_cost_eur','battery_energy_lower']:
            bad=self.plan.copy(); bad.loc[0,column]+=1.
            with self.assertRaises(ValueError):self.check(bad)

    def test_wrong_clock_and_over_budget_are_rejected(self):
        bad=self.plan.copy(); bad.loc[0,'plan_utc']+=pd.Timedelta(hours=1)
        with self.assertRaises(ValueError):self.check(bad)
        with self.assertRaises(ValueError):
            check_saved_plan(self.plan,self.row,self.nominal,self.system,self.cost,self.envelope,-1e6)

    def test_false_string_is_not_truthy_and_invalid_flags_reject(self):
        self.assertFalse(flag('False')); self.assertFalse(flag('')); self.assertTrue(flag(np.bool_(True)))
        with self.assertRaises(ValueError):flag('unknown')


if __name__=='__main__':unittest.main()

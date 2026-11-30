import json
from copy import deepcopy
import unittest
import numpy as np
import pandas as pd
from scripts.audit_credible_v2 import audit_plan,contains_polygon,actual_covered
from src.optimization.credible_problem_v2 import build_credible_problem
from src.optimization.credible_planning_v2 import economic_reference
from src.envs.integrated_energy_env import encode_dispatch_action,ACTION_NAMES
from src.safety.robust_backup import RobustEnvelope
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class CredibleV2AuditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.n=synthetic_frame(24);cls.s=tiny_system_config();cls.c=cost_config();cls.e=RobustEnvelope()
        problem=build_credible_problem(cls.n,cls.s,cls.c,reported_battery_mwh=1.,reported_heat_mwh_th=1.5)
        plan=economic_reference(problem);cls.p=plan.frame.reset_index(names='plan_utc');cls.p['planned_step']=range(24)
        action=encode_dispatch_action(plan.frame.iloc[0],cls.s)
        cls.row=pd.Series(dict(step=0,previous_output_available=False,previous_chp_mw=0.,previous_hp_mw_th=0.,
            beliefs_json=json.dumps({k:v.tolist() for k,v in plan.initial_vertices.items()}),ledger_active=False,
            stage_upper_eur=plan.frame.stage_upper_cost_eur.iloc[0],first_certificate=True,
            **{'issued_'+n:float(action[i]) for i,n in enumerate(ACTION_NAMES)}))

    def audit(self,p=None,row=None):audit_plan(self.p if p is None else p,self.row if row is None else row,self.n,self.s,self.c,self.e.__dict__)

    def test_certificate_accepted_without_solving(self):self.audit()

    def test_independent_membership_in_point_line_and_polygon(self):
        self.assertTrue(contains_polygon([[1.,2.]],[1.,2.]))
        self.assertFalse(contains_polygon([[1.,2.]],[1.,3.]))
        self.assertTrue(contains_polygon([[1.,2.],[2.,4.]],[1.5,3.]))
        self.assertFalse(contains_polygon([[1.,2.],[2.,4.]],[1.5,4.]))
        self.assertTrue(contains_polygon([[0.,0.],[1.,0.],[1.,1.],[0.,1.]],[.4,.6]))
        self.assertFalse(contains_polygon([[0.,0.],[1.,0.],[1.,1.],[0.,1.]],[1.4,.6]))

    def test_coverage_detects_outside_load_capacity_and_meter_bounds(self):
        n=self.n;s=self.s;e=self.e.__dict__;zeros=np.zeros((24,2))
        self.assertTrue(actual_covered(n,n,s,s,e,zeros,.8))
        outside=n.copy();outside['electric_load_mw']*=.5
        self.assertFalse(actual_covered(n,outside,s,s,e,zeros,.8))
        plant=deepcopy(s);plant['battery']['energy_capacity_mwh']*=.79
        self.assertFalse(actual_covered(n,n,s,plant,e,zeros,.8))
        self.assertFalse(actual_covered(n,n,s,s,e,zeros+.5,.8))

    def test_forged_tube_cost_and_command_rejected(self):
        for col in ['battery_energy_lower','thermal_storage_energy_upper','stage_upper_cost_eur','chp_electric_mw']:
            with self.subTest(col=col):
                p=self.p.copy();p.loc[0,col]+=1.
                with self.assertRaises(ValueError):self.audit(p)

    def test_wrong_timestamp_mode_and_issued_action_rejected(self):
        p=self.p.copy();p.loc[0,'plan_utc']+=pd.Timedelta(hours=1)
        with self.assertRaises(ValueError):self.audit(p)
        p=self.p.copy();p.loc[0,'battery_charge_mode']=.5
        with self.assertRaises(ValueError):self.audit(p)
        row=self.row.copy();row['issued_chp_electric_fraction']=-row['issued_chp_electric_fraction']+.1
        with self.assertRaises(ValueError):self.audit(row=row)


if __name__=='__main__':unittest.main()

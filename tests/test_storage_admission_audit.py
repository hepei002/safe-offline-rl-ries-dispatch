import json
import unittest
import numpy as np
from scripts.audit_storage_admission_sensitivity import initial_vertices,check_vertices,check_plan
from scripts.evaluate_storage_admission_sensitivity import one_problem
from src.safety.robust_backup import RobustEnvelope
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class StorageAdmissionAuditTests(unittest.TestCase):
    def test_exact_report_produces_line_and_meter_error_widens_it(self):
        line=initial_vertices(8.,.1,.9,4.,0.)
        self.assertEqual(len(line),2);np.testing.assert_allclose(line[:,1],4.)
        polygon=initial_vertices(8.,.1,.9,4.,.18)
        self.assertEqual(len(polygon),4);self.assertLess(polygon[:,1].min(),4.)
        self.assertGreater(polygon[:,1].max(),4.)
        check_vertices(polygon,polygon[::-1])

    def test_duplicate_vertex_cannot_hide_a_missing_extreme_state(self):
        vertices=initial_vertices(8.,.1,.9,4.,.09)
        corrupted=vertices.copy();corrupted[-1]=corrupted[0]
        with self.assertRaises(ValueError):check_vertices(corrupted,vertices)

    def test_valid_plan_passes_but_changed_cost_is_rejected(self):
        f=synthetic_frame(24);s=tiny_system_config();c=cost_config();e=RobustEnvelope()
        identity=dict(case='unit',scenario='id',start_utc='2018-01-01T00:00:00+00:00',
                      battery_factor=1.,thermal_factor=1.,meter_bound=.09)
        r,plan=one_problem(f,s,c,e,identity,dict(reported_energy_fraction_of_nominal_capacity=.5,capacity_lower_factor=.8))
        check_plan(plan,r,f,s,c,e.__dict__)
        bad=plan.copy();bad.loc[0,'stage_upper_cost_eur']+=10.
        with self.assertRaises(ValueError):check_plan(bad,r,f,s,c,e.__dict__)


if __name__=='__main__':unittest.main()

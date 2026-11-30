from copy import deepcopy
import unittest
from scripts.evaluate_storage_admission_sensitivity import resized_system,declared_grid,one_problem
from src.safety.robust_backup import RobustEnvelope
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class StorageAdmissionSensitivityTests(unittest.TestCase):
    def test_only_energy_sizes_change(self):
        original=tiny_system_config();before=deepcopy(original)
        changed=resized_system(original,.25,2.)
        self.assertEqual(original,before)
        self.assertEqual(changed['battery']['energy_capacity_mwh'],original['battery']['energy_capacity_mwh']*.25)
        self.assertEqual(changed['thermal_storage']['energy_capacity_mwh_th'],original['thermal_storage']['energy_capacity_mwh_th']*2.)
        changed['battery']['energy_capacity_mwh']=original['battery']['energy_capacity_mwh']
        changed['thermal_storage']['energy_capacity_mwh_th']=original['thermal_storage']['energy_capacity_mwh_th']
        self.assertEqual(changed,original)
        with self.assertRaises(ValueError):resized_system(original,0.,1.)

    def test_declared_grid_is_complete_without_outcome_selection(self):
        cfg=dict(months=[1,4,7,10],scenarios=['id','compound'],battery_energy_factors=[.25,.5,1.,2.],
                 thermal_energy_factors=[.25,.5,1.,2.],relative_meter_error_bounds=[0.,.09,.18])
        dates=[f'2018-{m:02d}-01T00:00:00+00:00' for m in range(1,13)]
        self.assertEqual(len(declared_grid('germany',dates,cfg)),384)
        self.assertEqual(len(declared_grid('germany',dates,cfg,True)),1)

    def test_single_problem_has_no_hidden_truth_and_returns_audited_plan(self):
        identity=dict(case='unit',scenario='id',start_utc='2018-01-01T00:00:00+00:00',
                      battery_factor=1.,thermal_factor=1.,meter_bound=.09)
        r,plan=one_problem(synthetic_frame(24),tiny_system_config(),cost_config(),RobustEnvelope(),identity,
                            dict(reported_energy_fraction_of_nominal_capacity=.5,capacity_lower_factor=.8))
        self.assertTrue(r['hard_admitted']);self.assertFalse(r['solver_failure']);self.assertEqual(len(plan),24)
        # Respect the unchanged 1e-7 per-row primal tolerance; do not require
        # exact binary floating-point zero from reconstructed recourse.
        self.assertLessEqual(r['restoration_electric_unserved_upper_mwh'],24e-7)
        self.assertLessEqual(r['restoration_heat_unserved_upper_mwh_th'],24e-7)


if __name__=='__main__':unittest.main()

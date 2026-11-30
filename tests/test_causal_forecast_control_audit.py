import unittest
import numpy as np
import pandas as pd
from scripts.audit_causal_forecast_control import coverage, flag


class ForecastControlAuditTests(unittest.TestCase):
    def fixtures(self):
        f = pd.DataFrame(dict(electric_load_mw=2., heat_load_mw_th=4.,
            pv_available_mw=1., wind_available_mw=2., cop_ashp_radiator=3.), index=range(24))
        e = dict(exogenous_relative_noise_bound=.09, load_error_upper=.2,
                 renewable_error_lower=.3, cop_error_lower=.2)
        return f, e

    def test_coverage_is_recomputed_not_trusted_from_log(self):
        f,e = self.fixtures(); truth = f.copy()
        self.assertTrue(coverage(f,truth,e).all())
        truth.loc[7,'heat_load_mw_th'] = 100.
        expected = np.ones(24,dtype=bool); expected[7] = False
        np.testing.assert_array_equal(coverage(f,truth,e),expected)

    def test_generation_is_a_total_and_cop_has_one_sided_upper_bound(self):
        f,e = self.fixtures(); truth = f.copy()
        truth['pv_available_mw'] = 0.; truth['wind_available_mw'] = 3.
        self.assertTrue(coverage(f,truth,e).all())
        truth.loc[3,'cop_ashp_radiator'] = 3.1
        self.assertFalse(coverage(f,truth,e)[3])

    def test_flags_are_not_python_truthiness_of_false_string(self):
        self.assertFalse(flag('False')); self.assertFalse(flag(0.))
        self.assertTrue(flag('True')); self.assertTrue(flag(1))
        with self.assertRaises(ValueError): flag('')


if __name__ == '__main__': unittest.main()

import unittest

import numpy as np

from src.network.ieee33 import IEEE33Network, dispatch_to_bus_power


class IEEE33NetworkTests(unittest.TestCase):
    def test_nominal_case_matches_known_voltage_range(self):
        network = IEEE33Network(base_power_mva=100.0, branch_current_limit_pu=10.0)
        p, q = network.nominal_load_mw_mvar()

        result = network.solve(p, q)

        self.assertTrue(result.converged)
        self.assertGreater(result.min_voltage_pu, 0.90)
        self.assertLess(result.min_voltage_pu, 0.94)
        self.assertGreater(result.active_loss_mw, 0.15)
        self.assertLess(result.active_loss_mw, 0.30)

    def test_zero_load_is_flat_and_lossless(self):
        network = IEEE33Network()
        result = network.solve(np.zeros(33), np.zeros(33))

        self.assertTrue(result.converged)
        np.testing.assert_allclose(result.voltage_pu, 1.0, atol=1e-12)
        self.assertAlmostEqual(result.active_loss_mw, 0.0)
        self.assertTrue(result.feasible)

    def test_dispatch_mapping_conserves_active_components(self):
        dispatch = {
            "electric_load_mw": 6.0,
            "heat_pump_electric_mw": 1.0,
            "chp_electric_mw": 2.0,
            "pv_used_mw": 1.5,
            "wind_used_mw": 0.5,
            "battery_charge_mw": 0.3,
            "battery_discharge_mw": 0.0,
        }

        p, q = dispatch_to_bus_power(dispatch)

        self.assertAlmostEqual(p.sum(), 3.3, places=10)
        self.assertGreater(q.sum(), 0.0)
        self.assertEqual(p.shape, (33,))
        self.assertEqual(q.shape, (33,))

    def test_wrong_bus_vector_shape_is_rejected(self):
        network = IEEE33Network()
        with self.assertRaises(ValueError):
            network.solve(np.zeros(32), np.zeros(33))


if __name__ == "__main__":
    unittest.main()


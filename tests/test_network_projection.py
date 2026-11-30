import unittest

import numpy as np
import pandas as pd

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.network.ieee33 import IEEE33Network
from src.safety.fixed_projection import FixedSafetyProjectionLayer
from src.safety.network_projection import NetworkAwareProjectionLayer
from tests.test_integrated_energy_env import cost_config, synthetic_frame, tiny_system_config


class NetworkProjectionTests(unittest.TestCase):
    def test_projection_does_not_worsen_lexicographic_safety(self):
        env = IntegratedEnergyEnv(
            synthetic_frame(hours=24),
            tiny_system_config(),
            cost_config(),
            episode_hours=24,
        )
        env.reset(seed=0)
        network = IEEE33Network(
            base_power_mva=10.0,
            voltage_min_pu=0.90,
            branch_current_limit_pu=1.5,
        )
        layer = NetworkAwareProjectionLayer(
            network,
            FixedSafetyProjectionLayer(),
        )
        raw = np.asarray([-1.0, 1.0, 1.0, 1.0], dtype=np.float32)

        result = layer.project(env, raw)

        self.assertLessEqual(
            result.projected_hard_safety_cost,
            result.raw_hard_safety_cost + 1e-6,
        )
        self.assertTrue(np.isfinite(result.action).all())
        self.assertTrue((-1.0 <= result.action).all())
        self.assertTrue((result.action <= 1.0).all())
        self.assertGreaterEqual(result.projected_min_voltage_pu, 0.0)


if __name__ == "__main__":
    unittest.main()


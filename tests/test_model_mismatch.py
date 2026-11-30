import unittest

import numpy as np

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.experiments.model_mismatch import (
    MismatchSpec,
    make_deployment_model,
    synchronize_nominal_safety_state,
    nominal_controller_observation,
    default_mismatch_specs,
)
from tests.test_integrated_energy_env import cost_config, synthetic_frame, tiny_system_config


class ModelMismatchTests(unittest.TestCase):
    def test_hidden_deployment_model_changes_without_mutating_nominal(self):
        frame = synthetic_frame(hours=24)
        system = tiny_system_config()
        original_capacity = system["battery"]["energy_capacity_mwh"]
        actual_frame, actual_system = make_deployment_model(
            frame,
            system,
            MismatchSpec(
                name="compound",
                load_actual_multiplier=1.2,
                renewable_actual_multiplier=0.8,
                storage_parameter_multiplier=0.9,
            ),
            seed=1,
        )

        self.assertAlmostEqual(actual_frame["electric_load_mw"].iloc[0], frame["electric_load_mw"].iloc[0] * 1.2)
        self.assertAlmostEqual(actual_system["battery"]["energy_capacity_mwh"], original_capacity * 0.9)
        self.assertEqual(system["battery"]["energy_capacity_mwh"], original_capacity)

    def test_synchronization_copies_time_and_clips_measured_soc(self):
        frame = synthetic_frame(hours=24)
        nominal = IntegratedEnergyEnv(frame, tiny_system_config(), cost_config(), episode_hours=24)
        actual = IntegratedEnergyEnv(frame, tiny_system_config(), cost_config(), episode_hours=24)
        nominal.reset(seed=0)
        actual.reset(seed=0)
        actual.current_step = 3
        actual.battery_soc_mwh = 100.0

        synchronize_nominal_safety_state(nominal, actual)

        self.assertEqual(nominal.current_step, 3)
        self.assertLess(nominal.battery_soc_mwh, 100.0)
        self.assertTrue(np.isfinite(nominal.battery_soc_mwh))

    def test_shared_observation_excludes_hidden_load_cop_and_normalization(self):
        frame = synthetic_frame(hours=24)
        system = tiny_system_config()
        changed, changed_system = make_deployment_model(
            frame, system, MismatchSpec(name="hidden", load_actual_multiplier=1.2,
            cop_actual_multiplier=.8, storage_parameter_multiplier=.8), seed=0)
        nominal = IntegratedEnergyEnv(frame, system, cost_config(), episode_hours=24)
        actual = IntegratedEnergyEnv(changed, changed_system, cost_config(), episode_hours=24)
        nominal.reset(seed=0)
        actual.reset(seed=0)
        observed = nominal_controller_observation(nominal, actual)
        np.testing.assert_array_equal(observed, nominal._observation())
        self.assertNotEqual(float(observed[0]), float(actual._observation()[0]))
        self.assertNotEqual(float(observed[4]), float(actual._observation()[4]))
        self.assertAlmostEqual(observed[6], actual.battery_soc_mwh/system['battery']['energy_capacity_mwh'])

    def test_protocol_contains_thirteen_unique_conditions(self):
        names = [x.name for x in default_mismatch_specs()]
        self.assertEqual(len(names), 13)
        self.assertEqual(len(set(names)), 13)


if __name__ == "__main__":
    unittest.main()


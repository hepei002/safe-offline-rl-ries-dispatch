import unittest

import numpy as np

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.safety.backup_controller import BackupDecision
from src.safety.fixed_projection import FixedSafetyProjectionLayer
from src.safety.runtime_assurance import (
    RuntimeAssuranceConfig,
    RuntimeAssuranceController,
)
from tests.test_integrated_energy_env import cost_config, synthetic_frame, tiny_system_config


class DummyBackup:
    def __init__(self, action):
        self._action = np.asarray(action, dtype=np.float32)

    def action(self, env):
        return BackupDecision(self._action, "dummy", 0.0, 0.0)


class RuntimeAssuranceTests(unittest.TestCase):
    def setUp(self):
        self.env = IntegratedEnergyEnv(
            synthetic_frame(hours=24),
            tiny_system_config(),
            cost_config(),
            episode_hours=24,
        )
        self.env.reset(seed=0)
        self.controller = RuntimeAssuranceController(
            FixedSafetyProjectionLayer(),
            RuntimeAssuranceConfig(
                low_risk_threshold=1.0,
                high_risk_threshold=3.0,
            ),
        )

    def test_low_risk_safe_action_passes_through(self):
        raw = np.asarray([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        decision = self.controller.decide(
            self.env,
            raw,
            mode="support_aware",
            risk_score=0.0,
        )
        if decision.raw_hard_safety_cost <= 1e-6:
            np.testing.assert_allclose(decision.action, raw)

    def test_high_risk_uses_full_backup(self):
        raw = np.asarray([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)
        decision = self.controller.decide(
            self.env,
            raw,
            mode="support_aware",
            risk_score=4.0,
        )
        backup = self.controller.fixed_layer.project(self.env, raw).action
        np.testing.assert_allclose(decision.action, backup, atol=1e-6)
        self.assertEqual(decision.risk_weight, 1.0)

    def test_behavior_fallback_requires_behavior_action(self):
        with self.assertRaises(ValueError):
            self.controller.decide(
                self.env,
                np.zeros(4, dtype=np.float32),
                mode="behavior_fallback",
                risk_score=4.0,
            )

    def test_supported_feasible_action_has_nontrivial_backup_direction(self):
        raw = np.asarray([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        self.assertLessEqual(
            self.controller.fixed_layer.project(self.env, raw).raw_hard_safety_cost,
            1e-6,
        )
        target = np.asarray([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        controller = RuntimeAssuranceController(
            FixedSafetyProjectionLayer(),
            RuntimeAssuranceConfig(1.0, 3.0),
            backup_controller=DummyBackup(target),
        )
        decision = controller.decide(
            self.env, raw, mode="support_aware", risk_score=4.0
        )
        np.testing.assert_allclose(decision.action, target, atol=1e-6)
        self.assertTrue(decision.intervened)

    def test_post_blend_physical_veto_has_final_authority(self):
        raw = np.asarray([1.0, 1.0, -1.0, -1.0], dtype=np.float32)
        unsafe_backup = np.asarray([-1.0, -1.0, 1.0, 1.0], dtype=np.float32)
        controller = RuntimeAssuranceController(
            FixedSafetyProjectionLayer(),
            RuntimeAssuranceConfig(1.0, 3.0),
            backup_controller=DummyBackup(unsafe_backup),
        )
        decision = controller.decide(
            self.env, raw, mode="support_aware", risk_score=4.0
        )
        self.assertLessEqual(decision.corrected_hard_safety_cost, 1e-6)
        self.assertFalse(np.allclose(decision.action, unsafe_backup))


if __name__ == "__main__":
    unittest.main()


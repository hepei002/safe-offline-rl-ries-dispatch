import unittest
from pathlib import Path

import numpy as np
import yaml

from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.optimization.deterministic_dispatch import load_dispatch_inputs
from src.safety.backup_controller import OneStepModelBackupController


class BackupControllerTests(unittest.TestCase):
    def test_one_step_backup_is_bounded_and_supply_feasible(self):
        frame, system = load_dispatch_inputs()
        cost = yaml.safe_load(
            Path("configs/behavior_policies.yaml").read_text(encoding="utf-8")
        )
        episode = frame.loc["2019-01-08":"2019-01-08 23:00:00"].copy()
        env = IntegratedEnergyEnv(
            episode, system, cost, episode_hours=len(episode), start_index=0
        )
        env.reset(seed=0)
        decision = OneStepModelBackupController().action(env)
        self.assertTrue(np.isfinite(decision.action).all())
        self.assertTrue(np.all(decision.action >= -1.0))
        self.assertTrue(np.all(decision.action <= 1.0))
        self.assertLessEqual(decision.hard_safety_cost, 1e-6)


if __name__ == "__main__":
    unittest.main()


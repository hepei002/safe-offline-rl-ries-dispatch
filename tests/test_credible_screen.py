import unittest
import numpy as np
from scripts.evaluate_credible_filter_screen import point_in_belief,run_episode
from src.experiments.model_mismatch import MismatchSpec
from src.safety.robust_backup import RobustEnvelope
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class Policy:
    def predict(self,x):return np.zeros(4,dtype=np.float32)


class CredibleScreenTests(unittest.TestCase):
    def test_point_membership_handles_thin_or_degenerate_beliefs(self):
        p=np.array([[8.,1.],[10.,1.],[10.,3.],[8.,3.]])
        self.assertTrue(point_in_belief(p,[9.,2.]));self.assertFalse(point_in_belief(p,[9.,4.]))
        self.assertTrue(point_in_belief(np.array([[10.,2.],[10.,3.]]),[10.,2.5]))
        self.assertFalse(point_in_belief(np.array([[10.,2.],[10.,3.]]),[9.,2.5]))

    def test_full_episode_metrics_and_budget_are_not_hidden_model_inputs(self):
        summary,f=run_episode(synthetic_frame(24),tiny_system_config(),cost_config(),MismatchSpec('matched'),
            'credible_filter',Policy(),0,RobustEnvelope(),dict(storage_capacity_lower_factor=.8,relative_cost_budget=.05))
        self.assertEqual(summary['external_episode_covered'],1.)
        self.assertEqual(summary['joint_unsafe_rate'],0.)
        self.assertEqual(summary['uncertified_fallback_hours'],0.)
        self.assertEqual(summary['day_budget_available'],1.)
        self.assertLessEqual(summary['full_settled_cost_eur'],summary['initial_upper_budget_eur']+1e-3)
        self.assertEqual(len(f),24)


if __name__=='__main__':unittest.main()

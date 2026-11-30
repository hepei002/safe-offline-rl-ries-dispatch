import unittest
import numpy as np
import pandas as pd
from scripts.analyze_causal_learning import METRICS, validate_learning_grid, learning_summaries


class LearningAnalysisTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(algorithm='td3_bc', regime='expert_mixed', seed=s,
            training_steps=k, start_utc=d, **{m: (0.1 if k == 10000 else 0.2) + .01 * s for m in METRICS})
            for s in [0, 1] for k in [10000, 20000] for d in ['a', 'b']])

    def test_complete_grid_and_finite_physical_outcomes_required(self):
        f = self.fixture()
        validate_learning_grid(f, [0, 1], [10000, 20000], ['a', 'b'], 'td3_bc', 'expert_mixed')
        with self.assertRaises(ValueError):
            validate_learning_grid(f.iloc[:-1], [0, 1], [10000, 20000], ['a', 'b'], 'td3_bc', 'expert_mixed')
        f.loc[0, METRICS[0]] = np.nan
        with self.assertRaises(ValueError):
            validate_learning_grid(f, [0, 1], [10000, 20000], ['a', 'b'], 'td3_bc', 'expert_mixed')

    def test_report_uses_seed_means_and_keeps_late_training_deterioration(self):
        seeds, aggregate, late = learning_summaries(self.fixture())
        self.assertEqual(len(seeds), 4)
        self.assertTrue(aggregate.seeds.eq(2).all())
        self.assertEqual(len(late), 2)
        np.testing.assert_allclose(late[METRICS[0] + '_20k_minus_10k'], .1)

    def test_checkpoint_comparison_is_paired_not_an_unmatched_aggregate(self):
        f = self.fixture()
        f = f.loc[~(f.seed.eq(1) & f.training_steps.eq(10000))]
        with self.assertRaises(ValueError):
            learning_summaries(f)


if __name__ == '__main__':
    unittest.main()

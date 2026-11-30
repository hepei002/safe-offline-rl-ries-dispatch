import unittest
import pandas as pd
from scripts.plot_jes_learning_checkpoints import seed_matrix


class LearningFigureTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(seed=s, training_steps=k, start_utc=d,
            joint_unsafe_rate=s / 100 + k / 100000, supply_unsafe_rate=.01, full_settled_cost_eur=100.)
            for s in [0, 1] for k in [1000, 5000] for d in ['a', 'b']])

    def test_all_seed_means_in_percent_in_declared_order(self):
        m = seed_matrix(self.fixture(), [1, 0], [5000, 1000], ['a', 'b'])
        self.assertEqual(list(m.index), [1, 0])
        self.assertEqual(list(m.columns), [5000, 1000])
        self.assertAlmostEqual(m.loc[1, 5000], 6.)

    def test_missing_or_duplicate_seed_checkpoint_day_cannot_be_hidden(self):
        f = self.fixture()
        with self.assertRaises(ValueError):
            seed_matrix(f.iloc[:-1], [0, 1], [1000, 5000], ['a', 'b'])
        with self.assertRaises(ValueError):
            seed_matrix(pd.concat([f, f.iloc[[0]]]), [0, 1], [1000, 5000], ['a', 'b'])


if __name__ == '__main__':
    unittest.main()

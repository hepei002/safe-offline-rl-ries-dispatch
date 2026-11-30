import unittest
import pandas as pd
from scripts.analyze_bdg2_reserved import METRICS, paired_seed_means, seed_resampling


class ReservedAnalysisTests(unittest.TestCase):
    def fixture(self):
        rows = []
        for month in range(1, 13):
            for condition in ['matched', 'storage_only_85']:
                for source, seeds, modes in [('learned', range(10), ['raw', 'mip', 'cached_lp']),
                                             ('none', [-1], ['mpc', 'cached_only']), ('nominal_mpc', [-1], ['raw', 'mip', 'cached_lp'])]:
                    for seed in seeds:
                        for mode in modes:
                            value = 10. + (seed + 1 if source == 'learned' and mode == 'cached_lp' else 0.)
                            rows.append(dict(case='one_clock', start_utc=f'2017-{month:02d}-01', mismatch=condition,
                                             proposal_source=source, actor_seed=seed, mode=mode,
                                             **{metric: value for metric in METRICS}))
        return pd.DataFrame(rows)

    def test_shared_baseline_not_counted_as_240_independent_observations(self):
        p = paired_seed_means(self.fixture())
        f = p.loc[p.contrast.eq('economic_mpc') & p.metric.eq(METRICS[0])]
        self.assertEqual(len(f), 10)
        self.assertEqual(sorted(f.mean_paired_difference), list(range(1, 11)))
        self.assertTrue(f.date_conditions.eq(24).all())

    def test_pairing_refuses_missing_physical_conditions_and_duplicate_baseline(self):
        f = self.fixture()
        with self.assertRaises(ValueError):
            paired_seed_means(f.iloc[:-1])
        duplicate = f.loc[f.proposal_source.eq('none')].iloc[[0]]
        with self.assertRaises(ValueError):
            paired_seed_means(pd.concat([f, duplicate]))

    def test_deterministic_seed_resampling_and_no_zero_or_missing_seed_masking(self):
        p = paired_seed_means(self.fixture())
        a = seed_resampling(p, replicates=100, seed=7)
        pd.testing.assert_frame_equal(a, seed_resampling(p, replicates=100, seed=7))
        self.assertTrue(a.seeds.eq(10).all())
        self.assertTrue(a.mean_paired_difference.eq(5.5).all())
        with self.assertRaises(ValueError):
            seed_resampling(p.iloc[:-1], replicates=10)


if __name__ == '__main__':
    unittest.main()

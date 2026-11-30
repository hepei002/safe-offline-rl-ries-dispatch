import unittest
import pandas as pd
from scripts.report_bdg2_reserved import summary_rows


class ReservedReportTests(unittest.TestCase):
    def fixture(self):
        return pd.DataFrame([dict(case='fixed_standard_GMT', mismatch='matched', proposal_source=source,
            mode='raw' if source == 'learned' else 'mpc', actor_seed=seed, start_utc=f'2017-{month:02d}-01',
            full_settled_cost_eur=10. + seed, joint_unsafe_rate=.1, supply_unsafe_rate=.05,
            electric_unserved_mwh=.1, heat_unserved_mwh_th=.2, initial_admitted=0. if source == 'learned' else 1.,
            max_battery_command_gap_mw=.01, max_heat_command_gap_mw_th=.02, external_episode_covered=1., uncertified_fallback_hours=0.)
            for month in range(1, 13) for source, seeds in [('none', [-1]), ('learned', range(10))] for seed in seeds])

    def test_retains_full_denominator_and_raw_admission_not_applicable(self):
        r = summary_rows(self.fixture()).set_index('proposal_source')
        self.assertEqual(r.loc['learned', 'episodes'], 120)
        self.assertEqual(r.loc['none', 'episodes'], 12)
        self.assertTrue(pd.isna(r.loc['learned', 'initial_admitted']))
        self.assertAlmostEqual(r.loc['learned', 'mean_heat_unserved_mwh_th'], .2)

    def test_partial_seed_or_date_cannot_be_relabelled_complete(self):
        f = self.fixture()
        with self.assertRaises(ValueError):
            summary_rows(f.iloc[:-1])
        with self.assertRaises(ValueError):
            summary_rows(f.loc[~f.start_utc.eq('2017-12-01')])


if __name__ == '__main__':
    unittest.main()

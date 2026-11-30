from pathlib import Path
import unittest
import pandas as pd
import yaml
from scripts.generate_epsr_yearround_offline import calendar_plan


class YearroundOfflinePlanTests(unittest.TestCase):
    def setUp(self):
        self.config=yaml.safe_load((Path(__file__).resolve().parents[1]/'configs/offline_yearround_v2.yaml').read_text())

    def test_counts_quality_and_heldout_timestamps_are_disjoint(self):
        f=calendar_plan(self.config)
        self.assertEqual(f.groupby('quality').size().to_dict(),{'expert':180,'mixed':60})
        self.assertEqual(f.groupby('split').size().to_dict(),{'training':192,'validation':48})
        self.assertFalse(set(f[f.split=='training'].start_utc)&set(f[f.split=='validation'].start_utc))

    def test_all_months_and_each_mixed_policy_have_declared_coverage(self):
        f=calendar_plan(self.config)
        for month,g in f.groupby('month'):
            self.assertEqual(len(g),20)
            self.assertEqual(len(g[(g.quality=='expert')&(g.split=='validation')]),3)
            self.assertEqual(len(g[(g.quality=='mixed')&(g.split=='validation')]),1)
        self.assertEqual(f[f.quality=='mixed'].groupby('policy').size().tolist(),[15]*4)

    def test_lookahead_does_not_cross_year(self):
        f=calendar_plan(self.config)
        starts=pd.to_datetime(f.start_utc,utc=True)
        self.assertTrue((starts.dt.year==2018).all())
        self.assertTrue(((starts+pd.Timedelta(hours=46)).dt.year==2018).all())

if __name__=='__main__':unittest.main()

import unittest
import pandas as pd
from src.experiments.matched_correction_analysis import summarize,grouped_summary


class MatchedAnalysisTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame(dict(eligible=[True]*4,mip_success=[True,True,False,True],
            lp_success=[True]*4,lp_cached_fallback=[False,True,True,False],
            native_mip_gap_available=[True,True,False,False],mip_refinement=[False,False,False,True],
            mip_gap=[0.,0.,float('nan'),float('nan')],mip_distance_l1=[1.,1.,float('nan'),.5],
            lp_distance_l1=[1.,2.,3.,.5],source_mode=['mip','mip','cached_lp','cached_lp']))

    def test_rejection_and_cached_returns_remain_in_denominators(self):
        r=summarize(self.frame())
        self.assertEqual(r['states'],4);self.assertEqual(r['mip_accepted'],3)
        self.assertEqual(r['verified_cached_returns'],2);self.assertEqual(r['cached_return_rate'],.5)
        self.assertEqual(r['native_reference_pairs'],2);self.assertEqual(r['mean_distance_increase'],.5)

    def test_refined_candidate_does_not_create_a_native_reference(self):
        f=self.frame().iloc[[3]];r=summarize(f)
        self.assertEqual(r['native_reference_pairs'],0);self.assertIsNone(r['mean_distance_increase'])

    def test_numerically_material_negative_gap_is_not_clipped_away(self):
        f=self.frame();f.loc[0,'lp_distance_l1']=.9
        with self.assertRaises(ValueError):summarize(f)

    def test_group_counts_reconcile(self):
        r=grouped_summary(self.frame(),['source_mode'])
        self.assertEqual(r.states.sum(),4);self.assertEqual(r.verified_cached_returns.sum(),2)

    def test_nonfinite_accepted_distance_is_rejected(self):
        f=self.frame();f.loc[0,'lp_distance_l1']=float('inf')
        with self.assertRaises(ValueError):summarize(f)


if __name__=='__main__':unittest.main()

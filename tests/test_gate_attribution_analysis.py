import unittest
import numpy as np
import pandas as pd
from scripts.analyze_corrected_gate_attribution import validate_grid, score_quality, paired_effects, METRICS


class GateAnalysisTests(unittest.TestCase):
    def test_grid_rejects_duplicate_or_missing(self):
        protocol = dict(seeds=[0], checkpoints=[1000], scenarios=['id'], starts=['2018-01-01'],
                        mismatch_specs=[dict(name='matched')], configuration=dict(modes=['raw', 'support_aware']))
        frame = pd.DataFrame([dict(seed=0, checkpoint=1000, scenario='id', start_utc='2018-01-01',
                                  mismatch='matched', mode=m) for m in ['raw', 'support_aware']])
        validate_grid(frame, protocol)
        with self.assertRaises(ValueError): validate_grid(frame.iloc[:1], protocol)
        with self.assertRaises(ValueError): validate_grid(pd.concat([frame, frame.iloc[:1]]), protocol)

    def test_score_never_pools_other_controllers_and_single_class_undefined(self):
        f = pd.DataFrame(dict(seed=[0]*4, checkpoint=[1000]*4, scenario=['id']*4,
            mismatch=['matched']*4, mode=['raw','raw','support_aware','support_aware'],
            unsafe_step=[0,0,1,0], pre_action_support_score=[.2,.3,100.,0.]))
        r = score_quality(f).iloc[0]
        self.assertEqual(r.hours, 2)
        self.assertEqual(r.status, 'undefined_single_class')
        self.assertTrue(pd.isna(r.auroc))
        f.loc[1, 'unsafe_step'] = 1
        self.assertAlmostEqual(score_quality(f).iloc[0].auroc, 1.)

    def test_pairing_is_within_seed_and_case(self):
        rows=[]
        for seed in [0,1]:
            for mode in ['support_aware','raw']:
                rows.append(dict(seed=seed, checkpoint=1000, scenario='id', start_utc='2018-01-01',
                    mismatch='matched', mode=mode, **{m:100*seed+(1 if mode=='support_aware' else 3) for m in METRICS}))
        frame=pd.DataFrame(rows)
        r=paired_effects(frame,'support_aware','raw')
        np.testing.assert_allclose(r.settled_cost_eur_difference_mean, -2.)
        self.assertEqual(len(r),2)
        with self.assertRaises(ValueError): paired_effects(frame.iloc[:-1],'support_aware','raw')


if __name__ == '__main__': unittest.main()

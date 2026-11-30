import unittest
import numpy as np
import pandas as pd
from scripts.analyze_credible_filter_screen import validate_grid,contrasts,METRICS


class CredibleScreenAnalysisTests(unittest.TestCase):
    def protocol(self):return dict(configuration=dict(baseline_modes=['upper_mpc_persistent'],
        policy_modes=['credible_filter'],actor_seed=0,noise_seeds=[0]),checkpoints=[1000,5000],
        starts=['2018-01-11'],scenarios=['id'],mismatch_specs=[dict(name='matched')])

    def frame(self):
        rows=[]
        for actor,checkpoint,mode in [(-1,0,'upper_mpc_persistent'),(0,1000,'credible_filter'),(0,5000,'credible_filter')]:
            rows.append(dict(noise_seed=0,actor_seed=actor,checkpoint=checkpoint,scenario='id',start_utc='2018-01-11',
                mismatch='matched',mode=mode,**{m:1. if mode=='credible_filter' else 0. for m in METRICS}))
        return pd.DataFrame(rows)

    def test_standalone_baseline_runs_once_not_once_per_actor_checkpoint(self):
        f=self.frame();validate_grid(f,self.protocol(),True)
        with self.assertRaises(ValueError):validate_grid(pd.concat([f,f.iloc[:1]]),self.protocol(),True)
        with self.assertRaises(ValueError):validate_grid(f.iloc[:2],self.protocol(),False)

    def test_standalone_intervention_is_unavailable_not_zero(self):
        c=contrasts(self.frame())
        self.assertEqual(len(c),2)
        self.assertTrue(c.intervention_rate_difference_mean.isna().all())
        self.assertTrue(c.mean_correction_l1_difference_mean.isna().all())
        np.testing.assert_allclose(c.full_settled_cost_eur_difference_mean,1.)


if __name__=='__main__':unittest.main()

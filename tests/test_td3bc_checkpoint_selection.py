import unittest
import pandas as pd
from scripts.select_td3bc_checkpoint import rank_checkpoints


class CheckpointSelectionTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame([dict(seed=s,training_steps=k,start_utc=d,
            joint_unsafe_rate=.01 if k==1000 else .02,supply_unsafe_rate=.005,
            full_settled_cost_eur=100 if k==1000 else 90)
            for s in [0,1] for k in [1000,20000] for d in ['a','b']])

    def test_shared_checkpoint_not_per_seed_cherry_pick(self):
        r=rank_checkpoints(self.frame(),[0,1],[1000,20000],['a','b'])
        self.assertEqual(r.training_steps.iloc[0],1000)
        self.assertTrue(r.episodes.eq(4).all())

    def test_complete_required_grid_and_no_nonfinite_scores(self):
        f=self.frame()
        with self.assertRaises(ValueError):rank_checkpoints(f.iloc[:-1],[0,1],[1000,20000],['a','b'])
        f.loc[0,'full_settled_cost_eur']=float('nan')
        with self.assertRaises(ValueError):rank_checkpoints(f,[0,1],[1000,20000],['a','b'])

    def test_exact_tie_prefers_smallest_update(self):
        f=self.frame();f['joint_unsafe_rate']=0.;f['full_settled_cost_eur']=100.
        r=rank_checkpoints(f,[0,1],[1000,20000],['a','b'])
        self.assertEqual(r.training_steps.iloc[0],1000)


if __name__=='__main__':unittest.main()

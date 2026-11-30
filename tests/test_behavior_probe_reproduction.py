import unittest
import numpy as np
import pandas as pd
from scripts.evaluate_behavior_probe import require_identical_predictions
from src.envs.integrated_energy_env import ACTION_NAMES


class BehaviorProbeReproductionTests(unittest.TestCase):
    def test_saved_predictions_and_keys_must_reproduce(self):
        rows=pd.DataFrame([dict(quality='expert',episode_id='expert_20180101',step=0,utc_timestamp='2018-01-01T00:00:00Z')])
        expected=rows.copy()
        for name in ACTION_NAMES:expected['predicted_'+name]=0.
        self.assertEqual(require_identical_predictions(expected,np.zeros((1,4)),rows),0.)
        with self.assertRaises(ValueError):require_identical_predictions(expected,np.ones((1,4))*.01,rows)
        changed=rows.copy();changed.loc[0,'step']=1
        with self.assertRaises(ValueError):require_identical_predictions(expected,np.zeros((1,4)),changed)


if __name__=='__main__':unittest.main()

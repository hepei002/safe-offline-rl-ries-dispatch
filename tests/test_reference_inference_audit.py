import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from src.offline_rl.reference_stochastic import ReferenceBC,save_reference_bundle
from src.offline_rl.inference_audit import load_canonical_policy


class ReferenceInferenceAuditTests(unittest.TestCase):
    def test_serialized_predict_matches_live_float32_normalization_exactly(self):
        torch.set_num_threads(1)
        rng=np.random.default_rng(48)
        obs=(rng.normal(size=(80,10))*np.geomspace(.001,100,10)).astype(np.float32)
        learner=ReferenceBC(obs,4,seed=3,hidden_dim=32)
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bc.pt';save_reference_bundle(path,learner,'bc',3,{})
            loaded,_=load_canonical_policy(path)
            self.assertEqual(loaded.observation_mean.dtype,np.float32)
            for row in obs:
                np.testing.assert_array_equal(loaded.predict(row),learner.policy().predict(row))

    def test_rejects_nonpositive_serialized_scale(self):
        learner=ReferenceBC(np.ones((3,2),np.float32),1,hidden_dim=8)
        learner.std[0]=0
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'bc.pt';save_reference_bundle(path,learner,'bc',0,{})
            with self.assertRaises(ValueError):load_canonical_policy(path)

if __name__=='__main__':unittest.main()

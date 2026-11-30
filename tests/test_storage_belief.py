import unittest
import numpy as np
from src.safety.storage_belief import canonical_vertices,propagate_storage,condition_on_meter,BeliefInconsistencyError


class StorageBeliefTests(unittest.TestCase):
    def test_degenerate_constant_capacity_state_is_retained(self):
        p=canonical_vertices([[10.,2.],[10.,4.],[10.,3.],[10.,2.]])
        self.assertEqual(len(p),2)
        np.testing.assert_allclose(p[:,1],[2.,4.])

    def test_posterior_retains_capacity_correlation_and_excludes_inconsistent_meter(self):
        p=np.array([[8.,1.],[10.,1.],[10.,2.],[8.,2.]])
        propagated=propagate_storage(p,charge=.1,discharge=0.,retention=.99,
            eta_c_lower=.8,eta_c_upper=.95,eta_d_lower=.8,eta_d_upper=.95)
        self.assertGreaterEqual(propagated[:,1].min(),1.07-1e-10)
        posterior=condition_on_meter(propagated,1.1,.01,1.,9.,soc_min=.1,soc_max=.9)
        self.assertLessEqual(posterior[:,1].max(),1.1/.99+1e-9)
        with self.assertRaises(BeliefInconsistencyError):condition_on_meter(propagated,8.,.01,1.,9.,soc_min=.1,soc_max=.9)


if __name__=='__main__':unittest.main()

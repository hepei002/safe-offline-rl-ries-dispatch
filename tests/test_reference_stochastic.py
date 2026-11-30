import math
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from src.offline_rl.reference_stochastic import (
    GaussianActor,ReferenceBC,ReferenceIQL,ReferenceCQL,
    expectile_objective,advantage_likelihood_loss,conservative_objective,save_reference_bundle)
from src.offline_rl.baselines import OfflineTransitions,load_policy_bundle

class ReferenceStochasticTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        r=np.random.default_rng(4)
        self.obs=r.normal(size=(24,3)).astype(np.float32)
        self.data=OfflineTransitions(self.obs,r.uniform(-1,1,(24,2)).astype(np.float32),
            r.normal(size=(24,1)).astype(np.float32),self.obs*.9,
            np.ones((24,1),np.float32),np.zeros((24,1),np.float32))

    def test_expectile_has_correct_positive_negative_weights(self):
        self.assertAlmostEqual(float(expectile_objective(torch.tensor([2.,-2.]),.7)),2.,places=6)

    def test_advantage_likelihood_clips_weights_without_overflow(self):
        loss=advantage_likelihood_loss(torch.tensor([[-2.],[-1.]]),torch.tensor([[1e6],[0.]]))
        self.assertAlmostEqual(float(loss),100.5,places=3)

    def test_cql_importance_sampling_density_term(self):
        z=torch.zeros((1,2));lp=torch.zeros_like(z)
        # Two uniform terms each exp(log 4), four policy terms exp(0).
        penalty=conservative_objective(torch.zeros((1,1)),z,z,z,lp,lp,2)
        self.assertAlmostEqual(float(penalty),math.log(12),places=5)

    def test_squashed_density_agrees_between_sample_and_recompute(self):
        torch.manual_seed(1);a=GaussianActor(3,2,8,'cql')
        obs=torch.tensor(self.obs[:8]);actions,lp=a.sample(obs)
        torch.testing.assert_close(lp,a.log_prob(obs,actions),atol=2e-4,rtol=2e-4)
        self.assertTrue(torch.isfinite(a.log_prob(obs,torch.ones_like(actions))).all())

    def test_iql_uses_normal_with_bounded_mean_not_squashed_density(self):
        actor=GaussianActor(3,2,8,'iql');obs=torch.tensor(self.obs[:3])
        mean,log_std=actor.parameters_of_distribution(obs)
        expected=torch.distributions.Normal(mean,log_std.exp()).log_prob(torch.ones_like(mean)).sum(-1,keepdim=True)
        torch.testing.assert_close(actor.log_prob(obs,torch.ones_like(mean)),expected)

    def test_three_learner_updates_and_bundle_round_trips(self):
        for name,cls in [('bc',ReferenceBC),('iql',ReferenceIQL),('cql',ReferenceCQL)]:
            learner=cls(self.obs,2,hidden_dim=8,seed=3)
            initial=[p.detach().clone() for p in learner.actor.parameters()]
            for _ in range(3):
                report=learner.update(self.data,batch_size=8)
                self.assertTrue(np.isfinite(report['actor_loss']))
            self.assertTrue(any(not torch.equal(a,b) for a,b in zip(initial,learner.actor.parameters())))
            if name=='cql':
                for q in learner.critics:
                    self.assertTrue(all(p.grad is not None for p in q.parameters()))
            with tempfile.TemporaryDirectory() as tmp:
                p=Path(tmp)/'bundle.pt';save_reference_bundle(p,learner,name,3,{})
                loaded,_=load_policy_bundle(p)
                np.testing.assert_allclose(learner.policy().predict(self.obs[0]),loaded.predict(self.obs[0]),atol=1e-7)

if __name__=='__main__':unittest.main()

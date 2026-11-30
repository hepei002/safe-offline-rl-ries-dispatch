import unittest
import tempfile
from pathlib import Path
import numpy as np
import torch
from src.offline_rl.reference_td3bc import ReferenceTD3BC,reference_actor_loss,smoothed_target_action
from src.offline_rl.baselines import TrainingResult,save_policy_bundle,load_policy_bundle,OfflineTransitions

class ReferenceTD3BCTests(unittest.TestCase):
    def test_actor_equation_has_alpha_on_q_not_bc(self):
        q=torch.tensor([[-2.],[-4.]])
        a=torch.tensor([[1.],[0.]])
        b=torch.tensor([[0.],[0.]])
        self.assertAlmostEqual(float(reference_actor_loss(q,a,b)),3.0,places=6)

    def test_target_noise_and_action_clipping(self):
        a=torch.tensor([[.9,-.9]])
        noise=torch.tensor([[1.,-1.]])
        np.testing.assert_allclose(smoothed_target_action(a,noise).numpy(),[[1.,-1.]])

    def test_normalizer_round_trips_in_policy_bundle(self):
        x=np.array([[1.,2.],[3.,4.]],dtype=np.float32)
        model=ReferenceTD3BC(x,1,hidden_dim=8)
        policy=model.policy()
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'model.pt'
            save_policy_bundle(p,TrainingResult('td3_bc_reference',0,policy,{}),obs_dim=2,action_dim=1,hidden_dim=8)
            loaded,_=load_policy_bundle(p)
            np.testing.assert_array_equal(loaded.predict(x[0]),policy.predict(x[0]))

    def test_actor_and_targets_update_only_on_even_steps(self):
        x=np.array([[1.,2.],[3.,4.]],dtype=np.float32)
        model=ReferenceTD3BC(x,1,hidden_dim=8)
        data=OfflineTransitions(x,np.zeros((2,1),np.float32),np.ones((2,1),np.float32),
            x,np.zeros((2,1),np.float32),np.zeros((2,1),np.float32))
        before=[v.detach().clone() for v in model.actor.parameters()]
        target_before=[v.detach().clone() for v in model.critic_targets[0].parameters()]
        model.update(data,batch_size=2)
        for old,new in zip(before,model.actor.parameters()):self.assertTrue(torch.equal(old,new))
        for old,new in zip(target_before,model.critic_targets[0].parameters()):self.assertTrue(torch.equal(old,new))
        model.update(data,batch_size=2)
        self.assertTrue(any(not torch.equal(old,new) for old,new in zip(before,model.actor.parameters())))
        self.assertTrue(any(not torch.equal(old,new) for old,new in zip(target_before,model.critic_targets[0].parameters())))

if __name__=='__main__':unittest.main()

"""TD3+BC equations aligned with the authors' sfujim/TD3_BC implementation.

Independent implementation using this repository's network primitives. Source
reference: https://github.com/sfujim/TD3_BC/blob/main/TD3_BC.py
Domain adaptation: unit action bounds; reward scaling recorded by the caller.
"""
from copy import deepcopy
import numpy as np
import torch
from torch.nn import functional as F
from src.offline_rl.baselines import Actor, Critic, TorchPolicy, soft_update


def reference_actor_loss(q, proposed, logged, alpha=2.5):
    coefficient = float(alpha) / q.abs().mean().detach().clamp(min=1e-8)
    return -coefficient*q.mean() + F.mse_loss(proposed, logged)


def smoothed_target_action(action, noise, noise_clip=.5):
    return (action+noise.clamp(-noise_clip,noise_clip)).clamp(-1,1)


class ReferenceTD3BC:
    def __init__(self, observations, action_dim, *, seed=0, hidden_dim=256,
                 alpha=2.5, reward_scale=.001):
        torch.manual_seed(seed)
        self.rng=np.random.default_rng(seed)
        self.mean=observations.mean(axis=0).astype(np.float32)
        self.std=(observations.std(axis=0)+.001).astype(np.float32)
        self.actor=Actor(observations.shape[1],action_dim,hidden_dim)
        self.critics=[Critic(observations.shape[1],action_dim,hidden_dim) for _ in range(2)]
        self.actor_target=deepcopy(self.actor)
        self.critic_targets=deepcopy(self.critics)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        params=list(self.critics[0].parameters())+list(self.critics[1].parameters())
        self.critic_optimizer=torch.optim.Adam(params,lr=3e-4)
        self.alpha=alpha;self.reward_scale=reward_scale;self.updates=0

    def policy(self):
        return TorchPolicy(self.actor,self.mean,self.std)

    def update(self,data,batch_size=256):
        self.updates+=1
        idx=self.rng.integers(0,len(data.observations),size=batch_size)
        obs=torch.as_tensor((data.observations[idx]-self.mean)/self.std)
        nxt=torch.as_tensor((data.next_observations[idx]-self.mean)/self.std)
        actions=torch.as_tensor(data.actions[idx])
        reward=torch.as_tensor(data.rewards[idx])*self.reward_scale
        terminal=torch.as_tensor(data.terminals[idx])
        with torch.no_grad():
            noise=torch.randn_like(actions)*.2
            target_action=smoothed_target_action(self.actor_target(nxt),noise)
            target_values=[q(nxt,target_action) for q in self.critic_targets]
            target=reward+.99*(1-terminal)*torch.minimum(*target_values)
        critic_loss=sum(F.mse_loss(q(obs,actions),target) for q in self.critics)
        self.critic_optimizer.zero_grad();critic_loss.backward();self.critic_optimizer.step()
        actor_value=np.nan
        if self.updates%2==0:
            proposed=self.actor(obs)
            actor_loss=reference_actor_loss(self.critics[0](obs,proposed),proposed,actions,self.alpha)
            self.actor_optimizer.zero_grad();actor_loss.backward();self.actor_optimizer.step()
            soft_update(self.actor_target,self.actor,.005)
            for target_q,q in zip(self.critic_targets,self.critics):soft_update(target_q,q,.005)
            actor_value=float(actor_loss.detach())
        return dict(step=self.updates,actor_loss=actor_value,critic_loss=float(critic_loss.detach()))

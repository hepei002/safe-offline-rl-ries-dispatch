"""Independent PyTorch implementations of reference CQL/IQL equations.

Primary algorithm sources:
https://github.com/aviralkumar2907/CQL/blob/master/d4rl/rlkit/torch/sac/cql.py
https://github.com/ikostrikov/implicit_q_learning
Energy-domain preprocessing and hyperparameters are declared by the runner;
these implementations are not bitwise reproductions of published benchmarks.
"""
from copy import deepcopy
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from src.offline_rl.baselines import Actor, Critic, ValueNet, MLP, TorchPolicy, soft_update


class GaussianActor(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256, kind='cql'):
        super().__init__()
        self.kind=kind
        self.features=nn.Sequential(nn.Linear(obs_dim,hidden_dim),nn.ReLU(),
                                    nn.Linear(hidden_dim,hidden_dim),nn.ReLU())
        self.mean_head=nn.Linear(hidden_dim,action_dim)
        if kind=='cql':self.log_std_head=nn.Linear(hidden_dim,action_dim)
        elif kind=='iql':self.log_std=nn.Parameter(torch.zeros(action_dim))
        else:raise ValueError(kind)

    def parameters_of_distribution(self, obs):
        h=self.features(obs);mean=self.mean_head(h)
        if self.kind=='cql':return mean,self.log_std_head(h).clamp(-20,2)
        return mean.tanh(),self.log_std.clamp(-5,2).expand_as(mean)

    def forward(self, obs):
        mean,_=self.parameters_of_distribution(obs)
        return mean.tanh() if self.kind=='cql' else mean

    def sample(self, obs):
        mean,log_std=self.parameters_of_distribution(obs)
        dist=torch.distributions.Normal(mean,log_std.exp())
        z=dist.rsample()
        if self.kind=='iql':return z,dist.log_prob(z).sum(-1,keepdim=True)
        action=z.tanh()
        correction=2*(math.log(2)-z-F.softplus(-2*z))
        log_prob=(dist.log_prob(z)-correction).sum(-1,keepdim=True)
        return action,log_prob

    def log_prob(self, obs, action):
        mean,log_std=self.parameters_of_distribution(obs)
        dist=torch.distributions.Normal(mean,log_std.exp())
        if self.kind=='iql':return dist.log_prob(action).sum(-1,keepdim=True)
        a=action.clamp(-1+1e-6,1-1e-6);z=torch.atanh(a)
        correction=2*(math.log(2)-z-F.softplus(-2*z))
        return (dist.log_prob(z)-correction).sum(-1,keepdim=True)


def expectile_objective(difference, expectile=.7):
    return (torch.where(difference>0,expectile,1-expectile)*difference.square()).mean()


def advantage_likelihood_loss(log_prob, advantage, temperature=3., max_weight=100.):
    # Clamp before exponentiation, avoiding overflow without changing clipped weights.
    weight=(advantage.detach()*temperature).clamp(max=math.log(max_weight)).exp()
    return -(weight*log_prob).mean()


def conservative_objective(data_q, random_q, current_q, next_policy_q,
                           current_log_prob,next_log_prob,action_dim):
    log_uniform=-float(action_dim)*math.log(2)
    corrected=torch.cat([random_q-log_uniform,
                         current_q-current_log_prob.detach(),
                         next_policy_q-next_log_prob.detach()],dim=1)
    return torch.logsumexp(corrected,dim=1).mean()-data_q.mean()


class ReferenceBase:
    def setup(self, observations, action_dim, seed, hidden_dim, reward_scale):
        torch.manual_seed(seed);self.rng=np.random.default_rng(seed)
        self.mean=observations.mean(0).astype(np.float32)
        self.std=(observations.std(0)+.001).astype(np.float32)
        self.obs_dim=observations.shape[1];self.action_dim=action_dim
        self.hidden_dim=hidden_dim;self.reward_scale=reward_scale;self.updates=0

    def batch(self,data,batch_size):
        idx=self.rng.integers(0,len(data.observations),size=batch_size)
        return (torch.as_tensor((data.observations[idx]-self.mean)/self.std),
                torch.as_tensor(data.actions[idx]),torch.as_tensor(data.rewards[idx])*self.reward_scale,
                torch.as_tensor((data.next_observations[idx]-self.mean)/self.std),
                torch.as_tensor(data.terminals[idx]))

    def policy(self):return TorchPolicy(self.actor,self.mean,self.std)


class ReferenceBC(ReferenceBase):
    def __init__(self,observations,action_dim,*,seed=0,hidden_dim=256,reward_scale=.001):
        self.setup(observations,action_dim,seed,hidden_dim,reward_scale)
        self.actor=Actor(self.obs_dim,action_dim,hidden_dim)
        self.optimizer=torch.optim.Adam(self.actor.parameters(),lr=3e-4)

    def update(self,data,batch_size=256):
        self.updates+=1;obs,actions,*_=self.batch(data,batch_size)
        loss=F.mse_loss(self.actor(obs),actions)
        self.optimizer.zero_grad();loss.backward();self.optimizer.step()
        return dict(step=self.updates,actor_loss=float(loss.detach()),critic_loss=np.nan)


class ReferenceIQL(ReferenceBase):
    def __init__(self,observations,action_dim,*,seed=0,hidden_dim=256,reward_scale=.001,
                 expectile=.7,temperature=3.,max_steps=20000):
        self.setup(observations,action_dim,seed,hidden_dim,reward_scale)
        self.actor=GaussianActor(self.obs_dim,action_dim,hidden_dim,'iql')
        self.critics=[Critic(self.obs_dim,action_dim,hidden_dim) for _ in range(2)]
        self.targets=deepcopy(self.critics);self.value=ValueNet(self.obs_dim,hidden_dim)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.critic_optimizer=torch.optim.Adam([p for q in self.critics for p in q.parameters()],lr=3e-4)
        self.value_optimizer=torch.optim.Adam(self.value.parameters(),lr=3e-4)
        self.expectile=expectile;self.temperature=temperature;self.max_steps=max_steps

    def update(self,data,batch_size=256):
        self.updates+=1;obs,actions,reward,nxt,terminal=self.batch(data,batch_size)
        with torch.no_grad():q_target=torch.minimum(*(q(obs,actions) for q in self.targets))
        value_loss=expectile_objective(q_target-self.value(obs),self.expectile)
        self.value_optimizer.zero_grad();value_loss.backward();self.value_optimizer.step()
        with torch.no_grad():advantage=q_target-self.value(obs)
        actor_loss=advantage_likelihood_loss(self.actor.log_prob(obs,actions),advantage,self.temperature)
        self.actor_optimizer.zero_grad();actor_loss.backward();self.actor_optimizer.step()
        for group in self.actor_optimizer.param_groups:
            group['lr']=3e-4*.5*(1+math.cos(math.pi*min(self.updates/self.max_steps,1)))
        with torch.no_grad():target=reward+.99*(1-terminal)*self.value(nxt)
        critic_loss=sum(F.mse_loss(q(obs,actions),target) for q in self.critics)
        self.critic_optimizer.zero_grad();critic_loss.backward();self.critic_optimizer.step()
        for q,t in zip(self.critics,self.targets):soft_update(t,q,.005)
        return dict(step=self.updates,actor_loss=float(actor_loss.detach()),
                    critic_loss=float(critic_loss.detach()),value_loss=float(value_loss.detach()))


class ReferenceCQL(ReferenceBase):
    def __init__(self,observations,action_dim,*,seed=0,hidden_dim=256,reward_scale=.001,
                 cql_weight=1.,num_samples=10):
        self.setup(observations,action_dim,seed,hidden_dim,reward_scale)
        self.actor=GaussianActor(self.obs_dim,action_dim,hidden_dim,'cql')
        self.critics=[Critic(self.obs_dim,action_dim,hidden_dim) for _ in range(2)]
        self.targets=deepcopy(self.critics)
        self.actor_optimizer=torch.optim.Adam(self.actor.parameters(),lr=3e-4)
        self.critic_optimizer=torch.optim.Adam([p for q in self.critics for p in q.parameters()],lr=3e-4)
        self.log_alpha=torch.tensor(0.,requires_grad=True)
        self.alpha_optimizer=torch.optim.Adam([self.log_alpha],lr=3e-4)
        self.weight=cql_weight;self.num_samples=num_samples

    def update(self,data,batch_size=256):
        self.updates+=1;obs,actions,reward,nxt,terminal=self.batch(data,batch_size)
        proposed,log_pi=self.actor.sample(obs)
        alpha_loss=-(self.log_alpha*(log_pi-self.action_dim).detach()).mean()
        self.alpha_optimizer.zero_grad();alpha_loss.backward();self.alpha_optimizer.step()
        alpha=self.log_alpha.exp().detach()
        actor_loss=(alpha*log_pi-torch.minimum(*(q(obs,proposed) for q in self.critics))).mean()
        n=self.num_samples
        expanded=obs[:,None,:].expand(-1,n,-1).reshape(-1,self.obs_dim)
        expanded_next=nxt[:,None,:].expand(-1,n,-1).reshape(-1,self.obs_dim)
        with torch.no_grad():
            next_action,_=self.actor.sample(nxt)
            # CQL reference option deterministic_backup=True: no entropy in target.
            target=reward+.99*(1-terminal)*torch.minimum(*(q(nxt,next_action) for q in self.targets))
            current,lp_current=self.actor.sample(expanded)
            future,lp_future=self.actor.sample(expanded_next)
            random=torch.empty_like(current).uniform_(-1,1)
        regularizers=[];bellman=[]
        for q in self.critics:
            logged=q(obs,actions);bellman.append(F.mse_loss(logged,target))
            regularizers.append(conservative_objective(logged,
                q(expanded,random).view(-1,n),q(expanded,current).view(-1,n),
                q(expanded,future).view(-1,n),lp_current.view(-1,n),lp_future.view(-1,n),self.action_dim))
        critic_loss=sum(bellman)+self.weight*sum(regularizers)
        self.actor_optimizer.zero_grad();actor_loss.backward();self.actor_optimizer.step()
        self.critic_optimizer.zero_grad();critic_loss.backward();self.critic_optimizer.step()
        for q,t in zip(self.critics,self.targets):soft_update(t,q,.005)
        return dict(step=self.updates,actor_loss=float(actor_loss.detach()),
            critic_loss=float(critic_loss.detach()),conservative_loss=float(sum(regularizers).detach()),
            entropy_alpha=float(alpha),alpha_loss=float(alpha_loss.detach()))


def save_reference_bundle(path,learner,algorithm,seed,metadata):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    torch.save(dict(actor_kind=getattr(learner.actor,'kind','deterministic'),
        algorithm=algorithm,seed=seed,obs_dim=learner.obs_dim,action_dim=learner.action_dim,
        hidden_dim=learner.hidden_dim,actor_state_dict=learner.actor.state_dict(),
        observation_mean=learner.mean.tolist(),observation_std=learner.std.tolist(),metadata=metadata),path)

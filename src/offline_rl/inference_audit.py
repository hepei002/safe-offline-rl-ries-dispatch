"""Canonical float32 inference for list-serialized normalization statistics.

Live training uses float32 arrays. Python lists promote NumPy arithmetic to
float64 before TorchPolicy casts back; this loader restores the live training
operation order without altering any archived checkpoint or training source.
"""
import numpy as np
from src.offline_rl.baselines import load_policy_bundle


def load_canonical_policy(path):
    policy,metadata=load_policy_bundle(path)
    if policy.observation_mean is not None:
        mean=np.asarray(policy.observation_mean,dtype=np.float32)
        std=np.asarray(policy.observation_std,dtype=np.float32)
        if mean.ndim!=1 or std.shape!=mean.shape or not np.isfinite(mean).all():
            raise ValueError('invalid observation normalization')
        if not np.isfinite(std).all() or not (std>0).all():
            raise ValueError('normalization standard deviations must be finite and positive')
        policy.observation_mean=mean;policy.observation_std=std
    return policy,metadata

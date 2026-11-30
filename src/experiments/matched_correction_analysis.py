"""Descriptive matched-state summaries, not independent deployment statistics."""
import numpy as np
import pandas as pd


def summarize(frame, tolerance=1e-4):
    eligible=frame.loc[frame.eligible]
    paired=eligible.loc[eligible.mip_success & eligible.lp_success]
    reference=paired.loc[paired.native_mip_gap_available & (paired.mip_gap<=1e-8) & ~paired.mip_refinement]
    if not np.isfinite(paired[['mip_distance_l1','lp_distance_l1']].to_numpy(float)).all():
        raise ValueError('nonfinite accepted paired distance')
    delta=reference.lp_distance_l1-reference.mip_distance_l1
    if len(delta) and float(delta.min()) < -1e-6:
        raise ValueError('LP beats the reported near-optimal native MIP beyond numerical tolerance')
    result=dict(states=len(frame),eligible_states=len(eligible),
                mip_accepted=int(eligible.mip_success.sum()),
                lp_or_cached_accepted=int(eligible.lp_success.sum()),
                lp_candidate_accepted=int((eligible.lp_success & ~eligible.lp_cached_fallback).sum()),
                verified_cached_returns=int((eligible.lp_success & eligible.lp_cached_fallback).sum()),
                paired_accepted=len(paired),native_reference_pairs=len(reference),
                mip_refined=int(eligible.mip_refinement.sum()))
    result['cached_return_rate']=result['verified_cached_returns']/len(eligible) if len(eligible) else None
    for label,func in [('mean',np.mean),('median',np.median),('p95',lambda x:np.quantile(x,.95)),('maximum',np.max)]:
        result[label+'_distance_increase']=float(func(delta)) if len(delta) else None
    result['within_tolerance_fraction']=float((delta.abs()<=tolerance).mean()) if len(delta) else None
    result['coincidence_tolerance']=tolerance
    return result


def grouped_summary(frame, keys):
    records=[]
    for identity,part in frame.groupby(keys[0] if len(keys)==1 else keys):
        values=identity if isinstance(identity,tuple) else (identity,)
        records.append(dict(zip(keys,values),**summarize(part)))
    return pd.DataFrame(records)

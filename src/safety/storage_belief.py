"""Causal capacity/energy set propagation and clipped-meter intersection.

Capacity is fixed during an episode. Efficiency may vary anywhere in the
declared box, a conservative superset of the fixed-parameter test plants.
Empty posteriors are explicit inconsistencies, never silently reset priors.
"""
import numpy as np
from scipy.spatial import ConvexHull
from src.safety.storage_realizability import capacity_energy_vertices


class BeliefInconsistencyError(ValueError):pass


def canonical_vertices(points):
    p=np.asarray(points,float)
    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or not len(p):
        raise BeliefInconsistencyError('nonempty finite capacity/energy points required')
    scale=max(1.,float(np.abs(p).max()));tol=1e-11*scale;unique=[]
    for point in p:
        if not any(np.max(np.abs(point-q))<=tol for q in unique):unique.append(point)
    p=np.asarray(unique)
    if len(p)<=1:return p
    _,singular,vh=np.linalg.svd(p-p.mean(axis=0),full_matrices=False)
    if len(singular)<2 or singular[-1]<=tol:
        axis=vh[0];projection=p@axis
        return p[[int(np.argmin(projection)),int(np.argmax(projection))]]
    return p[ConvexHull(p).vertices]


def intersect_halfplane(points,normal,upper):
    p=canonical_vertices(points);normal=np.asarray(normal,float)
    eps=1e-10*max(1.,abs(float(upper)),float(np.abs(p).max()))
    out=[]
    for i in range(len(p)):
        first=p[i];second=p[(i+1)%len(p)]
        d1=float(normal@first-upper);d2=float(normal@second-upper)
        inside1=d1<=eps;inside2=d2<=eps
        if inside1:out.append(first)
        if inside1!=inside2:
            alpha=d1/(d1-d2);out.append(first+alpha*(second-first))
    if not out:raise BeliefInconsistencyError('meter/physical constraints contradict propagated state belief')
    return canonical_vertices(out)


def condition_on_meter(points,reported,relative_error,clip_lower,clip_upper,*,soc_min,soc_max):
    if not np.isfinite([reported,relative_error,clip_lower,clip_upper]).all() or not 0<=relative_error<1:
        raise ValueError('invalid bounded meter')
    tol=1e-10*max(1.,clip_upper)
    if reported<clip_lower-tol or reported>clip_upper+tol:raise BeliefInconsistencyError('meter outside reporting clip limits')
    p=intersect_halfplane(points,[soc_min,-1.],0.)
    p=intersect_halfplane(p,[-soc_max,1.],0.)
    if reported>clip_lower+tol:p=intersect_halfplane(p,[0.,-1.],-reported/(1+relative_error))
    if reported<clip_upper-tol:p=intersect_halfplane(p,[0.,1.],reported/(1-relative_error))
    return p


def propagate_storage(points,*,charge,discharge,retention,eta_c_lower,eta_c_upper,
                      eta_d_lower,eta_d_upper,energy_rounding_bound=0.):
    values=np.asarray([charge,discharge,retention,eta_c_lower,eta_c_upper,eta_d_lower,eta_d_upper,energy_rounding_bound])
    if not np.isfinite(values).all() or min(charge,discharge,energy_rounding_bound)<0 or min(charge,discharge)>1e-9:
        raise ValueError('finite exclusive nonnegative powers/rounding bound required')
    if not 0<retention<=1 or not 0<eta_c_lower<=eta_c_upper<=1 or not 0<eta_d_lower<=eta_d_upper<=1:
        raise ValueError('invalid retention/efficiency box')
    p=canonical_vertices(points);result=[]
    for capacity,energy in p:
        lower=retention*energy+eta_c_lower*charge-discharge/eta_d_lower-energy_rounding_bound
        upper=retention*energy+eta_c_upper*charge-discharge/eta_d_upper+energy_rounding_bound
        result.extend([[capacity,lower],[capacity,upper]])
    return canonical_vertices(result)


def initial_belief(storage,capacity_key,reported,capacity_lower_factor,meter_error):
    cap=storage[capacity_key]
    return canonical_vertices(capacity_energy_vertices(cap*capacity_lower_factor,cap,
        storage['soc_min'],storage['soc_max'],reported,meter_error,
        storage['soc_min']*cap,storage['soc_max']*cap))

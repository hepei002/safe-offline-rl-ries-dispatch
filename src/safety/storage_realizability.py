"""One-step storage command realizability under a bounded state/parameter set.

Engineering primitive, not a new safe-RL algorithm or recursive guarantee.
Positive signed power means charge; negative means discharge. The feasible
set ensures an unclipped command respects next-step energy bounds for every
capacity/energy state consistent with a clipped, bounded-error meter. It does
NOT certify electricity/heat balance, grid, ramp, AC or hydraulic constraints.
"""
from dataclasses import dataclass
from itertools import combinations
import numpy as np


def capacity_energy_vertices(capacity_lower,capacity_upper,soc_min,soc_max,
                             reported_energy,relative_meter_error,
                             report_clip_lower,report_clip_upper):
    values=np.asarray([capacity_lower,capacity_upper,soc_min,soc_max,reported_energy,
                       relative_meter_error,report_clip_lower,report_clip_upper],float)
    if not np.isfinite(values).all():raise ValueError('finite meter/state bounds required')
    if not 0<capacity_lower<=capacity_upper or not 0<=soc_min<soc_max<=1:
        raise ValueError('invalid capacity/SOC bounds')
    if not 0<=relative_meter_error<1 or not 0<=report_clip_lower<report_clip_upper:
        raise ValueError('invalid meter/clipping bounds')
    scale=max(1.,capacity_upper,report_clip_upper);tol=1e-10*scale
    if reported_energy<report_clip_lower-tol or reported_energy>report_clip_upper+tol:
        raise ValueError('reported energy outside declared sensor clipping range')
    # A x <= b, x = [capacity, energy]. Equality-capacity/energy cases are
    # retained; their vertices are intersections of independent constraints.
    a=[[-1.,0.],[1.,0.],[soc_min,-1.],[-soc_max,1.]]
    b=[-capacity_lower,capacity_upper,0.,0.]
    if reported_energy>report_clip_lower+tol:
        a.append([0.,-1.]);b.append(-reported_energy/(1+relative_meter_error))
    if reported_energy<report_clip_upper-tol:
        a.append([0.,1.]);b.append(reported_energy/(1-relative_meter_error))
    a,b=np.asarray(a,float),np.asarray(b,float);vertices=[]
    for i,j in combinations(range(len(b)),2):
        matrix=a[[i,j]]
        if abs(np.linalg.det(matrix))<1e-14:continue
        vertex=np.linalg.solve(matrix,b[[i,j]])
        if (a@vertex<=b+tol).all() and not any(np.allclose(vertex,v,atol=tol,rtol=0) for v in vertices):
            vertices.append(vertex)
    if not vertices:raise ValueError('meter and physical state set are inconsistent')
    return np.asarray(vertices)


@dataclass(frozen=True)
class StorageCommandInterval:
    minimum_signed_power: float
    maximum_signed_power: float
    state_vertices: np.ndarray
    time_step_hours: float

    def contains(self,power,tolerance=1e-9):
        return bool(np.isfinite(power) and self.minimum_signed_power-tolerance<=power<=self.maximum_signed_power+tolerance)

    def project(self,power):
        if not np.isfinite(power):raise ValueError('finite requested power required')
        return float(np.clip(power,self.minimum_signed_power,self.maximum_signed_power))


def realizable_power_interval(*,capacity_lower,capacity_upper,soc_min,soc_max,
        reported_energy,relative_meter_error,report_clip_lower,report_clip_upper,
        charge_efficiency_lower,charge_efficiency_upper,discharge_efficiency_lower,
        retention,charge_power_limit,discharge_power_limit,time_step_hours=1.):
    parameters=np.asarray([charge_efficiency_lower,charge_efficiency_upper,
        discharge_efficiency_lower,retention,charge_power_limit,discharge_power_limit,time_step_hours],float)
    if not np.isfinite(parameters).all() or not 0<charge_efficiency_lower<=charge_efficiency_upper<=1:
        raise ValueError('invalid charging efficiency interval')
    if not 0<discharge_efficiency_lower<=1 or not 0<retention<=1:
        raise ValueError('invalid discharge efficiency/retention')
    if min(charge_power_limit,discharge_power_limit)<0 or time_step_hours<=0:
        raise ValueError('invalid power limits/time step')
    vertices=capacity_energy_vertices(capacity_lower,capacity_upper,soc_min,soc_max,
        reported_energy,relative_meter_error,report_clip_lower,report_clip_upper)
    c,e=vertices[:,0],vertices[:,1];retained=retention*e
    need=float(np.max(soc_min*c-retained))
    charge_min=max(0.,need/(charge_efficiency_lower*time_step_hours))
    charge_max=min(charge_power_limit,float(np.min(soc_max*c-retained))/(charge_efficiency_upper*time_step_hours))
    discharge_max=min(discharge_power_limit,discharge_efficiency_lower*float(np.min(retained-soc_min*c))/time_step_hours)
    # Maintenance charge can be strictly necessary at the lower boundary.
    # Such a state set admits no zero/discharge action. Do not silently clamp
    # an empty robust set into a supposedly safe zero-power command.
    lower=charge_min if need>0 else -max(0.,discharge_max)
    if lower>charge_max+1e-10:
        raise ValueError('no common unclipped command for the declared uncertainty set')
    return StorageCommandInterval(float(lower),float(max(lower,charge_max)),vertices,float(time_step_hours))

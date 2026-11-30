"""Independent one-variable LP and extremal witnesses for the analytic interval."""
import unittest
import numpy as np
from scipy.optimize import linprog
from src.safety.storage_realizability import realizable_power_interval
from tests.test_storage_realizability import parameters


def branch_range(p,vertices,charge):
    c,e=vertices.T;dt=p['time_step_hours'];rho=p['retention']
    if charge:
        a=np.r_[-np.full(len(c),dt*p['charge_efficiency_lower']),np.full(len(c),dt*p['charge_efficiency_upper'])]
        limit=p['charge_power_limit']
    else:
        a=np.r_[np.full(len(c),dt/p['discharge_efficiency_lower']),-np.full(len(c),dt/.95)]
        limit=p['discharge_power_limit']
    b=np.r_[rho*e-p['soc_min']*c,p['soc_max']*c-rho*e]
    lower=linprog([1.],A_ub=a[:,None],b_ub=b,bounds=[(0.,limit)],method='highs')
    upper=linprog([-1.],A_ub=a[:,None],b_ub=b,bounds=[(0.,limit)],method='highs')
    if not lower.success or not upper.success:return None
    return (lower.x[0],upper.x[0]) if charge else (-upper.x[0],-lower.x[0])


def worst_energy_exceedance(p,vertices,power):
    c,e=vertices.T;result=0.
    for ec in [p['charge_efficiency_lower'],p['charge_efficiency_upper']]:
        for ed in [p['discharge_efficiency_lower'],.95]:
            energy=p['retention']*e+p.get('time_step_hours',1.)*(ec*max(power,0)-max(-power,0)/ed)
            result=max(result,float(np.maximum(p['soc_min']*c-energy,energy-p['soc_max']*c).max()))
    return result


class StorageIntervalMaximalityTests(unittest.TestCase):
    def test_closed_form_equals_independent_lp_including_clipped_reports(self):
        for dt in [.25,1.,2.]:
            for report in [1.,1.05,1.5,3.,5.,6.8,8.5,9.]:
                with self.subTest(dt=dt,report=report):
                    p=parameters(reported_energy=report,time_step_hours=dt);r=realizable_power_interval(**p)
                    branches=[b for b in [branch_range(p,r.state_vertices,False),branch_range(p,r.state_vertices,True)] if b is not None]
                    self.assertTrue(branches)
                    self.assertAlmostEqual(r.minimum_signed_power,min(b[0] for b in branches),places=8)
                    self.assertAlmostEqual(r.maximum_signed_power,max(b[1] for b in branches),places=8)

    def test_power_outside_each_non_nameplate_endpoint_has_a_state_witness(self):
        for report in [1.,1.05,1.5,3.,5.,6.8,8.5,9.]:
            p=parameters(reported_energy=report);r=realizable_power_interval(**p)
            if r.minimum_signed_power>-p['discharge_power_limit']+1e-8:
                self.assertGreater(worst_energy_exceedance(p,r.state_vertices,r.minimum_signed_power-1e-5),1e-7)
            if r.maximum_signed_power<p['charge_power_limit']-1e-8:
                self.assertGreater(worst_energy_exceedance(p,r.state_vertices,r.maximum_signed_power+1e-5),1e-7)

    def test_saturated_report_uses_inequality_not_falsely_exact_energy(self):
        r=realizable_power_interval(**parameters(reported_energy=1.))
        self.assertLess(r.state_vertices[:,1].min(),1.)
        self.assertGreater(r.minimum_signed_power,0.)
        self.assertFalse(r.contains(0.))


if __name__=='__main__':unittest.main()

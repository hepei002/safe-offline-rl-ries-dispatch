from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
from scipy.optimize import OptimizeResult
from src.optimization.refining_assembly_v21 import RefiningAssemblyV21


class RefiningAssemblyV21Tests(unittest.TestCase):
    def small(self):
        a=RefiningAssemblyV21();x=a.variable(0.,1.);b=a.variable(0.,1.,1)
        a.add({x:1.},lo=.7);return a,x,b

    def candidate(self,x,b=0.):
        return OptimizeResult(success=True,status=0,message='Optimal native candidate',x=np.array([x,b]),fun=x,mip_gap=0.)

    def test_rejected_continuous_residual_is_repaired_not_tolerance_relaxed(self):
        a,x,b=self.small()
        with patch('src.optimization.audited_assembly.milp',return_value=self.candidate(.7-5.4e-7)):
            r=a.solve({x:1.})
        self.assertTrue(r.success);self.assertEqual(r.solver_kind,'MILP+LP')
        self.assertGreater(r.native_primal_rejection['physical_row_max'],1e-7)
        self.assertLessEqual(r.residuals['physical_row_max'],1e-7)
        self.assertAlmostEqual(r.x[x],.7)
        self.assertEqual([h['kind'] for h in a.history],['MILP','LP'])
        self.assertFalse(a.history[0]['success']);self.assertTrue(a.history[1]['success'])

    def test_integer_error_is_not_silently_rounded_into_a_certificate(self):
        a,x,b=self.small()
        with patch('src.optimization.audited_assembly.milp',return_value=self.candidate(.7,.2)):
            r=a.solve({x:1.})
        self.assertFalse(r.success);self.assertEqual(len(a.history),1)

    def test_no_extra_solve_for_valid_candidate_or_continuous_branch(self):
        a,x,b=self.small();r=a.solve({x:1.})
        self.assertTrue(r.success);self.assertEqual(len(a.history),1)
        r=a.solve({x:1.},fixed={b:0.},continuous=True)
        self.assertTrue(r.success);self.assertEqual(len(a.history),2)
        self.assertEqual(a.history[-1]['kind'],'LP')

    def test_genuine_infeasibility_is_not_refined(self):
        a,x,b=self.small();a.add({x:1.},up=.3);r=a.solve({x:1.})
        self.assertFalse(r.success);self.assertEqual(r.status,2);self.assertEqual(len(a.history),1)

    def test_failed_or_still_invalid_lp_is_never_accepted(self):
        a,x,b=self.small()
        with patch('src.optimization.audited_assembly.milp',return_value=self.candidate(.7-5.4e-7)),patch('src.optimization.audited_assembly.linprog',return_value=self.candidate(.7-5.4e-7)):
            r=a.solve({x:1.})
        self.assertFalse(r.success);self.assertTrue(r.refinement_attempted)
        self.assertEqual(len(a.history),2);self.assertFalse(a.history[-1]['success'])

    def test_actual_frozen_rejected_matrix(self):
        path=Path(__file__).parent/'fixtures/credible_v2_rejected_mip.npz'
        d=np.load(path);a=RefiningAssemblyV21()
        a.lo=d['lo'].tolist();a.up=d['hi'].tolist();a.integer=d['integer'].tolist()
        for row,lo,hi in zip(d['A'],d['lb'],d['ub']):a.add({int(i):float(row[i]) for i in np.flatnonzero(row)},float(lo),float(hi))
        candidate=OptimizeResult(success=True,status=0,message='Frozen native candidate',x=d['x'].copy(),fun=float(d['c']@d['x']),mip_gap=0.)
        with patch('src.optimization.audited_assembly.milp',return_value=candidate):r=a.solve({int(i):float(d['c'][i]) for i in np.flatnonzero(d['c'])})
        self.assertTrue(r.success);self.assertLessEqual(r.residuals['physical_row_max'],1e-7)
        self.assertGreater(r.native_primal_rejection['physical_row_max'],5e-7)
        self.assertLess(abs(r.fixed_mode_objective_change),1e-3)


if __name__=='__main__':unittest.main()

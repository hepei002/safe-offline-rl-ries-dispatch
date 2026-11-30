"""V2.1: a fixed-integer LP may repair a rejected near-feasible MIP candidate.

No row, bound, objective or acceptance tolerance is relaxed. Native rejected
solutions stay in the solve history. A repaired reference is a verified
feasible economic reference, not a claim of exact global optimality.
"""
import time
import numpy as np
from src.optimization.audited_assembly import AuditedAssembly


class RefiningAssemblyV21(AuditedAssembly):
    def solve(self,objective,extra=(),upper_overrides=None,fixed=None,continuous=False,time_limit_s=60.):
        tic=time.perf_counter()
        result=super().solve(objective,extra,upper_overrides,fixed,continuous,time_limit_s)
        if continuous or result.success or result.x is None:return result
        report=result.residuals
        if (not str(result.message).startswith('post-solve primal audit rejected solution:')
                or not np.isfinite(result.x).all()
                or report.get('integrality_max',np.inf)>1e-7
                or report.get('physical_row_max',np.inf)>1e-5
                or report.get('bound_max',np.inf)>1e-5
                or report.get('cost_row_max',np.inf)>1e-3):return result
        remaining=time_limit_s-(time.perf_counter()-tic)
        if remaining<=0:return result
        fixed_modes=dict(fixed or {})
        for i,integer in enumerate(self.integer):
            if integer:fixed_modes[i]=float(np.rint(result.x[i]))
        native_record=self.history[-1]
        native_record['purpose']='native_candidate_rejected_before_refinement'
        native_record['native_mip_gap']=result.get('mip_gap')
        native_record['native_objective']=float(result.fun)
        repaired=super().solve(objective,extra,upper_overrides,fixed_modes,True,remaining)
        self.history[-1]['purpose']='fixed_mode_primal_refinement'
        if not repaired.success:
            result['refinement_attempted']=True
            result['refinement_failure']=str(repaired.message)
            result['elapsed_ms']=(time.perf_counter()-tic)*1000
            return result
        repaired['solver_kind']='MILP+LP'
        repaired['native_primal_rejection']=report
        repaired['native_objective']=float(result.fun)
        repaired['fixed_mode_objective_change']=float(repaired.fun-result.fun)
        repaired['elapsed_ms']=(time.perf_counter()-tic)*1000
        self.history[-1]['objective_change_from_native']=repaired.fixed_mode_objective_change
        return repaired

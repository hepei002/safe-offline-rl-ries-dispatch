"""Audited LP/MILP adapter: solver success alone is not a certificate."""
import time
import numpy as np
from scipy.optimize import milp,linprog,Bounds,LinearConstraint
from scipy.sparse import coo_matrix,vstack
from src.optimization.credible_storage_dispatch import Assembly


class AuditedAssembly(Assembly):
    def __init__(self):
        super().__init__();self.history=[]
    def packed(self,extra=(),fixed=None,upper_overrides=None):
        rows=self.rows+[e[0] for e in extra];lower=np.asarray(self.lb+[e[1] for e in extra]);upper=np.asarray(self.ub+[e[2] for e in extra])
        ri=[];ci=[];values=[]
        for j,row in enumerate(rows):
            for i,v in row.items():
                if v:ri.append(j);ci.append(i);values.append(v)
        matrix=coo_matrix((values,(ri,ci)),shape=(len(rows),len(self.lo))).tocsc()
        lo=np.asarray(self.lo).copy();hi=np.asarray(self.up).copy()
        for i,v in (upper_overrides or {}).items():hi[i]=v
        for i,v in (fixed or {}).items():lo[i]=hi[i]=v
        cost_rows=np.zeros(len(rows),bool)
        for j,e in enumerate(extra):cost_rows[len(self.rows)+j]=len(e)>3 and e[3]=='cost'
        return matrix,lower,upper,lo,hi,cost_rows

    def residuals(self,x,extra=(),fixed=None,upper_overrides=None):
        matrix,lb,ub,lo,hi,cost_rows=self.packed(extra,fixed,upper_overrides)
        x=np.asarray(x,float)
        if x.shape!=(len(lo),) or not np.isfinite(x).all():return dict(valid=False,reason='nonfinite/wrong-width solution')
        value=matrix@x;violation=np.maximum(np.maximum(lb-value,value-ub),0.)
        physical=float(violation[~cost_rows].max(initial=0.));money=float(violation[cost_rows].max(initial=0.))
        bounds=float(np.maximum(np.maximum(lo-x,x-hi),0.).max(initial=0.))
        integer=np.asarray(self.integer).astype(bool)
        discrete=float(np.abs(x[integer]-np.rint(x[integer])).max(initial=0.))
        return dict(valid=physical<=1e-7 and bounds<=1e-7 and discrete<=1e-7 and money<=1e-4,
            physical_row_max=physical,cost_row_max=money,bound_max=bounds,integrality_max=discrete,
            variables=len(lo),rows=len(lb))

    def solve(self,objective,extra=(),upper_overrides=None,fixed=None,continuous=False,time_limit_s=60.):
        tic=time.perf_counter();matrix,lb,ub,lo,hi,cost_rows=self.packed(extra,fixed,upper_overrides)
        c=np.zeros(len(lo))
        for i,v in objective.items():c[i]=v
        if continuous:
            discrete=np.asarray(self.integer).astype(bool)
            if not np.array_equal(lo[discrete],hi[discrete]):raise ValueError('LP solve requires every direction binary to be fixed, not relaxed')
            eq=np.isfinite(lb)&np.isfinite(ub)&(lb==ub);upper=np.isfinite(ub)&~eq;lower=np.isfinite(lb)&~eq
            inequality=vstack([matrix[upper],-matrix[lower]],format='csc')
            rhs=np.r_[ub[upper],-lb[lower]]
            result=linprog(c,A_ub=inequality,b_ub=rhs,A_eq=matrix[eq],b_eq=lb[eq],bounds=list(zip(lo,hi)),method='highs',
                options=dict(time_limit=float(time_limit_s),primal_feasibility_tolerance=1e-8,dual_feasibility_tolerance=1e-8))
        else:
            result=milp(c,integrality=self.integer,bounds=Bounds(lo,hi),constraints=LinearConstraint(matrix,lb,ub),
                options=dict(time_limit=float(time_limit_s),mip_rel_gap=1e-9))
        result['solver_kind']='LP' if continuous else 'MILP';result['elapsed_ms']=(time.perf_counter()-tic)*1000
        if result.success:
            report=self.residuals(result.x,extra,fixed,upper_overrides);result['residuals']=report
            if not report['valid']:
                result.success=False;result.status=4;result.message='post-solve primal audit rejected solution: '+str(report)
        else:result['residuals']=dict(valid=False,reason=str(result.message))
        self.history.append(dict(kind=result.solver_kind,success=bool(result.success),status=int(result.status),
            elapsed_ms=float(result.elapsed_ms),residuals=result.residuals))
        return result

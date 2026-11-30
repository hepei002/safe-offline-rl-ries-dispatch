"""Reproduce the frozen German V2 rejection and preserve its exact matrix.

Instrumentation is process-local and never changes the frozen source files.
No rejected solution is passed to the plant or counted as an accepted result.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import scripts.evaluate_credible_v2 as runner
from scripts.credible_case_io import case_inputs,sha
from src.safety.credible_controller_v2 import CredibleControllerV2
from src.optimization.audited_assembly import AuditedAssembly
from src.optimization.credible_planning_v2 import PlanningFailure
from src.experiments.model_mismatch import MismatchSpec
from src.safety.robust_backup import RobustEnvelope
from src.shift.protocols import load_shift_protocol,scenario_by_name,apply_shift_protocol


def main():
    root=ROOT/'results/jes_rebuild/credible_v2_expanded/germany_2018_noise00'
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for section in ['source_sha256','checkpoint_sha256']:
        for name,digest in protocol[section].items():
            if sha(ROOT/name)!=digest:raise ValueError('frozen dependency changed '+name)
    out=ROOT/'analysis/credible_v2_failure_20180209';out.mkdir(parents=True,exist_ok=True)
    context={};events=[];native=AuditedAssembly.solve
    class TracedController(CredibleControllerV2):
        def action(self,nominal,**kwargs):
            context['step']=nominal.current_step;context['strategy']=self.strategy
            context['initial_admitted']=self.initial_admitted
            return super().action(nominal,**kwargs)
    def monitored(self,objective,extra=(),upper_overrides=None,fixed=None,continuous=False,time_limit_s=60.):
        r=native(self,objective,extra,upper_overrides,fixed,continuous,time_limit_s)
        if not r.success and r.x is not None and r.residuals.get('valid') is False:
            a,lb,ub,lo,hi,cost_rows=self.packed(extra,fixed,upper_overrides)
            value=a@r.x;violation=np.maximum(np.maximum(lb-value,value-ub),0.)
            bad=np.flatnonzero(violation>1e-9)
            event=dict(context,status=int(r.status),message=str(r.message),kind=r.solver_kind,
                residuals=r.residuals,objective=float(r.fun),dual_bound=r.get('mip_dual_bound'),mip_gap=r.get('mip_gap'),
                rows=[dict(index=int(j),value=float(value[j]),lower=float(lb[j]),upper=float(ub[j]),
                    violation=float(violation[j]),coefficients={str(i):float(v) for i,v in zip(a.getrow(j).indices,a.getrow(j).data)}) for j in bad])
            index=len(events);events.append(event)
            c=np.zeros(len(lo))
            for i,v in objective.items():c[i]=v
            np.savez_compressed(out/f'rejected_matrix_{index:02d}.npz',A=a.toarray(),lb=lb,ub=ub,lo=lo,hi=hi,
                integer=np.array(self.integer),x=r.x,c=c,cost_rows=cost_rows)
        return r
    runner.CredibleControllerV2=TracedController;AuditedAssembly.solve=monitored
    source,system,_,_=case_inputs('germany_2018');start=pd.Timestamp('2018-02-09',tz='UTC')
    nominal,_=apply_shift_protocol(source.loc[start:start+pd.Timedelta(hours=23)],scenario_by_name(load_shift_protocol(),'cold_wave'))
    cfg=protocol['configuration'];cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    shared=yaml.safe_load((ROOT/cfg['uncertainty_reference']).read_text(encoding='utf-8'));envelope=RobustEnvelope(**shared['envelope'])
    spec=next(MismatchSpec(**x) for x in protocol['mismatch_specs'] if x['name']=='compound_mismatch')
    try:runner.run_episode(nominal,system,cost,spec,'mpc','none',None,0,envelope,cfg)
    except PlanningFailure as error:
        if not events:raise
        report=dict(status='REPRODUCED frozen V2 failure; rejected action was not executed',case='germany_2018',
            start_utc=start.isoformat(),scenario='cold_wave',mismatch=spec.name,mode='mpc',noise_seed=0,
            protocol_sha256=sha(root/'protocol.json'),diagnostic_source_sha256=sha(Path(__file__)),
            error=str(error),events=events,scope='Diagnostic instrumentation only, not a replacement experiment or a completed episode.')
        (out/'failure.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(json.dumps(report,indent=2));return
    raise AssertionError('the frozen failing case unexpectedly completed; inspect source/runtime identity')


if __name__=='__main__':main()

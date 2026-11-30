"""Keep the V2 physical model; replace only its audited solver adapter."""
from src.optimization.credible_problem_v2 import build_credible_problem as build_v2
from src.optimization.refining_assembly_v21 import RefiningAssemblyV21


def build_credible_problem(*args,**kwargs):
    problem=build_v2(*args,**kwargs)
    original=problem.assembly
    if original.history:raise ValueError('replace the adapter before any optimization')
    adapter=RefiningAssemblyV21()
    for name in ['lo','up','integer','rows','lb','ub']:
        setattr(adapter,name,getattr(original,name))
    problem.assembly=adapter
    return problem

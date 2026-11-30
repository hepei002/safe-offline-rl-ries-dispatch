"""Run the unchanged controller contract tests against the V2.1 adapter."""
from unittest.mock import patch
import tests.test_credible_v2 as contract
from src.safety.credible_controller_v21 import CredibleControllerV21
from src.optimization.credible_problem_v21 import build_credible_problem


class CredibleV21ControllerTests(contract.CredibleV2Tests):
    def setUp(self):
        for name,value in [('CredibleControllerV2',CredibleControllerV21),('build_credible_problem',build_credible_problem)]:
            p=patch.object(contract,name,value);p.start();self.addCleanup(p.stop)

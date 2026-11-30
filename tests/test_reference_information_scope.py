import unittest
import pandas as pd
from scripts.audit_reference_information_scope import calendar_information,preview_hours


class ReferenceInformationTests(unittest.TestCase):
    def test_execution_separation_does_not_prove_preview_separation(self):
        plan=pd.DataFrame([
            dict(start_utc='2018-01-01T00:00:00+00:00',split='training',quality='mixed',policy='rolling_mpc'),
            dict(start_utc='2018-01-02T00:00:00+00:00',split='validation',quality='expert',policy='perfect_information_lp')])
        r,spans=calendar_information(plan)
        self.assertEqual(r['years'],[2018]);self.assertEqual(r['executed_hour_intersection'],0)
        self.assertEqual(spans.validation_covariate_hours.iloc[0],23)

    def test_expert_does_not_inherit_47h_loader_span(self):
        self.assertEqual(preview_hours('perfect_information_lp'),24)
        self.assertEqual(preview_hours('noisy_rolling_mpc'),47)
        with self.assertRaises(ValueError):preview_hours('unknown')


if __name__=='__main__':unittest.main()

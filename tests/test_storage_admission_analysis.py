import unittest
import pandas as pd
from src.experiments.storage_admission_analysis import paired_cost_contrasts


class AdmissionContrastTests(unittest.TestCase):
    def frame(self):
        rows=[]
        for bf in [1.,2.]:
            for bound in [0.,.09]:
                rows.append(dict(case='unit',scenario='id',start_utc='2018-01-01',battery_factor=bf,
                    thermal_factor=1.,meter_bound=bound,reference_upper_cost_eur=100.-10*(bf-1)+bound*100,
                    plan_available=True,hard_admitted=True,solver_failure=False,restoration_infeasible_reported=False))
        return pd.DataFrame(rows)

    def test_contrasts_hold_the_other_axis_and_condition_fixed(self):
        result=paired_cost_contrasts(self.frame())
        row=result.loc[result.battery_factor.eq(2)&result.meter_bound.eq(.09)].iloc[0]
        self.assertAlmostEqual(row.size_change_percent,-1000/109)
        self.assertAlmostEqual(row.meter_change_percent,10.)

    def test_unavailable_reference_does_not_turn_into_zero_or_saving(self):
        f=self.frame();f.loc[f.battery_factor.eq(1),'hard_admitted']=False
        result=paired_cost_contrasts(f)
        self.assertTrue(result.size_change_percent.isna().all())

    def test_duplicates_reject(self):
        f=self.frame()
        with self.assertRaises(ValueError):paired_cost_contrasts(pd.concat([f,f.iloc[[0]]]))


if __name__=='__main__':unittest.main()

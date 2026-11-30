import unittest
import numpy as np
import pandas as pd
from scripts.qualify_bdg2_candidate import training_coverage


class Bdg2QualificationTests(unittest.TestCase):
    def test_evaluation_year_never_enters_qualification(self):
        index=pd.date_range('2016-01-01','2018-01-01',freq='h',inclusive='left')
        e=pd.Series(1.,index=index);h=e.copy();before=training_coverage(e,h,2016)
        h.loc['2017']=np.nan;e.loc['2017']=-999
        self.assertEqual(training_coverage(e,h,2016),before)
        self.assertEqual(before,(1.,1.))

    def test_missing_or_negative_training_values_count_against_coverage(self):
        index=pd.date_range('2016-01-01','2017-01-01',freq='h',inclusive='left')
        e=pd.Series(1.,index=index);h=e.copy();h.loc['2016-02']=np.nan
        overall,monthly=training_coverage(e,h,2016)
        self.assertLess(overall,.95);self.assertEqual(monthly,0.)
        h=e.copy();h.iloc[0]=-1
        self.assertLess(training_coverage(e,h,2016)[0],1.)
        with self.assertRaises(ValueError):training_coverage(e,h,2017)


if __name__=='__main__':unittest.main()

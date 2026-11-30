import unittest
import pandas as pd
from scripts.train_epsr_reference_td3bc import calendar_split

class CalendarSplitTests(unittest.TestCase):
    def test_same_date_cannot_cross_quality_split(self):
        frame=pd.DataFrame({'utc_timestamp':list(pd.date_range('2018-01-01',periods=10,tz='UTC'))*2,
                            'quality':['expert']*10+['mixed']*10})
        train,val,days=calendar_split(frame)
        self.assertEqual(len(days),2)
        self.assertFalse(set(train.utc_timestamp).intersection(val.utc_timestamp))
        self.assertEqual(set(val.quality),{'expert','mixed'})

    def test_deployment_year_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'2018 only'):
            calendar_split(pd.DataFrame({'utc_timestamp':['2019-01-01']}))

if __name__=='__main__':unittest.main()

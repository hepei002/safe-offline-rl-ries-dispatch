import unittest
import numpy as np
import pandas as pd
from scripts.build_bdg2_clock_views import source_to_utc, aggregate_meters, make_view, episode_eligibility


class BDG2ClockViewTests(unittest.TestCase):
    def test_civil_unresolvable_hours_are_not_invented(self):
        index = pd.DatetimeIndex(['2016-03-27 01:00', '2016-10-30 01:00'])
        self.assertEqual(source_to_utc(index, 'civil_Europe_London').isna().sum(), 2)
        self.assertFalse(source_to_utc(index, 'fixed_standard_GMT').isna().any())

    def test_weather_remains_standard_clock_in_both_views(self):
        index=pd.date_range('2016-07-01', periods=24, freq='h')
        e=pd.DataFrame({'a':np.arange(24)+100.}, index=index)
        meters=aggregate_meters(e,e)
        weather=pd.DataFrame({'airTemperature':np.arange(24)},index=index)
        fixed,_=make_view(meters,weather,'fixed_standard_GMT')
        civil,_=make_view(meters,weather,'civil_Europe_London')
        stamp=pd.Timestamp('2016-07-01 04:00',tz='UTC')
        self.assertEqual(fixed.loc[stamp,'airTemperature'],4)
        self.assertEqual(civil.loc[stamp,'airTemperature'],4)
        self.assertAlmostEqual(fixed.loc[stamp,'electric_load_mw'],.104)
        self.assertAlmostEqual(civil.loc[stamp,'electric_load_mw'],.105)

    def test_no_partial_building_sum_or_negative_imputation(self):
        index=pd.date_range('2016-01-01',periods=3,freq='h')
        e=pd.DataFrame({'a':[1000.,np.nan,1000.],'b':[1000.,1000.,-1.]},index=index)
        h=pd.DataFrame({'a':[1000.]*3,'b':[1000.]*3},index=index)
        f=aggregate_meters(e,h)
        self.assertEqual(f.electric_load_mw.iloc[0],2.)
        self.assertTrue(f.electric_load_mw.iloc[1:].isna().all())
        np.testing.assert_allclose(f.heat_load_mw_th,2.)

    def test_missing_hour_excludes_daily_episode_without_filling(self):
        index=pd.date_range('2017-01-01',periods=48,freq='h',tz='UTC')
        f=pd.DataFrame({'input_complete':True},index=index)
        f.loc[index[5],'input_complete']=False
        cal=episode_eligibility(f,2017)
        self.assertFalse(cal.iloc[0].eligible)
        self.assertTrue(cal.iloc[1].eligible)
        self.assertEqual(cal.eligible.sum(),1)
        with self.assertRaises(ValueError):episode_eligibility(f,2017,24,48)


if __name__=='__main__':unittest.main()

from copy import deepcopy
import unittest
import numpy as np
import pandas as pd
import yaml
from scripts.prepare_bdg2_case import training_peaks,modeled_system,development_calendar,ROOT


class BDG2CaseTests(unittest.TestCase):
    def test_calibration_ignores_reserved_year_and_uses_source_not_clock_peaks(self):
        index=pd.DatetimeIndex(['2016-01-01','2016-10-30 01:00','2017-01-01'])
        f=pd.DataFrame({prefix+str(b):[100.,1000.,1.e8] for prefix in ['electric_kwh__','heat_kwh__'] for b in range(3)},index=index)
        self.assertEqual(training_peaks(f),(3.,3.))
        f.loc[index[-1],:]=0.
        self.assertEqual(training_peaks(f),(3.,3.))

    def test_equipment_units_and_zero_unmeasured_generation(self):
        s=yaml.safe_load((ROOT/'configs/bdg2_case_development.yaml').read_text(encoding='utf-8'))['modeled_equipment']
        template=yaml.safe_load((ROOT/'configs/system.yaml').read_text(encoding='utf-8'));old=deepcopy(template)
        system=modeled_system(template,(2.,1.),s)
        self.assertEqual(template,old)
        self.assertAlmostEqual(system['battery']['energy_capacity_mwh'],1.6)
        self.assertAlmostEqual(system['battery']['charge_power_mw'],.8)
        self.assertAlmostEqual(system['thermal_storage']['energy_capacity_mwh_th'],2.)
        self.assertAlmostEqual(system['chp']['electric_capacity_mw'],.7/1.2)
        self.assertEqual(system['renewables']['photovoltaic']['capacity_mw'],0.)
        self.assertEqual(system['renewables']['wind']['capacity_mw'],0.)

    def test_calendar_never_uses_reserved_year_or_performance(self):
        dates=pd.date_range('2016-01-01','2017-12-31',freq='D',tz='UTC')
        f=pd.DataFrame(dict(year_utc=dates.year,start_utc=[x.isoformat() for x in dates],eligible_under_both=True))
        chosen=development_calendar(f)
        self.assertEqual(len(chosen),36)
        self.assertEqual({pd.Timestamp(x).year for x in chosen},{2016})
        self.assertEqual({pd.Timestamp(x).day for x in chosen},{1,11,21})
        f.loc[f.year_utc.eq(2017),'eligible_under_both']=False
        self.assertEqual(development_calendar(f),chosen)


if __name__=='__main__':unittest.main()

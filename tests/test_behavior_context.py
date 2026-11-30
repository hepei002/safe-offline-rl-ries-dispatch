import unittest
import numpy as np
import pandas as pd
from scripts.diagnose_behavior_context import context_features
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config


class BehaviorContextTests(unittest.TestCase):
    def inputs(self):
        f=synthetic_frame(48);f.index=pd.date_range('2018-01-01',periods=48,freq='h',tz='UTC')
        rows=pd.DataFrame({'utc_timestamp':[f.index[0].isoformat(),f.index[23].isoformat()],'step':[0,23]})
        return rows,f,tiny_system_config()

    def test_future_mask_never_observes_next_day(self):
        rows,f,s=self.inputs();x,n=context_features(rows,f,s)
        self.assertEqual(x.shape,(2,144));self.assertEqual(len(n),144)
        changed=f.copy();changed.iloc[24:]*=100
        np.testing.assert_array_equal(context_features(rows,changed,s)[0],x)
        self.assertEqual(x[1,5],1.)
        self.assertTrue((x[1,6:]==0).all())

    def test_allowed_future_changes_features_and_missing_values_rejected(self):
        rows,f,s=self.inputs();x,_=context_features(rows,f,s)
        changed=f.copy();changed.iloc[1,changed.columns.get_loc('heat_load_mw_th')]+=1
        self.assertFalse(np.array_equal(x,context_features(rows,changed,s)[0]))
        with self.assertRaises(ValueError):context_features(rows,f.drop(f.index[1]),s)

    def test_foreign_year_and_bad_step_rejected(self):
        rows,f,s=self.inputs();rows.loc[0,'utc_timestamp']='2019-01-01T00:00:00Z'
        with self.assertRaises(ValueError):context_features(rows,f,s)
        rows,f,s=self.inputs();rows.loc[0,'step']=1
        with self.assertRaises(ValueError):context_features(rows,f,s)


if __name__=='__main__':unittest.main()

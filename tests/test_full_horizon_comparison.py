import unittest
from copy import deepcopy
import pandas as pd
from scripts.analyze_physical_full_horizon import validate_shared_information,paired_contrast,METRICS


class FullHorizonComparisonTests(unittest.TestCase):
    def test_permission_and_implementation_drift_rejected(self):
        fields=['seeds','scenarios','envelope','storage_capacity_lower_factor',
                'information_contract','forecast_provenance','dataset_calendar']
        base=dict(starts=['2018-01-01'],mismatch_specs=[{'name':'matched'}],
                  configuration={k:'fixed' for k in fields},source_sha256={'core.py':'hash'})
        new=deepcopy(base);validate_shared_information(base,new)
        new['configuration']['information_contract']='actual future'
        with self.assertRaises(ValueError):validate_shared_information(base,new)
        new=deepcopy(base);new['source_sha256']['core.py']='different'
        with self.assertRaises(ValueError):validate_shared_information(base,new)

    def test_paired_differences_keep_case_identity(self):
        rows=[]
        for day in ['2018-01-01','2018-02-01']:
            for mode,value in [('bounded_6h',10.),('bounded_24h',9.)]:
                rows.append(dict(seed=0,scenario='id',start_utc=day,mismatch='matched',mode=mode,
                                 **{m:value for m in METRICS}))
        frame=pd.DataFrame(rows);effect=paired_contrast(frame,'bounded_24h','bounded_6h').iloc[0]
        self.assertEqual(effect.paired_episodes,2)
        self.assertEqual(effect.settled_cost_eur_difference_mean,-1.)
        with self.assertRaises(ValueError):paired_contrast(frame.iloc[1:],'bounded_24h','bounded_6h')


if __name__=='__main__':unittest.main()

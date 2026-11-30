import unittest
import pandas as pd
from scripts.analyze_physical_backup_development import validate_grid,paired_effects,METRICS


class BackupAnalysisTests(unittest.TestCase):
    def fixture(self):
        modes={'nominal_1h':{},'nominal_6h':{},'bounded_1h':{},'bounded_6h':{}}
        protocol=dict(configuration=dict(seeds=[0],scenarios=['id'],modes=modes),
                      starts=['2018-01-01','2018-02-01'],mismatch_specs=[{'name':'matched'}])
        rows=[]
        for day in protocol['starts']:
            for i,mode in enumerate(modes):
                rows.append(dict(seed=0,scenario='id',start_utc=day,mismatch='matched',mode=mode,
                    **{m:(float(i) if m.endswith('cost_eur') else 0.) for m in METRICS}))
        return pd.DataFrame(rows),protocol

    def test_complete_and_explicit_partial_grid(self):
        frame,p=self.fixture();self.assertEqual(validate_grid(frame,p,complete=True),8)
        validate_grid(frame.iloc[:4],p,complete=False)
        with self.assertRaises(ValueError):validate_grid(frame.iloc[:4],p,complete=True)
        with self.assertRaises(ValueError):validate_grid(frame.iloc[:3],p,complete=False)

    def test_undeclared_or_duplicated_cases_rejected(self):
        frame,p=self.fixture()
        with self.assertRaises(ValueError):validate_grid(pd.concat([frame,frame.iloc[:1]]),p,complete=False)
        frame.loc[0,'seed']=99
        with self.assertRaises(ValueError):validate_grid(frame,p,complete=False)

    def test_paired_direction_and_missing_comparator(self):
        frame,p=self.fixture();effects=paired_effects(frame)
        row=effects[effects.contrast=='bounded_1h minus nominal_1h'].iloc[0]
        self.assertEqual(row.settled_cost_eur_difference_mean,2.)
        with self.assertRaises(ValueError):paired_effects(frame.iloc[1:])


if __name__=='__main__':unittest.main()

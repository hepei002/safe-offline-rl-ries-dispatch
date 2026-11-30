import unittest
import pandas as pd
from scripts.analyze_reference_yearround_v2 import check_checkpoint_grid
from scripts.train_reference_yearround_v2 import validate_split
from scripts.generate_epsr_yearround_offline import calendar_plan
from tests import test_yearround_offline_plan as yearround_fixture


class ReferenceYearroundProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol=dict(algorithm='bc',data_regime='expert_mixed',
            configuration=dict(final_required_seeds=[0,1],checkpoints=[1000,5000]),
            development_starts=['2018-01-01T00:00:00+00:00','2018-07-01T00:00:00+00:00'])
        self.frame=pd.DataFrame([dict(algorithm='bc',data_regime='expert_mixed',seed=s,training_steps=u,start_utc=d)
            for s in [0,1] for u in [1000,5000] for d in self.protocol['development_starts']])

    def test_complete_grid_and_missing_seed_refusal(self):
        check_checkpoint_grid(self.frame,self.protocol,complete=True)
        with self.assertRaises(ValueError):check_checkpoint_grid(self.frame[self.frame.seed==0],self.protocol,complete=True)

    def test_partial_checkpoint_and_duplicate_refused(self):
        for frame in [self.frame.iloc[1:],pd.concat([self.frame,self.frame.iloc[:1]])]:
            with self.assertRaises(ValueError):check_checkpoint_grid(frame,self.protocol)

    def test_foreign_seed_and_year_refused(self):
        for column,value in [('seed',17),('start_utc','2019-01-01T00:00:00+00:00')]:
            frame=self.frame.copy();frame.loc[0,column]=value
            with self.assertRaises(ValueError):check_checkpoint_grid(frame,self.protocol)

    def test_actual_calendar_plan_creates_exact_shared_date_splits(self):
        fixture=yearround_fixture.YearroundOfflinePlanTests();fixture.setUp();plan=calendar_plan(fixture.config)
        rows=[]
        for r in plan.itertuples():
            for stamp in pd.date_range(r.start_utc,periods=24,freq='h'):
                rows.append(dict(quality=r.quality,utc_timestamp=stamp.isoformat(),development_split=r.split))
        frame=pd.DataFrame(rows)
        for regime,expected in [('expert_mixed',(4608,1152)),('expert_only',(3456,864))]:
            train,val,starts=validate_split(frame,regime)
            self.assertEqual((len(train),len(val)),expected);self.assertEqual(len(starts),36)
        broken=frame.copy();broken.loc[0,'utc_timestamp']='2019-01-01T00:00:00+00:00'
        with self.assertRaises(ValueError):validate_split(broken,'expert_mixed')

if __name__=='__main__':unittest.main()

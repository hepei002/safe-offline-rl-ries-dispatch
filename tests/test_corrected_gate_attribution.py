from copy import deepcopy
import unittest
import numpy as np
import pandas as pd
from scripts.evaluate_corrected_gate_attribution import monthly_starts,risk_training_reference,run_gate_episode,MeasuredRampBackup
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from src.experiments.model_mismatch import MismatchSpec
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class Policy:
    def predict(self,obs):return np.array([0.,0.,0.,0.],dtype=np.float32)
class Risk:
    def pre_action_thresholds(self):return 1.,2.
    def score_pre_action_array(self,obs,raw):return 1.5


class CorrectedGateAttributionTests(unittest.TestCase):
    def test_dates_selected_by_calendar_not_performance(self):
        f=pd.DataFrame([dict(split='validation',start_utc=f'2018-{m:02d}-{d:02d}T00:00:00+00:00')
                        for m in range(1,13) for d in [11,15,19]])
        chosen=monthly_starts(f)
        self.assertEqual(len(chosen),12);self.assertTrue(all(pd.Timestamp(s).day==11 for s in chosen))
        f.loc[0,'start_utc']='2019-01-11T00:00:00+00:00'
        with self.assertRaises(ValueError):monthly_starts(f)

    def test_risk_fit_excludes_unsafe_validation_not_unsafe_training(self):
        f=pd.DataFrame(dict(development_split=['training']*3456+['validation'],
            utc_timestamp=['2018-01-01T00:00:00+00:00']*3457,
            quality=['expert']*3457,hard_safety_cost=[0.]*3456+[99.]))
        self.assertEqual(len(risk_training_reference(f)),3456)
        f.loc[0,'hard_safety_cost']=1.
        with self.assertRaises(ValueError):risk_training_reference(f)

    def test_raw_episode_metrics_match_direct_execution(self):
        frame=synthetic_frame(24);system=tiny_system_config();cost=cost_config()
        summary,trace=run_gate_episode(Policy(),Policy(),frame,system,cost,MismatchSpec('matched'),Risk(),
            np.array([.5,1.5]),'raw',0,dict(backup_horizon_hours=1,fixed_alpha=.5))
        env=IntegratedEnergyEnv(frame,system,cost,episode_hours=24);obs,_=env.reset(seed=0);electric=heat=0.
        for _ in range(24):
            obs,_,_,_,info=env.step(Policy().predict(obs));electric+=info['dispatch']['electric_shedding_mw'];heat+=info['dispatch']['heat_shedding_mw_th']
        self.assertEqual(len(trace),24);self.assertAlmostEqual(summary['electric_unserved_mwh'],electric)
        self.assertAlmostEqual(summary['heat_unserved_mwh_th'],heat)
        self.assertEqual(summary['intervention_rate'],0.)
        np.testing.assert_allclose(trace.heat_unserved_mwh_th,trace.counterfactual_raw_heat_unserved_mwh_th)

    def test_backup_receives_previous_measured_outputs(self):
        system=tiny_system_config();system['chp']['ramp_up_mw_per_hour']=.1
        env=IntegratedEnergyEnv(synthetic_frame(24),system,cost_config(),episode_hours=24);env.reset(seed=0)
        backup=MeasuredRampBackup(1);backup.previous=dict(chp_electric_mw=0.,heat_pump_heat_mw_th=0.)
        action=backup.action(env).action;chp=(float(action[0])+1)*.5*system['chp']['electric_capacity_mw']
        self.assertLessEqual(chp,.1+1e-6)


if __name__=='__main__':unittest.main()

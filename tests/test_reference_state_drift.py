import unittest
import numpy as np
import pandas as pd
from scripts.audit_reference_state_drift import logged_state_comparison
from src.envs.integrated_energy_env import IntegratedEnergyEnv,OBSERVATION_NAMES,ACTION_NAMES
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class ConstantPolicy:
    def predict(self,observation):return np.asarray([1.,1.,0.,0.],dtype=np.float32)


class StateDriftAuditTests(unittest.TestCase):
    def logged_episode(self):
        frame=synthetic_frame(24);system=tiny_system_config();cost=cost_config()
        env=IntegratedEnergyEnv(frame,system,cost,episode_hours=24);obs,_=env.reset(seed=0)
        rows=[];policy=ConstantPolicy()
        for step in range(24):
            action=policy.predict(obs)
            row=dict(step=step,utc_timestamp=frame.index[step].isoformat(),
                **dict(zip(['obs_'+n for n in OBSERVATION_NAMES],obs)),
                **dict(zip(['action_'+n for n in ACTION_NAMES],action)))
            obs,_,_,_,info=env.step(action)
            row.update(battery_soc_mwh=info['dispatch']['battery_soc_mwh'],
                       thermal_soc_mwh_th=info['dispatch']['thermal_soc_mwh_th']);rows.append(row)
        return pd.DataFrame(rows),frame,system,cost

    def test_logged_action_and_state_reconstruction(self):
        rows,frame,system,cost=self.logged_episode()
        report=logged_state_comparison(ConstantPolicy(),rows,frame,system,cost,0)
        self.assertEqual(len(report),24)
        np.testing.assert_array_equal(report.logged_hard,report.learned_hard)
        self.assertEqual(report.state_reconstruction_maxdiff.max(),0.)

    def test_changed_logged_observation_or_incomplete_episode_is_rejected(self):
        rows,frame,system,cost=self.logged_episode()
        with self.assertRaises(ValueError):logged_state_comparison(ConstantPolicy(),rows.iloc[:23],frame,system,cost,0)
        rows.loc[3,'obs_thermal_soc_norm']+=.1
        with self.assertRaises(ValueError):logged_state_comparison(ConstantPolicy(),rows,frame,system,cost,0)


if __name__=='__main__':unittest.main()

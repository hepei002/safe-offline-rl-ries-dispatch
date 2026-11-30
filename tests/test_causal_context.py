import unittest
import numpy as np
import pandas as pd
from src.offline_rl.causal_context import dispatch_context,logged_episode_context,CONTEXT_NAMES
from src.envs.integrated_energy_env import OBSERVATION_NAMES
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class CausalContextTests(unittest.TestCase):
    def logged(self):
        f=synthetic_frame(24)
        rows=pd.DataFrame(dict(step=range(24),utc_timestamp=f.index,
            chp_electric_mw=np.arange(24)*.01,heat_pump_heat_mw_th=np.arange(24)*.02,
            **{'obs_'+n:np.zeros(24) for n in OBSERVATION_NAMES}))
        return rows,f

    def test_shape_and_end_of_episode_mask(self):
        rows,f=self.logged();x=logged_episode_context(rows,f,tiny_system_config(),cost_config())
        self.assertEqual(x.shape,(24,182));self.assertEqual(len(CONTEXT_NAMES),182)
        self.assertEqual(x.dtype,np.float32)
        self.assertEqual(x[0,12],0.);self.assertEqual(x[1,12],1.)
        self.assertAlmostEqual(x[-1,13],1/24.,places=7)
        block=x[-1,14:].reshape(24,7)
        self.assertEqual(block[0,-1],1.);self.assertTrue((block[1:]==0.).all())

    def test_no_current_or_future_executed_outcome_leakage(self):
        rows,f=self.logged();s=tiny_system_config();c=cost_config();before=logged_episode_context(rows,f,s,c)
        changed=rows.copy();changed.loc[10:,'chp_electric_mw']+=100.
        after=logged_episode_context(changed,f,s,c)
        np.testing.assert_array_equal(before[:11],after[:11])
        self.assertFalse(np.array_equal(before[11],after[11]))
        changed['action_arbitrary_target']=999.;changed['reward']=999.;changed['next_soc']=999.
        np.testing.assert_array_equal(after,logged_episode_context(changed,f,s,c))

    def test_extra_next_day_forecast_and_missing_previous_are_rejected(self):
        rows,f=self.logged();s=tiny_system_config();c=cost_config();obs=np.zeros(10)
        with self.assertRaises(ValueError):dispatch_context(obs,synthetic_frame(25),s,c,step=0,previous_outputs=None)
        with self.assertRaises(ValueError):dispatch_context(obs,f.iloc[1:],s,c,step=1,previous_outputs=None)
        with self.assertRaises(ValueError):dispatch_context(obs,f,s,c,step=0,previous_outputs=[0.,0.])


if __name__=='__main__':unittest.main()

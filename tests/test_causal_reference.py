import unittest
import numpy as np
import pandas as pd
from scripts.train_causal_reference import explicit_context_arrays
from src.offline_rl.causal_context import CONTEXT_NAMES
from src.experiments.context_policy_evaluation import evaluate_context_policy
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


class ConstantPolicy:
    def predict(self,x):
        if x.shape!=(182,):raise AssertionError('wrong context width')
        return np.zeros(4,dtype=np.float32)


class CausalReferenceTests(unittest.TestCase):
    def test_manifest_not_alphabetical_feature_order(self):
        columns={prefix+n:[i] for prefix in ['obs_','next_obs_'] for i,n in enumerate(CONTEXT_NAMES)}
        columns.update({'action_'+n:[0.] for n in ['chp_electric_fraction','heat_pump_heat_fraction','battery_power_fraction','thermal_power_fraction']})
        columns.update(reward=[0.],terminal=[False],safety_cost=[0.])
        data=explicit_context_arrays(pd.DataFrame(columns),CONTEXT_NAMES)
        np.testing.assert_array_equal(data.observations[0],np.arange(182))
        with self.assertRaises(ValueError):explicit_context_arrays(pd.DataFrame(columns),sorted(CONTEXT_NAMES))

    def test_rollout_uses_actual_previous_outputs_and_reports_joint_metrics(self):
        f=synthetic_frame(24);f.index=f.index-pd.DateOffset(years=1)
        episodes,traces=evaluate_context_policy(ConstantPolicy(),[f.index[0]],f,tiny_system_config(),cost_config(),0)
        self.assertEqual(len(traces),24);self.assertEqual(len(episodes),1)
        self.assertEqual(episodes.iloc[0].joint_unsafe_rate,0.)
        self.assertEqual(episodes.iloc[0].storage_command_changed_rate,0.)


if __name__=='__main__':unittest.main()

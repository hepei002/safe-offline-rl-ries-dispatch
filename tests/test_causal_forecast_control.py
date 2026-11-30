from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import yaml

from src.experiments.causal_forecast_control import (
    deployment_plant, requested_storage_power, run_episode, storage_contract)
from src.safety.robust_backup import RobustEnvelope

ROOT = Path(__file__).resolve().parents[1]


class ForecastControlInputTests(unittest.TestCase):
    def setUp(self):
        self.system = yaml.safe_load((ROOT/'configs/system.yaml').read_text(encoding='utf-8'))
        self.cost = yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
        self.envelope = RobustEnvelope(**yaml.safe_load((ROOT/'configs/physical_backup_development.yaml').read_text(encoding='utf-8'))['envelope'])
        self.forecast = pd.DataFrame(dict(electric_load_mw=1., heat_load_mw_th=1.,
            pv_available_mw=0., wind_available_mw=0., cop_ashp_radiator=3., temperature_c=10.),
            index=pd.date_range('2018-01-11', periods=24, freq='h', tz='UTC'))

    def test_deployment_changes_only_declared_storage_parameters(self):
        source = deepcopy(self.system)
        p = deployment_plant(source, dict(storage_capacity_factor=.85, storage_efficiency_factor=.85))
        self.assertEqual(source, self.system)
        self.assertEqual(p['chp'], source['chp'])
        self.assertEqual(p['heat_pump'], source['heat_pump'])
        self.assertEqual(p['battery']['charge_power_mw'], source['battery']['charge_power_mw'])
        self.assertAlmostEqual(p['battery']['energy_capacity_mwh'], .85*source['battery']['energy_capacity_mwh'])
        self.assertTrue(storage_contract(source, p, self.envelope, .8))
        p['battery']['energy_capacity_mwh'] *= .5
        self.assertFalse(storage_contract(source, p, self.envelope, .8))

    def test_requested_power_has_correct_sign_and_asymmetric_nameplate(self):
        s = deepcopy(self.system)
        s['battery'].update(charge_power_mw=2., discharge_power_mw=3.)
        self.assertEqual(requested_storage_power([0, 0, -.5, 0], s, 2, 'battery', 'mw'), -1.5)
        self.assertEqual(requested_storage_power([0, 0, 2., 0], s, 2, 'battery', 'mw'), 2.)

    def test_truth_is_executed_but_never_passed_as_controller_forecast(self):
        truth = self.forecast.copy()
        truth['electric_load_mw'] = 30.
        truth['heat_load_mw_th'] = 20.
        before = self.forecast.copy()
        calls = []
        class Recorder:
            def __init__(self, **kwargs):
                pass
            def action(inner, known, **kwargs):
                calls.append(known.frame.copy())
                return SimpleNamespace(action=np.array([-1., -1., 0., 0.], dtype=np.float32))
        with patch('src.experiments.causal_forecast_control.PhysicalBackupController', Recorder):
            summary, hourly, plans = run_episode(self.forecast, truth, self.system,
                deepcopy(self.system), self.cost, 'raw_nominal_mpc', self.envelope)
        self.assertEqual(len(calls), 24)
        self.assertTrue(all(x.electric_load_mw.eq(1.).all() for x in calls))
        self.assertTrue(hourly.realized_electric_load_mw.eq(30.).all())
        self.assertGreater(summary['electric_unserved_mwh'], 0.)
        self.assertAlmostEqual(summary['heat_unserved_mwh_th'], 480.)
        self.assertFalse(summary['external_episode_covered'])
        self.assertTrue(summary['storage_parameters_covered'])
        self.assertTrue(hourly.correction_l1.isna().eq(False).all())
        self.assertTrue(plans.empty)
        pd.testing.assert_frame_equal(before, self.forecast)


if __name__ == '__main__':
    unittest.main()

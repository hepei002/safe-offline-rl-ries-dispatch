import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import yaml

from scripts.prepare_bdg2_reserved import common_calendar, reserved_frame
from scripts.evaluate_bdg2_reserved import frozen_selection, expected_grid
from scripts.audit_bdg2_reserved import validate_grid, command_gaps, KEYS
from src.envs.integrated_energy_env import ACTION_NAMES

ROOT = Path(__file__).resolve().parents[1]


class ReservedConfirmationTests(unittest.TestCase):
    def config(self):
        return yaml.safe_load((ROOT / 'configs/bdg2_reserved_confirmation_v1.yaml').read_text(encoding='utf-8'))

    def calendar(self):
        return pd.DataFrame([dict(year_utc=y, start_utc=f'{y}-{m:02d}-{day:02d}T00:00:00+00:00',
                                  eligible_under_both=day != 1)
                             for y in [2016, 2017] for m in range(1, 13) for day in [1, 2, 3]])

    def test_earliest_common_input_only_calendar_and_false_strings(self):
        f = self.calendar()
        f['eligible_under_both'] = f.eligible_under_both.astype(str)
        starts = common_calendar(f.sample(frac=1., random_state=4))
        self.assertEqual(len(starts), 12)
        self.assertTrue(all(pd.Timestamp(s).year == 2017 and pd.Timestamp(s).day == 2 for s in starts))
        with self.assertRaises(ValueError):
            common_calendar(f.loc[~f.start_utc.str.startswith('2017-07')])
        with self.assertRaises(ValueError):
            common_calendar(pd.concat([f, f.iloc[[0]]]))

    def test_no_imputation_no_foreign_year_or_non_utc_source(self):
        start = '2017-01-02T00:00:00+00:00'
        index = pd.date_range(start, periods=24, freq='h')
        f = pd.DataFrame(dict(electric_load_mw=1., heat_load_mw_th=2., airTemperature=7., input_complete=True), index=index)
        result = reserved_frame(f, [start], 3.)
        self.assertTrue(result.cop_ashp_radiator.eq(3.).all())
        self.assertEqual(result.electric_load_mw.iloc[0], 1.)
        bad = f.copy(); bad.iloc[3, bad.columns.get_loc('electric_load_mw')] = np.nan
        with self.assertRaises(ValueError):
            reserved_frame(bad, [start], 3.)
        with self.assertRaises(ValueError):
            reserved_frame(f.iloc[:-1], [start], 3.)
        with self.assertRaises(ValueError):
            reserved_frame(f.tz_convert('Europe/London'), [start], 3.)
        with self.assertRaises(ValueError):
            reserved_frame(f, ['2016-01-02T00:00:00+00:00'], 3.)

    def test_model_gate_refuses_missing_selection_before_any_policy_load(self):
        cfg = self.config()
        with tempfile.TemporaryDirectory() as directory:
            with patch('scripts.evaluate_bdg2_reserved.ROOT', Path(directory)), patch('scripts.evaluate_bdg2_reserved.load_canonical_policy') as loader:
                with self.assertRaisesRegex(ValueError, 'BEFORE'):
                    frozen_selection(cfg)
                loader.assert_not_called()

    def test_complete_two_clock_ten_seed_grid_and_independent_audit_guard(self):
        cfg = self.config()
        starts = common_calendar(self.calendar())
        grids = [expected_grid(view, starts, cfg) for view in cfg['views']]
        self.assertEqual(sum(map(len, grids)), cfg['expected_episodes'])
        self.assertEqual(cfg['expected_episodes'] * 24, cfg['expected_hours'])
        protocol = dict(configuration=cfg, starts=starts, view=cfg['views'][0])
        f = pd.DataFrame(list(grids[0]), columns=KEYS)
        self.assertEqual(len(validate_grid(f, protocol)), 35)
        with self.assertRaises(ValueError):
            validate_grid(f.iloc[:-1], protocol)
        with self.assertRaises(ValueError):
            validate_grid(pd.concat([f, f.iloc[[0]]]), protocol)
        f.loc[0, 'actor_seed'] = 99
        with self.assertRaises(ValueError):
            validate_grid(f, protocol)

    def test_signed_command_gap_reconstructed_from_energy_not_logged_exchange(self):
        s = {}
        data = dict(pre_actual_battery_mwh=[1.], pre_actual_heat_mwh_th=[1.],
                    battery_soc_mwh=[1.45], thermal_soc_mwh_th=[.4])
        for name, unit, loss in [('battery', 'mw', 'hourly_self_discharge'), ('thermal_storage', 'mw_th', 'hourly_heat_loss')]:
            s[name] = {loss: 0., 'charge_efficiency': .9, 'discharge_efficiency': .8,
                       'charge_power_' + unit: 2., 'discharge_power_' + unit: 2.}
        data['issued_' + ACTION_NAMES[2]] = [.25]
        data['issued_' + ACTION_NAMES[3]] = [-.24]
        f = pd.DataFrame(data)
        gaps = command_gaps(f, s)
        self.assertLess(max(gaps.values()), 1e-10)
        f['battery_soc_mwh'] = 1.
        self.assertAlmostEqual(command_gaps(f, s)['b'], .5)


if __name__ == '__main__':
    unittest.main()

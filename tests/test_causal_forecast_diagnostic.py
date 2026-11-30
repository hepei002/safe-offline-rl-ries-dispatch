import unittest
import numpy as np
import pandas as pd
from src.experiments.causal_forecast_diagnostic import (
    FIELDS, lag_forecast, existing_box_coverage, forecast_metrics)


class CausalForecastTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame(2., index=pd.date_range("2016-01-01", periods=24*10,
                                                         freq="h", tz="UTC"), columns=FIELDS)
        self.frame["input_complete"] = True
        self.origin = pd.Timestamp("2016-01-09", tz="UTC")

    def test_future_values_cannot_change_prediction(self):
        before = lag_forecast(self.frame, self.origin)
        self.frame.loc[self.origin:, FIELDS] = 900.
        after = lag_forecast(self.frame, self.origin)
        pd.testing.assert_frame_equal(before, after)
        self.assertTrue((before.source_day_utc < self.origin).all())
        self.assertTrue((before.source_week_utc < self.origin).all())

    def test_equal_weights_and_exact_source_hours(self):
        self.frame.loc["2016-01-08", FIELDS] = 4.
        result = lag_forecast(self.frame, self.origin)
        np.testing.assert_equal(result[FIELDS].to_numpy(), 3.)

    def test_missing_or_incomplete_history_rejects(self):
        with self.assertRaises(ValueError):
            lag_forecast(self.frame, pd.Timestamp("2016-01-01", tz="UTC"))
        self.frame.loc["2016-01-02 03:00", "input_complete"] = False
        with self.assertRaises(ValueError):
            lag_forecast(self.frame, self.origin)

    def test_duplicate_unsorted_or_naive_index_rejects(self):
        for frame in [pd.concat([self.frame, self.frame.iloc[[-1]]]), self.frame.iloc[::-1],
                      self.frame.tz_localize(None)]:
            with self.assertRaises(ValueError):
                lag_forecast(frame, self.origin)

    def test_zero_denominator_and_asymmetric_cop_are_explicit(self):
        forecast = lag_forecast(self.frame, self.origin)
        truth = self.frame.loc[forecast.index, FIELDS].copy()
        forecast[["pv_available_mw", "wind_available_mw"]] = 0.
        truth[["pv_available_mw", "wind_available_mw"]] = 0.
        metrics = {r["variable"]: r for r in forecast_metrics(forecast, truth)}
        self.assertIsNone(metrics["pv_available_mw"]["wape"])
        envelope = dict(exogenous_relative_noise_bound=.09, load_error_upper=.2,
                        renewable_error_lower=.3, cop_error_lower=.2)
        self.assertTrue(existing_box_coverage(forecast, truth, envelope).to_numpy().all())
        truth["cop_ashp_radiator"] += .001
        self.assertFalse(existing_box_coverage(forecast, truth, envelope).cop.any())


if __name__ == "__main__":
    unittest.main()

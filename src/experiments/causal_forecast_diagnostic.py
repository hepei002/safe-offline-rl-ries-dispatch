"""Fixed-origin lag forecast diagnostic; never a dispatch or calibration result."""
from __future__ import annotations

import numpy as np
import pandas as pd

FIELDS = ["electric_load_mw", "heat_load_mw_th", "pv_available_mw",
          "wind_available_mw", "cop_ashp_radiator"]


def lag_forecast(frame, start, hours=24):
    """Equal-weight previous-day/week UTC hours, all strictly before origin.

    Missing/invalid sources reject the entire forecast. No target observations
    or later intraday updates are read. This simple rule has no fitted weights.
    """
    if not isinstance(frame.index, pd.DatetimeIndex) or str(frame.index.tz) != "UTC":
        raise ValueError("unique sorted UTC index required")
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError("unique sorted UTC index required")
    start = pd.Timestamp(start)
    if str(start.tz) != "UTC" or start != start.floor("h") or hours != 24:
        raise ValueError("UTC hour origin and 24-hour horizon required")
    target = pd.date_range(start, periods=hours, freq="h")
    sources = [target-pd.Timedelta(days=lag) for lag in [1, 7]]
    if any((source >= start).any() for source in sources):
        raise AssertionError("forecast source is not strictly in the past")
    parts = []
    for source in sources:
        rows = frame.reindex(source)
        values = rows[FIELDS].to_numpy(float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("missing or invalid lag source; no imputation")
        if "input_complete" in rows and not rows.input_complete.eq(True).all():
            raise ValueError("incomplete lag source; no partial aggregation")
        if (values[:, -1] < 1).any():
            raise ValueError("invalid lag COP")
        parts.append(values)
    result = pd.DataFrame(.5*parts[0]+.5*parts[1], index=target, columns=FIELDS)
    result["source_day_utc"] = sources[0]
    result["source_week_utc"] = sources[1]
    result["origin_utc"] = start
    return result


def existing_box_coverage(forecast, truth, envelope):
    """Read-only reconstruction of V2.1 exogenous bounds, not a widened box."""
    if not forecast.index.equals(truth.index):
        raise ValueError("forecast and truth hours differ")
    f = forecast[FIELDS].to_numpy(float)
    y = truth[FIELDS].to_numpy(float)
    if not np.isfinite(f).all() or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("invalid forecast/truth")
    noise = envelope["exogenous_relative_noise_bound"]
    lo = f[:, :2]*(1-noise)
    hi = f[:, :2]*(1+envelope["load_error_upper"])*(1+noise)
    ren = f[:, 2:4].sum(axis=1)
    bounds = {
        "electric_load": (lo[:, 0], hi[:, 0], y[:, 0]),
        "heat_load": (lo[:, 1], hi[:, 1], y[:, 1]),
        "renewable_total": (ren*(1-envelope["renewable_error_lower"])*(1-noise),
                            ren*(1+noise), y[:, 2:4].sum(axis=1)),
        "cop": (np.maximum(1., f[:, 4]*(1-envelope["cop_error_lower"])),
                np.maximum(1., f[:, 4]), y[:, 4]),
    }
    return pd.DataFrame({name: (actual >= lower-1e-10) & (actual <= upper+1e-10)
                         for name, (lower, upper, actual) in bounds.items()},
                        index=forecast.index)


def forecast_metrics(forecast, truth):
    """WAPE is undefined for all-zero truth; do not invent a zero error ratio."""
    if not forecast.index.equals(truth.index):
        raise ValueError("forecast and truth hours differ")
    rows = []
    for name in FIELDS:
        actual = truth[name].to_numpy(float)
        error = forecast[name].to_numpy(float)-actual
        denominator = float(np.abs(actual).sum())
        rows.append(dict(variable=name, hours=len(actual), mae=float(np.abs(error).mean()),
                         bias=float(error.mean()), absolute_error_sum=float(np.abs(error).sum()),
                         absolute_truth_sum=denominator,
                         wape=None if denominator == 0 else float(np.abs(error).sum()/denominator)))
    return rows

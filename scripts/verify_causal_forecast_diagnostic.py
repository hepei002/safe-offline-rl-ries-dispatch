"""Second-pass input/output verification including the raw renewable input.

The first diagnostic's case loader records the joined input but omits a raw
renewable dependency. This verifier retains that limitation, adds the missing
hash and replays all predictions from inputs frozen during this verification.
"""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import case_inputs, sha
from src.experiments.causal_forecast_diagnostic import FIELDS, lag_forecast, existing_box_coverage


def main():
    out = ROOT/"analysis/causal_forecast_diagnostic_v1"
    original = json.loads((out/"COMPLETE.json").read_text())
    sources = dict(original["source_sha256"])
    extra = [Path(__file__), ROOT/"data/raw/opsd/time_series_60min_singleindex.csv",
             ROOT/"src/optimization/deterministic_dispatch.py", ROOT/"src/data/system_profiles.py"]
    sources.update({str(p.relative_to(ROOT)): sha(p) for p in extra})
    for name, digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError("changed source: "+name)
    for name, digest in original["output_sha256"].items():
        if sha(out/name) != digest:
            raise ValueError("changed output: "+name)
    hours = pd.read_csv(out/"hourly_forecasts.csv")
    days = pd.read_csv(out/"days.csv", keep_default_na=False)
    ep = ROOT/original["configuration"]["envelope_reference"]
    envelope = yaml.safe_load(ep.read_text(encoding="utf-8"))["envelope"]
    snapshots = {}
    for case in original["configuration"]["cases"]:
        frame, _, starts, _ = case_inputs(case)
        subset = days.loc[days.case.eq(case)]
        if set(subset.start_utc) != set(starts) or len(subset) != 12:
            raise ValueError("changed diagnostic date grid")
        columns = FIELDS+(["input_complete"] if "input_complete" in frame else [])
        target = out/(case+"_read_input.parquet")
        frame[columns].to_parquet(target)
        snapshots[target.name] = sha(target)
        for row in subset.itertuples(index=False):
            selected = hours.loc[hours.case.eq(case)&hours.start_utc.eq(row.start_utc)].copy()
            try:
                prediction = lag_forecast(frame, row.start_utc)
            except ValueError as error:
                if row.eligible or len(selected) or row.reason != str(error):
                    raise ValueError("eligibility differs")
                continue
            if not row.eligible or len(selected) != 24:
                raise ValueError("forecast coverage differs")
            selected.index = pd.to_datetime(selected.target_utc, utc=True)
            if not selected.index.equals(prediction.index):
                raise ValueError("target hours differ")
            for name in FIELDS:
                np.testing.assert_allclose(selected["forecast_"+name], prediction[name], atol=1e-12, rtol=1e-12)
                np.testing.assert_allclose(selected["truth_"+name], frame.loc[prediction.index, name], atol=1e-12, rtol=1e-12)
            for name in ["source_day_utc", "source_week_utc", "origin_utc"]:
                if not pd.to_datetime(selected[name], utc=True).equals(prediction[name]):
                    raise ValueError("forecast source clock differs")
            covered = existing_box_coverage(prediction, frame.loc[prediction.index], envelope)
            np.testing.assert_equal(selected[["covered_"+n for n in covered]].to_numpy(), covered.to_numpy())
            np.testing.assert_equal(selected.joint_covered.to_numpy(), covered.all(axis=1).to_numpy())
    for name, digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError("input changed during verification: "+name)
    report = dict(status="PASSED all forecast/truth/source-hour and coverage replays",
                  original_manifest_sha256=sha(out/"COMPLETE.json"),
                  verification_source_sha256=sources, input_snapshot_sha256=snapshots,
                  notice="Raw renewable hash added at second-pass verification, not claimed as original run-start evidence. No controller deployment or independent forecast model validation.")
    (out/"verification.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(report["status"])


if __name__ == "__main__":
    main()

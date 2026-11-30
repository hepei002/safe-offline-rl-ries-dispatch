"""Audit causal forecasts against actual public traces, without dispatch claims."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import case_inputs, sha
from src.experiments.causal_forecast_diagnostic import (
    FIELDS, lag_forecast, existing_box_coverage, forecast_metrics)


def main():
    cp = ROOT/"configs/causal_forecast_diagnostic_v1.yaml"
    cfg = yaml.safe_load(cp.read_text(encoding="utf-8"))
    ep = ROOT/cfg["envelope_reference"]
    envelope = yaml.safe_load(ep.read_text(encoding="utf-8"))["envelope"]
    paths = [cp, ep, Path(__file__), ROOT/"scripts/credible_case_io.py",
             ROOT/"src/experiments/causal_forecast_diagnostic.py"]
    sources = {str(p.relative_to(ROOT)): sha(p) for p in paths}
    out = ROOT/cfg["output_dir"]
    out.mkdir(parents=True, exist_ok=True)
    if (out/"COMPLETE.json").exists():
        raise ValueError("completed diagnostic exists; preserve version")
    hourly, days, metrics = [], [], []
    for case in cfg["cases"]:
        frame, _, starts, provenance = case_inputs(case)
        sources.update(provenance)
        for start in starts:
            truth = frame.reindex(pd.date_range(pd.Timestamp(start), periods=24, freq="h"))
            if not np.isfinite(truth[FIELDS].to_numpy(float)).all():
                raise ValueError("declared target day is invalid")
            try:
                prediction = lag_forecast(frame, start)
            except ValueError as error:
                days.append(dict(case=case, start_utc=start, eligible=False, reason=str(error),
                                 hours=0, joint_hour_coverage=np.nan, whole_day_covered=False))
                continue
            coverage = existing_box_coverage(prediction, truth, envelope)
            row = dict(case=case, start_utc=start, eligible=True, reason="", hours=24,
                       joint_hour_coverage=float(coverage.all(axis=1).mean()),
                       whole_day_covered=bool(coverage.to_numpy().all()))
            row.update({name+"_coverage": float(coverage[name].mean()) for name in coverage})
            days.append(row)
            combined = prediction.rename(columns={n: "forecast_"+n for n in FIELDS})
            for name in FIELDS:
                combined["truth_"+name] = truth[name]
            for name in coverage:
                combined["covered_"+name] = coverage[name]
            combined["joint_covered"] = coverage.all(axis=1)
            hourly.append(combined.assign(case=case, start_utc=start).rename_axis("target_utc").reset_index())
            metrics.extend(dict(case=case, start_utc=start, **r) for r in forecast_metrics(prediction, truth))
    day = pd.DataFrame(days)
    metric = pd.DataFrame(metrics)
    day.to_csv(out/"days.csv", index=False)
    metric.to_csv(out/"metrics_by_day.csv", index=False)
    pd.concat(hourly, ignore_index=True).to_csv(out/"hourly_forecasts.csv", index=False)
    aggregate = metric.groupby(["case", "variable"], as_index=False).agg(
        hours=("hours", "sum"), mae=("mae", "mean"), bias=("bias", "mean"),
        absolute_error_sum=("absolute_error_sum", "sum"), absolute_truth_sum=("absolute_truth_sum", "sum"))
    aggregate["wape"] = aggregate.absolute_error_sum/aggregate.absolute_truth_sum.replace(0, np.nan)
    aggregate.to_csv(out/"metrics.csv", index=False)
    summary = day.loc[day.eligible].groupby("case", as_index=False).agg(
        eligible_days=("eligible", "size"), hours=("hours", "sum"),
        joint_hour_coverage=("joint_hour_coverage", "mean"),
        whole_day_covered=("whole_day_covered", "sum"),
        **{n+"_coverage": (n+"_coverage", "mean") for n in ["electric_load", "heat_load", "renewable_total", "cop"]})
    summary.to_csv(out/"coverage.csv", index=False)
    for name, digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError("source changed while running: "+name)
    files = sorted(out.glob("*.csv"))
    report = dict(status="COMPLETE forecast-only audit", configuration=cfg,
                  declared_days=len(day), eligible_days=int(day.eligible.sum()),
                  source_sha256=sources, output_sha256={p.name: sha(p) for p in files},
                  notice="No dispatch, confidence calibration or final confirmation claim.")
    (out/"COMPLETE.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(summary.to_string(index=False))
    print(aggregate[["case", "variable", "mae", "wape"]].to_string(index=False))


if __name__ == "__main__":
    main()

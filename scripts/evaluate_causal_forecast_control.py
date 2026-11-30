"""Run the predeclared historical-forecast control experiment, without new noise.

Forecasts and truth must be the already independently verified diagnostic.
The two clocks remain one cluster. No reserved-year controller outcome is read.
"""
from pathlib import Path
import argparse
import itertools
import json
import platform
import sys
import numpy as np
import pandas as pd
import scipy
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import case_inputs, sha
from src.experiments.causal_forecast_diagnostic import FIELDS
from src.experiments.causal_forecast_control import deployment_plant, run_episode
from src.safety.robust_backup import RobustEnvelope


def verified_diagnostic(root):
    complete = json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
    verification = json.loads((root/'verification.json').read_text(encoding='utf-8'))
    if not verification['status'].startswith('PASSED'):
        raise ValueError('independent forecast verification required')
    if sha(root/'COMPLETE.json') != verification['original_manifest_sha256']:
        raise ValueError('forecast original manifest changed')
    for name, digest in complete['output_sha256'].items():
        if sha(root/name) != digest:
            raise ValueError('forecast output changed: '+name)
    for name, digest in complete['source_sha256'].items():
        if sha(ROOT/name) != digest:
            raise ValueError('forecast input source changed: '+name)
    return pd.read_csv(root/'days.csv', keep_default_na=False), pd.read_csv(root/'hourly_forecasts.csv')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True, choices=['germany_2018', 'robin_gmt_2016', 'robin_civil_2016'])
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--resume', action='store_true')
    a = parser.parse_args()
    cp = ROOT/'configs/causal_forecast_control_v1.yaml'
    cfg = yaml.safe_load(cp.read_text(encoding='utf-8'))
    diagnostic = ROOT/cfg['forecast_diagnostic']
    days, forecasts = verified_diagnostic(diagnostic)
    source_frame, system, starts, provenance = case_inputs(a.case)
    dates = days.loc[days.case.eq(a.case)].copy()
    if set(dates.start_utc) != set(starts) or len(dates) != 12:
        raise ValueError('declared monthly calendar differs')
    if a.smoke:
        dates = dates.loc[dates.eligible.astype(str).str.lower().eq('true')].iloc[:1]
    shared = yaml.safe_load((ROOT/cfg['envelope_reference']).read_text(encoding='utf-8'))
    envelope = RobustEnvelope(**shared['envelope'])
    cost = yaml.safe_load((ROOT/cfg['cost_reference']).read_text(encoding='utf-8'))
    sources = dict(provenance)
    paths = [cp, Path(__file__), ROOT/'scripts/credible_case_io.py',
             ROOT/'scripts/evaluate_credible_filter_screen.py', ROOT/'scripts/evaluate_physical_backup_development.py',
             diagnostic/'COMPLETE.json', diagnostic/'verification.json', diagnostic/'days.csv',
             diagnostic/'hourly_forecasts.csv', ROOT/cfg['envelope_reference'], ROOT/cfg['cost_reference']]
    paths += sorted((ROOT/'src').rglob('*.py'))
    for p in paths:
        sources[str(p.relative_to(ROOT))] = sha(p)
    protocol = dict(configuration=cfg, case=a.case, role='smoke only' if a.smoke else 'historical-forecast development control',
        dates=dates[['start_utc', 'eligible', 'reason']].to_dict('records'), source_sha256=sources,
        software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__),
        failure_rule='Recognized certification failure locks conservative uncertified fallback for the remaining episode. Unexpected errors stop this chunk with FAILED.json; no silent date replacement or partial episode is labeled complete.',
        auxiliary_temperature='Environment/export schema requires temperature_c. Its prediction is the same equal-weight past-day/past-week UTC rule; actual temperature is read only by simulation. This extends the five-field forecast diagnostic without changing its predictions or calendar.',
        timing_role='concurrent workload, no isolated speed or hard-real-time benchmark')
    out = ROOT/cfg['results_dir']/(a.case+('_smoke_temperature_v2' if a.smoke else ''))
    out.mkdir(parents=True, exist_ok=True)
    pp = out/'protocol.json'
    payload = json.dumps(protocol, sort_keys=True, indent=2)
    if pp.exists() and pp.read_text(encoding='utf-8') != payload:
        raise ValueError('frozen protocol differs; preserve version')
    ep = out/'episodes.csv'
    if ep.exists() and not a.resume:
        raise ValueError('existing output; resume explicitly')
    pp.write_text(payload, encoding='utf-8')
    for name in ['hourly', 'plans']:
        (out/name).mkdir(exist_ok=True)
    rows = pd.read_csv(ep, keep_default_na=False).to_dict('records') if ep.exists() else []
    keys = ['start_utc', 'plant_condition', 'controller']
    seen = {tuple(r[k] for k in keys) for r in rows}
    conditions = cfg['plant_conditions'][:1] if a.smoke else cfg['plant_conditions']
    expected = {(d, c['name'], m) for d, c, m in itertools.product(dates.start_utc, conditions, cfg['controllers'])}
    if len(seen) != len(rows) or not seen.issubset(expected):
        raise ValueError('invalid committed grid')
    for date in dates.to_dict('records'):
        start = date['start_utc']
        eligible = str(date['eligible']).lower() == 'true'
        block = forecasts.loc[forecasts.case.eq(a.case) & forecasts.start_utc.eq(start)].copy()
        if eligible:
            index = pd.to_datetime(block.target_utc, utc=True)
            block.index = index
            expected_index = pd.date_range(pd.Timestamp(start), periods=24, freq='h')
            if not block.index.equals(expected_index):
                raise ValueError('incomplete verified episode')
            forecast = pd.DataFrame({n:block['forecast_'+n] for n in FIELDS}, index=index)
            truth = pd.DataFrame({n:block['truth_'+n] for n in FIELDS}, index=index)
            sources_day = index-pd.Timedelta(days=1)
            sources_week = index-pd.Timedelta(days=7)
            if (sources_day >= pd.Timestamp(start)).any() or (sources_week >= pd.Timestamp(start)).any():
                raise AssertionError('auxiliary temperature source is not past-only')
            forecast['temperature_c'] = .5*source_frame.reindex(sources_day).temperature_c.to_numpy(float)+.5*source_frame.reindex(sources_week).temperature_c.to_numpy(float)
            truth['temperature_c'] = source_frame.reindex(index).temperature_c.to_numpy(float)
        elif len(block):
            raise ValueError('ineligible date unexpectedly has forecast values')
        for condition, controller in itertools.product(conditions, cfg['controllers']):
            key = (start, condition['name'], controller)
            if key in seen:
                continue
            identity = dict(case=a.case, start_utc=start, plant_condition=condition['name'], controller=controller)
            if not eligible:
                summary = dict(status='ineligible_forecast', hours=0, reason=date['reason'])
            else:
                try:
                    summary, hourly, plans = run_episode(forecast, truth, system, deployment_plant(system, condition),
                        cost, controller, envelope, capacity_lower=shared['storage_capacity_lower_factor'],
                        relative_budget=cfg['relative_correction_upper_cost_allowance'])
                except Exception as error:
                    (out/'FAILED.json').write_text(json.dumps(dict(identity=identity, error_type=type(error).__name__,
                        error=str(error), protocol_sha256=sha(pp), notice='No rejected command or incomplete episode is relabelled accepted.'), indent=2), encoding='utf-8')
                    raise
                name = f"{pd.Timestamp(start):%Y%m%d}_{condition['name']}_{controller}.parquet"
                hourly.assign(**identity).to_parquet(out/'hourly'/name, index=False)
                if not plans.empty:
                    plans.assign(**identity).to_parquet(out/'plans'/name, index=False)
            rows.append(dict(**identity, **summary))
            temporary = ep.with_suffix('.tmp')
            pd.DataFrame(rows).to_csv(temporary, index=False)
            temporary.replace(ep)
            seen.add(key)
            print(f"FORECAST CONTROL {a.case} {len(rows)}/{len(expected)} {key} {summary['status']}", flush=True)
    if seen != expected:
        raise ValueError('incomplete declared chunk')
    for name, digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError('source changed during execution: '+name)
    f = pd.DataFrame(rows)
    executed = int(f.status.eq('executed').sum())
    files = [ep, *sorted((out/'hourly').glob('*.parquet')), *sorted((out/'plans').glob('*.parquet'))]
    (out/'COMPLETE.json').write_text(json.dumps(dict(entries=len(rows), executed_episodes=executed,
        ineligible_entries=int(f.status.eq('ineligible_forecast').sum()), executed_hours=24*executed,
        protocol_sha256=sha(pp), output_sha256={str(p.relative_to(out)):sha(p) for p in files}), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

"""Prepare held-out input dates only; never size equipment or execute controls."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import sha

PREP = ROOT / 'data/processed/bdg2_reserved_confirmation_v1'
CONFIG = ROOT / 'configs/bdg2_reserved_confirmation_v1.yaml'


def common_calendar(eligibility, year=2017):
    f = eligibility.copy()
    # Do not interpret a nonempty 'False' string as True.
    mapping = {'true': True, 'false': False}
    eligible = f.eligible_under_both.astype(str).str.lower().map(mapping)
    if eligible.isna().any():
        raise ValueError('invalid common-input eligibility flag')
    f['date'] = pd.to_datetime(f.start_utc, utc=True, errors='raise')
    if f.date.duplicated().any():
        raise ValueError('duplicate input calendar day')
    if not (f.date.dt.year == f.year_utc).all():
        raise ValueError('calendar year label differs')
    f = f.loc[eligible & f.date.dt.year.eq(year)]
    starts = []
    for month in range(1, 13):
        choices = f.loc[f.date.dt.month.eq(month), 'date']
        if choices.empty:
            raise ValueError('no common complete input day in reserved month')
        stamp = choices.min()
        if stamp != stamp.normalize():
            raise ValueError('daily calendar is not midnight UTC')
        starts.append(stamp.isoformat())
    return starts


def reserved_frame(original, starts, cop):
    if not isinstance(original.index, pd.DatetimeIndex) or str(original.index.tz) != 'UTC':
        raise ValueError('UTC clock view required')
    if original.index.has_duplicates or not original.index.is_monotonic_increasing:
        raise ValueError('duplicate/unsorted source hours')
    f = original.loc[original.index.year == 2017,
                     ['electric_load_mw', 'heat_load_mw_th', 'airTemperature', 'input_complete']].copy()
    f = f.rename(columns={'airTemperature': 'temperature_c'})
    f['cop_ashp_radiator'] = float(cop)
    f['pv_available_mw'] = 0.
    f['wind_available_mw'] = 0.
    for start in starts:
        stamp = pd.Timestamp(start)
        if stamp.year != 2017:
            raise ValueError('foreign/resized confirmation year')
        day = f.loc[stamp:stamp + pd.Timedelta(hours=23)]
        expected = pd.date_range(stamp, periods=24, freq='h')
        if not day.index.equals(expected) or not day.input_complete.eq(True).all():
            raise ValueError('selected reserved day not complete in this clock view')
        numeric = day.drop(columns='input_complete').to_numpy(float)
        if not np.isfinite(numeric).all() or (day[['electric_load_mw', 'heat_load_mw_th']] < 0).any().any():
            raise ValueError('invalid selected reserved input; no interpolation allowed')
    return f


def load_prepared():
    p = json.loads((PREP / 'preparation.json').read_text(encoding='utf-8'))
    for name, digest in p['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('reserved input dependency changed: ' + name)
    for name, digest in p['output_sha256'].items():
        if sha(PREP / name) != digest:
            raise ValueError('reserved prepared output changed: ' + name)
    return p


def main():
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    if cfg['reserved_year'] != 2017 or cfg['required_common_dates'] != 12:
        raise ValueError('locked reserved input design differs')
    source = ROOT / cfg['clock_data']
    ap = ROOT / cfg['clock_audit']
    audit = json.loads(ap.read_text(encoding='utf-8'))
    for name, digest in audit['output_sha256'].items():
        if sha(source / name) != digest:
            raise ValueError('clock source changed: ' + name)
    development = ROOT / 'data/processed/bdg2_case_v1/preparation.json'
    dp = json.loads(development.read_text(encoding='utf-8'))
    system_path = ROOT / cfg['system_reference']
    if sha(system_path) != dp['outputs_sha256']['system.yaml']:
        raise ValueError('2016 equipment reference changed')
    system = yaml.safe_load(system_path.read_text(encoding='utf-8'))
    calendar = source / 'common_daily_input_eligibility.csv'
    starts = common_calendar(pd.read_csv(calendar))
    frames = {view: reserved_frame(pd.read_parquet(source / (view + '.parquet')),
                                  starts, system['heat_pump']['observed_cop_range'][0])
              for view in cfg['views']}
    dependencies = [Path(__file__), CONFIG, ap, calendar, development, system_path,
                    ROOT / 'scripts/credible_case_io.py']
    dependencies += [source / (view + '.parquet') for view in cfg['views']]
    sources = {str(path.relative_to(ROOT)): sha(path) for path in dependencies}
    if (PREP / 'preparation.json').exists():
        p = load_prepared()
        if p['source_sha256'] != sources or p['starts'] != starts:
            raise ValueError('existing frozen preparation differs')
        print('UNCHANGED input-only preparation', starts)
        return
    PREP.mkdir(parents=True, exist_ok=True)
    files = []
    for view, frame in frames.items():
        path = PREP / (view + '_reserved_2017.parquet')
        frame.to_parquet(path)
        files.append(path)
    path = PREP / 'reserved_calendar.csv'
    pd.DataFrame(dict(start_utc=starts, role='input-only reserved 2017 confirmation')).to_csv(path, index=False)
    files.append(path)
    payload = dict(configuration=cfg, starts=starts, source_sha256=sources,
                   output_sha256={p.name: sha(p) for p in files},
                   equipment_sha256=sha(system_path), controls_executed=0,
                   scope='Input-only completeness selection; unchanged 2016 equipment; no 2017 fitting or controller outcome selection.')
    (PREP / 'preparation.json').write_text(json.dumps(payload, indent=2, sort_keys=True), encoding='utf-8')
    print('PREPARED input-only', json.dumps(starts))


if __name__ == '__main__':
    main()

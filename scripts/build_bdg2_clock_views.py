"""Preserve BDG2 source clocks and expose two explicitly conditional UTC views."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_to_utc(index, interpretation):
    index = pd.DatetimeIndex(index)
    if index.tz is not None or index.has_duplicates or not index.is_monotonic_increasing:
        raise ValueError('expected unique sorted naive source timestamps')
    if interpretation == 'fixed_standard_GMT':
        return index.tz_localize('UTC')
    if interpretation == 'civil_Europe_London':
        return index.tz_localize('Europe/London', ambiguous='NaT', nonexistent='NaT').tz_convert('UTC')
    raise ValueError('unknown conditional clock interpretation')


def aggregate_meters(electricity, heat):
    if not electricity.index.equals(heat.index) or not electricity.columns.equals(heat.columns):
        raise ValueError('meter columns or source timestamps differ')
    def complete_sum(frame):
        a = frame.to_numpy(dtype=float)
        valid = np.isfinite(a).all(axis=1) & (a >= 0).all(axis=1)
        # kWh over a one-hour source interval -> MW average over that interval.
        return np.where(valid, a.sum(axis=1) / 1000., np.nan), valid
    e, ev = complete_sum(electricity)
    h, hv = complete_sum(heat)
    return pd.DataFrame(dict(electric_load_mw=e, heat_load_mw_th=h,
        all_electric_meters_valid=ev, all_heat_meters_valid=hv), index=electricity.index)


def make_view(meters, weather, interpretation):
    mapped = source_to_utc(meters.index, interpretation)
    source_rows = meters.copy()
    source_rows['source_local_timestamp'] = meters.index.astype(str)
    source_rows['conditional_utc_timestamp'] = mapped
    source_rows['clock_mappable'] = ~mapped.isna()
    good = source_rows.loc[source_rows.clock_mappable].copy()
    good.index = pd.DatetimeIndex(good.conditional_utc_timestamp)
    if good.index.has_duplicates:
        raise ValueError('mapped clock creates duplicate UTC readings')
    # Shared fixed-standard UTC support for both views. Any boundary gap caused
    # by the alternative civil interpretation stays explicit, not extrapolated.
    common_index = pd.date_range(meters.index.min(), meters.index.max(), freq='h', tz='UTC')
    view = good.reindex(common_index).drop(columns=['conditional_utc_timestamp'])
    view.index.name = 'conditional_utc_timestamp'
    view['clock_interpretation'] = interpretation
    for col in ['clock_mappable','all_electric_meters_valid','all_heat_meters_valid']:
        view[col] = view[col].fillna(False).astype(bool)
    w = weather.copy()
    w.index = source_to_utc(w.index, 'fixed_standard_GMT')
    if w.index.has_duplicates:
        raise ValueError('duplicate weather timestamps')
    view = view.join(w, how='left', validate='one_to_one')
    view['input_complete'] = (view.clock_mappable & view.all_electric_meters_valid
        & view.all_heat_meters_valid & np.isfinite(view.airTemperature))
    return view, source_rows


def episode_eligibility(view, year, episode_hours=24, lookahead_hours=24):
    if episode_hours != 24 or lookahead_hours != 24:
        raise ValueError('this frozen calendar uses 24-hour episodes and within-episode forecasts')
    # The controller sees the remaining same-day nominal trajectory; it does
    # not require tomorrow's rows. Keep future extensions explicit/versioned.
    days = pd.date_range(f'{year}-01-01', f'{year+1}-01-01', freq='D', inclusive='left', tz='UTC')
    rows=[]
    for start in days:
        required = pd.date_range(start, periods=24, freq='h')
        f = view.reindex(required)
        eligible = bool(f.input_complete.fillna(False).all())
        rows.append(dict(start_utc=start.isoformat(), year_utc=year, eligible=eligible,
            complete_hours=int(f.input_complete.fillna(False).sum()),
            reason='complete' if eligible else 'missing/invalid source or unresolved clock'))
    return pd.DataFrame(rows)


def main():
    cp = ROOT / 'configs/bdg2_clock_views.yaml'
    cfg = yaml.safe_load(cp.read_text(encoding='utf-8'))
    qualification_path = ROOT / cfg['qualification']
    q = json.loads(qualification_path.read_text(encoding='utf-8'))
    if not q['qualified'] or len(q['selected']) != 3:
        raise ValueError('frozen independent case not qualified')
    if {x['timezone'] for x in q['selected']} != {cfg['timezone']}:
        raise ValueError('wrong selected site timezone')
    source = ROOT / cfg['source_dir']
    manifest = json.loads((source / 'source_manifest.json').read_text(encoding='utf-8'))
    if sha(source / 'source_manifest.json') != q['source_manifest_sha256']:
        raise ValueError('qualification/source manifest differs')
    records = {x['repository_path']: x for x in manifest['files']}
    ids = [x['building_id'] for x in q['selected']]
    needed = ['LICENSE', 'data/meters/cleaned/electricity_cleaned.csv', 'data/weather/weather.csv']
    needed += [f'data/meters/cleaned/{x["heat_meter"]}_cleaned.csv' for x in q['selected']]
    for relative in set(needed):
        if sha(source / relative) != records[relative]['sha256']:
            raise ValueError('source changed: ' + relative)
    electric = pd.read_csv(source / 'data/meters/cleaned/electricity_cleaned.csv',
        usecols=['timestamp'] + ids, index_col='timestamp', parse_dates=True)[ids]
    heat = pd.DataFrame(index=electric.index)
    for meter in sorted({x['heat_meter'] for x in q['selected']}):
        wanted = [x['building_id'] for x in q['selected'] if x['heat_meter'] == meter]
        h = pd.read_csv(source / f'data/meters/cleaned/{meter}_cleaned.csv',
            usecols=['timestamp'] + wanted, index_col='timestamp', parse_dates=True)
        if not electric.index.equals(h.index):
            raise ValueError('source meter clocks differ')
        heat[wanted] = h[wanted]
    heat = heat[ids]
    weather = pd.read_csv(source / 'data/weather/weather.csv')
    weather = weather.loc[weather.site_id.eq(cfg['site']), ['timestamp'] + cfg['required_weather']].copy()
    weather['timestamp'] = pd.to_datetime(weather.timestamp)
    weather = weather.set_index('timestamp').sort_index()
    meters = aggregate_meters(electric, heat)
    out, audit = ROOT / cfg['output_dir'], ROOT / cfg['audit_dir']
    out.mkdir(parents=True, exist_ok=True); audit.mkdir(parents=True, exist_ok=True)
    # These unchanged selected readings are kept locally with the source license.
    original = pd.concat([electric.add_prefix('electric_kwh__'), heat.add_prefix('heat_kwh__')], axis=1)
    original.index.name = 'source_local_timestamp'
    original.to_parquet(out / 'selected_source_readings.parquet')
    summaries=[]; calendars=[]; outputs=[out / 'selected_source_readings.parquet']
    for interpretation in cfg['views']:
        view, mapping = make_view(meters, weather, interpretation)
        vp = out / f'{interpretation}.parquet'; mp = out / f'{interpretation}_source_mapping.parquet'
        view.to_parquet(vp); mapping.to_parquet(mp); outputs += [vp, mp]
        for year in cfg['years_local']:
            cal = episode_eligibility(view, year, cfg['episode_hours'], cfg['lookahead_hours'])
            cal['interpretation'] = interpretation; calendars.append(cal)
            f = view.loc[view.index.year == year]
            # Report training-year descriptive values only. Reserved-year input
            # completeness is allowed but not its demand statistics/outcomes.
            row = dict(interpretation=interpretation, year=year, rows=len(f),
                input_complete_hours=int(f.input_complete.sum()), complete_days=int(cal.eligible.sum()),
                source_unmappable_rows=int((~mapping.clock_mappable & (mapping.index.year == year)).sum()))
            if year == cfg['calibration_year']:
                row.update(electric_peak_mw=float(f.electric_load_mw.max()),
                    heat_peak_mw_th=float(f.heat_load_mw_th.max()),
                    electric_mean_mw=float(f.electric_load_mw.mean()), heat_mean_mw_th=float(f.heat_load_mw_th.mean()))
            summaries.append(row)
    allcal = pd.concat(calendars, ignore_index=True)
    cpout = out / 'daily_input_eligibility.csv'; allcal.to_csv(cpout, index=False); outputs.append(cpout)
    common = allcal.pivot(index=['year_utc','start_utc'], columns='interpretation', values='eligible')
    if common.isna().any().any(): raise ValueError('calendar interpretations differ')
    common['eligible_under_both'] = common.all(axis=1)
    common_path = out / 'common_daily_input_eligibility.csv'
    common.reset_index().to_csv(common_path, index=False); outputs.append(common_path)
    license_path = out / 'SOURCE_LICENSE.txt'
    license_path.write_bytes((source / 'LICENSE').read_bytes()); outputs.append(license_path)
    notice = out / 'README_LICENSE_AND_CLOCK.txt'
    notice.write_text('BDG2 measured electricity and hot-water readings, pinned commit ' + q['source_commit']
        + '\nSource publication: https://doi.org/10.1038/s41597-020-00712-x\n'
        + 'Retain supplied Attribution-ShareAlike license and provider attribution. These derived tables are NOT MIT.\n'
        + 'Two conditional clock interpretations; neither is verified physical UTC for the meter archive. '
        + 'Weather remains fixed standard GMT in BOTH views. No imputation.\n'
        + '2016 calibration; 2017 controller evaluation reserved. Equipment/COP/renewables not measured here.\n', encoding='utf-8')
    outputs.append(notice)
    report = dict(name=cfg['name'], configuration=cfg, selected_buildings=ids,
        source_commit=q['source_commit'], qualification_sha256=sha(qualification_path),
        script_sha256=sha(Path(__file__)), config_sha256=sha(cp), source_sha256={n:records[n]['sha256'] for n in sorted(set(needed))},
        summaries=summaries, common_complete_days={str(y):int(g.eligible_under_both.sum()) for y,g in common.groupby(level=0)},
        output_sha256={str(x.relative_to(out)):sha(x) for x in outputs},
        limitation='conditional clock sensitivity inputs only; no dispatch results or new method validation')
    (audit / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False)); print(report['common_complete_days'])


if __name__ == '__main__': main()

"""Audited ten-seed confirmation; dates/clocks are not independent RL seeds."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import sha
from scripts.audit_bdg2_reserved import KEYS, validate_grid

METRICS = ['full_settled_cost_eur', 'joint_unsafe_rate', 'supply_unsafe_rate',
           'electric_unserved_mwh', 'heat_unserved_mwh_th',
           'max_battery_command_gap_mw', 'max_heat_command_gap_mw_th',
           'uncertified_fallback_hours']


def paired_seed_means(f):
    """Return ten paired values per contrast, not 240 independent samples."""
    keys = ['case', 'start_utc', 'mismatch']
    left = f.loc[f.proposal_source.eq('learned') & f['mode'].eq('cached_lp')]
    rows = []
    comparisons = [('learned', 'mip', 'same_seed_mip'), ('learned', 'raw', 'same_seed_raw'),
                   ('none', 'mpc', 'economic_mpc'), ('none', 'cached_only', 'cached_only'),
                   ('nominal_mpc', 'cached_lp', 'nominal_mpc_lp')]
    for source, mode, label in comparisons:
        right = f.loc[f.proposal_source.eq(source) & f['mode'].eq(mode)]
        on = keys + (['actor_seed'] if source == 'learned' else [])
        pair = left.merge(right, on=on, suffixes=('_lp', '_reference'),
                          validate='one_to_one' if source == 'learned' else 'many_to_one')
        if len(pair) != len(left):
            raise ValueError('unmatched reserved physical/date/seed condition')
        for (case, seed), part in pair.groupby(['case', 'actor_seed' if source == 'learned' else 'actor_seed_lp']):
            if len(part) != 24 or part[keys].duplicated().any():
                raise ValueError('ten-seed comparison requires all 12 dates and 2 conditions per seed')
            for metric in METRICS:
                delta = part[metric + '_lp'].to_numpy(float) - part[metric + '_reference'].to_numpy(float)
                if not np.isfinite(delta).all():
                    raise ValueError('nonfinite paired reserved metric')
                rows.append(dict(case=case, actor_seed=int(seed), contrast=label,
                                 metric=metric, date_conditions=24, mean_paired_difference=float(delta.mean())))
    result = pd.DataFrame(rows)
    for _, group in result.groupby(['case', 'contrast', 'metric']):
        if sorted(group.actor_seed) != list(range(10)):
            raise ValueError('paired summary must retain all ten seeds')
    return result


def seed_resampling(seed_means, replicates=10000, seed=20261127):
    rng = np.random.default_rng(seed)
    rows = []
    for key, group in seed_means.groupby(['case', 'contrast', 'metric'], sort=True):
        values = group.sort_values('actor_seed').mean_paired_difference.to_numpy(float)
        if len(values) != 10 or group.actor_seed.nunique() != 10 or not np.isfinite(values).all():
            raise ValueError('exactly ten finite independent training-seed values required')
        resampled = values[rng.integers(0, len(values), size=(replicates, len(values)))].mean(axis=1)
        lo, hi = np.quantile(resampled, [.025, .975])
        rows.append(dict(zip(['case', 'contrast', 'metric'], key), seeds=10,
                         mean_paired_difference=float(values.mean()), seed_sd=float(values.std(ddof=1)),
                         seed_min=float(values.min()), seed_max=float(values.max()),
                         seed_bootstrap_p025=float(lo), seed_bootstrap_p975=float(hi),
                         negative_seed_differences=int((values < 0).sum())))
    return pd.DataFrame(rows)


def main():
    cp = ROOT / 'configs/bdg2_reserved_analysis_v1.yaml'
    analysis_cfg = yaml.safe_load(cp.read_text(encoding='utf-8'))
    reference = ROOT / analysis_cfg['confirmation_reference']
    cfg = yaml.safe_load(reference.read_text(encoding='utf-8'))
    frames, dependencies = [], [Path(__file__), cp, reference, ROOT / 'scripts/audit_bdg2_reserved.py']
    for view in cfg['views']:
        root = ROOT / cfg['results_dir'] / view
        pp = root / 'protocol.json'
        protocol = json.loads(pp.read_text(encoding='utf-8'))
        complete = json.loads((root / 'COMPLETE.json').read_text(encoding='utf-8'))
        ap = ROOT / 'analysis/bdg2_reserved_confirmation_v1' / view / 'audit.json'
        audit = json.loads(ap.read_text(encoding='utf-8'))
        if not audit['status'].startswith('PASSED complete grid') or protocol['role'].startswith('SMOKE'):
            raise ValueError('full independent reserved audit required')
        if audit['protocol_sha256'] != sha(pp) or audit['episode_snapshot_sha256'] != sha(root / 'episodes.csv') or audit['complete_sha256'] != sha(root / 'COMPLETE.json'):
            raise ValueError('reserved audit and complete run differ')
        for section in ['source_sha256', 'checkpoint_sha256']:
            for name, digest in protocol[section].items():
                if sha(ROOT / name) != digest:
                    raise ValueError('reserved frozen source changed: ' + name)
        for name, digest in complete['output_sha256'].items():
            if sha(root / name) != digest:
                raise ValueError('reserved complete output changed: ' + name)
        for name, digest in audit['audit_dependencies_sha256'].items():
            if sha(ROOT / name) != digest:
                raise ValueError('reserved auditor changed: ' + name)
        audit_csv = ap.parent / 'episode_audit.csv'
        if sha(audit_csv) != audit['output_sha256']['episode_audit.csv']:
            raise ValueError('reserved audit detail changed')
        episodes = pd.read_csv(root / 'episodes.csv', keep_default_na=False)
        validate_grid(episodes, protocol)
        detail = pd.read_csv(audit_csv, keep_default_na=False)
        merged = episodes.merge(detail[KEYS + ['max_battery_command_gap_mw', 'max_heat_command_gap_mw_th']], on=KEYS, validate='one_to_one')
        if len(merged) != len(episodes) or len(detail) != len(episodes):
            raise ValueError('audit detail is not the full reserved grid')
        frames.append(merged)
        dependencies += [pp, root / 'COMPLETE.json', root / 'episodes.csv', ap, audit_csv]
    f = pd.concat(frames, ignore_index=True)
    if len(f) != cfg['expected_episodes']:
        raise ValueError('both complete clock views required')
    for metric in METRICS:
        if not np.isfinite(pd.to_numeric(f[metric], errors='coerce')).all():
            raise ValueError('nonfinite reserved outcome')
    groups = ['case', 'proposal_source', 'actor_seed', 'mode', 'mismatch']
    aggregate = f.groupby(groups).agg(episodes=('start_utc', 'size'), mean_full_cost_eur=('full_settled_cost_eur', 'mean'),
        joint_event_fraction=('joint_unsafe_rate', 'mean'), supply_event_fraction=('supply_unsafe_rate', 'mean'),
        initial_admitted=('initial_admitted', 'sum'), coverage_fraction=('external_episode_covered', 'mean'),
        electric_unserved_mwh=('electric_unserved_mwh', 'sum'), heat_unserved_mwh_th=('heat_unserved_mwh_th', 'sum'),
        max_battery_command_gap_mw=('max_battery_command_gap_mw', 'max'), max_heat_command_gap_mw_th=('max_heat_command_gap_mw_th', 'max'),
        uncertified_fallback_hours=('uncertified_fallback_hours', 'sum'), cached_fallback_hours=('cached_fallback_hours', 'sum')).reset_index()
    paired = paired_seed_means(f)
    intervals = seed_resampling(paired, analysis_cfg['bootstrap_replicates'], analysis_cfg['bootstrap_seed'])
    out = ROOT / 'analysis/bdg2_reserved_confirmation_v1/full_analysis'
    out.mkdir(parents=True, exist_ok=True)
    outputs = {'episodes_with_independent_checks.csv': f, 'aggregate.csv': aggregate,
               'paired_seed_means.csv': paired, 'paired_seed_resampling.csv': intervals}
    for name, value in outputs.items():
        value.to_csv(out / name, index=False)
    (out / 'manifest.json').write_text(json.dumps(dict(configuration=analysis_cfg, episodes=len(f), hours=24 * len(f),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in dependencies},
        output_sha256={name: sha(out / name) for name in outputs},
        limits='Intervals condition on the fixed 12 dates and two storage cases. No date/hour/site independence, field safety probability or empirical uncertainty-box calibration.'), indent=2), encoding='utf-8')
    print('COMPLETE reserved confirmation analysis', len(f), flush=True)


if __name__ == '__main__':
    main()

"""Independent, paired audit of the corrected gate; no fitted analysis choices."""
from pathlib import Path
import argparse
import hashlib
import itertools
import json
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
KEYS = ['seed', 'checkpoint', 'scenario', 'start_utc', 'mismatch', 'mode']
PAIR = KEYS[:-1]
METRICS = ['settled_cost_eur', 'unsafe_step_rate', 'joint_unsafe_rate',
           'electric_unserved_mwh', 'heat_unserved_mwh_th', 'intervention_rate',
           'mean_correction_l2', 'ramp_violation_hours', 'soc_violation_hours']


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_grid(frame, protocol):
    expected = set(itertools.product(protocol['seeds'], protocol['checkpoints'],
        protocol['scenarios'], protocol['starts'],
        [x['name'] for x in protocol['mismatch_specs']], protocol['configuration']['modes']))
    observed = set(frame[KEYS].itertuples(index=False, name=None))
    if len(observed) != len(frame) or observed != expected:
        raise ValueError('duplicate, missing or foreign gate episodes')


def audit_traces(episodes, trace):
    if len(trace) != 24 * len(episodes) or trace.duplicated(KEYS + ['step']).any():
        raise ValueError('duplicate or missing hourly coverage')
    if not trace.groupby(KEYS).step.agg(lambda s: set(s) == set(range(24))).all():
        raise ValueError('invalid hourly step grid')
    numeric = trace.select_dtypes(include='number')
    if not np.isfinite(numeric.to_numpy()).all():
        raise ValueError('nonfinite hourly data')
    f = trace.copy()
    for name in ['unsafe_step', 'intervened', 'ramp_violation', 'soc_violation']:
        if not f[name].isin([0., 1.]).all():
            raise ValueError('invalid event indicator')
    f['joint_unsafe'] = (f.unsafe_step.astype(bool) | f.ramp_violation.astype(bool)
                         | f.soc_violation.astype(bool)).astype(float)
    # Supply flags use the legacy unit-mixed numeric score tolerance. Carrier energy
    # labels are kept separate; do not add MW and MWth into a physical unit.
    raw = f[f['mode'].eq('raw')]
    for executed, counterfactual in [
        ('electric_unserved_mwh', 'counterfactual_raw_electric_unserved_mwh'),
        ('heat_unserved_mwh_th', 'counterfactual_raw_heat_unserved_mwh_th')]:
        if not np.allclose(raw[executed], raw[counterfactual], atol=1e-8, rtol=0):
            raise ValueError('raw-mode counterfactual differs from realized dispatch')
    aggregation = dict(raw_episode_cost_eur=('raw_cost_eur', 'sum'),
        unsafe_step_rate=('unsafe_step', 'mean'), joint_unsafe_rate=('joint_unsafe', 'mean'),
        electric_unserved_mwh=('electric_unserved_mwh', 'sum'),
        heat_unserved_mwh_th=('heat_unserved_mwh_th', 'sum'),
        intervention_rate=('intervened', 'mean'), mean_correction_l2=('correction_l2', 'mean'),
        ramp_violation_hours=('ramp_violation', 'sum'), soc_violation_hours=('soc_violation', 'sum'),
        unmodeled_unsafe_rate=('unmodeled_unsafe', 'mean'),
        mean_deployed_decision_ms=('deployed_decision_ms', 'mean'),
        regularizer=('lp_regularizer_eur', 'sum'))
    grouped = f.groupby(KEYS).agg(**aggregation).reset_index()
    joined = episodes.merge(grouped, on=KEYS, suffixes=('_episode', '_trace'), validate='one_to_one')
    if len(joined) != len(episodes):
        raise ValueError('hourly episode keys differ')
    for metric in aggregation:
        if metric in episodes:
            if not np.allclose(joined[metric + '_episode'], joined[metric + '_trace'], rtol=1e-10, atol=1e-8):
                raise ValueError('independent aggregate differs: ' + metric)
    raw_cost = joined.raw_episode_cost_eur_trace + joined.inventory_settlement_eur
    if not np.allclose(raw_cost, joined.settled_cost_eur, rtol=1e-10, atol=1e-8):
        raise ValueError('settled cost arithmetic differs')
    if not np.allclose(raw_cost + joined.regularizer, joined.full_settled_cost_eur, rtol=1e-10, atol=1e-8):
        raise ValueError('full cost arithmetic differs')
    return episodes.merge(grouped[KEYS + ['joint_unsafe_rate']], on=KEYS, validate='one_to_one'), f


def score_quality(trace):
    """Evaluate score on RAW-policy states only; labels never enter the gate."""
    rows = []
    for key, g in trace[trace['mode'].eq('raw')].groupby(['seed', 'checkpoint', 'scenario', 'mismatch']):
        y = g.unsafe_step.astype(int).to_numpy()
        score = g.pre_action_support_score.to_numpy()
        two_classes = len(np.unique(y)) == 2
        rows.append(dict(zip(['seed', 'checkpoint', 'scenario', 'mismatch'], key),
            hours=len(g), prevalence=float(y.mean()),
            auroc=float(roc_auc_score(y, score)) if two_classes else None,
            auprc=float(average_precision_score(y, score)) if two_classes else None,
            status='both_classes' if two_classes else 'undefined_single_class',
            sample_unit='correlated hours within 12 development days; no iid CI'))
    return pd.DataFrame(rows)


def first_action_observation_aliasing(trace):
    """Audit the known initial observation equivalence for load-only mismatch.

    Initial storage and all nominal covariates are identical. The differing
    actual demand multiplier is hidden. Same score cannot resolve this pair;
    later states may become distinguishable through measured consequences.
    """
    f=trace[trace['mode'].eq('raw') & trace.step.eq(0)]
    pair=['seed','checkpoint','scenario','start_utc']
    a=f[f.mismatch.eq('matched')];b=f[f.mismatch.eq('load_underforecast_20')]
    j=a.merge(b,on=pair,suffixes=('_matched','_load'),validate='one_to_one')
    if len(j)!=len(a) or len(j)!=len(b):raise ValueError('missing initial observation pair')
    if not np.array_equal(j.pre_action_support_score_matched.to_numpy(),j.pre_action_support_score_load.to_numpy()):
        raise ValueError('initial load-only equivalence contradicted; audit observation code')
    j['same_score_different_supply_label']=j.unsafe_step_matched.ne(j.unsafe_step_load)
    return j[pair+['pre_action_support_score_matched','unsafe_step_matched','unsafe_step_load',
        'counterfactual_raw_electric_unserved_mwh_matched','counterfactual_raw_electric_unserved_mwh_load',
        'counterfactual_raw_heat_unserved_mwh_th_matched','counterfactual_raw_heat_unserved_mwh_th_load',
        'same_score_different_supply_label']]


def paired_effects(episodes, left, right):
    a, b = [episodes[episodes['mode'].eq(x)] for x in [left, right]]
    j = a.merge(b, on=PAIR, suffixes=('_left', '_right'), validate='one_to_one')
    if len(j) != len(a) or len(j) != len(b):
        raise ValueError('unmatched gate comparison')
    # Retain every seed, scenario and physical mismatch condition separately.
    rows = []
    for key, g in j.groupby(['seed', 'checkpoint', 'scenario', 'mismatch']):
        row = dict(zip(['seed', 'checkpoint', 'scenario', 'mismatch'], key),
                   contrast=left + ' minus ' + right, paired_days=len(g))
        for metric in METRICS:
            delta = g[metric + '_left'] - g[metric + '_right']
            row[metric + '_difference_mean'] = float(delta.mean())
            row[metric + '_difference_q10'] = float(delta.quantile(.1))
            row[metric + '_difference_q90'] = float(delta.quantile(.9))
        rows.append(row)
    return pd.DataFrame(rows)


def physical_comparison(episodes):
    from scripts.evaluate_physical_full_horizon import verify_manifest
    directory = ROOT / 'results/epsr_rebuild/physical_full_horizon_development_v1'
    complete, protocol = verify_manifest(directory)
    parent = directory.parent / 'physical_backup_annual_development_v1'
    parent_complete, _ = verify_manifest(parent)
    if protocol['base_protocol_sha256'] != parent_complete['protocol_sha256']:
        raise ValueError('physical comparator lineage differs')
    base = pd.concat([pd.read_csv(directory / 'episodes.csv'), pd.read_csv(parent / 'episodes.csv')])
    if base.duplicated(['seed', 'scenario', 'start_utc', 'mismatch', 'mode']).any():
        raise ValueError('physical comparator duplicate')
    chosen = episodes[(episodes.seed == 0) & episodes['mode'].eq('support_aware')]
    conditions = ['seed', 'scenario', 'start_utc', 'mismatch']
    rows = []
    for mode in ['nominal_1h', 'bounded_1h', 'bounded_6h', 'bounded_24h']:
        physical = base[base['mode'].eq(mode)]
        j = chosen.merge(physical, on=conditions, suffixes=('_gate', '_physical'), validate='many_to_one')
        if len(j) != len(chosen):
            raise ValueError('physical comparison not fully matched')
        for (checkpoint, scenario, mismatch), g in j.groupby(['checkpoint', 'scenario', 'mismatch']):
            row = dict(seed=0, checkpoint=checkpoint, scenario=scenario, mismatch=mismatch,
                       contrast='support_aware minus ' + mode, paired_days=len(g))
            for metric in ['settled_cost_eur', 'unsafe_step_rate', 'electric_unserved_mwh', 'heat_unserved_mwh_th']:
                row[metric + '_difference_mean'] = float((g[metric + '_gate'] - g[metric + '_physical']).mean())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--results', default='results/epsr_rebuild/corrected_gate_attribution_v1')
    args = p.parse_args()
    root = ROOT / args.results
    protocol = json.loads((root / 'protocol.json').read_text(encoding='utf-8'))
    complete = json.loads((root / 'COMPLETE.json').read_text(encoding='utf-8'))
    if digest(root / 'protocol.json') != complete['protocol_sha256']:
        raise ValueError('protocol changed')
    for section, parent in [('source_sha256', ROOT), ('checkpoint_sha256', ROOT)]:
        for name, value in protocol[section].items():
            if digest(parent / name) != value:
                raise ValueError('frozen dependency changed: ' + name)
    for name, value in complete['outputs_sha256'].items():
        if digest(root / name) != value:
            raise ValueError('frozen result changed: ' + name)
    episodes = pd.read_csv(root / 'episodes.csv')
    validate_grid(episodes, protocol)
    expected_files = {f'seed{s:02d}_step{c}_{v}_{pd.Timestamp(d):%Y%m%d}.parquet'
        for s, c, v, d in episodes[KEYS[:4]].drop_duplicates().itertuples(index=False, name=None)}
    if expected_files != {x.name for x in (root / 'hourly').glob('*.parquet')}:
        raise ValueError('foreign/missing hourly block files')
    trace = pd.concat([pd.read_parquet(root / 'hourly' / n) for n in sorted(expected_files)], ignore_index=True)
    audited, trace = audit_traces(episodes, trace)
    if complete['episodes'] != len(episodes) or complete['hourly_rows'] != len(trace):
        raise ValueError('complete counts differ')
    out = ROOT / 'analysis' / protocol['name'] / 'complete'
    out.mkdir(parents=True, exist_ok=True)
    audited.to_csv(out / 'audited_episodes.csv', index=False)
    aggregate = audited.groupby(['checkpoint', 'scenario', 'mismatch', 'mode'])[METRICS].mean().reset_index()
    aggregate.to_csv(out / 'aggregate.csv', index=False)
    contrasts = pd.concat([paired_effects(audited, 'support_aware', mode)
        for mode in protocol['configuration']['modes'] if mode != 'support_aware'], ignore_index=True)
    contrasts.to_csv(out / 'paired_seed_effects.csv', index=False)
    score_quality(trace).to_csv(out / 'raw_policy_score_quality.csv', index=False)
    aliasing=first_action_observation_aliasing(trace)
    aliasing.to_csv(out / 'first_action_load_mismatch_aliasing.csv', index=False)
    physical_comparison(audited).to_csv(out / 'matched_physical_comparison_seed0.csv', index=False)
    (out / 'audit.json').write_text(json.dumps(dict(
        status='complete corrected two-seed development attribution, not confirmatory evidence',
        episodes=len(audited), hourly_rows=len(trace), protocol_sha256=complete['protocol_sha256'],
        analysis_sha256=digest(Path(__file__)), source_output_sha256=complete['outputs_sha256'],
        inference='12 dates/condition, two coupled model/disturbance seeds; hourly samples are not independent replicates',
        score='training-only normalized pre-action Mahalanobis; NOT ensemble error',
        random_comparator='training-reference score draws; NOT intervention-budget-matched',
        physical_comparator='seed0, exactly matched dates/scenarios/mismatch; standalone physical runs are not copied across actor seeds',
        initial_load_alias_pairs=len(aliasing),
        initial_load_alias_label_disagreements=int(aliasing.same_score_different_supply_label.sum()),
        joint_safety='union of legacy unit-mixed supply-score event, ramp event and SOC event; carrier energies reported separately',
        limits='weak learned backbones; no universal safety guarantee; latency concurrent; not a novel method validation'
    ), indent=2), encoding='utf-8')
    print(aggregate[aggregate.mismatch.eq('matched')][['checkpoint', 'scenario', 'mode',
        'unsafe_step_rate', 'joint_unsafe_rate', 'settled_cost_eur']].to_string(index=False))
    print('AUDIT PASSED', len(audited), 'episodes;', len(trace), 'hours;', out)


if __name__ == '__main__':
    main()

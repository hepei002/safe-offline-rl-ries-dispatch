"""Complete-context learning audit with saved-policy and physical reconstruction.

Uses only the frozen 2018 development calendar. It neither reads reserved2017
outcomes nor declares a ranked policy adequately trained or converged.
"""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import sha
from scripts.plan_jes_release import model_gate
from scripts.audit_bdg2_physical_balances import reconstruct
from scripts.audit_credible_v21 import near
from scripts.verify_jes_external_inputs import confined, check as check_external_input
from src.experiments.context_policy_evaluation import evaluate_context_policy
from src.offline_rl.inference_audit import load_canonical_policy
from src.optimization.deterministic_dispatch import load_dispatch_inputs

METRICS = ['full_settled_cost_eur', 'supply_unsafe_rate', 'joint_unsafe_rate',
           'storage_command_changed_rate', 'electric_unserved_mwh', 'heat_unserved_mwh_th']


def validate_learning_grid(f, seeds, checkpoints, starts, algorithm, regime):
    keys = ['seed', 'training_steps', 'start_utc']
    expected = {(s, k, d) for s in seeds for k in checkpoints for d in starts}
    observed = set(f[keys].itertuples(index=False, name=None))
    if len(f) != len(observed) or observed != expected:
        raise ValueError('complete learning seed/checkpoint/date grid required')
    if not f.algorithm.eq(algorithm).all() or not f.regime.eq(regime).all():
        raise ValueError('wrong algorithm or data-regime identity')
    if not np.isfinite(f[METRICS].apply(pd.to_numeric, errors='coerce').to_numpy()).all():
        raise ValueError('nonfinite learning outcome')
    for metric in ['supply_unsafe_rate', 'joint_unsafe_rate', 'storage_command_changed_rate']:
        if not f[metric].between(0, 1).all():
            raise ValueError('invalid event fraction')


def learning_summaries(f):
    per_seed = f.groupby(['algorithm', 'regime', 'seed', 'training_steps'])[METRICS].mean().reset_index()
    group = per_seed.groupby(['algorithm', 'regime', 'training_steps'])
    rows = []
    for key, part in group:
        row = dict(zip(['algorithm', 'regime', 'training_steps'], key), seeds=len(part))
        for metric in METRICS:
            v = part[metric].to_numpy(float)
            row[metric + '_mean'] = float(v.mean())
            row[metric + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else None
            row[metric + '_min'] = float(v.min())
            row[metric + '_max'] = float(v.max())
        rows.append(row)
    left = per_seed.loc[per_seed.training_steps.eq(20000)]
    right = per_seed.loc[per_seed.training_steps.eq(10000)]
    keys = ['algorithm', 'regime', 'seed']
    late = left.merge(right, on=keys, suffixes=('_20k', '_10k'), validate='one_to_one')
    if len(late) != len(left) or len(late) != len(right):
        raise ValueError('late-checkpoint comparison must be paired by seed')
    deltas = late[keys].copy()
    for metric in METRICS:
        deltas[metric + '_20k_minus_10k'] = late[metric + '_20k'] - late[metric + '_10k']
    return per_seed, pd.DataFrame(rows), deltas


def main():
    torch.set_num_threads(1)
    cp = ROOT / 'configs/jes_release_preflight_v1.yaml'
    cfg = yaml.safe_load(cp.read_text(encoding='utf-8'))
    selection_path = ROOT / 'analysis/reference_causal_context_v1/td3bc_selection_v1/selection.json'
    if not selection_path.exists():
        raise ValueError('ten-seed global development selection not complete; no final learning report')
    selection = json.loads(selection_path.read_text(encoding='utf-8'))
    if selection['seeds'] != list(range(10)) or selection['reserved_outcomes_read'] != 0:
        raise ValueError('selection identity differs')
    sources = [Path(__file__), cp, selection_path]
    records = []
    # Complete preflight BEFORE replay or report generation. No early-seed pilot
    # is silently promoted into a completed four-family learning comparison.
    for group in cfg['training_groups']:
        directory = ROOT / cfg['training_root'] / group['regime'] / group['algorithm']
        pp = directory / 'protocol.json'
        p = json.loads(pp.read_text(encoding='utf-8'))
        sources.append(pp)
        for name, digest in p['source_sha256'].items():
            if sha(ROOT / name) != digest:
                raise ValueError('frozen learning dependency changed: ' + name)
        for seed in group['seeds']:
            path = directory / f'development_seed{seed:02d}.csv'
            if not path.exists():
                raise ValueError('required seed evaluation absent: ' + str(path))
            f = pd.read_csv(path)
            validate_learning_grid(f, [seed], cfg['checkpoint_updates'], p['development_starts'], group['algorithm'], group['regime'])
            sources.append(path)
            for step in cfg['checkpoint_updates']:
                result = model_gate(ROOT, str(directory.relative_to(ROOT)), group['algorithm'], seed, step)
                if not result['passed']:
                    raise ValueError(result['reason'] + ': ' + result['path'])
                model = ROOT / result['path']
                hourly = directory / f'hourly_seed{seed:02d}_step{step:06d}.parquet'
                if not hourly.exists():
                    raise ValueError('saved development trace absent')
                sources.extend([model, hourly])
                records.append((group, seed, step, model, hourly, f.loc[f.training_steps.eq(step)].copy(), p['development_starts']))
    if len(records) != 72:
        raise ValueError('declared four-family/two-regime complete model inventory differs')
    source_hashes = {str(path.relative_to(ROOT)): sha(path) for path in sources}
    external_path = ROOT / 'release_assets/jes_external_inputs_v1.json'
    external = json.loads(external_path.read_text(encoding='utf-8'))
    source_hashes[str(external_path.relative_to(ROOT))] = sha(external_path)
    helper = ROOT / 'scripts/verify_jes_external_inputs.py'
    source_hashes[str(helper.relative_to(ROOT))] = sha(helper)
    for item in external['assets']:
        path = confined(ROOT, item['path'])
        check_external_input(path, item)
        source_hashes[item['path']] = sha(path)
    frame, system = load_dispatch_inputs()
    cost_path = ROOT / 'configs/behavior_policies.yaml'
    cost = yaml.safe_load(cost_path.read_text(encoding='utf-8'))
    source_hashes[str(cost_path.relative_to(ROOT))] = sha(cost_path)
    for folder in ['src']:
        source_hashes.update({str(path.relative_to(ROOT)): sha(path) for path in (ROOT / folder).rglob('*.py')})
    for name in ['scripts/plan_jes_release.py', 'scripts/audit_bdg2_physical_balances.py', 'scripts/audit_credible_v21.py',
                 'data/processed/exogenous/germany_joint_hourly_2017_2019.csv', 'configs/system.yaml']:
        source_hashes[name] = sha(ROOT / name)
    outputs, replay = [], []
    for group, seed, step, model, hourly, expected, starts in records:
        policy, metadata = load_canonical_policy(model)
        summary, trace = evaluate_context_policy(policy, starts, frame, system, cost, seed)
        saved = pd.read_parquet(hourly).sort_values(['start_utc', 'step']).reset_index(drop=True)
        regenerated = trace.sort_values(['start_utc', 'step']).reset_index(drop=True)
        if len(saved) != len(regenerated) or list(saved.start_utc) != list(regenerated.start_utc):
            raise ValueError('saved raw-learning trace calendar differs')
        for name in regenerated.select_dtypes(include='number'):
            near(saved[name], regenerated[name], 'saved-policy full development replay ' + name, 1e-7)
        summary = summary.sort_values('start_utc').reset_index(drop=True)
        expected = expected.sort_values('start_utc').reset_index(drop=True)
        for name in summary.select_dtypes(include='number'):
            near(expected[name], summary[name], 'learning summary replay ' + name, 1e-7)
        for start, part in saved.groupby('start_utc'):
            stamp = pd.Timestamp(start)
            physical = reconstruct(frame.loc[stamp:stamp + pd.Timedelta(hours=23)], system, cost, part)
            near(part.joint_unsafe.mean(), physical['audited_joint_unsafe_rate'], 'independent learning joint-event rate')
            replay.append(dict(algorithm=group['algorithm'], regime=group['regime'], seed=seed,
                               training_steps=step, start_utc=start, **physical))
        outputs.append(expected)
        print('LEARNING REPLAY', group['algorithm'], group['regime'], seed, step, flush=True)
    f = pd.concat(outputs, ignore_index=True)
    per_seed, aggregate, late = learning_summaries(f)
    out = ROOT / 'analysis/reference_causal_context_v1/final_learning_analysis'
    out.mkdir(parents=True, exist_ok=True)
    tables = {'development_episodes.csv': f, 'seed_checkpoint_means.csv': per_seed,
              'checkpoint_distributions.csv': aggregate, 'late_checkpoint_changes.csv': late,
              'independent_physical_replay.csv': pd.DataFrame(replay)}
    for name, table in tables.items():
        table.to_csv(out / name, index=False)
    for name, digest in source_hashes.items():
        if sha(ROOT / name) != digest:
            raise ValueError('learning audit dependency changed during replay: ' + name)
    manifest = dict(status='PASSED complete saved-policy and independent physical/cost reconstruction',
        models=len(records), development_episodes=len(f), simulated_hours=24 * len(f),
        chosen_global_td3bc_checkpoint=selection['chosen_checkpoint'], source_sha256=source_hashes,
        output_sha256={name: sha(out / name) for name in tables},
        limits='Same-evaluator saved-policy replay is complemented by independent conservation/cost checks. Development only; two-seed non-TD3 pilots do not support broad algorithm rankings. A completed budget, selected checkpoint or loss curve does not prove convergence/adequacy; reserved outcomes are not read.')
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('COMPLETE LEARNING REPORT', len(records), len(f), flush=True)


if __name__ == '__main__':
    main()

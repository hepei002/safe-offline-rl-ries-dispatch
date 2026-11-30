"""Locked-model held-out-year confirmation, not historical forecast evaluation."""
from pathlib import Path
from dataclasses import asdict
import argparse
import itertools
import json
import platform
import sys
import numpy as np
import pandas as pd
import scipy
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import sha
from scripts.prepare_bdg2_reserved import PREP, CONFIG, load_prepared
from scripts.evaluate_credible_v21 import KEYS, variants, run_episode
from src.experiments.model_mismatch import MismatchSpec
from src.offline_rl.inference_audit import load_canonical_policy
from src.offline_rl.causal_context import CONTEXT_NAMES
from src.safety.robust_backup import RobustEnvelope


def frozen_selection(cfg):
    path = ROOT / cfg['selection_reference']
    if not path.exists():
        raise ValueError('all ten models must be selected and frozen BEFORE any reserved controller outcome')
    p = json.loads(path.read_text(encoding='utf-8'))
    if p['seeds'] != cfg['actor_seeds'] or p['reserved_outcomes_read'] != 0:
        raise ValueError('selection does not match the ten-seed no-reserved-outcome contract')
    for section in ['source_sha256', 'checked_checkpoint_sha256']:
        for name, digest in p[section].items():
            if sha(ROOT / name) != digest:
                raise ValueError('frozen selection dependency changed: ' + name)
    training_path = ROOT / p['configuration']['training_directory'] / 'protocol.json'
    training = json.loads(training_path.read_text(encoding='utf-8'))
    if sha(training_path) != p['training_protocol_sha256'] or list(training['feature_order']) != list(CONTEXT_NAMES):
        raise ValueError('selected training observation/protocol contract differs')
    for name, digest in training['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('frozen training implementation changed: ' + name)
    policies = {}
    selected = p['selected_checkpoint_sha256']
    for name, digest in selected.items():
        if sha(ROOT / name) != digest:
            raise ValueError('selected checkpoint changed')
        policy, meta = load_canonical_policy(ROOT / name)
        seed = meta['seed']
        if seed in policies or meta['training_steps'] != p['chosen_checkpoint'] or meta['protocol_sha256'] != p['training_protocol_sha256']:
            raise ValueError('wrong selected policy identity')
        if meta['observation_contract'] != 'causal_nominal_remaining_episode_182_channels_v1' or len(policy.observation_mean) != len(CONTEXT_NAMES):
            raise ValueError('wrong selected policy feature contract')
        policies[seed] = policy
    if set(policies) != set(cfg['actor_seeds']) or len(selected) != 10:
        raise ValueError('selected checkpoint set is not exactly ten seeds')
    return p, policies


def expected_grid(case, starts, cfg):
    return {(case, cfg['noise_seed'], actor, source, 'nominal_daily_profile', start, condition['name'], mode)
            for start, condition, (actor, source, mode) in
            itertools.product(starts, cfg['hidden_conditions'], variants(cfg))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--view', required=True)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    if args.view not in cfg['views']:
        raise ValueError('unknown declared clock view')
    # Gate first: no inputs, output folder or controller episode before selection.
    selection, policies = frozen_selection(cfg)
    prepared = load_prepared()
    starts = prepared['starts'][:1] if args.smoke else prepared['starts']
    if len(variants(cfg)) != 35 or len(expected_grid(args.view, prepared['starts'], cfg)) * len(cfg['views']) != cfg['expected_episodes']:
        raise ValueError('confirmation Cartesian grid differs from the declared design')
    frame = pd.read_parquet(PREP / (args.view + '_reserved_2017.parquet'))
    system = yaml.safe_load((ROOT / cfg['system_reference']).read_text(encoding='utf-8'))
    cost = yaml.safe_load((ROOT / cfg['cost_reference']).read_text(encoding='utf-8'))
    uncertainty = yaml.safe_load((ROOT / cfg['uncertainty_reference']).read_text(encoding='utf-8'))
    cfg['storage_capacity_lower_factor'] = uncertainty['storage_capacity_lower_factor']
    envelope = RobustEnvelope(**uncertainty['envelope'])
    training_path = ROOT / selection['configuration']['training_directory'] / 'protocol.json'
    sources = dict(json.loads(training_path.read_text(encoding='utf-8'))['source_sha256'])
    sources.update(prepared['source_sha256'])
    sources.update({str((PREP / n).relative_to(ROOT)): digest for n, digest in prepared['output_sha256'].items()})
    sources.update(selection['source_sha256'])
    dependencies = [Path(__file__), ROOT / 'scripts/prepare_bdg2_reserved.py', ROOT / 'scripts/evaluate_credible_v21.py',
                    ROOT / 'scripts/credible_case_io.py', ROOT / 'scripts/evaluate_credible_filter_screen.py',
                    ROOT / 'scripts/evaluate_physical_backup_development.py', ROOT / cfg['selection_reference'],
                    PREP / 'preparation.json', CONFIG, ROOT / cfg['cost_reference'], ROOT / cfg['uncertainty_reference']]
    dependencies += sorted((ROOT / 'src').rglob('*.py'))
    sources.update({str(p.relative_to(ROOT)): sha(p) for p in dependencies})
    protocol = dict(configuration=cfg, starts=starts, view=args.view,
                    role='SMOKE only; not complete confirmation' if args.smoke else cfg['scope'],
                    selection_sha256=sha(ROOT / cfg['selection_reference']), chosen_checkpoint=selection['chosen_checkpoint'],
                    source_sha256=sources, checkpoint_sha256=selection['selected_checkpoint_sha256'],
                    mismatch_specs=[asdict(MismatchSpec(**item)) for item in cfg['hidden_conditions']],
                    software=dict(python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__, scipy=scipy.__version__, torch=torch.__version__))
    out = ROOT / cfg['results_dir'] / (args.view + ('_smoke' if args.smoke else ''))
    out.mkdir(parents=True, exist_ok=True)
    pp = out / 'protocol.json'
    payload = json.dumps(protocol, sort_keys=True, indent=2)
    if pp.exists() and pp.read_text(encoding='utf-8') != payload:
        raise ValueError('frozen reserved protocol changed')
    ep = out / 'episodes.csv'
    if ep.exists() and not args.resume:
        raise ValueError('existing reserved chunk; resume explicitly')
    pp.write_text(payload, encoding='utf-8')
    for name in ['hourly', 'plans']:
        (out / name).mkdir(exist_ok=True)
    expected = expected_grid(args.view, starts, cfg)
    rows = pd.read_csv(ep, keep_default_na=False).to_dict('records') if ep.exists() else []
    seen = set(tuple(row[n] for n in KEYS) for row in rows)
    if len(seen) != len(rows) or not seen.issubset(expected):
        raise ValueError('duplicate or foreign committed confirmation outcome')
    for start, item in itertools.product(starts, cfg['hidden_conditions']):
        block = {(args.view, cfg['noise_seed'], actor, source, 'nominal_daily_profile', start, item['name'], mode)
                 for actor, source, mode in variants(cfg)}
        if block.issubset(seen):
            continue
        if block & seen:
            raise ValueError('partially committed reserved physical block')
        stamp = pd.Timestamp(start)
        nominal = frame.loc[stamp:stamp + pd.Timedelta(hours=23)].copy()
        spec = MismatchSpec(**item)
        traces, plans, pending = [], [], []
        for actor, source, mode in variants(cfg):
            key = (args.view, cfg['noise_seed'], actor, source, 'nominal_daily_profile', start, item['name'], mode)
            try:
                summary, trace, plan = run_episode(nominal, system, cost, spec, mode, source,
                                                   policies.get(actor), cfg['noise_seed'], envelope, cfg)
            except Exception as error:
                (out / 'FAILED.json').write_text(json.dumps(dict(key=dict(zip(KEYS, key)),
                    error_type=type(error).__name__, error=str(error), protocol_sha256=sha(pp)), indent=2), encoding='utf-8')
                raise
            identity = dict(zip(KEYS, key))
            pending.append(dict(identity, **summary))
            traces.append(trace.assign(**identity))
            if not plan.empty:
                plans.append(plan.assign(**identity))
        name = f'{stamp:%Y%m%d}_{item["name"]}.parquet'
        pd.concat(traces, ignore_index=True).to_parquet(out / 'hourly' / name, index=False)
        pd.concat(plans, ignore_index=True).to_parquet(out / 'plans' / name, index=False)
        rows.extend(pending)
        seen.update(block)
        temporary = ep.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(ep)
        print('RESERVED', args.view, len(rows), '/', len(expected), start, item['name'], flush=True)
    if seen != expected:
        raise ValueError('reserved grid incomplete')
    outputs = [ep, *sorted((out / 'hourly').glob('*.parquet')), *sorted((out / 'plans').glob('*.parquet'))]
    for section in ['source_sha256', 'checkpoint_sha256']:
        for name, digest in protocol[section].items():
            if sha(ROOT / name) != digest:
                raise ValueError('dependency changed during confirmation: ' + name)
    (out / 'COMPLETE.json').write_text(json.dumps(dict(episodes=len(rows), hours=24 * len(rows),
        protocol_sha256=sha(pp), output_sha256={str(p.relative_to(out)): sha(p) for p in outputs}), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

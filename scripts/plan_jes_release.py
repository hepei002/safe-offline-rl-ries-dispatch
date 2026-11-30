"""Read-only evidence preflight plus local inventory; never upload or publish."""
from pathlib import Path, PureWindowsPath
import argparse
import hashlib
import json
import sys
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.offline_rl.inference_audit import load_canonical_policy


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def permitted_path(name):
    name = str(name).replace('\\', '/')
    windows = PureWindowsPath(name)
    parts = name.split('/')
    if windows.is_absolute() or windows.drive or name.startswith('/') or '..' in parts:
        return False
    forbidden = {'.git', '.codex', '.agents', '.aws', '.ssh', '__pycache__', 'manuscript', 'node_modules'}
    if any(p.lower() in forbidden or p.lower().startswith('submit') for p in parts):
        return False
    if any(p.lower().startswith('.env') or p.lower() in {'credentials', 'id_rsa', 'id_ed25519'} for p in parts):
        return False
    if Path(name).suffix.lower() in {'.pem', '.key', '.pfx', '.p12'}:
        return False
    return not name.lower().startswith('data/raw/')


def evidence_gate(root, name, field=None, expected=None, status_prefix=None):
    path = root / name
    result = dict(path=name, passed=False)
    if not path.is_file():
        return dict(result, reason='required file absent')
    try:
        p = json.loads(path.read_text(encoding='utf-8'))
        if field is not None and p.get(field) != expected:
            raise ValueError('declared complete count differs: ' + field)
        if status_prefix is not None and not p.get('status', '').startswith(status_prefix):
            raise ValueError('independent audit does not report the required status')
        if p.get('partial') or p.get('smoke'):
            raise ValueError('partial/smoke evidence is not final evidence')
        checked = 0
        for key in ['source_sha256', 'checkpoint_sha256', 'audit_dependencies_sha256',
                    'audit_source_sha256', 'verification_source_sha256']:
            for target, value in p.get(key, {}).items():
                dependency = root / target.replace('\\', '/')
                if not dependency.resolve().is_relative_to(root.resolve()):
                    raise ValueError('recorded dependency escapes the workspace')
                if not dependency.is_file() or digest(dependency) != value:
                    raise ValueError('recorded dependency absent/changed: ' + target)
                checked += 1
        return dict(result, passed=True, sha256=digest(path), checked_dependency_hashes=checked)
    except (OSError, ValueError, TypeError, AttributeError) as error:
        return dict(result, reason=str(error))


def model_gate(root, directory, algorithm, seed, step):
    name = f'{directory}/models/{algorithm}_seed{seed:02d}_step{step:06d}.pt'
    path = root / name
    result = dict(path=name, passed=False)
    if not path.exists():
        return dict(result, reason='required model checkpoint absent')
    try:
        protocol = root / directory / 'protocol.json'
        _, meta = load_canonical_policy(path)
        if meta['algorithm'] != algorithm or meta['seed'] != seed or meta['training_steps'] != step or meta['protocol_sha256'] != digest(protocol):
            raise ValueError('checkpoint identity differs')
        if meta['observation_contract'] != 'causal_nominal_remaining_episode_182_channels_v1':
            raise ValueError('legacy/non-context checkpoint is not interchangeable')
        return dict(result, passed=True, sha256=digest(path))
    except (OSError, ValueError, KeyError) as error:
        return dict(result, reason=str(error))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--inventory', action='store_true', help='hash candidate code/inputs too; no archive or public upload')
    args = parser.parse_args()
    cp = ROOT / 'configs/jes_release_preflight_v1.yaml'
    cfg = yaml.safe_load(cp.read_text(encoding='utf-8'))
    checks, roots = [], list(cfg['input_roots'])
    for reference, audit_root, count_field in [
        ('core_reference', 'analysis/credible_v21_expanded', 'episodes'),
        ('forecast_reference', 'analysis/causal_forecast_control_v1', 'executed_episodes'),
        ('confirmation_reference', 'analysis/bdg2_reserved_confirmation_v1', 'episodes')]:
        experiment = yaml.safe_load((ROOT / cfg[reference]).read_text(encoding='utf-8'))
        if reference == 'core_reference':
            chunks = [(f'{case}_noise{noise:02d}', 2376 if case == 'germany_2018' else 1980)
                      for case in experiment['cases'] for noise in experiment['noise_seeds']]
        elif reference == 'forecast_reference':
            chunks = [(case, 120 if case == 'germany_2018' else 100) for case in experiment['cases']]
        else:
            chunks = [(view, experiment['expected_episodes'] // len(experiment['views'])) for view in experiment['views']]
            checks.append(evidence_gate(ROOT, experiment['selection_reference']))
        for chunk, count in chunks:
            directory = experiment['results_dir'] + '/' + chunk
            roots.append(directory)
            checks.append(evidence_gate(ROOT, directory + '/COMPLETE.json', 'episodes' if reference != 'forecast_reference' else 'executed_episodes', count))
            checks.append(evidence_gate(ROOT, audit_root + '/' + chunk + '/audit.json', count_field, count, 'PASSED'))
    for item in cfg['extra_evidence']:
        checks.append(evidence_gate(ROOT, item['path'], item.get('field'), item.get('expected'), item.get('status_prefix')))
    for group in cfg['training_groups']:
        directory = f'{cfg["training_root"]}/{group["regime"]}/{group["algorithm"]}'
        roots.append(directory)
        for seed in group['seeds']:
            for step in cfg['checkpoint_updates']:
                checks.append(model_gate(ROOT, directory, group['algorithm'], seed, step))
        # Four checkpoints x36 validation days per seed; never infer completion
        # from the existence of a heartbeat or the largest update label alone.
        for seed in group['seeds']:
            name = directory + f'/development_seed{seed:02d}.csv'
            path = ROOT / name
            good, reason = False, 'complete checkpoint/date grid absent'
            if path.exists():
                f = pd.read_csv(path)
                expected = {(step, start) for step in cfg['checkpoint_updates'] for start in json.loads((ROOT / directory / 'protocol.json').read_text())['development_starts']}
                actual = set(f[['training_steps', 'start_utc']].itertuples(index=False, name=None))
                good = actual == expected and len(f) == len(expected)
            checks.append(dict(path=name, passed=good, reason=None if good else reason))
    candidates = set()
    if args.inventory:
        for folder in ['src', 'scripts', 'tests']:
            candidates.update(p for p in (ROOT / folder).rglob('*.py') if p.is_file())
        candidates.update(p for p in (ROOT / 'configs').glob('*.yaml') if p.is_file())
        for folder in roots:
            if (ROOT / folder).is_dir():
                candidates.update(p for p in (ROOT / folder).rglob('*') if p.is_file() and p.suffix in {'.csv', '.json', '.parquet', '.yaml', '.pt'}
                                  and 'source_snapshot' not in p.parts and not p.name.startswith(('heartbeat_', 'training_state_')))
        candidates.update(ROOT / name for name in ['LICENSE', 'requirements-research-tested.txt'])
    inventory = []
    for path in sorted(candidates):
        relative = path.relative_to(ROOT).as_posix()
        if not permitted_path(relative) or path.is_symlink():
            raise ValueError('private/unsafe candidate must not enter public inventory: ' + relative)
        inventory.append(dict(path=relative, bytes=path.stat().st_size, sha256=digest(path)))
    report = dict(configuration=cfg, evidence_complete=all(x['passed'] for x in checks),
                  ready_for_public_release=False, checks=checks, inventory_requested=args.inventory,
                  candidate_files=len(inventory) if args.inventory else None,
                  candidate_bytes=sum(x['bytes'] for x in inventory) if args.inventory else None,
                  scope='Local preflight only: no archive/deposit/push; clean-extraction reproduction, complete licence mapping and final author approval still required.',
                  source_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), cp]})
    out = ROOT / 'analysis/jes_release_preflight_v1'
    out.mkdir(parents=True, exist_ok=True)
    if args.inventory:
        pd.DataFrame(inventory).to_csv(out / 'candidate_inventory.csv', index=False)
        report['candidate_inventory_sha256'] = digest(out / 'candidate_inventory.csv')
    (out / 'readiness.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    failures = [x for x in checks if not x['passed']]
    print('EVIDENCE CHECKS', len(checks), 'passed', len(checks) - len(failures), 'pending/failed', len(failures), flush=True)
    for item in failures[:12]:
        print(item['path'], ':', item['reason'], flush=True)
    print('PUBLIC RELEASE: NOT CLAIMED; local preflight only', flush=True)
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()

"""Assemble a new local candidate only; no network, archive or publication."""
from pathlib import Path, PurePosixPath
import argparse
import csv
import hashlib
import json
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.plan_jes_release import permitted_path

EVIDENCE_ROOTS = [
    'tests/fixtures',
    'release_assets',
    'analysis/jes_external_inputs_v1',
    'analysis/credible_v21_expanded',
    'analysis/matched_correction_diagnostic_v1/full',
    'analysis/storage_admission_sensitivity_v1',
    'analysis/causal_forecast_diagnostic_v1',
    'analysis/causal_forecast_control_v1',
    'analysis/bdg2_reserved_confirmation_v1',
    'analysis/bdg2_clock_views_v1',
    'analysis/reference_information_scope_20261127',
    'analysis/reference_causal_context_v1/td3bc_selection_v1',
    'analysis/reference_causal_context_v1/td3bc_selection_figure_v1',
    'analysis/reference_causal_context_v1/final_learning_analysis',
    'results/jes_rebuild/credible_v2_expanded/robin_gmt_2016_noise00',
    'analysis/credible_v2_expanded/robin_gmt_2016_noise00',
    'data/processed/bdg2_clock_views_v1',
]
EXTENSIONS = {'.py', '.yaml', '.yml', '.csv', '.json', '.parquet', '.pt', '.npz', '.md', '.txt'}


def primary_artifact(name):
    parts = PurePosixPath(str(name).replace('\\', '/')).parts
    return not any('smoke' in p.lower() or p.lower().startswith(('partial_', 'audit_partial_')) for p in parts[:-1])


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_source(root, name):
    name = str(name).replace('\\', '/')
    if not permitted_path(name):
        raise ValueError('private/unsafe source: ' + name)
    p = root / name
    if not p.resolve().is_relative_to(root.resolve()):
        raise ValueError('source escapes root')
    # Reject ancestor symlinks too, not just the final component.
    q = p
    while q != root:
        if q.is_symlink():
            raise ValueError('symlink in source path')
        q = q.parent
    return p


def declared_hashes(value):
    if isinstance(value, dict):
        for key, child in value.items():
            if isinstance(child, str) and re.fullmatch('[0-9a-fA-F]{64}', child):
                if '/' in key or '\\' in key or PurePosixPath(key).suffix:
                    yield key, child.lower()
            elif isinstance(child, (dict, list)):
                yield from declared_hashes(child)
    elif isinstance(value, list):
        for child in value:
            yield from declared_hashes(child)


def inspect_dependencies(root, selected):
    """Resolve checksum maps without replacing recorded bytes or private inputs."""
    queue = list(selected)
    seen = set()
    issues = []
    by_basename = {}
    for item in selected:
        by_basename.setdefault(PurePosixPath(item).name, []).append(item)
    while queue:
        name = queue.pop()
        if name in seen:
            continue
        seen.add(name)
        p = safe_source(root, name)
        if p.suffix != '.json':
            continue
        try:
            payload = json.loads(p.read_text(encoding='utf-8'))
        except (UnicodeError, ValueError):
            issues.append(dict(manifest=name, reason='JSON not parsed'))
            continue
        for target, expected in declared_hashes(payload):
            target = target.replace('\\', '/')
            # Accept either workspace-relative maps or sibling output names.
            options = [target, (PurePosixPath(name).parent / target).as_posix()]
            # Some acquisition auditors store output basenames in an analysis
            # report although the actual outputs live under data/processed.
            # Content identity is required; a matching filename is insufficient.
            # A snapshot is an exact copy, not a new experiment directory.
            # Resolve its local output names in the ORIGINAL context as well.
            parts = PurePosixPath(name).parts
            if 'source_snapshot' in parts:
                index = parts.index('source_snapshot')
                tail = parts[index + 1:]
                if tail and tail[0] in {'data', 'results', 'analysis', 'src', 'scripts', 'configs'}:
                    origin = PurePosixPath(*tail).parent
                else:
                    origin = PurePosixPath(*parts[:index])
                options.append((origin / target).as_posix())
            if '/' not in target:
                options.extend(by_basename.get(target, []))
            found = False
            for candidate in dict.fromkeys(options):
                try:
                    dependency = safe_source(root, candidate)
                except ValueError:
                    continue
                if dependency.is_file() and digest(dependency) == expected:
                    if candidate not in selected:
                        selected.add(candidate)
                        queue.append(candidate)
                        by_basename.setdefault(PurePosixPath(candidate).name, []).append(candidate)
                    found = True
                    break
            if not found:
                issues.append(dict(manifest=name, dependency=target,
                                   expected_sha256=expected,
                                   reason='missing, changed, or excluded by privacy/raw-data boundary'))
    return issues


def copy_checked(source, destination, expected):
    if digest(source) != expected:
        raise ValueError('source changed since inventory: ' + str(source))
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    if digest(destination) != expected or digest(source) != expected:
        raise ValueError('copy/source verification failed: ' + str(source))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--copy-to', help='new single directory name inside release_staging; default is plan only')
    args = parser.parse_args()
    preflight = ROOT / 'analysis/jes_release_preflight_v1'
    readiness = json.loads((preflight / 'readiness.json').read_text(encoding='utf-8'))
    inventory_path = preflight / 'candidate_inventory.csv'
    if digest(inventory_path) != readiness.get('candidate_inventory_sha256'):
        raise ValueError('candidate inventory differs from its readiness report')
    rows = list(csv.DictReader(inventory_path.open(encoding='utf-8', newline='')))
    selected = set()
    for row in rows:
        p = safe_source(ROOT, row['path'])
        if digest(p) != row['sha256']:
            raise ValueError('candidate changed; rerun preflight: ' + row['path'])
        selected.add(row['path'])
    for folder in EVIDENCE_ROOTS:
        for p in (ROOT / folder).rglob('*'):
            if (p.is_file() and p.suffix in EXTENSIONS
                    and not p.name.startswith(('heartbeat_', 'training_state_'))
                    and primary_artifact(p.relative_to(ROOT).as_posix())):
                name = p.relative_to(ROOT).as_posix()
                safe_source(ROOT, name)
                selected.add(name)
    issues = inspect_dependencies(ROOT, selected)
    manifest = dict(status='LOCAL INCOMPLETE CANDIDATE; NOT FOR PUBLIC DISTRIBUTION',
                    ready_for_public_release=False, files={}, dependency_issues=issues,
                    evidence_pending=[x for x in readiness['checks'] if not x['passed']],
                    preflight_sha256=digest(preflight / 'readiness.json'),
                    builder_sha256=digest(Path(__file__)),
                    pending=(['complete learning evidence'] if not readiness['evidence_complete'] else [])
                            + ['source-specific redistribution review',
                               'supported clean-extraction verification', 'author-reviewed release metadata',
                               'explicit external publication action'])
    for name in sorted(selected):
        p = safe_source(ROOT, name)
        manifest['files'][name] = dict(bytes=p.stat().st_size, sha256=digest(p))
    if args.copy_to:
        name = args.copy_to
        if not re.fullmatch('[A-Za-z0-9][A-Za-z0-9_.-]{0,100}', name) or name in {'.', '..'}:
            raise ValueError('destination must be a simple new directory name')
        out = ROOT / 'release_staging' / name
        if out.exists():
            raise ValueError('refusing to overwrite any existing candidate directory')
        out.mkdir(parents=True)
        for name, item in manifest['files'].items():
            copy_checked(safe_source(ROOT, name), out / name, item['sha256'])
        additions = {
            'README.md': ROOT / 'release_assets/JES_EVIDENCE_README.md',
            'licenses/BDG2_UPSTREAM_LICENSE.txt': ROOT / 'data/raw/bdg2_9b97ccbe/LICENSE',
            'licenses/GERMAN_SOURCE_LEDGER.md': ROOT / 'docs/data_provenance.md',
            'licenses/OPSD_TIME_SERIES_DATAPACKAGE.json': ROOT / 'data/raw/opsd/datapackage.json',
            'licenses/OPSD_WEATHER_README.md': ROOT / 'data/raw/opsd_weather/README.md',
            'licenses/WHEN2HEAT_DATAPACKAGE.json': ROOT / 'data/raw/when2heat/datapackage.json',
        }
        for name, source in additions.items():
            value = digest(source)
            copy_checked(source, out / name, value)
            manifest['files'][name] = dict(bytes=source.stat().st_size, sha256=value)
        (out / 'LOCAL_CANDIDATE_MANIFEST.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        print('LOCAL COPY', out)
    else:
        out = ROOT / 'analysis/jes_release_preflight_v1'
        (out / 'dependency_plan.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('FILES', len(manifest['files']), 'BYTES', sum(x['bytes'] for x in manifest['files'].values()),
          'DEPENDENCY ISSUES', len(issues), 'EVIDENCE PENDING', len(manifest['evidence_pending']))
    print('No archive, upload, deposit, push or manuscript publication performed.')


if __name__ == '__main__':
    main()

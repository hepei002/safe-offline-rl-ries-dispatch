"""Check pinned runtime inputs; copying/downloading requires explicit flags."""
from pathlib import Path, PureWindowsPath
import argparse
import hashlib
import json
import shutil
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    value = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            value.update(block)
    return value.hexdigest()


def confined(root, relative):
    name = str(relative).replace('\\', '/')
    if (not name.startswith('data/raw/') or '..' in name.split('/')
            or PureWindowsPath(name).drive or Path(name).is_absolute()):
        raise ValueError('external-input path must be relative inside data/raw')
    p = root / name
    if not p.resolve().is_relative_to(root.resolve()):
        raise ValueError('external input escapes root')
    q = p
    while q != root:
        if q.is_symlink():
            raise ValueError('symlink in external-input path')
        q = q.parent
    return p


def check(path, item):
    if not path.is_file() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
        raise ValueError('missing or changed pinned external input: ' + str(path))


def obtain(root, item, from_directory=None, download=False):
    target = confined(root, item['path'])
    if target.exists():
        check(target, item)
        return 'verified existing input'
    if from_directory is None and not download:
        raise FileNotFoundError('external input absent; use --from-directory or --download explicitly: ' + item['path'])
    temporary = target.with_suffix(target.suffix + '.part')
    if temporary.exists():
        raise ValueError('existing partial input retained; refusing overwrite')
    target.parent.mkdir(parents=True, exist_ok=True)
    if from_directory is not None:
        source = confined(from_directory, item['path'])
        check(source, item)
        with source.open('rb') as inp, temporary.open('xb') as out:
            shutil.copyfileobj(inp, out)
        mode = 'copied explicitly supplied upstream input'
    else:
        url = urllib.parse.urlsplit(item['url'])
        if (url.scheme != 'https' or url.hostname != 'data.open-power-system-data.org'
                or url.username or url.password):
            raise ValueError('only the pinned HTTPS OPSD origin is allowed')
        with urllib.request.urlopen(item['url'], timeout=120) as inp, temporary.open('xb') as out:
            shutil.copyfileobj(inp, out)
        mode = 'downloaded explicitly requested upstream input'
    check(temporary, item)
    if target.exists():
        raise ValueError('target appeared during acquisition; partial retained')
    temporary.rename(target)
    check(target, item)
    return mode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--from-directory', type=Path, help='copy exact pinned input from an existing local dataset root')
    mode.add_argument('--download', action='store_true', help='explicitly fetch the pinned public OPSD input; no upload')
    args = parser.parse_args()
    manifest = ROOT / 'release_assets/jes_external_inputs_v1.json'
    config = json.loads(manifest.read_text(encoding='utf-8'))
    rows = []
    for item in config['assets']:
        result = obtain(ROOT, item, args.from_directory.resolve() if args.from_directory else None, args.download)
        rows.append(dict(path=item['path'], bytes=item['bytes'], sha256=item['sha256'], mode=result))
    out = ROOT / 'analysis/jes_external_inputs_v1'
    out.mkdir(parents=True, exist_ok=True)
    report = dict(status='PASSED explicit external runtime input verification', inputs=len(rows),
                  assets=rows, source_sha256={str(p.relative_to(ROOT)): digest(p) for p in [Path(__file__), manifest]},
                  scope=config['scope'])
    report['source_sha256'].update({item['path']: digest(confined(ROOT, item['path'])) for item in config['assets']})
    (out / 'verification.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(report['status'], report['inputs'], 'No raw redistribution or frozen-protocol rewrite.')


if __name__ == '__main__':
    main()

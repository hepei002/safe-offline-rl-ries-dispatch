"""Non-destructive local source/model snapshot before changing a frozen version.

No manuscript/raw data upload or redistribution. Large/tabular inputs remain
hash-addressed external references. Existing snapshot files are never replaced.
"""
from pathlib import Path
import argparse
import datetime
import hashlib
import json
import platform
import shutil
import zipfile
import numpy as np
import pandas as pd
import scipy
import torch
ROOT=Path(__file__).resolve().parents[1]


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser();p.add_argument('--results',required=True);a=p.parse_args()
    run=(ROOT/a.results).resolve();run.relative_to(ROOT.resolve())
    pp=run/'protocol.json';cp=run/'COMPLETE.json';protocol=json.loads(pp.read_text(encoding='utf-8'));complete=json.loads(cp.read_text(encoding='utf-8'))
    if sha(pp)!=complete['protocol_sha256']:raise ValueError('protocol identity differs')
    for n,v in complete.get('output_sha256',complete.get('outputs_sha256',{})).items():
        if sha(run/n)!=v:raise ValueError('result artifact changed')
    out=run/'source_snapshot';out.mkdir(exist_ok=True)
    copied={};external={}
    sources=dict(protocol['source_sha256']);sources.update(protocol.get('checkpoint_sha256',{}))
    for n,v in sources.items():
        source=(ROOT/n).resolve();source.relative_to(ROOT.resolve())
        target=(out/n).resolve();target.relative_to(out.resolve())
        if sha(source)!=v:raise ValueError('cannot snapshot changed source: '+n)
        if source.suffix.lower() in {'.py','.yaml','.yml','.json','.toml','.pt'}:
            if target.exists():
                if sha(target)!=v:raise ValueError('existing source snapshot differs')
            else:target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
            copied[n]=v
        else:external[n]=v
    for name,source in [('experiment_protocol.json',pp),('experiment_COMPLETE.json',cp),('LICENSE',ROOT/'LICENSE')]:
        target=out/name
        if target.exists() and sha(target)!=sha(source):raise ValueError('existing snapshot metadata differs')
        if not target.exists():shutil.copy2(source,target)
        copied[name]=sha(target)
    manifest=out/'manifest.json'
    if manifest.exists():
        previous=json.loads(manifest.read_text(encoding='utf-8'))
        if previous['copied_sha256']!=copied or previous['external_input_sha256']!=external:raise ValueError('snapshot identity changed')
    else:
        manifest.write_text(json.dumps(dict(protocol_sha256=sha(pp),copied_sha256=copied,external_input_sha256=external,
            archived_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            software_observed_at_archive=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,torch=torch.__version__),
            notice='Local historical source/model snapshot, not a public release or submission package. Input data retain their original licenses and are not included. Archive-time software observation is not substituted for an absent launch-time version record.'),sort_keys=True,indent=2),encoding='utf-8')
    archive=run/'frozen_source_models.zip'
    if not archive.exists():
        with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED) as z:
            for path in sorted(out.rglob('*')):
                if path.is_file():z.write(path,path.relative_to(out))
    with zipfile.ZipFile(archive) as z:
        if z.read('manifest.json')!=manifest.read_bytes():raise ValueError('zip manifest differs from snapshot')
        for n,v in copied.items():
            if hashlib.sha256(z.read(n.replace('\\','/'))).hexdigest()!=v:raise ValueError('zip differs from snapshot')
    print('SNAPSHOT VERIFIED',len(copied),'files;',len(external),'external input hashes;',sha(archive))


if __name__=='__main__':main()

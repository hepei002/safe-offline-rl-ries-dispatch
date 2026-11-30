"""Pinned public BDG2 source acquisition for an independent demand case.

Original files/license are retained separately. No user manuscript is sent and
no raw or adapted data are published by this script. LFS sizes and SHA-256
must match before a meter CSV is accepted; pointer files are not meter data.
"""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json
import re
import time
import requests
ROOT=Path(__file__).resolve().parents[1]
REPO='buds-lab/building-data-genome-project-2'
COMMIT='9b97ccbe90096aff42ed4fd6493bf7ae692d7118'
PATHS=['LICENSE','README.md','data/metadata/metadata.csv',
       'data/meters/cleaned/electricity_cleaned.csv','data/meters/cleaned/hotwater_cleaned.csv',
       'data/meters/cleaned/steam_cleaned.csv','data/weather/weather.csv']


def parse_lfs_pointer(content):
    if not content.startswith(b'version https://git-lfs.github.com/spec/v1'):return None
    text=content.decode('ascii')
    digest=re.search(r'^oid sha256:([a-f0-9]{64})$',text,re.M)
    size=re.search(r'^size (\d+)$',text,re.M)
    if digest is None or size is None:raise ValueError('invalid LFS pointer')
    return digest.group(1),int(size.group(1))


def file_digest(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def main():
    out=ROOT/'data/raw/bdg2_9b97ccbe';out.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='RIES-independent-demand-source-audit/1.0'
    manifest_path=out/'source_manifest.json'
    old=json.loads(manifest_path.read_text(encoding='utf-8')) if manifest_path.exists() else {}
    records={r['repository_path']:r for r in old.get('files',[])}
    for relative in PATHS:
        url=f'https://raw.githubusercontent.com/{REPO}/{COMMIT}/{relative}'
        response=session.get(url,timeout=(15,60));response.raise_for_status();pointer=response.content
        lfs=parse_lfs_pointer(pointer);expected,size=lfs if lfs else (hashlib.sha256(pointer).hexdigest(),len(pointer))
        target=out/relative;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if target.stat().st_size!=size or file_digest(target)!=expected:raise ValueError(f'existing source mismatch: {relative}')
        elif lfs:
            media=f'https://media.githubusercontent.com/media/{REPO}/{COMMIT}/{relative}'
            temporary=target.with_suffix(target.suffix+'.part')
            for attempt in range(3):
                try:
                    with session.get(media,stream=True,timeout=(15,90)) as download:
                        download.raise_for_status()
                        with temporary.open('wb') as handle:
                            for block in download.iter_content(1024*1024):
                                if block:handle.write(block)
                    if temporary.stat().st_size!=size or file_digest(temporary)!=expected:
                        raise ValueError('LFS binary size/hash mismatch')
                    temporary.replace(target);break
                except (requests.RequestException,ValueError):
                    if attempt==2:raise
                    time.sleep(3*(attempt+1))
        else:target.write_bytes(pointer)
        records[relative]=dict(repository_path=relative,pinned_commit=COMMIT,source_url=url,
            media_url=f'https://media.githubusercontent.com/media/{REPO}/{COMMIT}/{relative}' if lfs else None,
            bytes=size,sha256=expected,lfs=bool(lfs),downloaded_utc=records.get(relative,{}).get('downloaded_utc',datetime.now(timezone.utc).isoformat()))
        manifest=dict(dataset='Building Data Genome Project 2',repository=f'https://github.com/{REPO}',
            pinned_commit=COMMIT,source_publication_doi='10.1038/s41597-020-00712-x',
            license_as_supplied='Repository LICENSE header: Attribution-ShareAlike 4.0 Unported; retain exact source text and attribution; not the code MIT license.',
            role='candidate independent measured demand source; NO validated dispatch/field-deployment claim yet',
            raw_meter_units='Provider wiki: all energy meters kWh per hourly interval; local timezone timestamps; not Kaggle subset units',
            source_documentation='https://github.com/buds-lab/building-data-genome-project-2/wiki/Meters-data-features',
            files=list(records.values()))
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        print('VERIFIED',relative,size,expected,flush=True)
    if set(records)!=set(PATHS):raise ValueError('incomplete candidate source acquisition')


if __name__=='__main__':main()

"""Read-only bibliography audit against public Crossref/DataCite metadata.

No entry is edited automatically. Identifier resolution is distinct from title,
venue, year and author agreement; unresolved entries remain explicitly open.
"""
from pathlib import Path
import argparse
import difflib
import hashlib
import html
import json
import re
import time
import unicodedata
import requests
ROOT=Path(__file__).resolve().parents[1]


def parse_bib(text):
    text=text.lstrip('\ufeff')
    entries=[]
    for part in re.split(r'(?m)^@',text)[1:]:
        head=re.match(r'(\w+)\s*\{\s*([^,]+),',part)
        if not head:continue
        entry={'type':head.group(1).lower(),'key':head.group(2).strip()}
        for match in re.finditer(r'(?m)^\s*(\w+)\s*=\s*\{',part):
            i=match.end();start=i;depth=1
            while i<len(part) and depth:
                if part[i]=='{' and (i==0 or part[i-1]!='\\'):depth+=1
                elif part[i]=='}' and (i==0 or part[i-1]!='\\'):depth-=1
                i+=1
            if depth:raise ValueError(f'unclosed field in {entry["key"]}')
            entry[match.group(1).lower()]=part[start:i-1]
        entries.append(entry)
    if len({e['key'] for e in entries})!=len(entries):raise ValueError('duplicate BibTeX keys')
    return entries


def normalized(text):
    text=html.unescape(str(text)).lower().replace('\\&','and').replace('&','and')
    # Both Unicode and LaTeX accent encodings must preserve the base letter.
    text=re.sub(r'\\(?:v|c|H|u|r|k|b|d)\s*\{([a-z])\}',r'\1',text,flags=re.I)
    text=unicodedata.normalize('NFKD',text)
    return re.sub(r'[^a-z0-9]','',text)


def metadata_from_crossref(x):
    return dict(provider='Crossref',doi=x.get('DOI'),title=x.get('title',[''])[0],
        container=x.get('container-title',[]),type=x.get('type'),authors=x.get('author',[]),
        years=sorted({d['date-parts'][0][0] for field in ['published','published-print','published-online','issued']
                     if (d:=x.get(field)) and d.get('date-parts')}),
        volume=x.get('volume'),issue=x.get('issue'),pages=x.get('page'),url=x.get('URL'))


def metadata_from_datacite(x):
    x=x['attributes']
    return dict(provider='DataCite',doi=x.get('doi'),title=x.get('titles',[{}])[0].get('title',''),
        container=[x.get('publisher','')],type=x.get('types',{}).get('resourceTypeGeneral'),
        authors=x.get('creators',[]),years=[x.get('publicationYear')],url=x.get('url'))


def get(session,url):
    for attempt in range(3):
        r=session.get(url,timeout=25)
        if r.status_code!=429:return r
        time.sleep(3*(attempt+1))
    return r


def assess(entry,metadata):
    similarity=difflib.SequenceMatcher(None,normalized(entry.get('title','')),normalized(metadata['title'])).ratio()
    venue=entry.get('journal') or entry.get('booktitle')
    venue_matches=(None if not venue else any(normalized(venue)==normalized(v) for v in metadata.get('container',[])))
    year_matches=int(entry['year']) in metadata['years'] if entry.get('year','').isdigit() else None
    status='metadata_agrees'
    if similarity<.97:status='title_mismatch'
    elif venue_matches is False:status='venue_needs_review'
    elif year_matches is False:status='year_needs_review'
    authors=normalized(entry.get('author',''));families=[]
    for author in metadata.get('authors',[]):
        family=author.get('family') or author.get('familyName')
        if family and len(normalized(family))>2:families.append(family)
    missing=[name for name in families if normalized(name) not in authors]
    if missing and status=='metadata_agrees':status='author_needs_review'
    return dict(status=status,title_similarity=similarity,venue_matches=venue_matches,
                year_matches=year_matches,registry_family_names_not_found=missing)


def entry_digest(entry):
    return hashlib.sha256(json.dumps(entry,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()


def apply_primary_resolution(row,resolution):
    """Never let a manual identity check approve a changed bibliography entry."""
    if resolution is None:return row
    row['automated_status']=row['status']
    if resolution['entry_sha256']!=entry_digest(row['input']):
        row.update(status='manual_resolution_stale',primary_resolution=resolution)
    else:
        row.update(status='primary_identity_checked',primary_resolution=resolution)
    return row


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true',
        help='Refetch registry facts, including any previously locale-corrupted cache')
    args=parser.parse_args()
    path=ROOT/'submit - EPSR/manuscript/references.bib';entries=parse_bib(path.read_text(encoding='utf-8'))
    out=ROOT/'analysis/literature/working_bibliography_audit';out.mkdir(parents=True,exist_ok=True)
    # Windows locale defaults are not UTF-8. Re-reading a UTF-8 cache with GBK
    # manufactured author mismatches although the API response was correct.
    cache_path=out/'registry_cache.json';cache=json.loads(cache_path.read_text(encoding='utf-8')) if cache_path.exists() else {}
    resolutions_path=ROOT/'configs/bibliography_primary_resolutions_20261126.json'
    resolutions=json.loads(resolutions_path.read_text(encoding='utf-8'))['records'] if resolutions_path.exists() else {}
    s=requests.Session();s.headers['User-Agent']='RIES-bibliography-audit/1.0';rows=[]
    for entry in entries:
        row={'key':entry['key'],'input':entry};doi=entry.get('doi','').strip()
        if not doi:
            row.update(status='primary_source_needed',reason='no registry DOI; verify the conference/book/preprint source directly')
        else:
            key=doi.lower()
            try:
                if args.refresh or key not in cache:
                    r=get(s,'https://api.crossref.org/works/'+doi)
                    if r.status_code==404:
                        r=get(s,'https://api.datacite.org/dois/'+doi);r.raise_for_status()
                        cache[key]=metadata_from_datacite(r.json()['data'])
                    else:
                        r.raise_for_status();cache[key]=metadata_from_crossref(r.json()['message'])
                    cache_path.write_text(json.dumps(cache,ensure_ascii=False,indent=2),encoding='utf-8')
                    time.sleep(1.2)
                row['registry']=cache[key];row.update(assess(entry,cache[key]))
            except Exception as error:row.update(status='manual_needed',reason=str(error))
        row=apply_primary_resolution(row,resolutions.get(entry['key']))
        rows.append(row)
        (out/'audit.json').write_text(json.dumps(dict(bibliography_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            checked_on='2026-11-26',records=rows),ensure_ascii=False,indent=2),encoding='utf-8')
        print(entry['key'],row['status'],flush=True)
    counts={status:sum(r['status']==status for r in rows) for status in sorted({r['status'] for r in rows})}
    (out/'summary.json').write_text(json.dumps(dict(total=len(entries),counts=counts,
        boundary='metadata agreement is not full-text claim verification; notes are not automatically repaired'),indent=2),encoding='utf-8')
    print(counts)

if __name__=='__main__':main()

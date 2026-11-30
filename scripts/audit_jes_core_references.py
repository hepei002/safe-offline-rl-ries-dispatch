"""Verify the rebuilt core bibliography using registry and primary records."""
from pathlib import Path
from html.parser import HTMLParser
import datetime
import hashlib
import json
import re
import sys
import time
import requests
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.audit_working_bibliography import parse_bib,normalized,assess,metadata_from_crossref,metadata_from_datacite,entry_digest,get


class CitationMeta(HTMLParser):
    def __init__(self):super().__init__();self.fields={}
    def handle_starttag(self,tag,attrs):
        a=dict(attrs);name=a.get('name','').lower()
        if tag=='meta' and name.startswith('citation_'):self.fields.setdefault(name,[]).append(a.get('content',''))


def primary_metadata(session,url):
    proceedings={
        'https://proceedings.neurips.cc/paper_files/paper/2021/hash/a8166da05c5a094f7dc03724b41886e5-Abstract.html':
            'https://proceedings.neurips.cc/paper_files/paper/13163-/bibtex',
        'https://proceedings.neurips.cc/paper/2020/hash/0d2b2061826a5df3221116a5085a6052-Abstract.html':
            'https://proceedings.neurips.cc/paper_files/paper/9824-/bibtex'}
    if url in proceedings:
        r=get(session,proceedings[url]);r.raise_for_status();records=parse_bib(r.text)
        if len(records)!=1:raise ValueError('ambiguous primary proceedings record')
        b=records[0]
        return dict(provider='publisher formal BibTeX',title=b['title'],
            authors=[dict(full_name=a.strip()) for a in b['author'].split(' and ')],
            years=[int(b['year'])],container=[b['booktitle']],volume=b.get('volume'),
            pages=b.get('pages'),url=proceedings[url]),hashlib.sha256(r.content).hexdigest()
    r=get(session,url);r.raise_for_status();parser=CitationMeta();parser.feed(r.text);f=parser.fields
    if url=='https://iclr.cc/virtual/2022/poster/5941':
        # Verify the primary conference record, not a secondary bibliography.
        # OpenReview currently requires a browser challenge; no bypass is used.
        from html import unescape
        clean=re.sub(r'\s+',' ',unescape(re.sub(r'<[^>]+>',' ',r.text)))
        expected='Offline Reinforcement Learning with Implicit Q-Learning'
        names=['Ilya Kostrikov','Ashvin Nair','Sergey Levine']
        if expected not in clean or '2022 Poster' not in clean or not all(n in clean for n in names):
            raise ValueError('primary ICLR title/authors/venue-year record changed')
        return dict(provider='primary ICLR formal conference record',title=expected,
            authors=[dict(full_name=a) for a in names],years=[2022],
            container=['International Conference on Learning Representations'],
            volume=None,pages=None,url=url),hashlib.sha256(r.content).hexdigest()
    titles=f.get('citation_title',[]);authors=f.get('citation_author',[])
    if len(titles)!=1 or not authors:raise ValueError('primary citation metadata absent')
    dates=sum([v for k,v in f.items() if 'date' in k],[]);years=sorted({int(x[:4]) for x in dates if x[:4].isdigit()})
    first=lambda key:f.get(key,[None])[0]
    pages=(first('citation_firstpage')+'--'+first('citation_lastpage') if first('citation_firstpage') and first('citation_lastpage') else None)
    container=f.get('citation_conference_title',f.get('citation_journal_title',[]))
    return dict(provider='primary citation meta',title=titles[0],authors=[dict(full_name=a) for a in authors],years=years,container=container,volume=first('citation_volume'),pages=pages,url=url),hashlib.sha256(r.content).hexdigest()


def volume_pages_agree(entry,metadata):
    volume=metadata.get('volume');pages=metadata.get('pages');note=None
    if pages:
        combined=re.fullmatch(r'(\d+)\s*[-\u2013]\s*(\d+)\s+vol\.\s*(\d+)',str(pages))
        if combined:
            a,b,v=combined.groups()
            if volume is not None and str(volume)!=v:return False,'conflicting registry volume'
            volume=v;pages=a+'--'+b;note='Registry page field explicitly includes the proceedings volume'
    for field,value in [('volume',volume),('pages',pages)]:
        if entry.get(field) and value and normalized(entry[field])!=normalized(value):return False,field+' differs'
    return True,note


def main():
    bib=ROOT/'manuscript/jes_rebuild/references_core.bib';entries=parse_bib(bib.read_text(encoding='utf-8'))
    oldpath=ROOT/'analysis/literature/working_bibliography_audit/registry_cache.json';cache=json.loads(oldpath.read_text(encoding='utf-8'))
    for r in json.loads((ROOT/'analysis/literature/credible_filter_20261127/crossref_metadata.json').read_text(encoding='utf-8')):
        if r['status']=='identity_verified':
            cache[r['doi'].lower()]=dict(provider='Crossref pinned verification',doi=r['doi'],title=r['title'],authors=r['authors'],container=r['container_title'],years=[r['published']['date-parts'][0][0]],volume=r.get('volume'),pages=r.get('page'))
    out=ROOT/'analysis/literature/jes_core_bibliography';out.mkdir(parents=True,exist_ok=True);session=requests.Session();session.headers['User-Agent']='Storage-manuscript-reference-audit/1.0';rows=[]
    for e in entries:
        row=dict(key=e['key'],input=e,entry_sha256=entry_digest(e));doi=e.get('doi','').lower()
        try:
            if not doi:
                metadata,pagehash=primary_metadata(session,e['url']);row['primary_page_sha256']=pagehash
                result=assess(e,metadata)
                # Name order can differ, but every substantive primary author
                # token must occur in the actual bibliography author field.
                author_text=normalized(e['author']);tokens=[normalized(t) for a in metadata['authors'] for t in a['full_name'].split() if len(normalized(t))>=4]
                if not all(t in author_text for t in tokens):raise ValueError('primary author tokens differ')
                if result['title_similarity']<.97 or result['year_matches'] is False:raise ValueError('primary title/year differs')
                ok,note=volume_pages_agree(e,metadata)
                if not ok:raise ValueError(note)
                row.update(result,status='primary_identity_checked',source_url=e['url'])
            else:
                if doi not in cache:
                    r=get(session,'https://api.crossref.org/works/'+doi)
                    if r.status_code==404:
                        r=get(session,'https://api.datacite.org/dois/'+doi);r.raise_for_status();cache[doi]=metadata_from_datacite(r.json()['data'])
                    else:r.raise_for_status();cache[doi]=metadata_from_crossref(r.json()['message'])
                    time.sleep(1.)
                metadata=cache[doi];result=assess(e,metadata)
                if result['status']=='venue_needs_review' and e['key']=='Seto1998Simplex':
                    if not any(normalized(v).startswith(normalized(e['booktitle'])) for v in metadata['container']):raise ValueError('unrecognized conference venue alias')
                    result['status']='metadata_agrees';row['venue_alias']='Registry catalogue-number suffix omitted in bibliography'
                if result['status']!='metadata_agrees':raise ValueError('registry fields differ: '+str(result))
                ok,note=volume_pages_agree(e,metadata)
                if not ok:raise ValueError(note)
                if note:row['field_representation_note']=note
                row.update(result,status='registry_identity_checked',source_url='https://doi.org/'+doi)
            row['metadata']=metadata
            if normalized(e['title'])!=normalized(metadata['title']):raise ValueError('exact normalized title differs')
        except Exception as error:row.update(status='UNRESOLVED',error=str(error))
        rows.append(row);print(e['key'],row['status'],flush=True)
    (out/'registry_cache.json').write_text(json.dumps(cache,ensure_ascii=False,indent=2),encoding='utf-8')
    report=dict(checked_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),bibliography_sha256=hashlib.sha256(bib.read_bytes()).hexdigest(),audit_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),records=rows,total=len(rows),verified=sum(x['status']!='UNRESOLVED' for x in rows),limits='Identity/metadata checks do not prove every in-text claim. Preprint status and reading boundaries remain explicit; no invented conference DOI or acceptance guarantee.')
    (out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    if report['verified']!=report['total']:raise SystemExit('unresolved reference identities retained')
    print('CORE REFERENCE IDENTITIES VERIFIED',len(rows))


if __name__=='__main__':main()

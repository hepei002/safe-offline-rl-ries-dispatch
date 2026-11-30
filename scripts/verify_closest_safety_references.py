"""Public Crossref verification of closest mechanisms, not proof verification.

Only bibliographic facts are cached; full copyrighted abstracts/PDFs are not
bundled. Original articles or author full texts must be read for method claims.
"""
from pathlib import Path
import difflib
import json
import re
import requests
import time
ROOT=Path(__file__).resolve().parents[1]
RECORDS=[
    ('predictive_filter','10.1016/j.automatica.2021.109597','A predictive safety filter for learning-based control of constrained nonlinear dynamical systems'),
    ('predictive_barrier','10.1109/TAC.2022.3175628','Predictive Control Barrier Functions: Enhanced Safety Mechanisms for Learning-Based Control'),
    ('physical_battery','10.1109/TSG.2021.3109805','Guaranteeing a Physically Realizable Battery Dispatch Without Charge-Discharge Complementarity Constraints'),
    ('hybrid_rl_mpc','10.1016/j.ijepes.2026.112156','Hybrid safe deep reinforcement learning and model predictive control for power distribution grids management system under uncertainties'),
    ('anticipatory_filter','10.1016/j.segan.2026.102553','Anticipatory safe reinforcement learning to unlock renewable hosting capacity under fast voltage fluctuations'),
    ('offline_ev',None,'Charging scheduling strategy for electric vehicles in residential areas based on offline reinforcement learning'),
    ('mip_drl_preprint_record',None,'A Constraint Enforcement Deep Reinforcement Learning Framework for Optimal Energy Storage Systems Dispatch')]


def normalized(title):return re.sub(r'[^a-z0-9]','',title.lower())


def main():
    output=ROOT/'analysis/literature/closest_safety_storage_20261126';output.mkdir(parents=True,exist_ok=True)
    session=requests.Session();session.headers['User-Agent']='RIES-bibliographic-verification/1.0'
    cache_path=output/'crossref_metadata.json'
    cache={r['key']:r for r in json.loads(cache_path.read_text(encoding='utf-8'))} if cache_path.exists() else {}
    records=[]
    for key,doi,title in RECORDS:
        prior=cache.get(key,{})
        if prior.get('status')=='metadata_verified' and prior.get('expected_title')==title:
            records.append(prior);print('CACHED',key,prior['doi'],flush=True);continue
        params={} if doi else {'query.title':title,'rows':5}
        url='https://api.crossref.org/works'+('/'+doi if doi else '')
        try:
            for attempt in range(3):
                response=session.get(url,params=params,timeout=25)
                if response.status_code!=429:break
                time.sleep(3*(attempt+1))
            response.raise_for_status();message=response.json()['message']
            candidates=[message] if doi else message['items']
            matched=max(candidates,key=lambda x:difflib.SequenceMatcher(None,normalized(title),normalized(x.get('title',[''])[0])).ratio())
            actual=matched.get('title',[''])[0]
            similarity=difflib.SequenceMatcher(None,normalized(title),normalized(actual)).ratio()
            if similarity<.97:raise ValueError(f'title mismatch {similarity:.3f}: {actual}')
            record=dict(key=key,expected_title=title,title=actual,doi=matched['DOI'],type=matched.get('type'),
                authors=[{'given':a.get('given',''),'family':a.get('family','')} for a in matched.get('author',[])],
                container_title=matched.get('container-title',[]),volume=matched.get('volume'),issue=matched.get('issue'),
                pages=matched.get('page'),article_number=matched.get('article-number'),
                published=matched.get('published'),published_online=matched.get('published-online'),
                published_print=matched.get('published-print'),url=matched.get('URL'),
                registry_source=matched.get('source'),retrieved_on='2026-11-26',status='metadata_verified',
                method_evidence_status='requires original-source reading; metadata does not establish scientific claims')
            if key=='mip_drl_preprint_record':
                record['caution']='Crossref resolves SSRN preprint record, not a verified journal publication; author arXiv:2307.14304 remains separately identified.'
                names=normalized(' '.join(x['given']+' '+x['family'] for x in record['authors']))
                if not all(name in names for name in ['hou','palensky','vergara']):
                    record['status']='authorship_mismatch'
            records.append(record)
            print(key,record['doi'],record['type'],record['container_title'],flush=True)
        except Exception as error:
            records.append(dict(key=key,expected_title=title,status='manual_needed',error=str(error)))
            print('UNRESOLVED',key,str(error),flush=True)
        time.sleep(1.2)
    (output/'crossref_metadata.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    if any(r['status']!='metadata_verified' for r in records):raise SystemExit('unresolved references retained, not silently verified')

if __name__=='__main__':main()

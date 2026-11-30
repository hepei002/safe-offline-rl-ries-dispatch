"""Primary registry identity checks; no claimed method proof from metadata."""
from pathlib import Path
import datetime
import difflib
import json
import re
import time
import requests
ROOT=Path(__file__).resolve().parents[1]
RECORDS=[
    ('output_feedback_filter',None,'Robust Predictive Output-Feedback Safety Filter for Uncertain Nonlinear Control Systems'),
    ('robust_adaptive_mpc',None,'Linear robust adaptive model predictive control: Computational complexity and conservatism'),
    ('bounded_adaptive_performance','10.1016/j.ejcon.2022.100688','Performance bounds of adaptive MPC with bounded parameter uncertainties'),
    ('battery_set_membership',None,'A set membership theory based parameter and state of charge co-estimation method for all-climate batteries')]


def normalize(title):return re.sub('[^a-z0-9]','',title.lower())


def main():
    out=ROOT/'analysis/literature/credible_filter_20261127';out.mkdir(parents=True,exist_ok=True)
    cache=out/'crossref_metadata.json';old=json.loads(cache.read_text(encoding='utf-8')) if cache.exists() else []
    previous={x['key']:x for x in old};rows=[];session=requests.Session();session.headers['User-Agent']='RIES-reference-identity-audit/1.0'
    for key,doi,title in RECORDS:
        if previous.get(key,{}).get('status')=='identity_verified':rows.append(previous[key]);continue
        try:
            url='https://api.crossref.org/works'+('/'+doi if doi else '')
            for attempt in range(3):
                response=session.get(url,params={} if doi else {'query.title':title,'rows':5},timeout=25)
                if response.status_code!=429:break
                time.sleep(3*(attempt+1))
            response.raise_for_status();message=response.json()['message'];candidates=[message] if doi else message['items']
            matched=max(candidates,key=lambda x:difflib.SequenceMatcher(None,normalize(title),normalize(x.get('title',[''])[0])).ratio())
            actual=matched.get('title',[''])[0];similarity=difflib.SequenceMatcher(None,normalize(title),normalize(actual)).ratio()
            if similarity<.97:raise ValueError('nearest title mismatch: '+actual)
            rows.append(dict(key=key,status='identity_verified',expected_title=title,title=actual,doi=matched['DOI'],
                type=matched.get('type'),authors=matched.get('author',[]),container_title=matched.get('container-title'),
                volume=matched.get('volume'),page=matched.get('page'),article_number=matched.get('article-number'),
                published=matched.get('published'),published_online=matched.get('published-online'),
                source='Crossref public REST registry',retrieved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                boundary='Bibliographic identity only; original-source reading separately required for method claims'))
            print(key,matched['DOI'],matched.get('type'),flush=True)
        except Exception as error:
            rows.append(dict(key=key,status='manual_needed',expected_title=title,error=str(error)));print(key,'UNRESOLVED',str(error),flush=True)
        time.sleep(1.2)
    cache.write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf-8')
    if any(x['status']!='identity_verified' for x in rows):raise SystemExit('unresolved metadata retained, not verified')


if __name__=='__main__':main()

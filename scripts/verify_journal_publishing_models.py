"""Read public publisher pricing facts, never submit/purchase/request waivers."""
from pathlib import Path
import hashlib
import io
import json
from datetime import datetime,timezone
import requests
import openpyxl
ROOT=Path(__file__).resolve().parents[1]
URL='https://legacyfileshare.elsevier.com/els_com_pricing/article-publishing-charge.xlsx'
WANTED={'2352-152X','0360-5442','0378-7796','0142-0615','2352-4677','2352-4847'}


def main():
    r=requests.get(URL,timeout=60);r.raise_for_status()
    book=openpyxl.load_workbook(io.BytesIO(r.content),read_only=True,data_only=True)
    sheet=book['APC'];rows=list(sheet.iter_rows(values_only=True));header=list(rows[4]);matched=[]
    if header[:3]!=['ISSN','Title','Business model']:raise ValueError('publisher table schema changed')
    for row in rows[5:]:
        if row[0] in WANTED:
            record=dict(zip(header,row))
            record['author_cost_route']=('No-cost subscription route under publisher hybrid policy; paid OA elective'
                if row[2]=='Hybrid Open Access' else 'Full OA: no subscription route listed; APC applies unless covered/waived')
            matched.append(record)
    if {x['ISSN'] for x in matched}!=WANTED:raise ValueError('missing/duplicate journal match requires review')
    data=dict(source_url=URL,publisher='Elsevier',retrieved_utc=datetime.now(timezone.utc).isoformat(),
        publisher_price_date=rows[2][0],http_last_modified=r.headers.get('Last-Modified'),
        source_xlsx_sha256=hashlib.sha256(r.content).hexdigest(),records=matched,
        publisher_subscription_policy='https://www.elsevier.com/about/policies-and-standards/pricing',
        policy_evidence='Fee waivers section states that authors in hybrid journals can publish under the subscription model at no cost.',
        interpretation='Hybrid: listed OA price is elective, not a subscription APC. Full OA: no free subscription route listed; do not infer a waiver. Exclude paid options for this goal.',
        boundaries='Business model and standard subscription-cost route are verified. Article-type/length/figure requirements still require the journal author guide and final publishing agreement.')
    out=ROOT/'analysis/journal_policy_verification';out.mkdir(parents=True,exist_ok=True)
    (out/'publisher_pricing_20261126.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
    for x in matched:print(x['Title'],x['Business model'],'OA USD',x['USD'],x['author_cost_route'])


if __name__=='__main__':main()

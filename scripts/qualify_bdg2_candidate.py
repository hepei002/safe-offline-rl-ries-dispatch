"""Choose independent-case buildings from 2016 input quality, not outcomes."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1]


def training_coverage(electricity,heat,year):
    if year!=2016:raise ValueError('frozen qualification year is 2016')
    if not electricity.index.equals(heat.index):raise ValueError('meter timestamps differ')
    if electricity.index.has_duplicates or not electricity.index.is_monotonic_increasing:
        raise ValueError('duplicate/unsorted source timestamps')
    expected=pd.date_range(f'{year}-01-01',f'{year+1}-01-01',freq='h',inclusive='left')
    # Reindex only the declared training year. Evaluation-year values cannot
    # affect eligibility or rankings, even though source files contain them.
    e=electricity.reindex(expected);h=heat.reindex(expected)
    valid=np.isfinite(e.to_numpy()) & np.isfinite(h.to_numpy()) & (e.to_numpy()>=0) & (h.to_numpy()>=0)
    return float(valid.mean()),min(float(valid[expected.month==m].mean()) for m in range(1,13))


def main():
    cp=ROOT/'configs/bdg2_candidate_qualification.yaml';cfg=yaml.safe_load(cp.read_text(encoding='utf-8'))
    source=ROOT/cfg['source_dir'];manifest=json.loads((source/'source_manifest.json').read_text(encoding='utf-8'))
    required=['data/metadata/metadata.csv','data/meters/cleaned/electricity_cleaned.csv',
              'data/meters/cleaned/hotwater_cleaned.csv','data/meters/cleaned/steam_cleaned.csv']
    records={r['repository_path']:r for r in manifest['files']}
    for relative in required:
        if relative not in records:raise ValueError('candidate acquisition incomplete')
        digest=hashlib.sha256()
        with (source/relative).open('rb') as handle:
            for block in iter(lambda:handle.read(1024*1024),b''):digest.update(block)
        if digest.hexdigest()!=records[relative]['sha256']:raise ValueError('source hash differs')
    metadata=pd.read_csv(source/'data/metadata/metadata.csv')
    candidate=metadata[metadata.electricity.eq('Yes') & (metadata.hotwater.eq('Yes')|metadata.steam.eq('Yes'))].copy()
    ids=set(candidate.building_id)
    electricity=pd.read_csv(source/'data/meters/cleaned/electricity_cleaned.csv',
        usecols=lambda c:c=='timestamp' or c in ids,index_col='timestamp',parse_dates=True)
    ranking=[]
    for meter in cfg['heat_meter_order']:
        subset=candidate[candidate[meter].eq('Yes')];wanted=set(subset.building_id)
        heat=pd.read_csv(source/f'data/meters/cleaned/{meter}_cleaned.csv',
            usecols=lambda c:c=='timestamp' or c in wanted,index_col='timestamp',parse_dates=True)
        for r in subset.itertuples():
            if r.building_id not in heat or r.building_id not in electricity:raise ValueError('metadata/meter column mismatch')
            overall,monthly=training_coverage(electricity[r.building_id],heat[r.building_id],cfg['selection_year_local'])
            ranking.append(dict(building_id=r.building_id,site_id=r.site_id,timezone=r.timezone,heat_meter=meter,
                primary_space_usage=r.primaryspaceusage,joint_coverage_2016=overall,min_monthly_joint_coverage_2016=monthly,
                eligible=overall>=cfg['minimum_joint_coverage'] and monthly>=cfg['minimum_monthly_joint_coverage']))
    table=pd.DataFrame(ranking);eligible=table[table.eligible].copy()
    priority={m:i for i,m in enumerate(cfg['heat_meter_order'])}
    eligible['meter_priority']=eligible.heat_meter.map(priority)
    eligible=eligible.sort_values(['building_id','meter_priority']).drop_duplicates('building_id')
    counts=eligible.groupby('site_id').size();n=cfg['buildings_per_site']
    sites=sorted([s for s,v in counts.items() if v>=n],key=lambda s:(-counts[s],s))
    if cfg['preferred_site'] in sites:sites.remove(cfg['preferred_site']);sites.insert(0,cfg['preferred_site'])
    chosen=(eligible[eligible.site_id==sites[0]].sort_values(['joint_coverage_2016','building_id'],ascending=[False,True]).head(n)
            if sites else eligible.iloc[:0])
    if not chosen.empty and chosen.timezone.nunique()!=1:raise ValueError('site timezone ambiguous')
    out=ROOT/cfg['output_dir'];out.mkdir(parents=True,exist_ok=True)
    table.to_csv(out/'coverage_rankings_2016.csv',index=False);chosen.to_csv(out/'selected_buildings.csv',index=False)
    (out/'qualification.json').write_text(json.dumps(dict(configuration=cfg,
        qualified=bool(len(chosen)==n),eligible_buildings_by_site=counts.to_dict(),
        selected=chosen.to_dict('records'),source_commit=manifest['pinned_commit'],
        source_manifest_sha256=hashlib.sha256((source/'source_manifest.json').read_bytes()).hexdigest(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),config_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
        claims='2016 meter coverage qualification only. UTC/DST handling, equipment calibration, training and independent evaluation NOT complete.',
        licensing='Exact Attribution-ShareAlike source license retained; do not relabel data as MIT or redistribute adapted tables without their proper notices.'),indent=2),encoding='utf-8')
    print('eligible by site',counts.to_dict());print(chosen.to_string(index=False))


if __name__=='__main__':main()

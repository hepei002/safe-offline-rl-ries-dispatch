"""Independently aggregate second-case traces and clock-paired comparisons."""
from pathlib import Path
import argparse
import hashlib
import io
import itertools
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
KEYS=['clock','seed','scenario','start_utc','mismatch','mode']
METRICS=['unsafe_step_rate','joint_unsafe_rate','settled_cost_eur',
    'electric_unserved_mwh','heat_unserved_mwh_th','ramp_violation_hours','soc_violation_hours',
    'covered_step_rate','covered_certificate_failures']


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_case_grid(frame,protocol,complete):
    expected=set(itertools.product(protocol['clocks'],protocol['seeds'],protocol['scenarios'],protocol['starts'],
        [x['name'] for x in protocol['mismatch_specs']],protocol['configuration']['modes']))
    seen=set(frame[KEYS].itertuples(index=False,name=None))
    if len(seen)!=len(frame) or not seen.issubset(expected) or (complete and seen!=expected):
        raise ValueError('invalid independent-case grid')
    block_size=len(protocol['mismatch_specs'])*len(protocol['configuration']['modes'])
    if not frame.groupby(KEYS[:4]).size().eq(block_size).all():raise ValueError('partial committed block')


def paired_clock_effects(frame):
    pair=KEYS[1:]
    a=frame[frame.clock.eq('fixed_standard_GMT')];b=frame[frame.clock.eq('civil_Europe_London')]
    j=a.merge(b,on=pair,suffixes=('_fixed','_civil'),validate='one_to_one')
    rows=[]
    for key,g in j.groupby(['seed','scenario','mismatch','mode']):
        r=dict(zip(['seed','scenario','mismatch','mode'],key),paired_days=len(g),contrast='fixed GMT minus civil London')
        for m in METRICS:r[m+'_difference_mean']=float((g[m+'_fixed']-g[m+'_civil']).mean())
        rows.append(r)
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser();p.add_argument('--partial',action='store_true');p.add_argument('--smoke',action='store_true');a=p.parse_args()
    root=ROOT/('results/epsr_rebuild/bdg2_physical_development_v1'+('_smoke' if a.smoke else ''))
    protocol=json.loads((root/'protocol.json').read_text(encoding='utf-8'))
    for section in ['source_sha256','input_sha256']:
        for n,v in protocol[section].items():
            if sha(ROOT/n)!=v:raise ValueError('frozen source/input changed: '+n)
    prep=ROOT/protocol['configuration']['output_dir']/'preparation.json'
    if sha(prep)!=protocol['preparation_sha256']:raise ValueError('prepared case manifest changed')
    data=(root/'episodes.csv').read_bytes();episodes=pd.read_csv(io.BytesIO(data))
    validate_case_grid(episodes,protocol,complete=not a.partial)
    if not a.partial:
        complete=json.loads((root/'COMPLETE.json').read_text(encoding='utf-8'))
        if sha(root/'protocol.json')!=complete['protocol_sha256']:raise ValueError('run protocol changed')
        for n,v in complete['outputs_sha256'].items():
            if sha(root/n)!=v:raise ValueError('run output changed: '+n)
    names={f'{c}_seed{s:02d}_{v}_{pd.Timestamp(d):%Y%m%d}.parquet' for c,s,v,d
        in episodes[KEYS[:4]].drop_duplicates().itertuples(index=False,name=None)}
    if not a.partial and names!={x.name for x in (root/'hourly').glob('*.parquet')}:
        raise ValueError('foreign/missing hourly blocks')
    f=pd.concat([pd.read_parquet(root/'hourly'/n) for n in sorted(names)],ignore_index=True)
    if len(f)!=24*len(episodes) or f.duplicated(KEYS+['step']).any():raise ValueError('hourly count/keys differ')
    if not f.groupby(KEYS).step.agg(lambda x:set(x)==set(range(24))).all():raise ValueError('invalid hourly steps')
    if not np.isfinite(f.select_dtypes(include='number').to_numpy()).all():raise ValueError('nonfinite traces')
    recomputed=f.covered_model_and_state.astype(bool)&~f.modeled_supply_unsafe.astype(bool)&f.actual_supply_unsafe.astype(bool)
    if not np.array_equal(recomputed.astype(float),f.covered_certificate_failure):raise ValueError('certificate event differs')
    f['joint_unsafe']=(f.actual_supply_unsafe.astype(bool)|f.ramp_violation.astype(bool)|f.soc_violation.astype(bool)).astype(float)
    aggregation=dict(raw_episode_cost_eur=('raw_cost_eur','sum'),unsafe_step_rate=('actual_supply_unsafe','mean'),
        joint_unsafe_rate=('joint_unsafe','mean'),electric_unserved_mwh=('electric_unserved_mwh','sum'),
        heat_unserved_mwh_th=('heat_unserved_mwh_th','sum'),ramp_violation_hours=('ramp_violation','sum'),
        soc_violation_hours=('soc_violation','sum'),covered_step_rate=('covered_model_and_state','mean'),
        modeled_unsafe_step_rate=('modeled_supply_unsafe','mean'),covered_certificate_failures=('covered_certificate_failure','sum'),
        regularizer=('lp_regularizer_eur','sum'),final_battery_mwh=('battery_soc_mwh','last'),final_heat_mwh_th=('thermal_soc_mwh_th','last'))
    g=f.sort_values(KEYS+['step']).groupby(KEYS).agg(**aggregation).reset_index()
    j=episodes.merge(g,on=KEYS,suffixes=('_summary','_trace'),validate='one_to_one')
    if len(j)!=len(episodes):raise ValueError('trace/summary episode keys differ')
    for m in aggregation:
        if m in episodes and not np.allclose(j[m+'_summary'],j[m+'_trace'],rtol=1e-10,atol=1e-8):
            raise ValueError('independent trace metric differs: '+m)
    system=yaml.safe_load((ROOT/protocol['configuration']['output_dir']/'system.yaml').read_text(encoding='utf-8'))
    cost=yaml.safe_load((ROOT/protocol['configuration']['cost_reference']).read_text(encoding='utf-8'))['costs']
    multipliers={x['name']:x['storage_parameter_multiplier'] for x in protocol['mismatch_specs']}
    scale=j.mismatch.map(multipliers)
    battery=system['battery'];heat=system['thermal_storage'];price=cost['electricity_import_eur_per_mwh']['base']
    settlement=price/battery['charge_efficiency']*(scale*battery['soc_initial']*battery['energy_capacity_mwh']-j.final_battery_mwh_trace)
    settlement+=price/(3.*heat['charge_efficiency'])*(scale*heat['soc_initial']*heat['energy_capacity_mwh_th']-j.final_heat_mwh_th_trace)
    if not np.allclose(settlement,j.inventory_settlement_eur,rtol=1e-10,atol=1e-8):raise ValueError('endpoint settlement differs')
    for name,expected in [('settled_cost_eur',j.raw_episode_cost_eur_trace+settlement),
        ('full_settled_cost_eur',j.raw_episode_cost_eur_trace+j.regularizer+settlement),
        ('settled_cost_half_value_eur',j.raw_episode_cost_eur_trace+.5*settlement),
        ('settled_cost_one_and_half_value_eur',j.raw_episode_cost_eur_trace+1.5*settlement)]:
        if not np.allclose(j[name],expected,rtol=1e-10,atol=1e-8):raise ValueError('cost arithmetic differs: '+name)
    audited=episodes.merge(g[KEYS+['joint_unsafe_rate']],on=KEYS,validate='one_to_one')
    tag=f'partial_{len(episodes):04d}' if a.partial else ('smoke' if a.smoke else 'complete')
    out=ROOT/'analysis'/protocol['name']/tag;out.mkdir(parents=True,exist_ok=True)
    agg=audited.groupby(['clock','scenario','mismatch','mode'])[METRICS].mean().reset_index()
    agg.to_csv(out/'aggregate.csv',index=False);paired_clock_effects(audited).to_csv(out/'paired_clock_effects.csv',index=False)
    audited.to_csv(out/'audited_episodes.csv',index=False)
    (out/'audit.json').write_text(json.dumps(dict(status='PROVISIONAL partial calendar snapshot' if a.partial else protocol['scope'],
        episodes=len(episodes),hours=len(f),protocol_sha256=sha(root/'protocol.json'),episodes_sha256=hashlib.sha256(data).hexdigest(),
        analysis_sha256=sha(Path(__file__)),independent_checks='grid, trace keys/aggregates, covered event, actual-capacity endpoint valuation, full/half/1.5 cost',
        limits='Single development seed. Two clock interpretations are sensitivity, not two physical case studies. No learned-controller contribution established.'),indent=2),encoding='utf-8')
    print('AUDIT PASSED',len(episodes),'episodes',len(f),'hours')
    print(agg.groupby(['clock','mode'])[['unsafe_step_rate','joint_unsafe_rate','settled_cost_eur']].mean().to_string())


if __name__=='__main__':main()

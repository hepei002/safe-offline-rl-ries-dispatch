"""Require complete frozen screening keys; no confidence interval from one seed."""
from pathlib import Path
import argparse
import hashlib
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser();p.add_argument('--days',type=int,default=12);a=p.parse_args()
    out=ROOT/f'results/epsr_rebuild/robust_backup_development_{a.days}days'
    protocol_path=out/'protocol.json';protocol=json.loads(protocol_path.read_text())
    complete=json.loads((out/'COMPLETE.json').read_text())
    if complete['protocol_sha256']!=hashlib.sha256(protocol_path.read_bytes()).hexdigest():
        raise ValueError('protocol completion mismatch')
    f=pd.read_csv(out/'episodes.csv');keys=['seed','scenario','start_utc','mismatch','mode']
    expected={(seed,scenario,start,spec['name'],mode) for seed in protocol['seeds']
        for scenario in protocol['scenarios'] for start in protocol['starts']
        for spec in protocol['mismatch_specs'] for mode in protocol['modes']}
    actual=set(f[keys].itertuples(index=False,name=None))
    if f.duplicated(keys).any() or actual!=expected or len(f)!=complete['episodes']:
        raise ValueError('incomplete, duplicate or extra frozen episode grid')
    if not (pd.to_datetime(f.start_utc,utc=True).dt.year==2018).all():raise ValueError('2018 only')
    metrics=['unsafe_step_rate','electric_unserved_mwh','heat_unserved_mwh_th',
        'settled_cost_eur','full_settled_cost_eur','raw_episode_cost_eur','inventory_settlement_eur',
        'settled_cost_half_value_eur','settled_cost_one_and_half_value_eur',
        'final_battery_mwh','final_heat_mwh_th','mean_decision_ms','audit_failures',
        'conservative_predicted_unsafe_step_rate']
    summary=f.groupby(['scenario','mode'])[metrics].mean().reset_index()
    summary.to_csv(out/'overall_summary.csv',index=False)
    paired=[]
    pair_keys=['seed','scenario','start_utc','mismatch']
    for comparator in ['nominal_unvalued','nominal_valued']:
        merged=f[f['mode']=='fixed_robust_valued'].merge(f[f['mode']==comparator],
            on=pair_keys,validate='one_to_one',suffixes=('_robust','_comparator'))
        for scenario,g in merged.groupby('scenario'):
            for metric in metrics:
                d=g[metric+'_robust']-g[metric+'_comparator']
                paired.append(dict(scenario=scenario,comparator=comparator,metric=metric,
                    paired_episodes=len(g),seeds=g.seed.nunique(),mean_difference=d.mean(),
                    minimum_difference=d.min(),maximum_difference=d.max()))
    pd.DataFrame(paired).to_csv(out/'paired_effects.csv',index=False)
    lines=['# Fixed conservative backup: development screening','',
        'Status: diagnostic comparator, NOT a new method or a submission-readiness certificate.','',
        f"Complete grid: {len(f)} episodes / {24*len(f)} hours; {len(protocol['seeds'])} seed(s), "
        f"{len(protocol['starts'])} fixed 2018 dates, two shifts, thirteen model conditions, three backups.",
        'No 2019 data enter this screen. Dates and model conditions are fixed repeated cases, not independent stochastic seeds.',
        'No confidence interval is calculated from a single seed.','',
        '| Shift | Backup | Unsafe steps | Settled cost EUR/day | Heat unserved MWh_th/day |',
        '|---|---|---:|---:|---:|']
    for row in summary.itertuples():
        lines.append(f'| {row.scenario} | {row.mode} | {row.unsafe_step_rate:.2%} | '
            f'{row.settled_cost_eur:.2f} | {row.heat_unserved_mwh_th:.4f} |')
    failures=f[f['mode']=='fixed_robust_valued'].audit_failures.sum()
    lines+=['','## Interpretation limits','',
        f'- Actual-unsafe hours accepted by the fixed adverse-model check: {int(failures)} in this screen. '
        'This sample count is not a continuous uncertainty-set proof or a Gaussian tail guarantee.',
        '- Conservative predicted infeasibility and actual shortfall are retained, not censored.',
        '- The nominal-valued and robust-valued controllers share identical endpoint valuation. '
        'The unvalued controller isolates depletion incentives in the historical one-step backup.',
        '- Full settled cost additionally includes LP heat-dump/throughput regularizers. '
        'Primary settled cost uses the same environment operating reward for every controller.',
        '- `nonoptimized_step_rate` in the raw screen means the literal status differs from '
        '`optimized`. The historical unvalued controller uses the success label `optimal`; '
        'therefore that field must NOT be interpreted as its failure/fallback rate.',
        '- Latencies were measured with concurrent training jobs; no standalone speed superiority is claimed.',
        '- This comparator does not certify feeder limits, future-hour adequacy or physical inventory restoration.',
        '- Even a successful simple conservative backup would not establish novelty of a redesigned learned gate.','']
    (out/'development_report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary[['scenario','mode','unsafe_step_rate','settled_cost_eur','heat_unserved_mwh_th']].to_string(index=False))

if __name__=='__main__':main()

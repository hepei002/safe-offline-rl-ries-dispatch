"""Complete controlled-result table with explicit admission and proposal scope."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import sha


def main():
    root=ROOT/'analysis/credible_v21_expanded/full_analysis'
    manifest=json.loads((root/'manifest.json').read_text(encoding='utf-8'))
    for n,v in manifest['source_sha256'].items():
        if sha(ROOT/n)!=v:raise ValueError('complete analysis source differs '+n)
    for n,v in manifest['output_sha256'].items():
        if sha(root/n)!=v:raise ValueError('complete analysis output differs '+n)
    f=pd.read_csv(root/'episodes_with_command_checks.csv')
    admitted=f.loc[f['mode'].ne('raw')&f.initial_admitted.eq(1)]
    rows=[];keys=['case','proposal_source','actor_seed','mode']
    for identity,g in f.groupby(keys):
        raw=identity[-1]=='raw';a=g.loc[g.initial_admitted.eq(1)]
        rows.append(dict(zip(keys,identity),episodes=len(g),mean_all_cost_eur=float(g.full_settled_cost_eur.mean()),
            mean_admitted_cost_eur=np.nan if raw or a.empty else float(a.full_settled_cost_eur.mean()),
            joint_event_percent=100*float(g.joint_unsafe_rate.mean()),
            admitted=np.nan if raw else int(g.initial_admitted.sum()),
            battery_max_gap_mw=float(g.battery_max_command_gap_mw.max()),
            thermal_max_gap_mw_th=float(g.thermal_max_command_gap_mw_th.max())))
    report=pd.DataFrame(rows).set_index(keys)
    modes=[('none',-1,'mpc','Economic MPC'),('none',-1,'cached_only','Cached plan'),
           ('nominal_mpc',-1,'raw','Nominal / raw'),('nominal_mpc',-1,'mip','Nominal / MIP'),('nominal_mpc',-1,'cached_lp','Nominal / LP')]
    for seed in [0,1]:
        modes += [('learned',seed,m,f'TD3+BC {seed} / '+label) for m,label in [('raw','raw'),('mip','MIP'),('cached_lp','LP')]]
    lines=[r'\begin{table}[htbp]',r'\centering\small\setlength{\tabcolsep}{4pt}',
        r'\caption{Complete controlled development comparison. Costs are mean full inventory-settled objectives in EUR/episode, shown for all episodes and the initially admitted subset. Joint-event percentages retain non-admission outcomes. Admission is to the conservative model, not a physical-infeasibility classification; dashes denote inapplicable raw-policy admission. B/H gives maximum requested--executed battery/thermal power gaps in MW/MWth; zero is a numerical observation at the stated tolerance. TD3+BC seeds 0/1 are the fixed 1,000-update development proposals, not a ten-seed adequacy result. The two Robin clocks are one cluster; civil results are retained in the complete source data.}',
        r'\label{tab:controlledcomparison}',r'\medskip',r'\begin{tabular}{lrrrrr}',r'\toprule',
        r'Control & \shortstack{All\\cost} & \shortstack{Admitted\\cost} & \shortstack{Joint events\\\%} & \shortstack{Admitted\\episodes} & \shortstack{Max gap\\B/H} \\',r'\midrule']
    for case,label in [('germany_2018','Germany'),('robin_gmt_2016','Robin GMT')]:
        n=int(report.loc[(case,'none',-1,'mpc'),'episodes'])
        lines.append(r'\multicolumn{6}{l}{'+f'{label}; {n} physical date/scenario/error/noise conditions'+r'} \\')
        for source,seed,mode,label in modes:
            r=report.loc[(case,source,seed,mode)]
            cost='--' if mode=='raw' else f'{r.mean_admitted_cost_eur:.0f}'
            count='--' if mode=='raw' else f'{int(r.admitted)}/{int(r.episodes)}'
            b,h=r.battery_max_gap_mw,r.thermal_max_gap_mw_th
            gap='0 / 0' if max(b,h)<1e-6 else f'{b:.3f} / {h:.3f}'
            lines.append(f'{label} & {r.mean_all_cost_eur:.0f} & {cost} & {r.joint_event_percent:.3f} & {count} & {gap}'+r' \\')
        lines.append(r'\addlinespace')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    table=ROOT/'manuscript/jes_rebuild/tables/table_controlled_comparison.tex'
    table.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    out=root/'manuscript_report';out.mkdir(exist_ok=True)
    report.reset_index().to_csv(out/'table_values.csv',index=False)
    lp=admitted.loc[admitted['mode'].eq('cached_lp')]
    stats=dict(episodes=len(f),hours=24*len(f),admitted_corrected_episodes=len(admitted),
        maximum_admitted_joint_event_rate=float(admitted.joint_unsafe_rate.max()),
        covered_episodes=int(f.external_episode_covered.eq(1).sum()),
        uncertified_fallback_hours=int(f.uncertified_fallback_hours.sum()),
        admitted_lp_episodes=len(lp),checked_postinitial_lp_decisions=int(lp.checked_postinitial_correction_decisions.sum()),
        maximum_checked_correction_milp_calls=int(lp.max_checked_postinitial_correction_milp_calls.max()),
        maximum_checked_correction_lp_calls=int(lp.max_checked_postinitial_correction_lp_calls.max()),
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in [Path(__file__),root/'manifest.json',root/'episodes_with_command_checks.csv']},
        output_sha256={str(p.relative_to(ROOT)):sha(p) for p in [table,out/'table_values.csv']},
        limits='Constructed nominal trajectories and two repeated noise draws, not empirical calibration of forecast bounds. Proposal MILPs are additional to correction-stage counts. Initially unadmitted cases are not declared physically infeasible. Two development actor seeds do not fulfill ten-seed confirmation.')
    (out/'manifest.json').write_text(json.dumps(stats,indent=2),encoding='utf-8');print(json.dumps(stats,indent=2))


if __name__=='__main__':main()

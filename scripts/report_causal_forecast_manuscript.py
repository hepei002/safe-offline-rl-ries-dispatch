"""Render an audited result table; separate shedding penalties from total cost."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import sha


def main():
    data=ROOT/'analysis/causal_forecast_control_v1/full_analysis'
    manifest=json.loads((data/'manifest.json').read_text(encoding='utf-8'))
    for n,v in manifest['source_sha256'].items():
        if sha(ROOT/n)!=v:raise ValueError('changed complete analysis source '+n)
    for n,v in manifest['output_sha256'].items():
        if sha(data/n)!=v:raise ValueError('changed complete analysis output '+n)
    f=pd.read_csv(data/'executed_outcomes.csv')
    paths={'germany_2018':ROOT/'configs/system.yaml',
           'robin_gmt_2016':ROOT/'data/processed/bdg2_case_v1/system.yaml',
           'robin_civil_2016':ROOT/'data/processed/bdg2_case_v1/system.yaml'}
    f['shedding_penalty_eur']=np.nan
    for case,path in paths.items():
        s=yaml.safe_load(path.read_text(encoding='utf-8'))['reliability'];mask=f.case.eq(case)
        f.loc[mask,'shedding_penalty_eur']=(s['electricity_shedding_penalty_eur_per_mwh']*f.loc[mask,'electric_unserved_mwh']+
            s['heat_shedding_penalty_eur_per_mwh_th']*f.loc[mask,'heat_unserved_mwh_th'])
    f['non_shedding_component_eur']=f.full_settled_cost_eur-f.shedding_penalty_eur
    if not np.isfinite(f[['shedding_penalty_eur','non_shedding_component_eur']].to_numpy()).all():raise ValueError('invalid cost split')
    admitted=f.day_budget_available.astype(str).str.lower().eq('true')
    exceeded=f.full_settled_cost_eur>f.initial_upper_budget_eur+1e-3
    logged=f.actual_above_predicted_budget.astype(str).str.lower()
    if not logged.loc[admitted].isin(['true','false']).all() or not np.array_equal(logged.loc[admitted].eq('true'),exceeded.loc[admitted]):
        raise ValueError('actual above predicted budget flag differs')
    f['audited_actual_above_budget']=np.where(admitted,exceeded.astype(float),np.nan)
    group=['case','plant_condition','controller']
    a=f.groupby(group).agg(episodes=('status','size'),full_cost_eur=('full_settled_cost_eur','mean'),
        shedding_penalty_eur=('shedding_penalty_eur','mean'),non_shedding_component_eur=('non_shedding_component_eur','mean'),
        heat_unserved_mwh_th=('heat_unserved_mwh_th','sum'),electric_unserved_mwh=('electric_unserved_mwh','sum'),
        supply_unsafe_percent=('supply_unsafe_rate',lambda x:100*x.mean()),
        battery_max_command_gap_mw=('battery_max_command_gap_mw','max'),thermal_max_command_gap_mw_th=('thermal_max_command_gap_mw_th','max'),
        budget_exceedances=('audited_actual_above_budget',lambda x:int(x.dropna().sum()) if len(x.dropna()) else np.nan))
    out=data/'manuscript_report';out.mkdir(exist_ok=True)
    a.reset_index().to_csv(out/'cost_decomposition.csv',index=False)
    f.to_csv(out/'cost_decomposition_by_episode.csv',index=False)
    methods=[('raw_nominal_mpc','Nominal MPC'),('robust_mpc','Robust MPC'),('cached_only','Cached plan'),
             ('mip_correction','MIP correction'),('cached_lp_correction','LP / cache')]
    lines=[r'\begin{table}[htbp]',r'\centering\small\setlength{\tabcolsep}{4pt}',
        r'\caption{Historical-forecast control: complete eligible dates, with all ineligible entries retained in the protocol. Costs are means in EUR/episode; the non-shedding component excludes only the assigned electricity/heat shedding penalties and retains other charges, regularizers and endpoint valuation. Unserved heat is summed over the group; supply-event percentages are hourly. B/H gives maximum requested--executed battery/thermal power gaps in MW/MWth; a single inequality applies to both stores. Zero is a numerical observation, not an unconditional safety guarantee. The Robin civil view is reported in text and full source data.}',
        r'\label{tab:historicalcontrol}',r'\medskip',r'\begin{tabular}{lrrrrr}',r'\toprule',
        r'Method & \shortstack{Full\\cost} & \shortstack{Non-shedding\\component} & \shortstack{Unserved heat\\MWhth} & \shortstack{Supply\\events, \%} & \shortstack{Max gap\\B/H} \\',r'\midrule']
    for case,label in [('germany_2018','Germany'),('robin_gmt_2016','Robin GMT')]:
        for condition,conditionlabel in [('nominal_storage','nominal stores'),('reduced_storage','reduced stores')]:
            n=int(a.loc[(case,condition,'robust_mpc'),'episodes'])
            lines.append(r'\multicolumn{6}{l}{'+f'{label}, {conditionlabel}; {n} eligible dates'+r'} \\')
            for key,labelmethod in methods:
                r=a.loc[(case,condition,key)]
                b,h=r.battery_max_command_gap_mw,r.thermal_max_command_gap_mw_th
                if max(b,h)==0:gap='0 / 0'
                elif max(b,h)<1e-6:gap=r'$<10^{-6}$'
                else:gap=f'{b:.3f} / {h:.3f}'
                lines.append(f'{labelmethod} & {r.full_cost_eur:.0f} & {r.non_shedding_component_eur:.0f} & {r.heat_unserved_mwh_th:.3f} & {r.supply_unsafe_percent:.3f} & {gap}'+r' \\')
            lines.append(r'\addlinespace')
    lines += [r'\bottomrule',r'\end{tabular}',r'\end{table}']
    table=ROOT/'manuscript/jes_rebuild/tables/table_historical_forecast_control.tex';table.parent.mkdir(exist_ok=True)
    table.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    sources=[Path(__file__),data/'manifest.json',data/'executed_outcomes.csv',*set(paths.values())]
    report=dict(source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        output_sha256={str(p.relative_to(ROOT)):sha(p) for p in [table,out/'cost_decomposition.csv',out/'cost_decomposition_by_episode.csv']},
        limits='Post-specified descriptive cost decomposition; primary total-cost endpoint unchanged. Non-shedding component is not a pure energy bill. No independent probability or uniform cost superiority claimed.')
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(a.round(5).to_string())


if __name__=='__main__':main()

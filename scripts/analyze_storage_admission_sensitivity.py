"""Audited capacity/meter sensitivity figure with deliberately unexaggerated scale."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,TwoSlopeNorm
from matplotlib.patches import Patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import sha
from scripts.audit_matched_correction_diagnostic import flag
from src.experiments.storage_admission_analysis import paired_cost_contrasts,descriptive_summary


def main():
    root=ROOT/'analysis/storage_admission_sensitivity_v1';cases=['germany_2018','robin_gmt_2016'];frames=[];inputs=[]
    for case in cases:
        source=root/case;complete=json.loads((source/'COMPLETE.json').read_text());audit=json.loads((source/'audit.json').read_text())
        if audit['smoke'] or audit['problems']!=384 or not audit['status'].startswith('PASSED'):raise ValueError('full sensitivity audit required')
        if sha(source/'problems.csv')!=audit['problems_sha256'] or sha(source/'protocol.json')!=audit['protocol_sha256']:raise ValueError('audited sensitivity changed')
        for name,digest in complete['output_sha256'].items():
            if sha(source/name)!=digest:raise ValueError('changed sensitivity output: '+name)
        for name,digest in audit['audit_source_sha256'].items():
            if sha(ROOT/name)!=digest:raise ValueError('audit source differs: '+name)
        f=pd.read_csv(source/'problems.csv',keep_default_na=False)
        for name in ['plan_available','hard_admitted','solver_failure','restoration_infeasible_reported']:f[name]=f[name].map(flag)
        f['reference_upper_cost_eur']=pd.to_numeric(f.reference_upper_cost_eur,errors='coerce')
        frames.append(f);inputs.extend([source/'problems.csv',source/'audit.json',source/'protocol.json'])
    data=paired_cost_contrasts(pd.concat(frames,ignore_index=True))
    if len(data)!=768:raise ValueError('joint sensitivity count')
    out=root/'analysis';out.mkdir(exist_ok=True);data.to_csv(out/'paired_contrasts.csv',index=False)
    summary=descriptive_summary(data);(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    cells=data.loc[data.meter_bound.eq(.09)].groupby(['case','battery_duration_h','thermal_duration_h']).agg(
        conditions=('size_change_percent','size'),mean_size_change_percent=('size_change_percent','mean'))
    cells.reset_index().to_csv(out/'capacity_cells.csv',index=False)
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'svg.fonttype':'none','pdf.fonttype':42})
    fig=plt.figure(figsize=(183/25.4,124/25.4),facecolor='white')
    gs=fig.add_gridspec(2,2,left=.1,right=.86,bottom=.12,top=.92,hspace=.8,wspace=.48,height_ratios=[1.05,1.])
    top=[fig.add_subplot(gs[0,i]) for i in range(2)];bottom=fig.add_subplot(gs[1,:])
    cmap=LinearSegmentedColormap.from_list('small_effect',['#7499b2','#ffffff','#d2a17a'])
    labels=['German case','Robin GMT case']
    for i,(case,ax) in enumerate(zip(cases,top)):
        c=cells.loc[case].reset_index().pivot(index='thermal_duration_h',columns='battery_duration_h',values='mean_size_change_percent')
        # Fixed -1..+1% scale, not saturation at the observed small extremes.
        picture=ax.imshow(c.to_numpy(),origin='lower',aspect='auto',cmap=cmap,norm=TwoSlopeNorm(vmin=-1.,vcenter=0.,vmax=1.))
        ax.set_xticks(range(len(c.columns)),[f'{v:g}' for v in c.columns]);ax.set_yticks(range(len(c.index)),[f'{v:g}' for v in c.index])
        for row in range(len(c.index)):
            for col in range(len(c.columns)):ax.text(col,row,f'{c.iloc[row,col]:+.2f}',ha='center',va='center',fontsize=8,color='#263845')
        ax.set_xlabel('Battery nominal E/P (h)');ax.set_ylabel('Thermal nominal E/P (h)')
        ax.set_title(chr(97+i)+'  '+labels[i],loc='left',fontweight='bold',pad=7)
        ax.tick_params(length=0,pad=3)
        for spine in ax.spines.values():spine.set_visible(False)
    bar=fig.add_axes([.89,.59,.017,.3]);colorbar=fig.colorbar(picture,cax=bar,ticks=[-1,0,1]);colorbar.set_label('Reference-cost change (%)',fontsize=8,labelpad=3)
    colors=['#53889a','#ce9a6d'];positions=[0.,.35,1.1,1.45];groups=[]
    for bound in [.09,.18]:
        for case in cases:groups.append(data.loc[data['case'].eq(case)&data.meter_bound.eq(bound),'meter_change_percent'].dropna().to_numpy())
    box=bottom.boxplot(groups,positions=positions,widths=.24,patch_artist=True,whis=(0,100),showfliers=True,
        medianprops={'color':'#20333e','linewidth':1.1},boxprops={'linewidth':.7},whiskerprops={'linewidth':.7},capprops={'linewidth':.7})
    for k,patch in enumerate(box['boxes']):patch.set_facecolor(colors[k%2]);patch.set_alpha(.58)
    bottom.set_xticks([.175,1.275],['9% bound','18% bound']);bottom.set_xlim(-.25,1.8)
    bottom.set_ylabel('Cost increase vs.\nzero meter bound (%)');bottom.set_xlabel('Assumed relative meter-error bound')
    bottom.axhline(0.,color='#a3aab0',lw=.6,zorder=0);bottom.grid(axis='y',alpha=.16,lw=.5)
    bottom.set_title('c  Telemetry uncertainty at fixed energy sizes',loc='left',fontweight='bold',pad=7)
    bottom.legend(handles=[Patch(facecolor=colors[k],alpha=.58,label=labels[k]) for k in range(2)],frameon=False,loc='upper left',fontsize=8)
    target=ROOT/'manuscript/jes_rebuild/figures/storage_admission_sensitivity';target.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['svg','pdf','png','tiff']:fig.savefig(str(target)+'.'+ext,dpi=600 if ext=='tiff' else 300,facecolor='white')
    plt.close(fig)
    inputs.extend([Path(__file__),ROOT/'src/experiments/storage_admission_analysis.py'])
    report=dict(summary=summary,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in inputs},
        exports_sha256={ext:sha(Path(str(target)+'.'+ext)) for ext in ['svg','pdf','png','tiff']},
        limits='All 768 initial problems admitted in this grid. Small conservative-objective changes, not actual saving, risk reduction, CAPEX optimum or field calibration. Boxplots show configuration spread, not confidence intervals.')
    (out/'manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8');print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

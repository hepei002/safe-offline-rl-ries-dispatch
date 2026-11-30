"""Analyze and plot only the complete independently audited matched-state grid."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import sha
from scripts.audit_matched_correction_diagnostic import flag
from src.experiments.matched_correction_analysis import summarize,grouped_summary


def main():
    root=ROOT/'analysis/matched_correction_diagnostic_v1/full'
    completed=json.loads((root/'COMPLETE.json').read_text())
    audit=json.loads((root/'audit/audit.json').read_text())
    if audit['partial'] or audit['states']!=completed['states'] or not audit['status'].startswith('PASSED'):
        raise ValueError('complete independent audit required before plotting')
    if sha(root/'states.csv')!=audit['states_snapshot_sha256'] or sha(root/'protocol.json')!=audit['protocol_sha256']:
        raise ValueError('audited inputs changed')
    for name,digest in completed['output_sha256'].items():
        if sha(root/name)!=digest:raise ValueError('changed output: '+name)
    for name,digest in audit['audit_source_sha256'].items():
        if sha(ROOT/name)!=digest:raise ValueError('audit implementation changed: '+name)
    frame=pd.read_csv(root/'states.csv',keep_default_na=False)
    flags=['eligible','mip_success','lp_success','lp_cached_fallback','mip_refinement','native_mip_gap_available']
    for name in flags:frame[name]=frame[name].map(flag)
    for name in ['mip_gap','mip_distance_l1','lp_distance_l1','paired_distance_difference']:
        frame[name]=pd.to_numeric(frame[name],errors='coerce')
    if frame.loc[frame.mip_success,'mip_distance_l1'].isna().any() or frame.loc[frame.lp_success,'lp_distance_l1'].isna().any():
        raise ValueError('accepted plan has no finite distance')
    out=root/'analysis';out.mkdir(exist_ok=True)
    summary=summarize(frame)
    (out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    for label,keys in [('source_mode',['source_mode']),('scenario',['scenario']),('mismatch',['mismatch']),('month',['start_utc'])]:
        grouped_summary(frame,keys).to_csv(out/(label+'.csv'),index=False)
    points=frame[['case','source_mode','actor_seed','scenario','start_utc','mismatch','step']+flags+
                 ['mip_gap','mip_distance_l1','lp_distance_l1','paired_distance_difference']]
    points.to_csv(out/'plot_points.csv',index=False)
    reference=frame.loc[frame.eligible & frame.mip_success & frame.lp_success & frame.native_mip_gap_available &
                        ~frame.mip_refinement & (frame.mip_gap<=1e-8)].copy()
    reference['increase']=reference.lp_distance_l1-reference.mip_distance_l1
    cell=frame.loc[frame.eligible].groupby(['scenario','mismatch']).agg(
        states=('eligible','size'),cached_returns=('lp_cached_fallback','sum'))
    cell['rate']=cell.cached_returns/cell.states
    cell.reset_index().to_csv(out/'fallback_cells.csv',index=False)
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
                         'font.size':8,'axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,
                         'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
                         'svg.fonttype':'none','pdf.fonttype':42,'legend.frameon':False})
    fig=plt.figure(figsize=(183/25.4,112/25.4),facecolor='white')
    gs=fig.add_gridspec(2,2,width_ratios=[1.05,1.],left=.09,right=.98,bottom=.13,top=.93,wspace=.53,hspace=.64)
    ax=fig.add_subplot(gs[:,0]); ecdf=fig.add_subplot(gs[0,1]); heat=fig.add_subplot(gs[1,1])
    colors={False:'#247e8b',True:'#cf803c'}
    for fallback,label,marker in [(False,'LP solution','o'),(True,'Cached return','x')]:
        f=reference.loc[reference.lp_cached_fallback.eq(fallback)]
        ax.scatter(f.mip_distance_l1,f.lp_distance_l1,s=7,c=colors[fallback],marker=marker,
                   alpha=.5,linewidths=.5,label=label,rasterized=False)
        if len(f):
            x=np.sort(f.increase.to_numpy()); y=np.arange(1,len(x)+1)/len(x)
            ecdf.step(x,y,where='post',color=colors[fallback],lw=1.2,label=label)
    maximum=float(reference[['mip_distance_l1','lp_distance_l1']].to_numpy().max())*1.04
    ax.plot([0,maximum],[0,maximum],ls='--',color='#929aa1',lw=.8,zorder=0)
    ax.set(xlim=(-.02,maximum),ylim=(-.02,maximum),xlabel='Full-MIP distance',ylabel='LP / cached distance')
    ax.set_title('a  Matched correction',loc='left',fontweight='bold',pad=8)
    ax.legend(loc='lower right',fontsize=8,handlelength=1.1,handletextpad=.35)
    ax.grid(alpha=.15,lw=.5)
    ecdf.set_title('b  Additional correction',loc='left',fontweight='bold',pad=7)
    ecdf.set(xlabel='Distance increase',ylabel='Empirical fraction',ylim=(0,1.04))
    ecdf.set_xlim(min(-.002,float(reference.increase.min())),max(.01,float(reference.increase.max())*1.03))
    ecdf.set_yticks([0,.5,1.]);ecdf.grid(alpha=.15,lw=.5)
    scenarios=['in_distribution','load_up_20','cold_wave','equipment_degradation','compound_stress']
    mismatches=['matched','load_underforecast_20','compound_mismatch']
    matrix=np.array([[cell.loc[(s,m),'rate'] for m in mismatches] for s in scenarios])
    cmap=LinearSegmentedColormap.from_list('muted_blue',['#f5f8fa','#a8c5cf','#315d73'])
    heat.imshow(matrix,vmin=0,vmax=1,cmap=cmap,aspect='auto',interpolation='none')
    heat.set_xticks(range(3),['Matched','Load\n+20%','Compound'])
    heat.set_yticks(range(5),['ID','Load +20%','Cold wave','Equipment','Compound'])
    for i in range(5):
        for j in range(3):
            heat.text(j,i,f'{100*matrix[i,j]:.0f}%',ha='center',va='center',fontsize=8,
                      color='white' if matrix[i,j]>.65 else '#243744')
    heat.tick_params(axis='both',length=0,pad=3)
    heat.set_title('c  Cached-return frequency',loc='left',fontweight='bold',pad=7)
    heat.set_xlabel('Hidden condition',labelpad=3)
    for spine in heat.spines.values():spine.set_visible(False)
    target=ROOT/'manuscript/jes_rebuild/figures/matched_correction';target.parent.mkdir(parents=True,exist_ok=True)
    for ext in ['svg','pdf','png','tiff']:
        fig.savefig(str(target)+'.'+ext,dpi=600 if ext=='tiff' else 300,facecolor='white')
    plt.close(fig)
    sources=[Path(__file__),ROOT/'src/experiments/matched_correction_analysis.py',root/'states.csv',root/'audit/audit.json',root/'protocol.json']
    report=dict(summary=summary,source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
                exports_sha256={ext:sha(Path(str(target)+'.'+ext)) for ext in ['svg','pdf','png','tiff']},
                limits='Descriptive repeated development states from one cluster. No independent confidence intervals, closed-loop advantage, measured runtime speedup or exact global-optimality proof.')
    (out/'manifest.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()

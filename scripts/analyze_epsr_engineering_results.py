"""Seed-level analysis of focused feeder and hidden-model experiments."""
from pathlib import Path
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.analyze_epsr_runtime_results import t_interval, paired_bootstrap

BASE=ROOT/'results/epsr_rebuild'
OUT=ROOT/'submit - EPSR/manuscript/figures'
COLORS=['#7A7F87','#1F6F8B','#2A9D8F','#D9822B']

def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['network_validation','model_mismatch'])
    args=p.parse_args(); directory=BASE/args.kind
    episodes=pd.read_parquet(directory/'episode_metrics.parquet')
    group_keys=['algorithm','mode','scenario']+(['mismatch'] if args.kind=='model_mismatch' else [])
    metrics=['episode_cost_eur','hard_unserved_energy','unsafe_step_rate','unsafe_episode',
             'intervention_rate','mean_projection_distance_l2','mean_decision_time_ms']
    metrics += (['minimum_voltage_pu','voltage_violation_hours','branch_overload_hours',
                 'network_loss_mwh'] if args.kind=='network_validation' else
                ['nominal_final_unsafe_step_rate','unmodeled_unsafe_step_rate'])
    rows=[]
    for key,g in episodes.groupby(group_keys):
        row=dict(zip(group_keys,key));row.update(episodes=len(g),seeds=g.seed.nunique())
        for metric in metrics:
            values=g.groupby('seed')[metric].mean().to_numpy()
            mean,lo,hi=t_interval(values)
            row.update({metric+'_mean':mean,metric+'_ci95_low':lo,metric+'_ci95_high':hi})
        rows.append(row)
    summary=pd.DataFrame(rows);summary.to_csv(directory/'summary_with_ci.csv',index=False)
    paired=[];rng=np.random.default_rng(20261126)
    proposed='network_support_aware' if args.kind=='network_validation' else 'support_aware'
    join=['algorithm','seed','scenario','start_utc']+(['mismatch'] if args.kind=='model_mismatch' else [])
    for comparator in episodes['mode'].unique():
        if comparator==proposed:continue
        m=episodes[episodes['mode']==proposed].merge(episodes[episodes['mode']==comparator],
                  on=join,validate='one_to_one',suffixes=('_p','_c'))
        stratum=['scenario']+(['mismatch'] if args.kind=='model_mismatch' else [])
        for key,g in m.groupby(stratum[0] if len(stratum)==1 else stratum):
            if not isinstance(key,tuple):key=(key,)
            for metric in metrics:
                d=g.assign(delta=g[metric+'_p']-g[metric+'_c']).groupby('seed').delta.mean().to_numpy()
                mean,lo,hi,_=paired_bootstrap(d,samples=5000,rng=rng)
                paired.append(dict(zip(stratum,key),comparator=comparator,metric=metric,
                                   difference=mean,ci95_low=lo,ci95_high=hi,seed_pairs=len(d)))
    pd.DataFrame(paired).to_csv(directory/'paired_seed_effects.csv',index=False)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
                         'axes.spines.top':False,'axes.spines.right':False,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    OUT.mkdir(parents=True,exist_ok=True)
    if args.kind=='network_validation':
        modes=['raw','full_backup','support_aware','network_support_aware']
        labels=['Raw','Full backup','Support-aware','Network-aware']
        fig,axes=plt.subplots(1,2,figsize=(7.2,2.75),layout='constrained')
        arrays=[episodes[episodes['mode']==m].minimum_voltage_pu.to_numpy() for m in modes]
        parts=axes[0].violinplot(arrays,showmedians=True,showextrema=False,widths=.8)
        for body,c in zip(parts['bodies'],COLORS):body.set_facecolor(c);body.set_alpha(.45)
        axes[0].axhline(.95,color='#D9822B',ls='--',lw=.8)
        axes[0].set_xticks(range(1,5),labels,rotation=25,ha='right')
        axes[0].set_ylabel('Episode minimum voltage (p.u.)')
        axes[0].set_title('a  Seasonal feeder voltage',loc='left',fontsize=9)
        means=episodes.groupby('mode').agg(hours=('voltage_violation_hours','mean'),
            cost=('episode_cost_eur','mean'),overloads=('branch_overload_hours','mean'))
        for i,m in enumerate(modes):
            axes[1].scatter(means.loc[m,'hours'],means.loc[m,'cost']/1000,
                            color=COLORS[i],marker=['x','s','o','D'][i],s=36,label=labels[i])
        axes[1].set(xlabel='Undervoltage hours / episode',ylabel='Cost (kEUR/episode)')
        axes[1].set_title('b  Carrier–feeder trade-off',loc='left',fontsize=9)
        axes[1].legend(frameon=False,fontsize=7);axes[1].grid(alpha=.16)
        name='fig06_network_validation'
    else:
        modes=['raw','full_backup','simplex_switch','support_aware']
        names=['Raw','Full backup','Simplex-style','Support-aware']
        order=list(episodes.mismatch.drop_duplicates())
        readable={
            'matched':'Matched', 'compound_mismatch':'Combined error',
            **{f'load_underforecast_{i}':f'Load +{i}%' for i in [5,10,20]},
            **{f'renewable_overforecast_{i}':f'Renew. −{i}%' for i in [10,20,30]},
            **{f'cop_overestimate_{i}':f'COP −{i}%' for i in [5,10,20]},
            **{f'storage_overestimate_{i}':f'Storage −{i}%' for i in [10,20]},
        }
        fig,axes=plt.subplots(1,2,figsize=(7.2,4.6),layout='constrained')
        for ax,scenario,label in zip(axes,['in_distribution','compound_stress'],['a','b']):
            a=episodes[episodes.scenario==scenario].pivot_table(index='mismatch',columns='mode',
                                       values='unsafe_step_rate').reindex(order)[modes]*100
            vals=a.to_numpy();ax.imshow(vals,cmap='YlOrBr',aspect='auto',vmin=0,vmax=100)
            for i in range(len(a)):
                for j in range(4):
                    ax.text(j,i,f'{vals[i,j]:.1f}',ha='center',va='center',fontsize=7,
                            color='white' if vals[i,j]>65 else '#36454F')
            ax.set_xticks(range(4),names,rotation=35,ha='right',fontsize=7)
            ax.set_yticks(range(len(a)),[readable[x] for x in order],fontsize=7)
            if label=='b':ax.tick_params(labelleft=False)
            ax.set_title(f'{label}  {scenario.replace("_"," ")}',loc='left',fontsize=9)
            ax.tick_params(length=0)
        name='fig07_model_mismatch'
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)
    print(summary[[x for x in summary if x in group_keys or x in ['unsafe_step_rate_mean',
          'episode_cost_eur_mean','voltage_violation_hours_mean']]].to_string(index=False))

if __name__=='__main__':main()

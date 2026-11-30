"""Ten-seed learning curves; no smoothing or convergence certification."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
TRAIN=ROOT/'results/epsr_rebuild/training'
OUT=ROOT/'submit - EPSR/manuscript/figures'

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
        'axes.spines.top':False,'axes.spines.right':False,
        'pdf.fonttype':42,'svg.fonttype':'none'})
    fig,axes=plt.subplots(1,4,figsize=(7.2,2.25),layout='constrained')
    for ax,alg,label,color in zip(axes,['bc','td3_bc','cql','iql'],
        ['BC','TD3+BC','CQL','IQL'],['#7A7F87','#1F6F8B','#2A9D8F','#D9822B']):
        files=sorted(TRAIN.glob(f'curve_{alg}_seed*.csv'))
        if len(files)!=10:
            raise ValueError(f'expected 10 curves for {alg}, got {len(files)}')
        curves=[pd.read_csv(x) for x in files]
        metric='actor_loss' if alg=='bc' else 'critic_loss'
        steps=curves[0].step.to_numpy()
        if any(not np.array_equal(c.step.to_numpy(),steps) for c in curves):
            raise ValueError('learning-curve steps do not align')
        values=np.array([c[metric].to_numpy() for c in curves])
        for y in values:
            ax.plot(steps,y,color=color,alpha=.12,lw=.6)
        lo,mid,hi=np.quantile(values,[.1,.5,.9],axis=0)
        ax.fill_between(steps,lo,hi,color=color,alpha=.15,lw=0)
        ax.plot(steps,mid,color=color,lw=1.1)
        ax.set_yscale('log')
        ax.set_title(label,fontsize=9,loc='left')
        ax.set_xlabel('Gradient updates',fontsize=7)
        ax.set_ylabel('Actor MSE' if alg=='bc' else 'Critic loss',fontsize=7)
        ax.set_xticks([0,2500,5000],['0','2.5k','5k']);ax.tick_params(labelsize=7)
        ax.grid(alpha=.16)
    OUT.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'figS01_training_diagnostics.{ext}',dpi=400,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':
    main()

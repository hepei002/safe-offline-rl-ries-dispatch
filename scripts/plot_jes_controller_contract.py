"""Native single-graph figure matched to the restricted V2.1 controller."""
from pathlib import Path
import hashlib
import json
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch, PathPatch
from matplotlib.path import Path as MplPath

ROOT=Path(__file__).resolve().parents[1]


def main():
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
        'font.size':10.5,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42})
    fig,ax=plt.subplots(figsize=(6.4,3.6),facecolor='white')
    fig.subplots_adjust(left=.01,right=.99,bottom=.03,top=.98)
    ax.set(xlim=(0,180),ylim=(0,98));ax.axis('off')
    colors={'info':('#edf2f6','#406f92'),'physical':('#edf5f2','#2c8075'),
            'cost':('#fbf2e8','#bd7437'),'neutral':('#f5f6f7','#707b85')}
    def box(x,y,w,h,text,group):
        fill,edge=colors[group]
        ax.add_patch(Rectangle((x,y),w,h,facecolor=fill,edgecolor=edge,lw=.9,zorder=3))
        ax.text(x+w/2,y+h/2,text,ha='center',va='center',linespacing=1.3,
                color='#243744',fontsize=10.5,zorder=4)
    def route(points,color='#6a7883'):
        if len(points)>2:
            ax.add_patch(PathPatch(MplPath(points[:-1],[MplPath.MOVETO]+[MplPath.LINETO]*(len(points)-2)),
                fill=False,color=color,lw=.95,zorder=2,joinstyle='miter'))
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
            mutation_scale=9,lw=.95,color=color,zorder=2,shrinkA=0,shrinkB=0))
    box(4,56,40,17,'Energy report\nPrevious outputs','info')
    box(58,56,45,17,'Capacity–energy set\nPosterior update','info')
    box(120,56,52,17,'Robust tubes\nPhysical constraints','physical')
    box(58,80,45,11,'Fixed-origin forecast','info')
    box(120,80,52,11,'Carried allowance','cost')
    box(58,25,45,17,'Proposed action\nLearned policy / MPC','neutral')
    box(120,25,52,17,'Initial MIP\nSector LP / cache','physical')
    box(4,15,40,17,'Storage actuator\nElectricity–heat hub','neutral')
    route([(24,32),(24,56)])
    route([(44,64.5),(58,64.5)])
    route([(103,64.5),(120,64.5)])
    route([(103,85.5),(110,85.5),(110,76),(130,76),(130,73)])
    route([(166,80),(166,76),(174,76),(174,46),(160,46),(160,42)],colors['cost'][1])
    route([(44,59),(48,59),(48,48),(137,48),(137,56)])
    ax.text(92,50,'Previous outputs',ha='center',va='bottom',color='#6a7883',fontsize=10.5)
    route([(146,56),(146,42)],colors['physical'][1])
    route([(103,33.5),(120,33.5)])
    route([(146,25),(146,18),(44,18)],colors['physical'][1])
    ax.text(96,20,'Issued command',ha='center',va='bottom',color=colors['physical'][1],fontsize=10.5)
    route([(172,33.5),(177,33.5),(177,85.5),(172,85.5)],colors['cost'][1])
    ax.text(90,6,'Hidden plant quantities: simulation / audit only',ha='center',
            va='center',color='#697580',fontsize=10.5)
    target=ROOT/'manuscript/jes_rebuild/figures/Figure_controller_contract'
    outputs=[]
    for ext in ['pdf','svg','png']:
        p=target.with_suffix('.'+ext);fig.savefig(p,dpi=300,facecolor='white');outputs.append(p)
    plt.close(fig)
    sources=[Path(__file__),ROOT/'docs/jes_controller_figure_contract.md',
        ROOT/'src/safety/credible_controller_v21.py',ROOT/'src/safety/storage_belief.py',
        ROOT/'src/optimization/credible_problem_v2.py',ROOT/'src/optimization/credible_problem_v21.py']
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    out=ROOT/'analysis/jes_controller_figure_20261127';out.mkdir(exist_ok=True)
    report=dict(role='native conceptual diagram, not experimental data',
        source_sha256={str(p.relative_to(ROOT)):sha(p) for p in sources},
        output_sha256={str(p.relative_to(ROOT)):sha(p) for p in outputs},
        ordinary_font_pt=10.5,source_width_inch=6.4,
        limits='Restricted post-admission implementation. No gate, local-interval runtime layer, hidden-truth input, network or field guarantee. Numeric timing is not depicted.')
    (out/'manifest.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

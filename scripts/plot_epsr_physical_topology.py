"""Draw model-only carrier buses and feeder topology as editable vectors."""
from pathlib import Path
import sys
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.network.ieee33 import IEEE33Network
BLUE, TEAL, ORANGE = '#1F6F8B', '#2A9D8F', '#D9822B'
SLATE, GRAY = '#36454F', '#7A7F87'

def box(ax, x, y, label, face='#F0F2F4', edge=GRAY, w=1.2, h=.44):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,
        boxstyle='round,pad=0.015,rounding_size=.06',
        facecolor=face, edgecolor=edge, lw=.8, zorder=3))
    ax.text(x,y,label,ha='center',va='center',fontsize=7.3,color=SLATE,zorder=4)

def arrow(ax, x, y1, y2, color, both=False):
    ax.annotate('',(x,y2),(x,y1),arrowprops=dict(
        arrowstyle='<->' if both else '-|>', color=color,lw=.9,
        mutation_scale=7,shrinkA=0,shrinkB=0),zorder=2)

def draw_hub(ax):
    ax.set(xlim=(-.35,10.5),ylim=(-.4,3.6)); ax.axis('off')
    ax.text(-.2,3.38,'a  Coupled electricity–heat park',fontsize=9,weight='bold',color=SLATE)
    ax.plot([.7,9.1],[2.35,2.35],color=BLUE,lw=1.7)
    ax.plot([3.2,9.1],[.55,.55],color=ORANGE,lw=1.7)
    ax.text(9.25,2.35,'Electricity',fontsize=7,color=BLUE,va='center')
    ax.text(9.25,.55,'Heat',fontsize=7,color=ORANGE,va='center')
    for x,label,both in [(.7,'Grid',True),(2.4,'PV + wind',False),(6.3,'Battery',True),(8.6,'Electric load',False)]:
        box(ax,x,2.95,label)
        arrow(ax,x,2.35 if label=='Electric load' else 2.73,
              2.73 if label=='Electric load' else 2.35,BLUE,both=both)
    box(ax,4,1.45,'CHP','#F7E6D2',ORANGE)
    box(ax,6.3,1.45,'Heat pump','#DDEFEA',TEAL,w=1.4)
    box(ax,2.15,1.45,'Gas supply',w=1.25)
    ax.annotate('',(3.37,1.45),(2.79,1.45),arrowprops=dict(arrowstyle='-|>',color=GRAY,lw=.9))
    arrow(ax,4,1.67,2.35,BLUE);arrow(ax,4,1.23,.55,ORANGE)
    arrow(ax,6.3,2.35,1.67,BLUE);arrow(ax,6.3,1.23,.55,ORANGE)
    box(ax,4,-.01,'Thermal store','#F7E6D2',ORANGE,w=1.5)
    box(ax,8.6,-.01,'Heat load')
    arrow(ax,4,.55,.22,ORANGE,both=True);arrow(ax,8.6,.55,.22,ORANGE)

def draw_feeder(ax, config):
    ax.set(xlim=(-.8,18.8),ylim=(-2.8,2.5)); ax.axis('off')
    ax.text(-.5,2.22,'b  Adapted IEEE 33-bus feeder, 22 kV',fontsize=9,weight='bold',color=SLATE)
    coords={i:(i-1,.3) for i in range(1,19)}
    coords.update({i:(i-18,-.85) for i in range(19,23)})
    coords.update({i:(i-21,1.42) for i in range(23,26)})
    coords.update({i:(i-21,-1.9) for i in range(26,34)})
    net=IEEE33Network()
    for p,c in zip(net.parent+1,net.child+1):
        x,y=coords[p]; u,v=coords[c]
        ax.plot([x,x,u] if y!=v else [x,u], [y,v,v] if y!=v else [y,v],color='#A6ADB4',lw=.8,zorder=0)
    labels={'chp':('CHP',ORANGE),'heat_pump':('Heat pump',TEAL),'pv':('PV',TEAL),
            'wind':('Wind',TEAL),'battery':('Battery',BLUE)}
    devices={int(bus):labels[name] for name,bus in config['device_buses'].items()}
    for bus,(x,y) in coords.items():
        color=devices.get(bus,('',GRAY))[1]
        ax.scatter([x],[y],s=23 if bus in devices else 10,marker='s',
                   facecolors=color if bus in devices else 'white',edgecolors=color,lw=.8,zorder=2)
        ax.text(x,y+.20,str(bus),ha='center',va='bottom',fontsize=6.4,color=SLATE)
        if bus in devices:
            label,color=devices[bus]
            ax.text(x+.28 if bus==6 else x,y-.36,label,
                    ha='left' if bus==6 else 'center',va='top',fontsize=7,color=color,weight='bold')
    ax.text(0,-.05,'Slack',ha='center',va='top',fontsize=6.5,color=GRAY)

def main():
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,
                         'pdf.fonttype':42,'svg.fonttype':'none'})
    config=yaml.safe_load((ROOT/'configs/ieee33_network.yaml').read_text())['network']
    fig,axes=plt.subplots(2,1,figsize=(7.2,4.5),gridspec_kw={'height_ratios':[1,1.05]})
    draw_hub(axes[0]);draw_feeder(axes[1],config)
    fig.subplots_adjust(left=.035,right=.96,bottom=.04,top=.98,hspace=.22)
    out=ROOT/'submit - EPSR/manuscript/figures';out.mkdir(parents=True,exist_ok=True)
    for ext in ['pdf','svg','png']:
        fig.savefig(out/f'fig02_system_network.{ext}',dpi=400,bbox_inches='tight',facecolor='white')
    plt.close(fig)

if __name__=='__main__':
    main()

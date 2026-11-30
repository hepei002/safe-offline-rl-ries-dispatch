"""Analytic one-step storage geometry, limits and actual command witnesses.

This is a deterministic model probe, not empirical dispatch performance.
All figures and previews are produced in Python from exported source tables.
"""
from pathlib import Path
from copy import deepcopy
import hashlib
import json
import platform
import sys
import numpy as np
import pandas as pd
import yaml
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon,Rectangle
from matplotlib.lines import Line2D
from scipy.spatial import ConvexHull
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.safety.storage_realizability import realizable_power_interval
from src.envs.integrated_energy_env import IntegratedEnergyEnv


def parameters(system,envelope,name,report,*,capacity=True,meter=True,efficiency=True):
    s=system[name];thermal=name=='thermal_storage';cap=s['energy_capacity_mwh_th' if thermal else 'energy_capacity_mwh']
    factor=envelope['storage_efficiency_error_lower'] if efficiency else 0.
    return dict(capacity_lower=cap*(.8 if capacity else 1.),capacity_upper=cap,soc_min=s['soc_min'],soc_max=s['soc_max'],
        reported_energy=report,relative_meter_error=envelope['soc_measurement_relative_error_bound'] if meter else 0.,
        report_clip_lower=cap*s['soc_min'],report_clip_upper=cap*s['soc_max'],charge_efficiency_lower=max(.5,s['charge_efficiency']*(1-factor)),
        charge_efficiency_upper=s['charge_efficiency'],discharge_efficiency_lower=max(.5,s['discharge_efficiency']*(1-factor)),
        retention=1-s['hourly_heat_loss' if thermal else 'hourly_self_discharge'],
        charge_power_limit=s['charge_power_mw_th' if thermal else 'charge_power_mw'],discharge_power_limit=s['discharge_power_mw_th' if thermal else 'discharge_power_mw'],time_step_hours=1.)


def validate_interval(p,result,eta_d_upper):
    """All vertices and efficiency corners, including zero and power caps."""
    residual=0.
    for power in [result.minimum_signed_power,result.maximum_signed_power,(result.minimum_signed_power+result.maximum_signed_power)/2]:
        for eta_c in [p['charge_efficiency_lower'],p['charge_efficiency_upper']]:
            for eta_d in [p['discharge_efficiency_lower'],eta_d_upper]:
                c,e=result.state_vertices.T;end=p['retention']*e+p['time_step_hours']*(eta_c*max(power,0)-max(-power,0)/eta_d)
                residual=max(residual,float(np.maximum(p['soc_min']*c-end,end-p['soc_max']*c).max()))
    if residual>1e-8:raise AssertionError('robust interval endpoint failed')
    return residual


def adverse_state(p,power,eta_d_upper):
    c,e=realizable_power_interval(**p).state_vertices.T;records=[]
    for eta_c in [p['charge_efficiency_lower'],p['charge_efficiency_upper']]:
        for eta_d in [p['discharge_efficiency_lower'],eta_d_upper]:
            end=p['retention']*e+eta_c*max(power,0)-max(-power,0)/eta_d
            violation=np.maximum(p['soc_min']*c-end,end-p['soc_max']*c)
            j=int(np.argmax(violation));records.append((float(violation[j]),c[j],e[j],eta_c,eta_d,end[j]))
    return max(records,key=lambda x:x[0])


def replay_store(system,name,capacity,energy,eta_c,eta_d,power):
    s=deepcopy(system);thermal=name=='thermal_storage';k='energy_capacity_mwh_th' if thermal else 'energy_capacity_mwh'
    s[name][k]=float(capacity);s[name]['charge_efficiency']=float(eta_c);s[name]['discharge_efficiency']=float(eta_d)
    # Other carrier flows are zero model inputs, not claimed observations.
    frame=pd.DataFrame(dict(electric_load_mw=[0.],heat_load_mw_th=[0.],pv_available_mw=[0.],wind_available_mw=[0.],cop_ashp_radiator=[3.]),index=pd.date_range('2018-01-01',periods=1,tz='UTC',freq='h'))
    cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    env=IntegratedEnergyEnv(frame,s,cost,episode_hours=1)
    env.reset(seed=0);setattr(env,'thermal_soc_mwh_th' if thermal else 'battery_soc_mwh',float(energy))
    action=np.array([-1.,-1.,0.,0.],np.float32);power_limit=s[name][('charge_power_mw_th' if thermal else 'charge_power_mw') if power>=0 else ('discharge_power_mw_th' if thermal else 'discharge_power_mw')]
    action[3 if thermal else 2]=power/power_limit
    _,_,_,_,info=env.step(action);d=info['dispatch'];realized=d['thermal_charge_mw_th' if thermal else 'battery_charge_mw']-d['thermal_discharge_mw_th' if thermal else 'battery_discharge_mw']
    return float(realized)


def main():
    system=yaml.safe_load((ROOT/'configs/system.yaml').read_text(encoding='utf-8'));e=yaml.safe_load((ROOT/'configs/physical_backup_development.yaml').read_text(encoding='utf-8'))['envelope']
    curves=[];witness=[];audit=[];vertices=[]
    for name in ['battery','thermal_storage']:
        s=system[name];cap=s['energy_capacity_mwh' if name=='battery' else 'energy_capacity_mwh_th']
        for fraction in np.linspace(s['soc_min'],s['soc_max'],161):
            report=float(fraction*cap);row=dict(store=name,reported_energy=report,nominal_capacity=cap,report_fraction=fraction)
            for label,kw in [('nominal',dict(capacity=False,meter=False,efficiency=False)),('capacity_only',dict(meter=False,efficiency=False)),('meter_only',dict(capacity=False,efficiency=False)),('efficiency_only',dict(capacity=False,meter=False)),('joint',{})]:
                p=parameters(system,e,name,report,**kw);r=realizable_power_interval(**p);residual=validate_interval(p,r,s['discharge_efficiency'])
                row[label+'_min_power']=r.minimum_signed_power;row[label+'_max_power']=r.maximum_signed_power;audit.append(residual)
            curves.append(row)
        for direction,fraction in [('charge',.68),('discharge',.2)]:
            p=parameters(system,e,name,fraction*cap);r=realizable_power_interval(**p);n=realizable_power_interval(**parameters(system,e,name,fraction*cap,capacity=False,meter=False,efficiency=False))
            point=n.maximum_signed_power if direction=='charge' else n.minimum_signed_power
            safe=r.maximum_signed_power if direction=='charge' else r.minimum_signed_power
            error,c,energy,ec,ed,end=adverse_state(p,point,s['discharge_efficiency'])
            if error<=1e-6:raise AssertionError('chosen point-state endpoint is not a counterexample')
            realized=replay_store(system,name,c,energy,ec,ed,point);realized_safe=replay_store(system,name,c,energy,ec,ed,safe)
            if abs(realized_safe-safe)>1e-6:raise AssertionError('certified endpoint clipped in adverse plant')
            if abs(realized-point)<1e-6:raise AssertionError('point-state witness not reproduced by actual decoder')
            witness.append(dict(store=name,direction=direction,report_fraction=fraction,reported_energy=fraction*cap,nominal_capacity=cap,
                actual_capacity=c,actual_energy=energy,meter_error=fraction*cap/energy-1,eta_c=ec,eta_d=ed,
                point_requested_power=point,point_realized_power=realized,certified_requested_power=safe,certified_realized_power=realized_safe,
                unclipped_next_energy=end,unclipped_energy_bound_exceedance=error,point_command_gap=abs(realized-point),certified_command_gap=abs(realized_safe-safe)))
        if name=='battery':
            pv=realizable_power_interval(**parameters(system,e,name,.68*cap)).state_vertices
            pv=pv[ConvexHull(pv).vertices]
            vertices=pd.DataFrame(pv,columns=['capacity_mwh','energy_mwh'])
    out=ROOT/'analysis/storage_realizability_v1';out.mkdir(parents=True,exist_ok=True)
    curves=pd.DataFrame(curves);witness=pd.DataFrame(witness);curves.to_csv(out/'report_sweep.csv',index=False);witness.to_csv(out/'command_witnesses.csv',index=False);vertices.to_csv(out/'geometry_vertices.csv',index=False)
    figures=ROOT/'manuscript/jes_rebuild/figures';figures.mkdir(parents=True,exist_ok=True)
    mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],'font.size':7.5,'axes.titlesize':8,'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42,'ps.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7,'savefig.facecolor':'white'})
    blue='#406F92';teal='#23877F';orange='#C57842';gray='#8C9399'
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),layout='constrained');fig.set_constrained_layout_pads(w_pad=.04,h_pad=.07,wspace=.12,hspace=.1)
    ax=axes[0,0];v=vertices.to_numpy()/system['battery']['energy_capacity_mwh'];ax.add_patch(Rectangle(v.min(0),*(v.max(0)-v.min(0)),fill=False,ec=gray,ls=':',lw=1.));ax.add_patch(Polygon(v,facecolor=teal,alpha=.18,edgecolor='none'));ax.plot(*np.vstack([v,v[0]]).T,color=teal,lw=1.2)
    ax.scatter([1],[.68],marker='s',s=20,c=blue);w=witness.loc[witness.store.eq('battery')&witness.direction.eq('charge')].iloc[0]
    ax.scatter([w.actual_capacity/w.nominal_capacity],[w.actual_energy/w.nominal_capacity],marker='x',s=30,color=orange);ax.text(.9,.685,'Joint state set',ha='center',va='center',color=teal,fontsize=7.5)
    ax.annotate('Nominal point',xy=(1.,.68),xytext=(.94,.65),ha='center',color=blue,fontsize=7,arrowprops=dict(arrowstyle='-',color=blue,lw=.7))
    ax.annotate('Adverse state',xy=(w.actual_capacity/w.nominal_capacity,w.actual_energy/w.nominal_capacity),xytext=(.85,.756),ha='center',color=orange,fontsize=7,arrowprops=dict(arrowstyle='-',color=orange,lw=.7))
    ax.set(xlim=(.77,1.03),ylim=(.60,.77),xlabel='Capacity / nominal capacity',ylabel='Energy / nominal capacity',title='a  A report does not fix the physical state')
    for ax,name,letter,title in [(axes[0,1],'battery','b','Battery command interval'),(axes[1,0],'thermal_storage','c','Thermal-store command interval')]:
        f=curves.loc[curves.store.eq(name)];cap=f.nominal_capacity.iloc[0];x=f.report_fraction.to_numpy()
        ax.fill_between(x,f.joint_min_power.to_numpy()/cap,f.joint_max_power.to_numpy()/cap,color=teal,alpha=.18)
        for side in ['min','max']:
            ax.plot(x,f['joint_'+side+'_power']/cap,color=teal,lw=1.1,label='Common feasible interval' if side=='max' else None)
            ax.plot(x,f['nominal_'+side+'_power']/cap,color=blue,ls='--',lw=.9,label='Exact nominal-state limits' if side=='max' else None)
        ax.axhline(0,color=gray,lw=.5);ax.set(xlabel='Reported energy / nominal capacity',ylabel=r'Signed power / nominal capacity (h$^{-1}$)',title=letter+'  '+title,xlim=(.1,.9));ax.grid(axis='y',color='#e7e9eb',lw=.5);ax.set_axisbelow(True)
        if name=='battery':
            ax.text(.56,.40,'Nominal-point limits',color=blue,fontsize=7)
            ax.text(.19,.08,'Common feasible interval',color=teal,fontsize=7)
    ax=axes[1,1];labels=[]
    for j,row in witness.iterrows():
        cap=row.nominal_capacity;requested=abs(row.point_requested_power)/cap;realized=abs(row.point_realized_power)/cap;safe=abs(row.certified_requested_power)/cap
        ax.plot([realized,requested],[j,j],color=gray,lw=1.2);ax.scatter([requested],[j],s=22,facecolors='white',edgecolors=blue,zorder=3);ax.scatter([realized],[j],s=20,c=orange,zorder=4);ax.scatter([safe],[j-.15],s=23,c=teal,marker='D',zorder=5)
        labels.append(('Battery' if row.store=='battery' else 'Thermal')+' '+row.direction)
    ax.set_yticks(range(len(witness)),labels);ax.invert_yaxis();ax.set(xlabel=r'Power magnitude / nominal capacity (h$^{-1}$)',title='d  Requested and executed exchange',xlim=(-.006,.28));ax.grid(axis='x',color='#e7e9eb',lw=.5);ax.set_axisbelow(True)
    handles=[Line2D([],[],marker='o',color=blue,markerfacecolor='white',ls='none',label='Point-state request'),Line2D([],[],marker='o',color=orange,ls='none',label='Its realized exchange'),Line2D([],[],marker='D',color=teal,ls='none',label='Certified request and realization')]
    ax.legend(handles=handles,loc='upper left',bbox_to_anchor=(0,-.32),frameon=False,ncol=1,handletextpad=.5,borderaxespad=0)
    target=figures/'storage_realizability'
    for ext in ['svg','pdf','png','tiff']:fig.savefig(target.with_suffix('.'+ext),dpi=600 if ext=='tiff' else 300)
    plt.close(fig)
    sources=['scripts/plot_storage_realizability.py','src/safety/storage_realizability.py','src/envs/integrated_energy_env.py','src/policies/common.py','configs/system.yaml','configs/physical_backup_development.yaml','configs/behavior_policies.yaml']
    paths=[out/'report_sweep.csv',out/'command_witnesses.csv',out/'geometry_vertices.csv',*[target.with_suffix('.'+x) for x in ['svg','pdf','png','tiff']]]
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    report=dict(role='deterministic one-step analytic geometry and adversarial decoder replay, not empirical performance or novelty proof',
        input_sha256={n:sha(ROOT/n) for n in sources},output_sha256={str(p.relative_to(ROOT)):sha(p) for p in paths},
        software=dict(python=platform.python_version(),numpy=np.__version__,pandas=pd.__version__,matplotlib=mpl.__version__),
        report_positions_per_store=161,independent_empirical_samples=0,interval_sets_checked=len(audit),max_vertex_energy_violation=max(audit),
        point_witnesses=len(witness),max_certified_command_gap=float(witness.certified_command_gap.max()),
        limits='Independent efficiency/capacity outer box, broader than tied stochastic deployment generator. No coupled supply, recursive, network, statistical or economic claim. Point-state limits are not a strong robust-MPC comparator.')
    (out/'audit.json').write_text(json.dumps(report,indent=2),encoding='utf-8');print(witness.to_string(index=False));print(json.dumps(report,indent=2))


if __name__=='__main__':main()

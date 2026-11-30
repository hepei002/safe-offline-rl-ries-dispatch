"""Perfect-information witness, NOT a deployable or information-matched control.

A zero-shortfall replay constructively witnesses avoidability of a backup's
failure. Nonzero oracle replay does not by itself prove physical infeasibility.
"""
from pathlib import Path
import hashlib
import json
import sys
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from src.envs.integrated_energy_env import IntegratedEnergyEnv,encode_dispatch_action
from src.optimization.deterministic_dispatch import load_dispatch_inputs,solve_dispatch_day
from src.experiments.model_mismatch import default_mismatch_specs,make_deployment_model
from src.experiments.terminal_accounting import inventory_values,endpoint_settlement
from src.shift.protocols import load_shift_protocol,apply_shift_protocol,scenario_by_name


def main():
    parent=ROOT/'results/epsr_rebuild/robust_backup_development_12days'
    completion=json.loads((parent/'COMPLETE.json').read_text())
    if completion['protocol_sha256']!=hashlib.sha256((parent/'protocol.json').read_bytes()).hexdigest():
        raise ValueError('screen completion mismatch')
    screen=pd.read_csv(parent/'episodes.csv');screen=screen[screen['mode']=='fixed_robust_valued']
    if len(screen)!=312 or screen.duplicated(['seed','scenario','start_utc','mismatch']).any():
        raise ValueError('requires complete 312-case screen')
    frame,system=load_dispatch_inputs();cost=yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text())
    shift=load_shift_protocol();specs={s.name:s for s in default_mismatch_specs()};values=inventory_values(system,cost)
    out=parent/'perfect_information_witness';out.mkdir(exist_ok=True);rows=[]
    for i,r in enumerate(screen.itertuples()):
        start=pd.Timestamp(r.start_utc)
        if start.year!=2018:raise ValueError('2018 development only')
        base=frame.loc[start:start+pd.Timedelta(hours=23)].copy()
        nominal,_=apply_shift_protocol(base,scenario_by_name(shift,r.scenario))
        actual,ac=make_deployment_model(nominal,system,specs[r.mismatch],seed=r.seed)
        result=solve_dispatch_day(actual,ac,cost,enforce_terminal_soc=False,
            terminal_inventory_values=(values.battery_eur_per_mwh,values.heat_eur_per_mwh_th))
        env=IntegratedEnergyEnv(actual,ac,cost,episode_hours=24);env.reset(seed=r.seed)
        initial=(env.battery_soc_mwh,env.thermal_soc_mwh_th)
        electric=0.;heat=0.;unsafe=0;raw=0.
        for _,dispatch in result.frame.iterrows():
            _,reward,_,_,info=env.step(encode_dispatch_action(dispatch,ac));d=info['dispatch']
            electric+=d['electric_shedding_mw'];heat+=d['heat_shedding_mw_th']
            unsafe+=info['hard_safety_cost']>1e-6;raw-=reward
        settlement=endpoint_settlement(*initial,env.battery_soc_mwh,env.thermal_soc_mwh_th,values)
        backup_failed=r.unsafe_step_rate>0;replay_safe=unsafe==0
        rows.append(dict(seed=r.seed,scenario=r.scenario,start_utc=r.start_utc,mismatch=r.mismatch,
            backup_unsafe_step_rate=r.unsafe_step_rate,backup_settled_cost_eur=r.settled_cost_eur,
            oracle_replay_unsafe_step_rate=unsafe/24,oracle_replay_electric_unserved_mwh=electric,
            oracle_replay_heat_unserved_mwh_th=heat,oracle_replay_settled_cost_eur=raw+settlement,
            oracle_lp_electric_unserved_mwh=result.frame.electric_shedding_mw.sum(),
            oracle_lp_heat_unserved_mwh_th=result.frame.heat_shedding_mw_th.sum(),
            backup_failed=int(backup_failed),zero_shortfall_replay_witness=int(replay_safe),
            avoidable_failure_witness=int(backup_failed and replay_safe),
            failure_unresolved=int(backup_failed and not replay_safe)))
        if (i+1)%26==0:print(f'perfect-information witness {i+1}/312',flush=True)
    f=pd.DataFrame(rows);f.to_csv(out/'episodes.csv',index=False)
    summary=f.groupby('scenario').agg(episodes=('seed','size'),backup_failed_episodes=('backup_failed','sum'),
        avoidable_failure_witnesses=('avoidable_failure_witness','sum'),
        unresolved_failed_episodes=('failure_unresolved','sum'),
        mean_oracle_replay_unsafe_step_rate=('oracle_replay_unsafe_step_rate','mean'),
        mean_oracle_replay_heat_unserved_mwh_th=('oracle_replay_heat_unserved_mwh_th','mean'))
    summary.to_csv(out/'summary.csv');print(summary.to_string())
    (out/'protocol.json').write_text(json.dumps(dict(
        evidence_role='constructive perfect-information replay witness; NOT a deployable baseline',
        interpretation='zero replay shortfall witnesses avoidability; nonzero does not prove infeasibility',
        information='oracle knows hidden actual 24h inputs/device parameters; ordinary controllers do not',
        accounting='same nominal inventory values, actual-plant operating reward; no terminal restoration requirement',
        screen_protocol_sha256=completion['protocol_sha256'],
        source_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in
            ['scripts/diagnose_backup_avoidable_shortfall.py','src/experiments/model_mismatch.py',
             'src/optimization/deterministic_dispatch.py','src/envs/integrated_energy_env.py']}),indent=2),encoding='utf-8')

if __name__=='__main__':main()

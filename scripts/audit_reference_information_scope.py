"""Read-only calendar/behavior preview audit; no live training inputs change."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.credible_case_io import sha
from src.offline.dataset import run_policy_dispatch
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config


def preview_hours(policy):
    if policy in ['rolling_mpc','noisy_rolling_mpc']:return 47
    if policy in ['perfect_information_lp','rule_based','safe_random']:return 24
    raise ValueError('unknown behavior information contract')


def calendar_information(plan):
    times=pd.to_datetime(plan.start_utc,utc=True)
    training=plan.loc[plan.split.eq('training')];validation=plan.loc[plan.split.eq('validation')]
    hours=lambda starts:{h for t in starts for h in pd.date_range(pd.Timestamp(t),periods=24,freq='h')}
    tr=hours(training.start_utc);va=hours(validation.start_utc)
    rows=[]
    for row in training.itertuples(index=False):
        span=set(pd.date_range(pd.Timestamp(row.start_utc),periods=preview_hours(row.policy),freq='h'))
        rows.append(dict(quality=row.quality,policy=row.policy,start_utc=row.start_utc,
                         preview_hours=preview_hours(row.policy),validation_covariate_hours=len(span&va)))
    return dict(years=sorted(int(x) for x in times.dt.year.unique()),
                training_episodes=len(training),validation_episodes=len(validation),
                training_transitions=24*len(training),validation_transitions=24*len(validation),
                unique_training_days=len(training.start_utc.unique()),unique_validation_days=len(validation.start_utc.unique()),
                executed_hour_intersection=len(tr&va)),pd.DataFrame(rows)


def main():
    calendar=ROOT/'data/processed/offline_yearround_v3/calendar_plan.csv'
    sources=[Path(__file__),calendar,ROOT/'configs/offline_yearround_v3.yaml',ROOT/'src/offline/dataset.py',
             ROOT/'src/policies/rolling_mpc.py',ROOT/'src/offline_rl/causal_context.py',
             ROOT/'scripts/prepare_causal_reference_data.py',ROOT/'src/experiments/terminal_accounting.py',
             ROOT/'tests/test_integrated_energy_env.py',ROOT/'src/optimization/deterministic_dispatch.py']
    before={str(p.relative_to(ROOT)):sha(p) for p in sources}
    report,previews=calendar_information(pd.read_csv(calendar))
    # A constructed regression probe proves the expert dispatch entry point
    # truncates at hour 24. It is not an empirical effect-size experiment.
    frame=synthetic_frame(47);modified=frame.copy()
    for name in ['electric_load_mw','heat_load_mw_th','pv_available_mw','wind_available_mw']:
        modified.loc[modified.index[24:],name]*=3.
    modified.loc[modified.index[24:],'cop_ashp_radiator']=1.01
    original=run_policy_dispatch('perfect_information_lp',frame,tiny_system_config(),cost_config(),episode_hours=24,seed=0)
    changed=run_policy_dispatch('perfect_information_lp',modified,tiny_system_config(),cost_config(),episode_hours=24,seed=0)
    pd.testing.assert_frame_equal(original,changed)
    report.update(expert_24h_future_noninterference_probe='PASSED exact dispatch equality after changing hours 24--46',
                  training_episodes_with_validation_covariate_overlap=int(previews.validation_covariate_hours.gt(0).sum()),
                  source_sha256=before,
                  limits='This audit distinguishes execution-row separation from behavior preview overlap. Covariate overlap is not direct reuse of validation action/reward targets. Mixed rolling-MPC actions can depend on next-day profiles absent from the 24h terminal-masked learner context. No adequacy or cause-of-failure claim.')
    for name,digest in before.items():
        if sha(ROOT/name)!=digest:raise ValueError('source changed during information audit: '+name)
    out=ROOT/'analysis/reference_information_scope_20261127';out.mkdir(exist_ok=True)
    previews.to_csv(out/'training_preview_spans.csv',index=False)
    (out/'audit.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()

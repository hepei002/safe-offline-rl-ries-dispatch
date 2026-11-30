"""Quantify decoder-fix effects without overwriting either dataset version."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]


def main():
    output=ROOT/'results/epsr_rebuild/decoder_boundary_revision';output.mkdir(exist_ok=True)
    rows=[];old_source=ROOT/'results/epsr_rebuild/source_snapshots/before_storage_boundary_fix/src/envs/integrated_energy_env.py'
    for quality in ['expert','mixed']:
        frames=[]
        for version in [2,3]:
            directory=ROOT/f'data/processed/offline_yearround_v{version}'
            complete=json.loads((directory/'COMPLETE.json').read_text())
            path=directory/f'{quality}.parquet'
            if hashlib.sha256(path.read_bytes()).hexdigest()!=complete['outputs_sha256'][quality]:
                raise ValueError('dataset completion hash mismatch')
            frames.append(pd.read_parquet(path).sort_values(['episode_id','step']).reset_index(drop=True))
        old,new=frames
        if not old[['episode_id','step','utc_timestamp']].equals(new[['episode_id','step','utc_timestamp']]):
            raise ValueError('version comparison does not have identical calendar/action cases')
        for column in ['reward','hard_safety_cost','battery_soc_mwh','thermal_soc_mwh_th',
                'obs_battery_soc_norm','obs_thermal_soc_norm']:
            difference=np.abs(old[column].to_numpy()-new[column].to_numpy())
            rows.append(dict(quality=quality,metric=column,transitions=len(new),
                changed_rows_above_1e_6=int((difference>1e-6).sum()),maximum_absolute_change=difference.max(),
                old_unsafe_steps=int((old.hard_safety_cost>1e-6).sum()),
                new_unsafe_steps=int((new.hard_safety_cost>1e-6).sum())))
        fit=[c for c in old if c.startswith(('obs_','action_','next_obs_'))]+['reward','terminal']
        if old[fit].equals(new[fit]):raise ValueError('expected changed fitting arrays not observed; inspect the audit')
    report=pd.DataFrame(rows);report.to_csv(output/'dataset_changes.csv',index=False)
    (output/'manifest.json').write_text(json.dumps(dict(
        old_environment_sha256=hashlib.sha256(old_source.read_bytes()).hexdigest(),
        corrected_environment_sha256=hashlib.sha256((ROOT/'src/envs/integrated_energy_env.py').read_bytes()).hexdigest(),
        fitting_arrays_changed=True,checkpoint_reuse='not equivalent training; fresh fitting required',
        interpretation='unchanged unsafe counts do not imply unchanged costs, states or learner inputs',
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2),encoding='utf-8')
    print(report.to_string(index=False))

if __name__=='__main__':main()

import unittest
import pandas as pd
import numpy as np
from scripts.analyze_credible_v21_expanded import KEYS,validate_grid,hourly_statistics


class CompleteExpandedAnalysisTests(unittest.TestCase):
    def protocol(self):
        return dict(configuration=dict(baseline_modes=['mpc'],actor_seeds=[0],proposal_modes=['raw','cached_lp']),
                    chunk=dict(case='a',noise_seed=1),scenarios=['s'],starts=['d'],mismatch_specs=[dict(name='m')])

    def test_complete_not_partial_grid(self):
        variants=[(-1,'none','mpc'),(0,'learned','raw'),(0,'learned','cached_lp'),(-1,'nominal_mpc','raw'),(-1,'nominal_mpc','cached_lp')]
        f=pd.DataFrame([dict(zip(KEYS,('a',1,seed,source,'s','d','m',mode))) for seed,source,mode in variants])
        self.assertEqual(validate_grid(f,self.protocol()),5)
        with self.assertRaises(ValueError):validate_grid(f.iloc[:-1],self.protocol())
        with self.assertRaises(ValueError):validate_grid(pd.concat([f,f.iloc[:1]]),self.protocol())

    def trace(self):
        f=pd.DataFrame(dict(step=range(24),initial_admitted=1.,external_episode_covered=1.,uncertified_fallback=0.,
            mode='cached_lp',proposal_source='nominal_mpc',proposal_queried=1.,milp_calls=0,lp_calls=1,
            issued_battery_power_fraction=.5,issued_thermal_power_fraction=-.5,
            realized_battery_charge_mw=1.,realized_battery_discharge_mw=0.,
            realized_thermal_charge_mw_th=0.,realized_thermal_discharge_mw_th=1.5))
        s=dict(battery=dict(charge_power_mw=2.,discharge_power_mw=2.),
               thermal_storage=dict(charge_power_mw_th=3.,discharge_power_mw_th=3.))
        return f,s

    def test_proposal_mips_not_hidden_by_zero_correction_mips(self):
        f,s=self.trace();r=hourly_statistics(f,s)
        self.assertEqual(r['nominal_mpc_proposal_milp_calls_reconstructed'],24)
        self.assertEqual(r['max_checked_postinitial_correction_milp_calls'],0)
        self.assertEqual(r['battery_command_gap_hours'],0)

    def test_conditional_call_contract_and_executed_gap(self):
        f,s=self.trace();f.loc[1,'milp_calls']=1
        with self.assertRaises(ValueError):hourly_statistics(f,s)
        f.loc[1,'initial_admitted']=0;f.loc[1,'realized_battery_charge_mw']=.2
        r=hourly_statistics(f,s);self.assertEqual(r['battery_command_gap_hours'],1)
        self.assertAlmostEqual(r['battery_max_command_gap_mw'],.8)


if __name__=='__main__':unittest.main()

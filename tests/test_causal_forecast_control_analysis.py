import unittest
import pandas as pd
from scripts.analyze_causal_forecast_control import prepare, paired_contrasts, aggregates, NUMERIC


class ForecastControlAnalysisTests(unittest.TestCase):
    def frame(self):
        rows=[]
        for mode in ['raw_nominal_mpc','robust_mpc','cached_only','mip_correction','cached_lp_correction']:
            r=dict(case='a',start_utc='d',plant_condition='p',controller=mode,status='executed',hours='24',
                initial_admitted='False' if mode=='raw_nominal_mpc' else 'True',
                external_episode_covered='False',storage_parameters_covered='True')
            r.update({c:'0.0' for c in NUMERIC});r['full_settled_cost_eur']='100.';rows.append(r)
        return pd.DataFrame(rows)

    def test_paired_rule_and_nonapplicable_admission(self):
        f=prepare(self.frame());p=paired_contrasts(f)
        self.assertEqual(len(p),6);self.assertTrue(p.full_settled_cost_eur_difference.eq(0).all())
        a=aggregates(f);self.assertTrue(a.loc[a.controller.eq('raw_nominal_mpc'),'initial_admitted'].isna().all())

    def test_unknown_failure_and_nonfinite_cost_do_not_disappear(self):
        f=self.frame();f.loc[0,'status']='solver_failure'
        with self.assertRaises(ValueError):prepare(f)
        f=self.frame();f.loc[0,'full_settled_cost_eur']=''
        with self.assertRaises(ValueError):prepare(f)

    def test_unmatched_baseline_rejected(self):
        f=prepare(self.frame());f=f.loc[~f.controller.eq('robust_mpc')]
        with self.assertRaises(ValueError):paired_contrasts(f)


if __name__=='__main__':unittest.main()

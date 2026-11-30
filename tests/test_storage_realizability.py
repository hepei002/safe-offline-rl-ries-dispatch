import unittest
import numpy as np
from src.envs.integrated_energy_env import IntegratedEnergyEnv
from tests.test_integrated_energy_env import synthetic_frame,tiny_system_config,cost_config
from src.safety.storage_realizability import capacity_energy_vertices,realizable_power_interval


def parameters(**changes):
    p=dict(capacity_lower=8.,capacity_upper=10.,soc_min=.1,soc_max=.9,
        reported_energy=5.,relative_meter_error=.09,report_clip_lower=1.,report_clip_upper=9.,
        charge_efficiency_lower=.76,charge_efficiency_upper=.95,discharge_efficiency_lower=.76,
        retention=.998,charge_power_limit=4.,discharge_power_limit=4.)
    p.update(changes);return p


class StorageRealizabilityTests(unittest.TestCase):
    def test_exact_state_matches_analytic_limits(self):
        r=realizable_power_interval(**parameters(capacity_lower=10.,capacity_upper=10.,reported_energy=5.,relative_meter_error=0.))
        self.assertAlmostEqual(r.minimum_signed_power,-.76*(.998*5.-1.))
        self.assertAlmostEqual(r.maximum_signed_power,min(4.,(9.-.998*5.)/.95))

    def test_clipped_lower_meter_does_not_invent_inventory(self):
        p=parameters(reported_energy=1.)
        vertices=capacity_energy_vertices(**{k:p[k] for k in ['capacity_lower','capacity_upper','soc_min','soc_max',
            'reported_energy','relative_meter_error','report_clip_lower','report_clip_upper']})
        self.assertTrue(any(np.allclose(v,[8.,.8]) for v in vertices))
        r=realizable_power_interval(**p)
        self.assertGreater(r.minimum_signed_power,0.)
        self.assertFalse(r.contains(0.))
        self.assertAlmostEqual(r.project(-4.),r.minimum_signed_power)

    def test_vertices_bound_random_consistent_states_and_efficiencies(self):
        rng=np.random.default_rng(123)
        for reported in [1.,2.,5.,7.,9.]:
            p=parameters(reported_energy=reported)
            interval=realizable_power_interval(**p)
            vertices=interval.state_vertices
            for _ in range(100):
                weights=rng.dirichlet(np.ones(len(vertices)))
                capacity,energy=weights@vertices
                for power in [interval.minimum_signed_power,interval.maximum_signed_power,
                              rng.uniform(interval.minimum_signed_power,interval.maximum_signed_power)]:
                    for eta_c in [.76,.95]:
                        for eta_d in [.76,.95]:
                            next_e=.998*energy+eta_c*max(power,0.)-max(-power,0.)/eta_d
                            self.assertGreaterEqual(next_e,.1*capacity-1e-9)
                            self.assertLessEqual(next_e,.9*capacity+1e-9)

    def test_empty_maintenance_set_is_explicit(self):
        with self.assertRaises(ValueError):realizable_power_interval(**parameters(reported_energy=1.,charge_power_limit=0.))

    def test_certified_commands_replay_without_storage_decoder_clipping(self):
        rng=np.random.default_rng(321)
        for reported in [1.,5.,9.]:
            interval=realizable_power_interval(**parameters(reported_energy=reported))
            for _ in range(10):
                capacity,energy=rng.dirichlet(np.ones(len(interval.state_vertices)))@interval.state_vertices
                for power in [interval.minimum_signed_power,interval.maximum_signed_power]:
                    for name,capacity_key,charge_key,discharge_key,state_attr,slot in [
                        ('battery','energy_capacity_mwh','battery_charge_mw','battery_discharge_mw','battery_soc_mwh',2),
                        ('thermal_storage','energy_capacity_mwh_th','thermal_charge_mw_th','thermal_discharge_mw_th','thermal_soc_mwh_th',3)]:
                        system=tiny_system_config();s=system[name]
                        s[capacity_key]=capacity;s['soc_min']=.1;s['soc_max']=.9
                        s['charge_power_mw' if name=='battery' else 'charge_power_mw_th']=4.
                        s['discharge_power_mw' if name=='battery' else 'discharge_power_mw_th']=4.
                        s['charge_efficiency']=rng.uniform(.76,.95);s['discharge_efficiency']=rng.uniform(.76,.95)
                        s['hourly_self_discharge' if name=='battery' else 'hourly_heat_loss']=.002
                        env=IntegratedEnergyEnv(synthetic_frame(24),system,cost_config(),episode_hours=24);env.reset(seed=0)
                        setattr(env,state_attr,energy)
                        action=np.array([0.,0.,0.,0.],dtype=np.float32);action[slot]=power/4.
                        _,_,_,_,info=env.step(action);d=info['dispatch']
                        realized=d[charge_key]-d[discharge_key]
                        self.assertAlmostEqual(realized,power,places=6)
                        self.assertGreaterEqual(getattr(env,state_attr),.1*capacity-1e-6)
                        self.assertLessEqual(getattr(env,state_attr),.9*capacity+1e-6)

    def test_inconsistent_or_unbounded_measurement_rejected(self):
        with self.assertRaises(ValueError):realizable_power_interval(**parameters(reported_energy=.5))
        with self.assertRaises(ValueError):realizable_power_interval(**parameters(relative_meter_error=1.))
        with self.assertRaises(ValueError):realizable_power_interval(**parameters(reported_energy=float('nan')))


if __name__=='__main__':unittest.main()

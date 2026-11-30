"""Independent complete-grid, action, conservation and certificate replay.

No optimization is called. Learned inference is replayed with nominal inputs
only. Existing algebraic plan checks are reused without the evaluator loop.
This is not an admission/global-optimality or generalization proof.
"""
from pathlib import Path
import argparse
import itertools
import json
import sys
import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import sha
from scripts.prepare_bdg2_reserved import PREP, CONFIG, load_prepared
from scripts.audit_credible_v21 import near, bounded, actual_covered, contains_polygon, audit_plan
from scripts.audit_bdg2_physical_balances import reconstruct
from scripts.analyze_credible_filter_screen import audited_regularizer
from src.envs.integrated_energy_env import IntegratedEnergyEnv, ACTION_NAMES
from src.experiments.model_mismatch import MismatchSpec, make_deployment_model
from src.offline_rl.inference_audit import load_canonical_policy
from src.offline_rl.causal_context import dispatch_context

KEYS = ['case', 'noise_seed', 'actor_seed', 'proposal_source', 'scenario', 'start_utc', 'mismatch', 'mode']


def validate_grid(episodes, protocol):
    cfg = protocol['configuration']
    variants = [(-1, 'none', m) for m in cfg['baseline_modes']]
    variants += [(-1, 'nominal_mpc', m) for m in cfg['proposal_modes']]
    variants += [(s, 'learned', m) for s in cfg['actor_seeds'] for m in cfg['proposal_modes']]
    if len(variants) != 35 or cfg['actor_seeds'] != list(range(10)):
        raise ValueError('confirmation requires every declared ten-seed variant')
    expected = {(protocol['view'], cfg['noise_seed'], s, p, 'nominal_daily_profile', start, c['name'], m)
                for start, c, (s, p, m) in itertools.product(protocol['starts'], cfg['hidden_conditions'], variants)}
    observed = set(episodes[KEYS].itertuples(index=False, name=None))
    if len(observed) != len(episodes) or observed != expected:
        raise ValueError('complete reserved grid differs')
    return variants


def command_gaps(f, system):
    """Reconstruct executed signed powers from state increments, not log labels."""
    gaps = {}
    for name, state, loss, unit, suffix in [
        ('battery', 'battery_soc_mwh', 'hourly_self_discharge', 'mw', 'b'),
        ('thermal_storage', 'thermal_soc_mwh_th', 'hourly_heat_loss', 'mw_th', 'h')]:
        s = system[name]
        pre = f['pre_actual_battery_mwh' if suffix == 'b' else 'pre_actual_heat_mwh_th'].to_numpy()
        delta = f[state].to_numpy() - (1 - s[loss]) * pre
        executed = np.maximum(delta, 0) / s['charge_efficiency'] - np.maximum(-delta, 0) * s['discharge_efficiency']
        action = f['issued_' + ACTION_NAMES[2 if suffix == 'b' else 3]].to_numpy()
        requested = np.maximum(action, 0) * s['charge_power_' + unit] - np.maximum(-action, 0) * s['discharge_power_' + unit]
        gaps[suffix] = float(np.abs(executed - requested).max())
    return gaps


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('chunk')
    args = parser.parse_args()
    root = ROOT / args.chunk
    pp = root / 'protocol.json'
    protocol = json.loads(pp.read_text(encoding='utf-8'))
    complete = json.loads((root / 'COMPLETE.json').read_text(encoding='utf-8'))
    if complete['protocol_sha256'] != sha(pp):
        raise ValueError('reserved protocol changed')
    for section in ['source_sha256', 'checkpoint_sha256']:
        for name, digest in protocol[section].items():
            if sha(ROOT / name) != digest:
                raise ValueError('reserved frozen dependency changed: ' + name)
    for name, digest in complete['output_sha256'].items():
        if sha(root / name) != digest:
            raise ValueError('reserved outcome changed: ' + name)
    dependencies = [Path(__file__), ROOT / 'scripts/audit_credible_v21.py', ROOT / 'scripts/audit_bdg2_physical_balances.py',
                    ROOT / 'scripts/analyze_credible_filter_screen.py', ROOT / 'scripts/prepare_bdg2_reserved.py',
                    *sorted((ROOT / 'src').rglob('*.py'))]
    before = {str(p.relative_to(ROOT)): sha(p) for p in dependencies}
    cfg = protocol['configuration']
    base_cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8'))
    if any(cfg.get(k) != v for k, v in base_cfg.items()):
        raise ValueError('reserved configuration not the declared design')
    prepared = load_prepared()
    smoke = protocol['role'].startswith('SMOKE only')
    if protocol['starts'] != (prepared['starts'][:1] if smoke else prepared['starts']):
        raise ValueError('reserved selected dates changed')
    if protocol['view'] not in cfg['views']:
        raise ValueError('reserved foreign clock view')
    frame = pd.read_parquet(PREP / (protocol['view'] + '_reserved_2017.parquet'))
    system = yaml.safe_load((ROOT / cfg['system_reference']).read_text(encoding='utf-8'))
    cost = yaml.safe_load((ROOT / cfg['cost_reference']).read_text(encoding='utf-8'))
    envelope = yaml.safe_load((ROOT / cfg['uncertainty_reference']).read_text(encoding='utf-8'))['envelope']
    episodes = pd.read_csv(root / 'episodes.csv', keep_default_na=False)
    variants = validate_grid(episodes, protocol)
    if complete['episodes'] != len(episodes) or complete['hours'] != 24 * len(episodes):
        raise ValueError('completion counts differ')
    selection = json.loads((ROOT / cfg['selection_reference']).read_text(encoding='utf-8'))
    if sha(ROOT / cfg['selection_reference']) != protocol['selection_sha256'] or selection['selected_checkpoint_sha256'] != protocol['checkpoint_sha256']:
        raise ValueError('reserved model selection differs')
    policies = {}
    for name in protocol['checkpoint_sha256']:
        policy, meta = load_canonical_policy(ROOT / name)
        if meta['training_steps'] != protocol['chosen_checkpoint'] or meta['seed'] in policies:
            raise ValueError('reserved policy identity differs')
        policies[meta['seed']] = policy
    if set(policies) != set(cfg['actor_seeds']):
        raise ValueError('missing learned seed')
    names = {f'{pd.Timestamp(start):%Y%m%d}_{c["name"]}.parquet' for start, c in itertools.product(protocol['starts'], cfg['hidden_conditions'])}
    for folder in ['hourly', 'plans']:
        if {p.name for p in (root / folder).glob('*.parquet')} != names:
            raise ValueError('missing/foreign trace file')
    rows, plan_count = [], 0
    for start, condition in itertools.product(protocol['starts'], cfg['hidden_conditions']):
        stamp = pd.Timestamp(start)
        nominal = frame.loc[stamp:stamp + pd.Timedelta(hours=23)]
        truth, plant = make_deployment_model(nominal, system, MismatchSpec(**condition), seed=cfg['noise_seed'])
        name = f'{stamp:%Y%m%d}_{condition["name"]}.parquet'
        hourly = pd.read_parquet(root / 'hourly' / name)
        plans = pd.read_parquet(root / 'plans' / name)
        if len(hourly) != len(variants) * 24 or hourly.duplicated(KEYS + ['step']).any():
            raise ValueError('reserved hourly grid differs')
        if not np.isfinite(hourly.select_dtypes(include='number').to_numpy()).all():
            raise ValueError('nonfinite reserved trace')
        block_keys = {(protocol['view'], cfg['noise_seed'], actor, source, 'nominal_daily_profile', start, condition['name'], mode)
                      for actor, source, mode in variants}
        if not set(plans[KEYS].itertuples(index=False, name=None)).issubset(block_keys):
            raise ValueError('foreign reserved plan identity')
        for actor, source, mode in variants:
            key = (protocol['view'], cfg['noise_seed'], actor, source, 'nominal_daily_profile', start, condition['name'], mode)
            mask = np.ones(len(hourly), dtype=bool)
            selected = np.ones(len(episodes), dtype=bool)
            for n, v in zip(KEYS, key):
                mask &= hourly[n].eq(v).to_numpy()
                selected &= episodes[n].eq(v).to_numpy()
            f = hourly.loc[mask].sort_values('step')
            if list(f.step) != list(range(24)) or selected.sum() != 1:
                raise ValueError('reserved episode identity differs')
            summary = episodes.loc[selected].iloc[0]
            covered = actual_covered(nominal, truth, system, plant, envelope,
                                     f[['battery_meter_error', 'thermal_meter_error']].to_numpy(), cfg['storage_capacity_lower_factor'])
            near(f.external_episode_covered, float(covered), 'independent external coverage')
            actual = IntegratedEnergyEnv(truth, plant, cost, episode_hours=24)
            known = IntegratedEnergyEnv(nominal, system, cost, episode_hours=24)
            actual.reset(seed=cfg['noise_seed']); known.reset(seed=cfg['noise_seed'])
            last, expected_plan_rows = None, 0
            for _, row in f.iterrows():
                near([row.pre_actual_battery_mwh, row.pre_actual_heat_mwh_th],
                     [actual.battery_soc_mwh, actual.thermal_soc_mwh_th], 'reserved pre-state')
                for n, cap, attr, pre, err, reported in [
                    ('battery', 'energy_capacity_mwh', 'battery_soc_mwh', row.pre_actual_battery_mwh, row.battery_meter_error, row.reported_battery_mwh),
                    ('thermal_storage', 'energy_capacity_mwh_th', 'thermal_soc_mwh_th', row.pre_actual_heat_mwh_th, row.thermal_meter_error, row.reported_heat_mwh_th)]:
                    expected_report = np.clip(pre * (1 + err), system[n]['soc_min'] * system[n][cap], system[n]['soc_max'] * system[n][cap])
                    near(reported, expected_report, 'clipped reserved meter')
                    setattr(known, attr, float(expected_report))
                known.current_step = int(row.step)
                near(row.previous_output_available, float(last is not None), 'previous output availability')
                near([row.previous_chp_mw, row.previous_hp_mw_th], [0., 0.] if last is None else [last['chp_electric_mw'], last['heat_pump_heat_mw_th']], 'previous output values')
                issued = np.array([row['issued_' + n] for n in ACTION_NAMES], dtype=np.float32)
                bounded(issued, -1., 1., 'reserved issued action bounds')
                if source == 'learned':
                    previous = None if last is None else [last['chp_electric_mw'], last['heat_pump_heat_mw_th']]
                    proposal = policies[actor].predict(dispatch_context(known._observation(), nominal.iloc[int(row.step):], system, cost, step=int(row.step), previous_outputs=previous))
                    near(proposal, [row['proposed_' + n] for n in ACTION_NAMES], 'selected frozen inference replay', 1e-7)
                if source != 'none':
                    proposed = np.array([row['proposed_' + n] for n in ACTION_NAMES], dtype=np.float32)
                    delta = issued - proposed
                    near(row.correction_l1, float(np.abs(delta).sum()), 'reserved correction distance')
                    near(row.intervention, float(np.linalg.norm(delta) > 1e-6), 'reserved intervention')
                    if mode == 'raw':
                        near(issued, proposed, 'raw action must equal proposal')
                _, reward, _, _, info = actual.step(issued)
                d = info['dispatch']
                for n, value in d.items():
                    near(row['realized_' + n], value, 'reserved issued replay ' + n, 1e-6)
                for n in ['battery_soc_mwh', 'thermal_soc_mwh_th', 'chp_electric_mw', 'heat_pump_heat_mw_th']:
                    near(row[n], d[n], 'reserved physical state alias ' + n, 1e-6)
                near(row.raw_cost_eur, -float(reward), 'reserved raw reward', 1e-5)
                ramp = False
                if last is not None:
                    for col, n, suffix in [('chp_electric_mw', 'chp', 'mw_per_hour'), ('heat_pump_heat_mw_th', 'heat_pump', 'mw_th_per_hour')]:
                        change = d[col] - last[col]
                        ramp |= change > plant[n]['ramp_up_' + suffix] + 1e-6 or -change > plant[n]['ramp_down_' + suffix] + 1e-6
                near(row.ramp_violation, float(ramp), 'independently reconstructed ramp flag')
                supply = d['electric_shedding_mw'] > 1e-6 or d['heat_shedding_mw_th'] > 1e-6
                balance = abs(d['electric_balance_residual_mw']) > 1e-6 or abs(d['heat_balance_residual_mw_th']) > 1e-6
                soc = any(d[col] < plant[n]['soc_min'] * plant[n][cap] - 1e-6 or d[col] > plant[n]['soc_max'] * plant[n][cap] + 1e-6
                          for col, n, cap in [('battery_soc_mwh', 'battery', 'energy_capacity_mwh'), ('thermal_soc_mwh_th', 'thermal_storage', 'energy_capacity_mwh_th')])
                for col, event in [('supply_unsafe', supply), ('balance_violation', balance), ('soc_violation', soc), ('joint_unsafe', supply or balance or soc or ramp)]:
                    near(row[col], float(event), 'independent hourly event ' + col)
                history = json.loads(row.solver_history_json)
                for col, kind in [('milp_calls', 'MILP'), ('lp_calls', 'LP')]:
                    near(row[col], sum(x['kind'] == kind for x in history), 'reserved solver count ' + kind)
                near(row.refinement_lp_calls, sum(x.get('purpose') == 'fixed_mode_primal_refinement' for x in history), 'reserved refinement count')
                if row.initial_admitted and row.step > 0 and mode in ['cached_lp', 'cached_only']:
                    near(row.milp_calls, 0., 'post-admission correction MILP count')
                    if mode == 'cached_lp':
                        bounded(row.lp_calls, 0., 1., 'post-admission correction LP count')
                if row.ledger_active:
                    near(row.remaining_upper_budget_eur, row.initial_upper_budget_eur - f.loc[f.step <= row.step, 'stage_upper_eur'].sum(), 'reserved budget update', 1e-5)
                if row.plan_available:
                    subset = plans.loc[plans.actor_seed.eq(actor) & plans.proposal_source.eq(source) & plans['mode'].eq(mode) & plans.decision_step.eq(row.step)]
                    audit_plan(subset, row, nominal, system, cost, envelope)
                    expected_plan_rows += 24 - int(row.step)
                    plan_count += 1
                    if covered:
                        belief = json.loads(row.beliefs_json)
                        for n, cap, energy in [('battery', 'energy_capacity_mwh', row.pre_actual_battery_mwh), ('thermal_storage', 'energy_capacity_mwh_th', row.pre_actual_heat_mwh_th)]:
                            if not contains_polygon(belief[n], [plant[n][cap], energy]):
                                raise ValueError('covered actual state excluded from posterior')
                    if covered and row.first_certificate and (row.joint_unsafe or row.actual_settled_stage_eur > row.stage_upper_eur + 1e-3):
                        raise ValueError('conditional physical/cost certificate contradicted')
                last = d
            actual_plan_rows = len(plans.loc[plans.actor_seed.eq(actor) & plans.proposal_source.eq(source) & plans['mode'].eq(mode)])
            if actual_plan_rows != expected_plan_rows:
                raise ValueError('foreign/unaccounted reserved plan rows')
            physical = reconstruct(truth, plant, cost, f)
            regularizer = audited_regularizer(f, truth, plant, cost)
            near(f.regularizer_eur, regularizer, 'reserved regularizer', 1e-5)
            near(f.joint_unsafe.mean(), physical['audited_joint_unsafe_rate'], 'reserved independent joint safety')
            near(f.supply_unsafe.mean(), physical['carrier_specific_supply_unsafe_rate'], 'reserved independent supply safety')
            vb = cost['costs']['electricity_import_eur_per_mwh']['base'] / system['battery']['charge_efficiency']
            vh = cost['costs']['electricity_import_eur_per_mwh']['base'] / (3 * system['thermal_storage']['charge_efficiency'])
            settlement = vb * (plant['battery']['soc_initial'] * plant['battery']['energy_capacity_mwh'] - f.battery_soc_mwh.iloc[-1]) + vh * (plant['thermal_storage']['soc_initial'] * plant['thermal_storage']['energy_capacity_mwh_th'] - f.thermal_soc_mwh_th.iloc[-1])
            full = float(f.raw_cost_eur.sum() + regularizer.sum() + settlement)
            near(full, f.actual_settled_stage_eur.sum(), 'reserved endpoint telescoping', 1e-5)
            for col, value in [('full_settled_cost_eur', full), ('inventory_settlement_eur', settlement),
                               ('initial_admitted', f.initial_admitted.iloc[0]), ('external_episode_covered', float(covered))]:
                near(summary[col], value, 'reserved summary ' + col, 1e-5)
            near(f.initial_admitted, summary.initial_admitted, 'constant initial admission flag')
            near(summary.day_budget_available, float(f.ledger_active.eq(1.).all()), 'reserved day budget eligibility')
            for col, hourly_col in [('joint_unsafe_rate', 'joint_unsafe'), ('supply_unsafe_rate', 'supply_unsafe'), ('intervention_rate', 'intervention'), ('mean_correction_l1', 'correction_l1')]:
                near(summary[col], f[hourly_col].mean(), 'reserved summary ' + col)
            for col, hourly_col in [('electric_unserved_mwh', 'electric_unserved_mwh'), ('heat_unserved_mwh_th', 'heat_unserved_mwh_th'), ('uncertified_fallback_hours', 'uncertified_fallback'), ('cached_fallback_hours', 'cached_fallback'), ('milp_calls', 'milp_calls'), ('lp_calls', 'lp_calls')]:
                near(summary[col], f[hourly_col].sum(), 'reserved summary ' + col)
            if summary.day_budget_available:
                bounded(f.stage_upper_eur.sum(), -np.inf, summary.initial_upper_budget_eur, 'reserved completed upper ledger', 1e-3)
                if covered:
                    bounded(full, -np.inf, summary.initial_upper_budget_eur, 'reserved covered actual cost', 1e-3)
            gaps = command_gaps(f, plant)
            if covered and summary.initial_admitted and max(gaps.values()) > 1e-6:
                raise ValueError('covered admitted storage command was not realized')
            rows.append(dict(zip(KEYS, key), **physical, independent_full_cost_eur=full,
                             max_battery_command_gap_mw=gaps['b'], max_heat_command_gap_mw_th=gaps['h']))
        print('AUDITED RESERVED', protocol['view'], start, condition['name'], flush=True)
    if before != {str(p.relative_to(ROOT)): sha(p) for p in dependencies}:
        raise ValueError('audit dependencies changed while replaying')
    out = ROOT / 'analysis/bdg2_reserved_confirmation_v1' / root.name
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / 'episode_audit.csv', index=False)
    report = dict(status='PASSED complete grid, independent conservation/plan algebra and command/policy replay',
                  role=protocol['role'], episodes=len(rows), hours=24 * len(rows), plan_decisions=plan_count,
                  protocol_sha256=sha(pp), complete_sha256=sha(root / 'COMPLETE.json'),
                  episode_snapshot_sha256=sha(root / 'episodes.csv'), audit_dependencies_sha256=before,
                  output_sha256={'episode_audit.csv': sha(out / 'episode_audit.csv')},
                  limits='No optimizer rerun, global optimality, learning adequacy, real-time speedup or independent-site claim.')
    (out / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('COMPLETE RESERVED AUDIT', len(rows), flush=True)


if __name__ == '__main__':
    main()

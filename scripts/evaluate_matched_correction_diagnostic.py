"""Matched-state MIP/sector-LP correction diagnostic, not closed-loop outcomes."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
import pandas as pd
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import case_inputs, sha
from src.envs.integrated_energy_env import ACTION_NAMES
from src.safety.robust_backup import RobustEnvelope
from src.shift.protocols import load_shift_protocol, scenario_by_name, apply_shift_protocol
from src.optimization.credible_problem_v21 import build_credible_problem
from src.optimization.credible_planning_v2 import (
    add_distance, commands_from_solution, canonical_certificate,
    normalized_first, cached_sector_correction, PlanAuditFailure, PlanningFailure)


def matched_arguments(nominal, system, cost, envelope, row, cached, reserve):
    """Reconstruct permitted information only; truth fields are never read."""
    step = int(row['step'])
    remaining = 24-step
    if not bool(row['initial_admitted']) or not bool(row['ledger_active']):
        raise ValueError('source state has no active hard-admitted ledger')
    if len(nominal) != remaining or not nominal.index.equals(cached.index):
        raise ValueError('current forecast/cached suffix clocks differ')
    before = float(row['remaining_upper_budget_eur'])+float(row['stage_upper_eur'])
    budget = before-remaining*reserve
    vertices = {n: np.asarray(v, float) for n, v in json.loads(row['beliefs_json']).items()}
    proposal = np.asarray([row['proposed_'+n] for n in ACTION_NAMES], float)
    kwargs = dict(reported_battery_mwh=float(row['reported_battery_mwh']),
                  reported_heat_mwh_th=float(row['reported_heat_mwh_th']),
                  envelope=envelope, initial_state_vertices=vertices,
                  capacity_lower_factor=.8,
                  previous_chp_electric_mw=float(row['previous_chp_mw']),
                  previous_heat_pump_heat_mw_th=float(row['previous_hp_mw_th']))
    return kwargs, budget, proposal


def compare(nominal, system, cost, kwargs, budget, proposal, cached, cfg):
    # Independent assemblies: add_distance mutates its own model layout.
    full = build_credible_problem(nominal, system, cost, **kwargs)
    canonical_certificate(full, cached, budget=budget, hard=True)
    objective = add_distance(full, proposal)
    solved = full.assembly.solve(objective,
        [(full.objective, -np.inf, budget-full.constant, 'cost')],
        upper_overrides=full.hard, time_limit_s=cfg['milp_time_limit_s'])
    result = dict(mip_success=False, mip_status=str(solved.message),
                  mip_refinement=bool(solved.get('native_primal_rejection') is not None),
                  mip_gap=solved.get('mip_gap'), mip_dual_bound=solved.get('mip_dual_bound'),
                  mip_objective=solved.get('fun'), mip_history=json.dumps(full.assembly.history),
                  allowed_upper_budget_eur=budget)
    plans = [cached.assign(comparison_plan='source_cached')]
    if solved.success:
        try:
            frame, residuals = canonical_certificate(full, commands_from_solution(full, solved), budget=budget, hard=True)
            result.update(mip_success=True, mip_distance_l1=float(np.abs(normalized_first(frame, system)-proposal).sum()),
                          mip_residuals=json.dumps(residuals))
            plans.append(frame.assign(comparison_plan='full_mip'))
        except PlanAuditFailure as error:
            result['mip_status'] = str(error)
    sector = build_credible_problem(nominal, system, cost, **kwargs)
    try:
        selected = cached_sector_correction(sector, proposal, cached, budget,
                                             time_limit_s=cfg['lp_time_limit_s'])
        result.update(lp_success=True, lp_status=selected.status,
                      lp_cached_fallback=selected.solver_kind == 'cached',
                      lp_distance_l1=float(np.abs(normalized_first(selected.frame, system)-proposal).sum()),
                      lp_residuals=json.dumps(selected.residuals))
        plans.append(selected.frame.assign(comparison_plan='sector_or_cached'))
    except (PlanAuditFailure, PlanningFailure) as error:
        result.update(lp_success=False, lp_status=str(error))
    result['lp_history'] = json.dumps(sector.assembly.history)
    if result['mip_success'] and result['lp_success']:
        result['paired_distance_difference'] = result['lp_distance_l1']-result['mip_distance_l1']
    # A refined feasible candidate has no returned global mixed-integer bound.
    result['native_mip_gap_available'] = bool(result['mip_success'] and not result['mip_refinement']
                                              and result['mip_gap'] is not None)
    plans = [p.drop(columns=['plan_utc'], errors='ignore') for p in plans]
    return result, pd.concat(plans, keys=range(len(plans)), names=['plan_number','plan_utc']).reset_index()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--tag', default=None)
    args = parser.parse_args()
    cp = ROOT/'configs/matched_correction_diagnostic_v1.yaml'
    cfg = yaml.safe_load(cp.read_text(encoding='utf-8'))
    source = ROOT/cfg['source_chunk']
    pp, complete_path = source/'protocol.json', source/'COMPLETE.json'
    protocol = json.loads(pp.read_text(encoding='utf-8'))
    complete = json.loads(complete_path.read_text(encoding='utf-8'))
    audit = json.loads((ROOT/cfg['source_audit']).read_text(encoding='utf-8'))
    if not audit['status'].startswith('PASSED complete grid') or audit['episodes'] != complete['episodes']:
        raise ValueError('source grid lacks matching full audit')
    if sha(pp) != complete['protocol_sha256'] or sha(pp) != audit['protocol_sha256'] or sha(source/'episodes.csv') != audit['episode_snapshot_sha256']:
        raise ValueError('source identity differs')
    for name, digest in complete['output_sha256'].items():
        if sha(source/name) != digest:
            raise ValueError('source output differs: '+name)
    tag = args.tag or ('smoke' if args.smoke else 'full')
    if not tag.replace('_','').isalnum():
        raise ValueError('simple unique run tag required')
    out = ROOT/cfg['results_dir']/tag
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('preserve existing diagnostic; no implicit overwrite')
    frame, system, _, input_hashes = case_inputs(protocol['chunk']['case'])
    cost = yaml.safe_load((ROOT/'configs/behavior_policies.yaml').read_text(encoding='utf-8'))
    ec = ROOT/protocol['configuration']['uncertainty_reference']
    envelope = RobustEnvelope(**yaml.safe_load(ec.read_text(encoding='utf-8'))['envelope'])
    current = json.loads((ROOT/'results/jes_rebuild/credible_v21_expanded/robin_gmt_2016_noise00_smoke/protocol.json').read_text(encoding='utf-8'))
    sources = dict(current['source_sha256'])
    sources.update(input_hashes)
    for path in [Path(__file__), cp, ROOT/cfg['source_audit'], complete_path, pp, ROOT/'src/optimization/credible_planning_v2.py']:
        sources[str(path.relative_to(ROOT))] = sha(path)
    for name, digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError('source changed: '+name)
    declared = dict(configuration=cfg, source_sha256=sources, smoke=args.smoke,
                    source_episodes=complete['episodes'], expected_states=1 if args.smoke else 2160,
                    notice='Retrospective paired correction; no new rollout or speedup claim.')
    (out/'protocol.json').write_text(json.dumps(declared, indent=2), encoding='utf-8')
    shifts = load_shift_protocol()
    rows = []
    for trace_path in sorted((source/'hourly').glob('*.parquet')):
        hours = pd.read_parquet(trace_path)
        plans = pd.read_parquet(source/'plans'/trace_path.name)
        for (seed, mode), trace in hours.loc[hours.proposal_source.eq('learned')].groupby(['actor_seed','mode']):
            if seed not in cfg['actor_seeds'] or mode not in cfg['source_trajectory_modes']:
                continue
            for step in cfg['decision_steps']:
                row = trace.loc[trace.step.eq(step)].iloc[0]
                stamp = pd.Timestamp(row.start_utc)
                nominal, _ = apply_shift_protocol(frame.loc[stamp:stamp+pd.Timedelta(hours=23)], scenario_by_name(shifts,row.scenario))
                cached = plans.loc[plans.actor_seed.eq(seed)&plans.proposal_source.eq('learned')&plans['mode'].eq(mode)&plans.decision_step.eq(step-1)].copy()
                cached = cached.sort_values('planned_step').iloc[1:]
                cached.index = pd.to_datetime(cached.plan_utc, utc=True)
                identity = dict(case=row['case'], source_mode=mode, actor_seed=int(seed),
                                scenario=row.scenario, start_utc=row.start_utc, mismatch=row.mismatch, step=step)
                try:
                    kwargs, budget, proposal = matched_arguments(nominal.iloc[step:], system, cost, envelope, row, cached,
                                                                  cfg['numeric_reserve_eur_per_remaining_hour'])
                except ValueError as error:
                    rows.append(dict(identity, eligible=False, exclusion_reason=str(error)))
                else:
                    result, compared = compare(nominal.iloc[step:], system, cost, kwargs, budget, proposal, cached, cfg)
                    rows.append(dict(identity, eligible=True, **result))
                    compared.to_parquet(out/f'plans_{len(rows):05d}.parquet', index=False)
                pd.DataFrame(rows).to_csv(out/'states.csv', index=False)
                print('MATCHED',len(rows),'/',declared['expected_states'],identity,flush=True)
                if args.smoke:break
            if args.smoke:break
        if args.smoke:break
    if len(rows) != declared['expected_states']:
        raise ValueError('matched-state grid incomplete')
    for name, digest in sources.items():
        if sha(ROOT/name) != digest:
            raise ValueError('source changed during diagnostic: '+name)
    (out/'COMPLETE.json').write_text(json.dumps(dict(states=len(rows), protocol_sha256=sha(out/'protocol.json'),
        output_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix in ['.csv','.parquet']}), indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()

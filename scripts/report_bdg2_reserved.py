"""Render complete audited confirmation without dropping failed/non-admitted rows."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import sha


def summary_rows(frame):
    rows = []
    for key, part in frame.groupby(['case', 'mismatch', 'proposal_source', 'mode']):
        case, condition, source, mode = key
        dates = part.start_utc.nunique()
        expected = dates * (10 if source == 'learned' else 1)
        if dates != 12 or len(part) != expected or (source == 'learned' and sorted(part.actor_seed.unique()) != list(range(10))):
            raise ValueError('full twelve-date, ten-seed confirmation group required')
        rows.append(dict(case=case, mismatch=condition, proposal_source=source, mode=mode,
            episodes=len(part), mean_full_cost_eur=float(part.full_settled_cost_eur.mean()),
            joint_event_percent=100 * float(part.joint_unsafe_rate.mean()),
            supply_event_percent=100 * float(part.supply_unsafe_rate.mean()),
            mean_electric_unserved_mwh=float(part.electric_unserved_mwh.mean()),
            mean_heat_unserved_mwh_th=float(part.heat_unserved_mwh_th.mean()),
            initial_admitted=None if mode == 'raw' else int(part.initial_admitted.sum()),
            battery_max_gap_mw=float(part.max_battery_command_gap_mw.max()),
            heat_max_gap_mw_th=float(part.max_heat_command_gap_mw_th.max()),
            external_coverage_percent=100 * float(part.external_episode_covered.mean()),
            uncertified_fallback_hours=int(part.uncertified_fallback_hours.sum())))
    return pd.DataFrame(rows)


def main():
    root = ROOT / 'analysis/bdg2_reserved_confirmation_v1/full_analysis'
    mp = root / 'manifest.json'
    m = json.loads(mp.read_text(encoding='utf-8'))
    if m['episodes'] != 1680 or m['hours'] != 40320:
        raise ValueError('complete reserved-year confirmation required')
    for name, digest in m['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('complete confirmation analysis dependency changed: ' + name)
    for name, digest in m['output_sha256'].items():
        if sha(root / name) != digest:
            raise ValueError('complete confirmation analysis output changed: ' + name)
    f = pd.read_csv(root / 'episodes_with_independent_checks.csv')
    aggregate = summary_rows(f)
    numeric = [c for c in aggregate if c not in ['case', 'mismatch', 'proposal_source', 'mode', 'initial_admitted']]
    if len(aggregate) != 32 or not np.isfinite(aggregate[numeric].to_numpy(float)).all():
        raise ValueError('complete finite two-view confirmation summary required')
    indexed = aggregate.set_index(['case', 'mismatch', 'proposal_source', 'mode'])
    controllers = [('none', 'mpc', 'Economic MPC'), ('none', 'cached_only', 'Cached plan'),
        ('nominal_mpc', 'raw', 'Nominal / raw'), ('nominal_mpc', 'mip', 'Nominal / MIP'),
        ('nominal_mpc', 'cached_lp', 'Nominal / LP'), ('learned', 'raw', 'TD3+BC / raw'),
        ('learned', 'mip', 'TD3+BC / MIP'), ('learned', 'cached_lp', 'TD3+BC / LP')]
    lines = [r'\begin{table}[htbp]', r'\centering\small', r'\setlength{\tabcolsep}{4pt}',
        r'\caption{Complete frozen-model Robin 2017 confirmation, GMT view. Costs are mean full objectives in EUR/episode over all $n$ rollouts; TD3+BC rows aggregate ten frozen seeds on twelve dates. Joint-event rates retain non-admission. B/H is maximum requested--executed battery/thermal power gap in MW/MWth; zero is at the stated numerical tolerance. Dashes indicate no raw-policy admission test. The civil view is a sensitivity of the same cluster and is retained in the source summaries. Nominal exogenous profiles are supplied perfect information, not operational forecasts.}',
        r'\label{tab:reservedconfirmation}', r'\medskip', r'\begin{tabular}{lrrrrr}', r'\toprule',
        r'Control & $n$ & Mean cost & Joint events, \% & Admitted & Max gap B/H \\', r'\midrule']
    for condition, label in [('matched', 'Nominal stores'), ('storage_only_85', 'Capacity and both efficiencies multiplied by 0.85')]:
        lines.append(r'\multicolumn{6}{l}{' + label + r'} \\')
        for source, mode, title in controllers:
            r = indexed.loc[('fixed_standard_GMT', condition, source, mode)]
            admission = '--' if mode == 'raw' else f'{int(r.initial_admitted)}/{int(r.episodes)}'
            b = '0' if r.battery_max_gap_mw <= 1e-6 else f'{r.battery_max_gap_mw:.3f}'
            h = '0' if r.heat_max_gap_mw_th <= 1e-6 else f'{r.heat_max_gap_mw_th:.3f}'
            lines.append(f'{title} & {int(r.episodes)} & {r.mean_full_cost_eur:.0f} & {r.joint_event_percent:.3f} & {admission} & {b} / {h} ' + r'\\')
        lines.append(r'\addlinespace')
    lines += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
    table = ROOT / 'manuscript/jes_rebuild/tables/table_reserved_confirmation.tex'
    table.parent.mkdir(parents=True, exist_ok=True)
    table.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    out = root / 'manuscript_report'
    out.mkdir(exist_ok=True)
    aggregate.to_csv(out / 'table_values.csv', index=False)
    report = dict(episodes=1680, hours=40320, table_groups=len(aggregate),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__), mp]},
        output_sha256={'table_values.csv': sha(out / 'table_values.csv'), str(table.relative_to(ROOT)): sha(table)},
        limits='All conditions retained; learned rows have ten-seed averages, deterministic controls one rollout/date. Clock views not independent sites; no chronological transfer, field safety, actual MPC regret or runtime speedup claim.')
    (out / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(aggregate.round(5).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()

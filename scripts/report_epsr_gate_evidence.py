"""Generate conservative, seed-paired gate diagnostics from frozen v3 runs."""
from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.analyze_epsr_runtime_results import paired_bootstrap

BASE = ROOT / 'results/epsr_rebuild/runtime_assurance'
FIG = ROOT / 'submit - EPSR/manuscript/figures'
TABLE = ROOT / 'submit - EPSR/manuscript/tables'
SCENARIOS = ['in_distribution', 'load_up_20', 'renewable_down_20',
             'cold_wave', 'equipment_degradation', 'compound_stress']
LABELS = ['In-dist.', 'Load +20%', 'Renew. −20%', 'Cold wave', 'Equipment', 'Compound']
MODES = ['raw', 'full_backup', 'shortfall_only', 'fixed_alpha',
         'random_matched_budget', 'behavior_fallback', 'simplex_switch', 'support_aware']
NAMES = ['Raw', 'Full backup', 'Shortfall only', 'Fixed blend',
         'Permuted support', 'Behavior fallback', 'Simplex-style', 'Support-aware']


def main():
    e = pd.read_parquet(BASE / 'episode_metrics.parquet')
    s = pd.read_parquet(BASE / 'step_metrics.parquet')
    rng = np.random.default_rng(20261126)
    rows = []
    for alg in ['td3_bc', 'cql']:
        a = e[e.algorithm == alg]
        pivot = a.pivot(index=['seed', 'scenario', 'start_utc'], columns='mode',
                        values='episode_cost_eur')
        for comp in [m for m in MODES if m != 'support_aware']:
            d = (pivot.support_aware - pivot[comp]).groupby('seed').mean()
            mean, lo, hi, prob = paired_bootstrap(d.to_numpy(), samples=5000, rng=rng)
            rows.append(dict(algorithm=alg, comparator=comp, seed_pairs=len(d),
                             cost_difference_eur=mean, ci95_low=lo, ci95_high=hi,
                             probability_below_zero=prob))
    effects = pd.DataFrame(rows)
    effects.to_csv(BASE / 'overall_seed_paired_effects.csv', index=False)
    # This is an allocation-matched diagnostic, not an online deployable control:
    # its scores are obtained by permutation of a paired support-aware trajectory.
    match = []
    manifest = json.loads((BASE/'manifest.json').read_text(encoding='utf-8'))
    thresholds = manifest['shard_manifests'][0]['risk_thresholds']
    keys = ['algorithm', 'seed', 'scenario', 'start_utc']
    for k, g in s[s['mode'].isin(['support_aware', 'random_matched_budget'])].groupby(keys):
        counts = g.groupby('mode')['risk_weight'].agg(
            positive=lambda x: int((x > 0).sum()), total='sum')
        support = g[g['mode']=='support_aware'].sort_values('hour')
        scores = support.risk_score.to_numpy()
        scheduled = np.clip((scores-thresholds['low']) /
                            (thresholds['high']-thresholds['low']), 0, 1)
        seed = int(k[1])*1_000_003 + sum(ord(c) for c in k[2]+k[3])
        permuted = np.random.default_rng(seed).permutation(scores)
        permuted_weights = np.clip((permuted-thresholds['low']) /
                                   (thresholds['high']-thresholds['low']), 0, 1)
        match.append(dict(zip(keys, k), planned_positive_difference=int(
            (scheduled>0).sum()-(permuted_weights>0).sum()),
            planned_total_weight_difference=float(scheduled.sum()-permuted_weights.sum()),
            realized_positive_count_difference=int(
            counts.loc['support_aware', 'positive'] - counts.loc['random_matched_budget', 'positive']),
            realized_total_weight_difference=float(counts.loc['support_aware', 'total'] -
                                          counts.loc['random_matched_budget', 'total'])))
    pd.DataFrame(match).to_csv(BASE / 'matched_allocation_audit.csv', index=False)

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.4), layout='constrained')
    colors = ['#B7BDC3', '#1F6F8B', '#9B8B7C', '#6B93AA', '#A7B8B2',
              '#AFA3B7', '#D9822B', '#2A9D8F']
    for col, alg in enumerate(['td3_bc', 'cql']):
        a = e[e.algorithm == alg]
        cost = a.pivot_table(index='mode', columns='scenario', values='episode_cost_eur')
        excess = 100 * (cost.div(cost.loc['full_backup']) - 1)
        values = excess.reindex(MODES)[SCENARIOS].to_numpy()
        im = axs[0, col].imshow(values, cmap='YlOrBr', aspect='auto', vmin=0, vmax=100)
        axs[0, col].set_xticks(range(6), LABELS, rotation=35, ha='right', fontsize=7)
        axs[0, col].set_yticks(range(8), NAMES, fontsize=7)
        axs[0, col].tick_params(length=0)
        for i in range(8):
            for j in range(6):
                v = values[i, j]
                axs[0, col].text(j, i, f'{v:.1f}', ha='center', va='center', fontsize=6.5,
                                     color='white' if v > 65 else '#26353F')
        axs[0, col].set_title(f'{chr(97+col)}  {alg.upper().replace("_", "+")}-style cost excess (%)', loc='left', fontsize=9)
        agg = a.groupby('mode').agg(cost=('episode_cost_eur', 'mean'),
                                    intervention=('intervention_rate', 'mean'))
        for idx, mode in enumerate(MODES[1:]):
            ax = axs[1, col]
            ax.scatter(100 * agg.loc[mode, 'intervention'], agg.loc[mode, 'cost']/1000,
                       color=colors[idx+1], marker=['s','^','v','P','X','D','o'][idx],
                       s=38, label=NAMES[idx+1], zorder=3)
        axs[1, col].set(xlabel='Intervened hours (%)', ylabel='Mean cost (kEUR/episode)')
        axs[1, col].set_title(f'{chr(99+col)}  Safety-controlled trade-off', loc='left', fontsize=9)
        axs[1, col].grid(alpha=.18)
    axs[1, 1].legend(loc='upper left', bbox_to_anchor=(1.02,1), frameon=False, fontsize=7)
    for ext in ['pdf', 'svg', 'png']:
        fig.savefig(FIG/f'fig04_gate_evidence.{ext}', dpi=400, bbox_inches='tight')
    plt.close(fig)
    risk = pd.read_csv(BASE / 'risk_discrimination.csv')
    dec = pd.read_csv(BASE / 'risk_decile_calibration.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), layout='constrained')
    for ax, alg, label in zip(axes, ['td3_bc','cql'], ['a','b']):
        d = dec[dec.algorithm == alg]
        r = risk[risk.algorithm == alg].iloc[0]
        ax.plot(d.risk_decile+1, 100*d.unsafe_rate, '-o', color='#1F6F8B', ms=3,
                label='Observed shortfall rate')
        ax.axhline(100*r.unsafe_rate, ls='--', color='#D9822B', label='Overall prevalence')
        ax.set(xlabel='Support-distance decile', ylabel='Unsafe raw steps (%)',
               xticks=[1, 3, 5, 7, 10])
        ax.set_title(f'{label}  {alg.upper().replace("_", "+")}-style | AUROC {r.auroc:.3f}', loc='left', fontsize=9)
        ax.grid(alpha=.18)
    axes[1].legend(frameon=False, fontsize=7)
    for ext in ['pdf','svg','png']:
        fig.savefig(FIG/f'fig05_support_diagnostic.{ext}', dpi=400, bbox_inches='tight')
    plt.close(fig)
    tex = ['\\begin{table}[t]', '\\centering',
           '\\caption{Overall runtime-assurance results averaged across six shifts and twelve fixed monthly starts. Unsafe-step rates use a $10^{-6}$ per-step tolerance. Cost includes emergency-shortfall penalties.}',
           '\\label{tab:runtime_overall}', '\\small', '\\begin{tabular}{llrrr}',
           '\\toprule', 'Policy & Controller & Cost (EUR) & Unsafe (\\%) & Intervention (\\%) \\\\', '\\midrule']
    for alg in ['td3_bc','cql']:
        for mode, name in zip(MODES,NAMES):
            g=e[(e.algorithm==alg)&(e['mode']==mode)]
            tex.append(f'{alg.upper().replace("_", "+")} & {name} & {g.episode_cost_eur.mean():,.0f} & {100*g.unsafe_step_rate.mean():.2f} & {100*g.intervention_rate.mean():.1f} \\\\')
        tex.append('\\midrule')
    tex[-1]='\\bottomrule'
    tex += ['\\end{tabular}', '\\end{table}']
    TABLE.mkdir(parents=True, exist_ok=True)
    (TABLE/'table_runtime_overall.tex').write_text('\n'.join(tex)+'\n', encoding='utf-8')
    print(effects.to_string(index=False))
    print('Unsafe-step rates:', e.groupby('mode').unsafe_step_rate.mean().to_dict())
    print('Matched allocation audit:', pd.DataFrame(match).select_dtypes('number').abs().max().to_dict())


if __name__ == '__main__':
    main()

"""Native single-axis visualization of the frozen ten-seed selection inputs."""
from pathlib import Path
import json
import sys
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.credible_case_io import sha
from scripts.select_td3bc_checkpoint import rank_checkpoints


def seed_matrix(frame, seeds, checkpoints, starts):
    # Reuse the complete-grid ranking validation, not a subset selected for
    # visually favorable late-training trajectories.
    rank_checkpoints(frame, seeds, checkpoints, starts)
    f = frame.groupby(['seed', 'training_steps']).joint_unsafe_rate.mean().unstack('training_steps')
    return f.reindex(index=seeds, columns=checkpoints) * 100.


def main():
    selected_path = ROOT / 'analysis/reference_causal_context_v1/td3bc_selection_v1/selection.json'
    p = json.loads(selected_path.read_text(encoding='utf-8'))
    cfg = p['configuration']
    if p['seeds'] != list(range(10)) or p['reserved_outcomes_read'] != 0:
        raise ValueError('exact ten-seed development selection required')
    for section in ['source_sha256', 'checked_checkpoint_sha256']:
        for name, digest in p[section].items():
            if sha(ROOT / name) != digest:
                raise ValueError('changed frozen selection dependency: ' + name)
    directory = ROOT / cfg['training_directory']
    pp = directory / 'protocol.json'
    protocol = json.loads(pp.read_text(encoding='utf-8'))
    rows = [pd.read_csv(directory / f'development_seed{s:02d}.csv') for s in p['seeds']]
    f = pd.concat(rows, ignore_index=True)
    steps = cfg['required_checkpoints']
    ranked = rank_checkpoints(f, p['seeds'], steps, protocol['development_starts'])
    if int(ranked.training_steps.iloc[0]) != p['chosen_checkpoint']:
        raise ValueError('selection no longer agrees with complete development outcomes')
    matrix = seed_matrix(f, p['seeds'], steps, protocol['development_starts'])
    mpl.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 10.5, 'axes.labelsize': 10.5, 'xtick.labelsize': 10.5,
        'ytick.labelsize': 10.5, 'legend.fontsize': 10.5, 'axes.linewidth': .7,
        'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor='white')
    fig.subplots_adjust(left=.13, right=.98, bottom=.22, top=.86)
    positions = np.arange(1, len(steps) + 1)
    offsets = np.linspace(-.13, .13, len(matrix))
    for (_, row), offset in zip(matrix.iterrows(), offsets):
        ax.plot(positions + offset, row.to_numpy(), color='#a6b0b8', lw=.7, alpha=.55, zorder=1)
        ax.scatter(positions + offset, row.to_numpy(), color='#406f92', s=17, alpha=.9, zorder=4)
    boxes = ax.boxplot([matrix[step].to_numpy() for step in steps], positions=positions,
        widths=.54, whis=(0, 100), patch_artist=True, showfliers=False,
        medianprops={'color': '#243744', 'linewidth': 1.3},
        whiskerprops={'color': '#788791', 'linewidth': .85},
        capprops={'color': '#788791', 'linewidth': .85})
    for step, box in zip(steps, boxes['boxes']):
        color = '#bd7437' if step == p['chosen_checkpoint'] else '#406f92'
        box.set(facecolor=color, edgecolor=color, alpha=.17)
    ax.scatter(positions, matrix.mean(axis=0), marker='D', s=25, color='#243744', zorder=5)
    ax.set_xticks(positions, [f'{step:,}' + ('\nselected' if step == p['chosen_checkpoint'] else '') for step in steps])
    for tick, step in zip(ax.get_xticklabels(), steps):
        if step == p['chosen_checkpoint']:
            tick.set_color('#a5602c')
    peak = max(float(matrix.to_numpy().max()), 1.)
    ax.set(xlabel='Training updates', ylabel='Raw joint-event hours (%)',
           xlim=(.55, len(steps) + .45), ylim=(-.035 * peak, 1.16 * peak))
    ax.grid(axis='y', color='#d7dce1', linewidth=.55, alpha=.65)
    ax.set_axisbelow(True)
    handles = [Line2D([], [], color='#406f92', marker='o', linestyle='none', markersize=4, label='Seed mean (36 dates)'),
               Line2D([], [], color='#243744', marker='D', linestyle='none', markersize=4, label='Ten-seed mean')]
    ax.legend(handles=handles, loc='lower left', bbox_to_anchor=(0., 1.03), ncol=2, borderaxespad=0., handletextpad=.5, columnspacing=1.5)
    out = ROOT / 'analysis/reference_causal_context_v1/td3bc_selection_figure_v1'
    out.mkdir(parents=True, exist_ok=True)
    data = out / 'seed_checkpoint_percent.csv'
    matrix.reset_index().to_csv(data, index=False)
    target = ROOT / 'manuscript/jes_rebuild/figures/Figure_4_td3bc_checkpoints'
    target.parent.mkdir(parents=True, exist_ok=True)
    exports = []
    for ext in ['pdf', 'svg', 'png']:
        path = target.with_suffix('.' + ext)
        fig.savefig(path, dpi=300, facecolor='white')
        exports.append(path)
    plt.close(fig)
    inputs = [Path(__file__), selected_path, pp, ROOT / 'docs/jes_learning_figure_contract.md',
              *[directory / f'development_seed{s:02d}.csv' for s in p['seeds']]]
    report = dict(role='Complete frozen development selection inputs only, not final four-family physical replay or held-out performance',
        seeds=10, checkpoints=4, validation_dates=36, seed_mean_points=40,
        selected_global_checkpoint=p['chosen_checkpoint'], source_font_pt=10.5, width_inch=6.4,
        source_sha256={str(path.relative_to(ROOT)): sha(path) for path in inputs},
        output_sha256={str(path.relative_to(ROOT)): sha(path) for path in [data, *exports]},
        statistics='Seed means; median/IQR boxes; min/max whiskers; diamond arithmetic means. Horizontal offsets deterministic, no vertical jitter, CIs, tests or omitted seeds.',
        limits='Fixed within-2018 development calendar, selection optimism possible. Choice is not convergence/adequacy; no reserved or CQL outcomes read. PDF vector artwork formal; PNG preview only.')
    (out / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('EXPORTED ten-seed checkpoint figure', matrix.shape, flush=True)


if __name__ == '__main__':
    main()

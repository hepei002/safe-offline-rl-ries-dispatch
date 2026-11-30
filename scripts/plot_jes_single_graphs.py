"""Guide-specific single-axis exports from already audited, complete studies.

This does not rerun any controller or replace the original audit manifests.
"""
from pathlib import Path
import hashlib
import json
import platform
import sys

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.experiments.storage_admission_analysis import paired_cost_contrasts


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_sources(manifest):
    for name, digest in manifest['source_sha256'].items():
        if sha(ROOT / name) != digest:
            raise ValueError('Changed audited source: ' + name)


def boolean(series):
    mapped = series.astype(str).str.lower().map({'true': True, 'false': False})
    if mapped.isna().any():
        raise ValueError('Invalid boolean source column')
    return mapped.astype(bool)


def matched_reference(frame):
    f = frame.copy()
    for col in ['eligible', 'mip_success', 'lp_success', 'lp_cached_fallback',
                'native_mip_gap_available', 'mip_refinement']:
        f[col] = boolean(f[col])
    for col in ['mip_gap', 'mip_distance_l1', 'lp_distance_l1']:
        f[col] = pd.to_numeric(f[col], errors='coerce')
    f = f.loc[f.eligible & f.mip_success & f.lp_success & f.native_mip_gap_available
              & ~f.mip_refinement & f.mip_gap.le(1e-8)]
    if not np.isfinite(f[['mip_distance_l1', 'lp_distance_l1']].to_numpy(float)).all():
        raise ValueError('Nonfinite accepted correction distance')
    return f


def main():
    figures = ROOT / 'manuscript/jes_rebuild/figures'
    out = ROOT / 'analysis/jes_single_graphs_20261127'
    out.mkdir(parents=True, exist_ok=True)
    inputs = [Path(__file__), ROOT / 'docs/jes_single_graph_figure_contract_20261127.md']
    exports = []
    mpl.rcParams.update({
        'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'font.size': 10.5, 'axes.labelsize': 10.5, 'axes.titlesize': 10.5,
        'xtick.labelsize': 10.5, 'ytick.labelsize': 10.5, 'legend.fontsize': 10.5,
        'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7,
        'svg.fonttype': 'none', 'pdf.fonttype': 42, 'ps.fonttype': 42,
        'legend.frameon': False, 'savefig.facecolor': 'white',
    })

    def save(fig, name):
        for ext in ['pdf', 'svg', 'png']:
            path = figures / (name + '.' + ext)
            fig.savefig(path, dpi=300, facecolor='white')
            exports.append(path)
        plt.close(fig)

    # Analytic sweep: retain original command-replay and vertex audit.
    sweep_root = ROOT / 'analysis/storage_realizability_v1'
    a = json.loads((sweep_root / 'audit.json').read_text())
    for name in ['report_sweep.csv', 'command_witnesses.csv', 'geometry_vertices.csv']:
        path = sweep_root / name
        key = str(path.relative_to(ROOT))
        if sha(path) != a['output_sha256'][key]:
            raise ValueError('Analytic data changed: ' + name)
        inputs.append(path)
    inputs.append(sweep_root / 'audit.json')
    frame = pd.read_csv(sweep_root / 'report_sweep.csv')
    if len(frame) != 322 or frame.groupby('store').size().tolist() != [161, 161]:
        raise ValueError('Incomplete analytic sweep')
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    fig.subplots_adjust(left=.13, right=.98, bottom=.19, top=.79)
    handles = []
    for name, label, color in [('battery', 'Battery', '#406f92'),
                               ('thermal_storage', 'Thermal store', '#c57842')]:
        f = frame.loc[frame.store.eq(name)].sort_values('report_fraction')
        x = f.report_fraction.to_numpy()
        lo = f.joint_min_power.to_numpy() / f.nominal_capacity.to_numpy()
        hi = f.joint_max_power.to_numpy() / f.nominal_capacity.to_numpy()
        if not np.isfinite(np.c_[lo, hi]).all() or (lo > hi + 1e-10).any():
            raise ValueError('Invalid common interval; do not fill an empty set')
        ax.fill_between(x, lo, hi, color=color, alpha=.12, linewidth=0)
        for low, high, style in [('joint_min_power', 'joint_max_power', '-'),
                                 ('nominal_min_power', 'nominal_max_power', '--')]:
            ax.plot(x, f[low] / f.nominal_capacity, color=color, ls=style, lw=1.35)
            ax.plot(x, f[high] / f.nominal_capacity, color=color, ls=style, lw=1.35)
        handles.append(Line2D([], [], color=color, lw=1.6, label=label))
    handles += [Line2D([], [], color='#525b65', lw=1.3, label='Common limits'),
                Line2D([], [], color='#525b65', lw=1.3, ls='--', label='Nominal-point limits')]
    ax.axhline(0, color='#b7bec4', lw=.65, zorder=0)
    ax.set(xlim=(.1, .9), xlabel='Reported energy / nominal capacity',
           ylabel='Signed power / nominal capacity (1/h)')
    ax.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, 1.04),
              ncol=2, columnspacing=1.4, handlelength=2.1)
    ax.grid(alpha=.15, lw=.55)
    save(fig, 'Figure_1_storage_intervals')

    matched = ROOT / 'analysis/matched_correction_diagnostic_v1/full'
    mpath = matched / 'analysis/manifest.json'
    verify_sources(json.loads(mpath.read_text()))
    inputs += [mpath, matched / 'states.csv', matched / 'audit/audit.json']
    f = pd.read_csv(matched / 'states.csv', keep_default_na=False)
    f = matched_reference(f)
    if len(f) != 2125:
        raise ValueError('Reference set differs from complete matched audit')
    fig, ax = plt.subplots(figsize=(6.4, 4.3))
    fig.subplots_adjust(left=.14, right=.98, bottom=.17, top=.86)
    for fallback, label, marker, color in [(False, 'LP solution', 'o', '#247e8b'),
                                           (True, 'Cached return', 'x', '#bd7437')]:
        part = f.loc[f.lp_cached_fallback.eq(fallback)]
        ax.scatter(part.mip_distance_l1, part.lp_distance_l1, s=12, marker=marker,
                   color=color, linewidths=.65, alpha=.55, label=label, rasterized=False)
    maximum = f[['mip_distance_l1', 'lp_distance_l1']].to_numpy(float).max() * 1.04
    ax.plot([0, maximum], [0, maximum], color='#929aa1', ls='--', lw=.9)
    ax.set(xlim=(-.04, maximum), ylim=(-.04, maximum),
           xlabel='Full-MIP normalized correction distance',
           ylabel='LP / cached normalized correction distance')
    ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.01), ncol=2)
    ax.grid(alpha=.15, lw=.55)
    save(fig, 'Figure_2_matched_correction')

    sensitivity = ROOT / 'analysis/storage_admission_sensitivity_v1'
    spath = sensitivity / 'analysis/manifest.json'
    verify_sources(json.loads(spath.read_text()))
    inputs.append(spath)
    parts = []
    for case in ['germany_2018', 'robin_gmt_2016']:
        path = sensitivity / case / 'problems.csv'
        p = pd.read_csv(path, keep_default_na=False)
        for col in ['plan_available', 'hard_admitted', 'solver_failure', 'restoration_infeasible_reported']:
            p[col] = boolean(p[col])
        if len(p) != 384 or not p.hard_admitted.all() or p.solver_failure.any():
            raise ValueError('Sensitivity population changed; do not silently filter failures')
        inputs.append(path)
        parts.append(p)
    paired = paired_cost_contrasts(pd.concat(parts, ignore_index=True))
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    fig.subplots_adjust(left=.13, right=.98, bottom=.2, top=.95)
    values, colors = [], []
    for case, color in [('germany_2018', '#406f92'), ('robin_gmt_2016', '#c57842')]:
        for bound in [.09, .18]:
            v = paired.loc[paired.case.eq(case) & paired.meter_bound.eq(bound),
                           'meter_change_percent'].to_numpy()
            if len(v) != 128 or not np.isfinite(v).all():
                raise ValueError('Incomplete paired sensitivity population')
            values.append(v)
            colors.append(color)
    b = ax.boxplot(values, positions=[1, 2, 3.3, 4.3], widths=.48, whis=(0, 100),
                   patch_artist=True, medianprops={'color': '#243744', 'linewidth': 1.5})
    for box, color in zip(b['boxes'], colors):
        box.set(facecolor=color, edgecolor=color, alpha=.55)
    ax.set_xticks([1, 2, 3.3, 4.3], ['Germany\n9%', 'Germany\n18%', 'Robin GMT\n9%', 'Robin GMT\n18%'])
    ax.set(ylim=(0, 1), ylabel='Reference-cost increase (%)',
           xlabel='Case and assumed relative meter-error bound')
    ax.grid(axis='y', alpha=.15, lw=.55)
    save(fig, 'Figure_A1_meter_sensitivity')
    report = dict(
        role='Guide-specific presentation of unchanged audited data; not new experiments',
        software=dict(python=platform.python_version(), matplotlib=mpl.__version__, pandas=pd.__version__),
        source_sha256={str(p.relative_to(ROOT)): sha(p) for p in inputs},
        output_sha256={str(p.relative_to(ROOT)): sha(p) for p in exports},
        analytic_reports=322, native_reference_pairs=2125, sensitivity_problems=768,
        ordinary_source_font_pt=10.5, source_width_inch=6.4,
        limits='All sensitivity cases admitted; small conservative objective effects only. Correlated constructed conditions are not independent deployment samples. Vector PDF is the submission artwork; PNG is preview only.',
    )
    (out / 'manifest.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()

"""Plot saved readiness simulations; never fit data or recreate window samples.

    python sample_fit/plot_readiness.py RESULTS.jsonl --outdir NEW_DIRECTORY
    python sample_fit/plot_readiness.py LINEAR.jsonl QUADRATIC.jsonl --outdir NEW_DIRECTORY

Reads each complete JSONL snapshot and its .design.json sidecar. Representative
NPZ files are taken from saved example_path entries, preferring the background
scene. Figures have separate Markdown captions and an input/output manifest.
Native GaiaMock orbit rendering needs the compiled Kepler solver, but performs
no optimization. Sensitivity panels describe fixed conditional scenes.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

os.environ.setdefault('OMP_NUM_THREADS', '1')
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '1'

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
PRESET = Path('sample_fit/validation.mplstyle')

STATUS = {
    'right_period': dict(marker='o', color='k', fill=True, label='Period within 5%'),
    'wrong_period': dict(marker='^', color='#c56b20', fill=False, label='Wrong period'),
    'null_clean': dict(marker='D', color='#26735a', fill=True, label='Null: no orbit detected'),
    'null_false': dict(marker='*', color='#b52c2c', fill=True, label='Null: orbit detected'),
    'numerical_failure': dict(marker='x', color='#b52c2c', fill=False, label='Numerical failure'),
    'error': dict(marker='+', color='#9d3c83', fill=False, label='Execution error'),
    'unsupported': dict(marker='s', color='0.45', fill=False, label='Unsupported'),
    'unattempted': dict(marker='o', color='0.72', fill=False, label='Not attempted'),
}


def style():
    if PRESET.is_file():
        plt.style.use(PRESET)
    plt.rcParams.update({'figure.facecolor': 'white', 'axes.facecolor': 'white',
                         'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'mathtext.fontset': 'cm', 'text.usetex': False,
                         'axes.labelsize': 16, 'xtick.labelsize': 13, 'ytick.labelsize': 13,
                         'legend.fontsize': 11, 'legend.frameon': False,
                         'xtick.direction': 'in', 'ytick.direction': 'in',
                         'xtick.top': True, 'ytick.right': True,
                         'xtick.minor.visible': True, 'ytick.minor.visible': True,
                         'axes.grid': False, 'pdf.fonttype': 42, 'savefig.dpi': 250})


def slug(text):
    return re.sub(r'[^a-zA-Z0-9_.-]+', '_', text).strip('_')


def load_run(path):
    path = Path(path).expanduser().resolve()
    raw = path.read_bytes()
    complete = raw if raw.endswith(b'\n') else raw.rsplit(b'\n', 1)[0] + b'\n'
    if b'\n' not in raw and not raw.endswith(b'\n'):
        complete = b''
    rows = [json.loads(line) for line in complete.splitlines() if line.strip()]
    manifest_path = Path(str(path) + '.design.json')
    manifest = json.loads(manifest_path.read_text())
    seen = set()
    planned = {(case['realization_id'], fitter) for case in manifest['design'] for fitter in manifest['fitters']}
    for row in rows:
        key = (row['realization_id'], row['fitter'])
        if key in seen or key not in planned:
            raise ValueError(f'Duplicate or unplanned row in {path}: {key}')
        if row['fingerprint'] != manifest['fingerprint']:
            raise ValueError(f'Result/sidecar fingerprint mismatch in {path}')
        seen.add(key)
    return dict(path=path, rows=rows, manifest=manifest,
                sha256=hashlib.sha256(complete).hexdigest(), partial_last_line=complete != raw)


def groups(runs):
    result = []
    fitter_counts = Counter(fitter for run in runs for fitter in run['manifest']['fitters'])
    for run in runs:
        for fitter in run['manifest']['fitters']:
            label = fitter if fitter_counts[fitter] == 1 else f"{run['path'].stem}_{fitter}"
            result.append(dict(run=run, fitter=fitter, label=label,
                               rows={r['realization_id']: r for r in run['rows'] if r['fitter'] == fitter},
                               design=run['manifest']['design']))
    return result


def outcome(row):
    if row is None:
        return 'unattempted'
    if row['status'] != 'success':
        return row['status'] if row['status'] in STATUS else 'error'
    if row.get('truth', {}).get('a0') == 0:
        return 'null_false' if row.get('detected_orbit') else 'null_clean'
    return 'right_period' if row.get('correct_period') else 'wrong_period'


def status_handle(key):
    s = STATUS[key]
    return Line2D([], [], ls='', marker=s['marker'], color=s['color'], markersize=6,
                  markerfacecolor=s['color'] if s['fill'] else 'none', label=s['label'])


def draw_status(ax, x, y, key, **kwargs):
    s = STATUS[key]
    args = dict(marker=s['marker'], color=s['color'], markersize=6, ls='',
                markerfacecolor=s['color'] if s['fill'] else 'none', markeredgewidth=1.1)
    args.update(kwargs)
    ax.plot(x, y, **args)


def save_figure(fig, folder, name, caption, overwrite=False):
    paths = [folder / f'{name}.{ext}' for ext in ('png', 'pdf', 'md')]
    if not overwrite and any(p.exists() for p in paths):
        raise FileExistsError(f'Existing figure/caption: {name}. Use a new output directory or --overwrite.')
    fig.savefig(paths[0], dpi=250, bbox_inches='tight', facecolor='white')
    fig.savefig(paths[1], bbox_inches='tight', facecolor='white')
    paths[2].write_text(caption.rstrip() + '\n')
    plt.close(fig)
    return [str(path.resolve()) for path in paths]


def representative(example, row, folder, overwrite=False):
    """Render exactly the stored window and epoch points with native GaiaMock."""
    from gaiamock3plus import gaiamock as gm
    with np.load(example, allow_pickle=False) as saved:
        z = {key: saved[key].copy() for key in saved.files}
    truth = json.loads(str(z['truth_json']))
    parameters = dict(zip(z['parameter_names'].tolist(), z['parameters']))
    if z['window_counts'].ndim != 1:
        raise ValueError('Representative 2D windows need a dedicated 2D panel; no AC averaging is performed silently.')
    if 'outer_reflex_corrected' in z:
        positions = z['outer_reflex_corrected']
    elif 'inner_orbit_positions' in z:
        positions = z['inner_orbit_positions']
    elif parameters.get('outer_mu', 0) != 0:
        raise ValueError('Quadratic example lacks explicitly reflex-corrected inner-orbit positions.')
    else:
        positions = z['deblended']
    required = ('ra', 'dec', 'plx', 'pmra', 'pmdec', 'P', 'ecc', 'phi_p', 'A', 'B', 'F', 'G')
    if any(key not in parameters for key in required):
        raise ValueError('Saved parameter names do not match the native GaiaMock orbit interface.')
    c_funcs = gm.read_in_C_functions()
    fig = plt.figure(figsize=(12.0, 5.3), layout='constrained')
    grid = fig.add_gridspec(2, 2, width_ratios=(1.2, 1), height_ratios=(3, 1))
    ax_window = fig.add_subplot(grid[0, 0])
    ax_residual = fig.add_subplot(grid[1, 0], sharex=ax_window)
    ax_orbit = fig.add_subplot(grid[:, 1])
    x = z['window_x'] - np.mean(z['window_x'])
    counts, sigma, model = z['window_counts'], z['window_sigma'], z['window_model']
    ax_window.errorbar(x, counts, sigma, fmt='o', ms=4, lw=0.8, color='k', label='Mock samples')
    ax_window.step(x, model, where='mid', lw=1.5, color='#2865a3', label='Joint model')
    ax_window.set_ylabel('Counts per sample')
    ax_window.legend(loc='best')
    ax_window.tick_params(labelbottom=False)
    ax_residual.errorbar(x, (counts - model) / sigma, np.ones_like(sigma), fmt='o', color='k', ms=4, lw=0.8)
    ax_residual.axhline(0, color='0.6', lw=0.8)
    ax_residual.set(xlabel='AL offset from window centre [mas]', ylabel=r'Residual / $\sigma$')
    gm.plot_2d_orbit_and_residuals(z['t'], z['psi'], z['plx_factor'], positions, z['centroid_error'],
                                 parameters['P'], parameters['ecc'], parameters['phi_p'] * parameters['P'] / (2 * np.pi),
                                 parameters['ra'], parameters['dec'], parameters['plx'], parameters['pmra'], parameters['pmdec'],
                                 parameters['A'], parameters['B'], parameters['F'], parameters['G'], 'dr4', c_funcs, ax=ax_orbit)
    time = np.linspace(float(np.min(z['t'])), float(np.min(z['t'])) + truth['P'] / 365.25, 600)
    true_xy = gm.photocenter_orbit_2d_from_thiele_innes(time, truth['plx'], truth['P'], truth['eccentricity'],
                                                     truth['phi_p'] * truth['P'] / (2 * np.pi),
                                                     truth['A'], truth['B'], truth['F'], truth['G'], c_funcs)
    ax_orbit.plot(*true_xy, color='#bd2b2b', ls='--', lw=1.4)
    ax_orbit.set_aspect('equal', adjustable='datalim')
    ax_orbit.set_xlabel(r'$\Delta\alpha\cos\delta$ [mas]', fontsize=16)
    ax_orbit.set_ylabel(r'$\Delta\delta$ [mas]', fontsize=16)
    ax_orbit.legend(handles=[Line2D([], [], color='b', lw=1.4, label='Fitted inner orbit'),
                             Line2D([], [], color='#bd2b2b', ls='--', lw=1.4, label='Injected inner orbit')], loc='best')
    caption = (
        f"SIMULATION. Representative {row['config']['scenario']} realization `{row['realization_id']}` with `{row['fitter']}`. "
        f"The left panels show the saved first CCD window and its normalized residuals. The same {len(z['t'])} stored transits enter the right panel. "
        "GaiaMock's native orbit renderer places each point on the fitted sky orbit and displaces it along its scan by its residual. "
        "The plotted positions come from deblending these same simulated windows. Fitted outer reflex curvature is removed before rendering the inner orbit. "
        "Their displayed errors are the conditional per-transit centroid errors. Shared calibration covariance and alternative orbit modes are not represented by these individual error bars. "
        "The grey square marks fitted periastron. No component profiles were saved, so none are reconstructed here. "
        f"Input: `{Path(example).resolve()}`. Numerical fit status: `{row['status']}`. "
        f"Outer-motion assumption: `{row.get('bound_model_assumption', 'unspecified')}`. "
        "The image profile is independently trained on simulated isolated-star windows; this is not a fit to an observed tertiary."
    )
    name = 'representative_' + slug(row['realization_id'] + '_' + row['fitter'])
    return save_figure(fig, folder, name, caption, overwrite)


def sensitivity(group, folder, overwrite=False):
    labels = dict(rho='Neighbor separation [mas]', f='Neighbor / binary flux', a0=r'Injected $a_0$ [mas]', period='Inner period [d]')
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 8.2), layout='constrained')
    states = set()
    n_planned = 0
    n_recorded = 0
    for ax, (parameter, label) in zip(axes.flat, labels.items()):
        cases = [case for case in group['design'] if case['scenario'].startswith(f'sensitivity_{parameter}_')]
        n_planned += len(cases)
        for case in cases:
            row = group['rows'].get(case['realization_id'])
            state = outcome(row)
            states.add(state)
            n_recorded += row is not None
            # A small deterministic horizontal dodge separates the two geometries.
            x = float(case[parameter]) * (1 + (-0.012 if case['geometry'] == 0 else 0.012))
            y = None if row is None else row.get('estimates', {}).get('a0')
            sigma = None if row is None else row.get('uncertainty', {}).get('a0')
            if y is not None and row.get('truth', {}).get('a0') is not None and np.isfinite(y):
                bias = y - row['truth']['a0']
                if sigma is not None and np.isfinite(sigma) and sigma > 0:
                    ax.errorbar(x, bias, sigma, fmt='none', ecolor=STATUS[state]['color'], elinewidth=0.8, capsize=2)
                draw_status(ax, x, bias, state)
            else:
                draw_status(ax, x, 0.055, state, transform=ax.get_xaxis_transform(), clip_on=False)
        ax.axhline(0, color='0.6', lw=0.8)
        ax.set_xlabel(label)
        ax.set_ylabel(r'Fitted $a_0$ $-$ injected $a_0$ [mas]')
        if cases:
            values = sorted({float(case[parameter]) for case in cases})
            if max(values) / min(values) > 3:
                ax.set_xscale('log')
            ax.set_xlim(min(values) / 1.25, max(values) * 1.25)
            ax.set_xticks(values)
            ax.set_xticklabels([f'{value:g}' for value in values])
        ax.margins(y=0.3)
    handles = [status_handle(key) for key in STATUS if key in states]
    if handles:
        axes.flat[0].legend(handles=handles, loc='best', fontsize=10)
    caption = (
        f"SIMULATION. One-factor sensitivity scenes for `{group['label']}`. "
        f"These four panels contain {n_planned} planned realizations and {n_recorded} recorded attempts in this snapshot. "
        "Each setting uses two fixed GaiaMock scan geometries and one seed. One quantity changes at a time in a synthetic linear light-contamination scene. "
        "Filled circles have recovered periods within 5% of the injected value. Open triangles retain wrong periods. Other symbols preserve numerical failures, unsupported cases, errors and pending attempts. "
        "Symbols without a fitted amplitude lie in a status strip near the lower edge; their vertical coordinates carry no amplitude information. "
        "The horizontal dodge separates the two scan geometries and is not parameter uncertainty. "
        "Vertical errors use the saved amplitude uncertainty. Independent calibration uncertainty is included where the saved local propagation was available. "
        "Statistical-only cases remain identified in the source rows. Errors are conditional on one fitted mode and the assumed calibration family. "
        "These are conditional sensitivity checks. They do not measure completeness. The LSF-ghost and 2D-window slices appear in the complete outcome matrix. "
        f"Input snapshot: `{group['run']['path']}`; SHA-256 `{group['run']['sha256']}`."
    )
    return save_figure(fig, folder, 'sensitivity_' + slug(group['label']), caption, overwrite)


def case_label(case):
    name = case['scenario']
    labels = {'bound_ms': 'Bound MS, 60 au', 'bound_cool_wd': 'Cool WD, 60 au',
              'bound_hot_wd': 'Hot WD, 60 au', 'background': 'Background star',
              'bound_curved': 'Bound MS, 10 au', 'fully_blended': 'Blended, 30 mas',
              'no_neighbor': 'No neighbor', 'no_orbit': 'No inner orbit'}
    if name in labels:
        return labels[name]
    for key, quantity in [('rho', 'Separation'), ('f', 'Flux ratio'), ('a0', 'Orbit size'), ('period', 'Period')]:
        if name.startswith(f'sensitivity_{key}_'):
            unit = ' mas' if key in ('rho', 'a0') else (' d' if key == 'period' else '')
            return f'{quantity} {case[key]:g}{unit}'
    if case.get('lsf_stress'):
        return 'LSF ghost, 3%'
    if case.get('window') == '2d':
        return '2D windows, G=12'
    return name


def outcomes(group, folder, overwrite=False):
    names = list(dict.fromkeys(case['scenario'] for case in group['design']))
    seeds = {geometry: sorted({case['seed'] for case in group['design'] if case['geometry'] == geometry and case['block'] == 'core'})
             for geometry in (0, 1)}
    # Sensitivity scenes each have one distinct seed; assign that realization to repeat 1.
    fig, ax = plt.subplots(figsize=(10.5, max(5.0, 0.36 * len(names) + 1.3)), layout='constrained')
    present = set()
    count = Counter()
    for case in group['design']:
        repeat = seeds[case['geometry']].index(case['seed']) if case['seed'] in seeds[case['geometry']] else 0
        x = 3 * case['geometry'] + repeat
        y = names.index(case['scenario'])
        state = outcome(group['rows'].get(case['realization_id']))
        draw_status(ax, x, y, state, markersize=7)
        present.add(state)
        count[state] += 1
    ax.set_xticks(range(6), ['A / 1', 'A / 2', 'A / 3', 'B / 1', 'B / 2', 'B / 3'])
    first = {case['scenario']: case for case in group['design']}
    ax.set_yticks(range(len(names)), [case_label(first[name]) for name in names])
    ax.tick_params(axis='y', labelsize=12)
    ax.set(xlim=(-0.6, 5.6), ylim=(len(names) - 0.4, -0.6), xlabel='Scan geometry / realization')
    ax.axvline(2.5, color='0.85', lw=0.8)
    ax.minorticks_off()
    ax.legend(handles=[status_handle(key) for key in STATUS if key in present], loc='upper left', bbox_to_anchor=(1.01, 1), fontsize=10)
    caption = (
        f"SIMULATION. Complete planned outcome ledger for `{group['label']}`. "
        f"There are {len(group['design'])} planned realizations, of which {len(group['rows'])} have recorded attempts. "
        "Scan geometry A is at (RA, Dec)=(150°,20°). Geometry B is at (210°,−35°). "
        "Core cases use three seeds per geometry. Sensitivity cases use one seed per geometry; their other cells are intentionally blank. "
        "Every planned realization has one symbol. A numerical success with a period within 5% is a recovery diagnostic. It does not establish physical model adequacy or detection significance. "
        "The 10-au bound case retains the short-arc model-mismatch flag. The 60-au quadratic approximation remains unvalidated. "
        "Null-orbit classifications use the saved ΔBIC>10 diagnostic; its calibration is limited to the stated experiments. "
        f"Counts: {json.dumps(dict(count), sort_keys=True)}. "
        f"Input snapshot: `{group['run']['path']}`; SHA-256 `{group['run']['sha256']}`."
    )
    return save_figure(fig, folder, 'outcomes_' + slug(group['label']), caption, overwrite)


def comparison(all_groups, folder, overwrite=False):
    linear = [g for g in all_groups if g['fitter'] == 'calibrated']
    quadratic = [g for g in all_groups if g['fitter'] == 'calibrated_quadratic']
    if len(linear) != 1 or len(quadratic) != 1:
        return []
    left, right = linear[0], quadratic[0]
    common = sorted(set(left['rows']) & set(right['rows']))
    fig, ax = plt.subplots(figsize=(6.2, 5.7), layout='constrained')
    plotted = []
    excluded = Counter()
    paired_sources = left['run']['manifest']['source_hashes'] == right['run']['manifest']['source_hashes']
    paired_runtime = left['run']['manifest']['settings'].get('runtime') == right['run']['manifest']['settings'].get('runtime')
    for identity in common:
        lrow, rrow = left['rows'][identity], right['rows'][identity]
        if lrow.get('truth') != rrow.get('truth') or lrow.get('scan_sha256') != rrow.get('scan_sha256'):
            excluded['different_truth_or_scan'] += 1
            continue
        x, y = lrow.get('z', {}).get('a0'), rrow.get('z', {}).get('a0')
        if x is None or y is None:
            excluded['no_available_amplitude_z'] += 1
            continue
        state = 'right_period' if lrow.get('correct_period') and rrow.get('correct_period') else 'wrong_period'
        draw_status(ax, x, y, state)
        plotted.append((x, y))
    if not plotted:
        plt.close(fig)
        return []
    extent = max(3.5, 1.1 * np.max(np.abs(plotted)))
    ax.plot([-extent, extent], [-extent, extent], color='0.6', lw=0.8)
    ax.axhline(0, color='0.85', lw=0.7)
    ax.axvline(0, color='0.85', lw=0.7)
    if extent > 20:
        ax.set_xscale('symlog', linthresh=3)
        ax.set_yscale('symlog', linthresh=3)
    ax.set(xlim=(-extent, extent), ylim=(-extent, extent), xlabel=r'Linear model: $a_0$ z-score', ylabel=r'Quadratic model: $a_0$ z-score')
    ax.set_aspect('equal')
    ax.legend(handles=[status_handle('right_period'), status_handle('wrong_period')], loc='best', fontsize=10)
    caption = (
        f"SIMULATION. Paired linear/quadratic amplitude comparison for {len(plotted)} matched realizations. "
        "Each z-score uses the saved uncertainty, preferring the local total with independent calibration covariance where available. "
        "Open triangles retain any pair with a wrong period. Identity is shown in grey. "
        "All fit failures and pending attempts remain in the separate outcome matrices. "
        f"Excluded matched records: {dict(excluded)}. Source hashes identical: {paired_sources}. Runtime settings identical: {paired_runtime}. "
        "Identical source hashes, runtime settings, realization identities and scans permit a deterministic same-window comparison. "
        "When source hashes differ, identical pixel data have not been verified. "
        "The independently perturbed outer mass-fraction prior enters the quadratic bound fit. This comparison remains conditional on that assumed measurement and the outer-arc approximation. "
        f"Inputs: `{left['run']['path']}` and `{right['run']['path']}`."
    )
    return save_figure(fig, folder, 'linear_quadratic_comparison', caption, overwrite)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', nargs='+')
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--max-examples', type=int, default=2)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    style()
    runs = [load_run(path) for path in args.results]
    grouped = groups(runs)
    folder = Path(args.outdir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    output = []
    examples = [(row, Path(row['example_path'])) for run in runs for row in run['rows'] if row.get('example_path')]
    examples.sort(key=lambda item: (item[0]['config']['scenario'] != 'background', item[0]['realization_id']))
    for row, example in examples[:args.max_examples]:
        output += representative(example, row, folder, args.overwrite)
    for group in grouped:
        if any(case['block'] == 'sensitivity' for case in group['design']):
            output += sensitivity(group, folder, args.overwrite)
        output += outcomes(group, folder, args.overwrite)
    output += comparison(grouped, folder, args.overwrite)
    provenance = dict(created_utc=datetime.now(timezone.utc).isoformat(), simulation_only=True,
                      plotting_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                      style='DejaVu Serif / Computer Modern mathtext approximation; native GaiaMock orbit renderer',
                      inputs=[dict(path=str(run['path']), snapshot_sha256=run['sha256'],
                                   recorded_attempts=len(run['rows']), planned_attempts=run['manifest']['planned_attempts'],
                                   skipped_incomplete_last_line=run['partial_last_line']) for run in runs], outputs=output)
    manifest_path = folder / 'readiness_plot_manifest.json'
    if manifest_path.exists() and not args.overwrite:
        raise FileExistsError(manifest_path)
    manifest_path.write_text(json.dumps(provenance, indent=2) + '\n')
    print(json.dumps(provenance, indent=2))


if __name__ == '__main__':
    main()

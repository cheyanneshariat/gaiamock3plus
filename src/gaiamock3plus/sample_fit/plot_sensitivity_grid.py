"""Plot scalar conditional sensitivity-grid results, with every planned cell.

    python sample_fit/plot_sensitivity_grid.py RESULTS.jsonl --outdir NEW_DIRECTORY

Reads JSONL and its design sidecar only. No window data, fitting, calibration
or native solver is loaded. Produces precision maps, a detection-score/period
illustration, and counts out of two for the magnitude/amplitude grid. Each
PNG/PDF has a separate Markdown caption and a snapshot manifest.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gaiamock3plus.sample_fit import plot_readiness as plotting

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

SCOPE = (
    'SIMULATION. These are conditional illustrations with a known neighbor. '
    'The independent imaging prior has 5 mas position uncertainty and log10-flux uncertainty 0.2/ln(10), approximately 20% in flux. '
    'Each cell has one noise realization at each of two fixed GaiaMock scan geometries. '
    'The three grid groups use different seeded phase, orientation, retained-transit and noise draws. '
    'Overlapping physical settings in different figures can therefore have different outcomes. '
    'The inner period is 400 d and eccentricity is 0.3. The contaminant follows prescribed linear relative motion. '
    'True profiles are the digitized EDR3 WC1 LSF. Target fits use the independently trained calibration and allow differential parallax. '
    'These plots estimate neither population completeness nor blind tertiary-detection sensitivity. '
    'Local total errors include independent calibration covariance when available. They condition on one fitted mode and the calibration family. '
)


def finite(value):
    return value is not None and np.isfinite(value)


def recovered(row):
    return bool(row is not None and row.get('status') == 'success' and row.get('correct_period')
                and finite(row.get('delta_bic')) and row['delta_bic'] > 10)


def total_sigma(row, parameter):
    if row is None or row.get('status') != 'success':
        return None
    value = row.get('sigma_a0_total') if parameter == 'a0' else row.get('calibration_uncertainty', {}).get('sigma_flux_ratio_total')
    return float(value) if finite(value) and value > 0 else None


def input_suffix(run):
    return f"Input snapshot: `{run['path']}`; SHA-256 `{run['sha256']}`. Recorded/planned attempts: {len(run['rows'])}/{run['manifest']['planned_attempts']}."


def axes_grid(ax, xvalues, yvalues, xlabel, ylabel):
    ax.set_xticks(range(len(xvalues)), [f'{value:g}' for value in xvalues])
    ax.set_yticks(range(len(yvalues)), [f'{value:g}' for value in yvalues])
    ax.set(xlabel=xlabel, ylabel=ylabel, xlim=(-0.5, len(xvalues) - 0.5), ylim=(-0.5, len(yvalues) - 0.5))
    ax.minorticks_off()
    for x in np.arange(0.5, len(xvalues), 1):
        ax.axvline(x, color='white', lw=0.6)
    for y in np.arange(0.5, len(yvalues), 1):
        ax.axhline(y, color='white', lw=0.6)


def precision_maps(run, rows, folder, overwrite):
    cases = [case for case in run['manifest']['design'] if case['grid_group'] == 'separation_flux']
    rho = sorted({case['rho'] for case in cases})
    flux = sorted({case['f'] for case in cases})
    values = {key: np.full((len(flux), len(rho)), np.nan) for key in ('a0', 'f')}
    cells = []
    for j, f in enumerate(flux):
        for i, separation in enumerate(rho):
            planned = [case for case in cases if case['rho'] == separation and case['f'] == f]
            attempted = [rows[case['realization_id']] for case in planned if case['realization_id'] in rows]
            cell = dict(rho_mas=separation, flux_ratio=f, planned=len(planned), attempted=len(attempted),
                        numerical_success=sum(row['status'] == 'success' for row in attempted),
                        period_within_5percent=sum(row['status'] == 'success' and row.get('correct_period', False) for row in attempted),
                        statuses=dict(Counter(row['status'] for row in attempted)), sigma_totals={})
            for key in values:
                ratios = []
                reasons = []
                for case in planned:
                    row = rows.get(case['realization_id'])
                    sigma = total_sigma(row, key)
                    truth = None if row is None else row.get('truth', {}).get(key)
                    if sigma is not None and finite(truth) and truth > 0:
                        ratios.append(100 * sigma / truth)
                    else:
                        reasons.append('not_attempted' if row is None else row.get('calibration_uncertainty', {}).get('status', row['status']))
                median = float(np.median(ratios)) if ratios else None
                values[key][j, i] = median if median is not None else np.nan
                cell['sigma_totals'][key] = dict(median_percent=median, available=len(ratios), unavailable_reasons=reasons)
            cells.append(cell)
    fig, axes = plt.subplots(1, 2, figsize=(12.1, 4.9), layout='constrained')
    labels = dict(a0=r'Median $\sigma(a_0)/a_{0,\rm injected}$ [%]', f=r'Median $\sigma(f)/f_{\rm injected}$ [%]')
    for ax, key in zip(axes, ('a0', 'f')):
        matrix = values[key]
        available = matrix[np.isfinite(matrix) & (matrix > 0)]
        if len(available):
            lo, hi = float(available.min()), float(available.max())
            if hi <= lo:
                lo, hi = lo / 1.1, hi * 1.1
            norm = LogNorm(lo, hi) if hi / lo >= 5 else Normalize(lo, hi)
        else:
            norm = Normalize(0, 1)
        cmap = plt.get_cmap('cividis').copy()
        cmap.set_bad('0.91')
        image = ax.imshow(np.ma.masked_invalid(matrix), origin='lower', aspect='auto', interpolation='nearest', cmap=cmap, norm=norm)
        for cell in cells:
            i, j = rho.index(cell['rho_mas']), flux.index(cell['flux_ratio'])
            detail = cell['sigma_totals'][key]
            value = detail['median_percent']
            if value is None:
                text, color = '×', '0.35'
            else:
                text = f'{value:.2g}' + ('†' if detail['available'] < 2 else '')
                color = 'white' if norm(value) < 0.50 else 'black'
            if cell['period_within_5percent'] < cell['attempted']:
                text += f"\nP {cell['period_within_5percent']}/2"
            ax.text(i, j, text, ha='center', va='center', fontsize=13, color=color)
        axes_grid(ax, rho, flux, 'Neighbor separation [mas]', r'Neighbor / binary flux $f$')
        fig.colorbar(image, ax=ax, label=labels[key], fraction=0.045, pad=0.03)
    caption = SCOPE + (
        'Precision maps at G=15 and injected a0=1.5 mas. Each cell gives the median fractional total uncertainty across the two histories, in percent. '
        'Only finite positive total errors enter that median. A grey cell marked × has no available total error; it remains displayed. '
        'A dagger marks a median from one available history. Missing or unavailable histories are counted explicitly in the accompanying scalar cell table. '
        'If a recorded cell contains a wrong period or numerical failure, its period-recovery count P k/2 is also shown. '
        'These local uncertainty estimates are separate from tests of their coverage. ' + input_suffix(run))
    paths = plotting.save_figure(fig, folder, 'precision_maps', caption, overwrite)
    return paths, cells


def amplitude_scores(run, rows, folder, overwrite):
    cases = [case for case in run['manifest']['design'] if case['grid_group'] == 'amplitude']
    amplitudes = sorted({case['a0'] for case in cases})
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.8), layout='constrained')
    unavailable = Counter()
    scores = []
    period_ratios = []
    for case in cases:
        row = rows.get(case['realization_id'])
        x = case['a0']
        marker = 'o' if case['geometry'] == 0 else 'D'
        color = 'k' if case['geometry'] == 0 else '#2865a3'
        fill = color if recovered(row) else 'none'
        score = None if row is None else row.get('delta_bic')
        if finite(score):
            axes[0].plot(x, score, marker=marker, ls='', color=color, mfc=fill, ms=6, mew=1.1)
            scores.append(score)
        else:
            axes[0].plot(x, 0.045, marker='x', ls='', color='0.5', ms=6, transform=axes[0].get_xaxis_transform())
            unavailable['score_not_available'] += 1
        period = None if row is None else row.get('estimates', {}).get('P')
        if x > 0 and finite(period):
            axes[1].plot(x, period / row['truth']['P'], marker=marker, ls='', color=color, mfc=fill, ms=6, mew=1.1)
            period_ratios.append(period / row['truth']['P'])
        else:
            axes[1].plot(x, 0.045, marker='x', ls='', color='0.5', ms=6, transform=axes[1].get_xaxis_transform())
            unavailable['period_undefined_or_unavailable'] += 1
    for ax in axes:
        ax.set_xscale('symlog', linthresh=0.05, linscale=1.0)
        ax.set_xticks(amplitudes, [f'{value:g}' for value in amplitudes])
        ax.tick_params(axis='x', labelsize=12)
        ax.set_xlabel(r'Injected $a_0$ [mas]')
        ax.set_xlim(-0.025, max(amplitudes) * 1.25)
    axes[0].set_yscale('symlog', linthresh=10)
    axes[0].axhline(10, color='#a84336', lw=1.0, ls='--')
    if scores:
        axes[0].set_ylim(min(-60.0, min(scores) * 1.4), max(20.0, max(scores) * 1.4))
    axes[0].set_ylabel(r'$\Delta$BIC: no orbit $-$ orbit')
    axes[1].axhline(1, color='0.65', lw=0.9)
    axes[1].axhspan(0.95, 1.05, color='0.94', zorder=0)
    axes[1].set(ylabel=r'Fitted period / injected period', ylim=(-0.02, max(1.12, 1.05 * max(period_ratios, default=1))))
    handles = [Line2D([], [], marker='o', ls='', color='k', ms=6, label='Scan A'),
               Line2D([], [], marker='D', ls='', color='#2865a3', ms=6, label='Scan B'),
               Line2D([], [], marker='o', ls='', color='0.35', mfc='none', ms=6, label='Open: recovery criterion failed')]
    if unavailable:
        handles.append(Line2D([], [], marker='x', ls='', color='0.5', ms=6, label='Undefined / unavailable'))
    axes[0].legend(handles=handles, loc='best', fontsize=10)
    caption = SCOPE + (
        'Amplitude illustration at G=15, separation 100 mas and flux ratio 0.3. Circles and diamonds distinguish the two scan geometries. '
        'Filled symbols require numerical success, period within 5%, and ΔBIC>10. All other candidate fits remain open. '
        'The red dashed line is the ΔBIC=10 diagnostic threshold. Its false-positive calibration remains limited to the recorded experiments. '
        'The grey period band spans 0.95–1.05. The period of a zero-amplitude injected orbit is undefined. Those nulls receive × symbols in the lower status strip of the period panel. '
        'Other unavailable or failed fits receive the same strip symbol; its vertical coordinate carries no measured value. '
        'Weak-signal candidate amplitudes and their broad local Gaussian errors are not presented as measured orbital amplitudes. '
        'Every point is plotted at its actual injected amplitude, with no jitter. The amplitude axis is linear inside ±0.05 mas and logarithmic outside that interval. '
        'The ΔBIC axis also uses a symmetric-log scale, retaining negative scores. '
        f'Undefined/unavailable counts: {dict(unavailable)}. ' + input_suffix(run))
    return plotting.save_figure(fig, folder, 'amplitude_scores', caption, overwrite)


def magnitude_counts(run, rows, folder, overwrite):
    cases = [case for case in run['manifest']['design'] if case['grid_group'] == 'magnitude_amplitude']
    magnitudes = sorted({case['g_mag'] for case in cases})
    amplitudes = sorted({case['a0'] for case in cases})
    matrix = np.full((len(magnitudes), len(amplitudes)), np.nan)
    cells = []
    for j, magnitude in enumerate(magnitudes):
        for i, amplitude in enumerate(amplitudes):
            planned = [case for case in cases if case['g_mag'] == magnitude and case['a0'] == amplitude]
            attempted = [rows[case['realization_id']] for case in planned if case['realization_id'] in rows]
            count = sum(recovered(row) for row in attempted)
            matrix[j, i] = count if attempted else np.nan
            cells.append(dict(g_mag=magnitude, a0_mas=amplitude, passed=count, attempted=len(attempted), planned=2,
                              failed=sum(row['status'] != 'success' for row in attempted),
                              unavailable_total_uncertainty=sum(total_sigma(row, 'a0') is None for row in attempted),
                              recorded_n_samples=sorted({row['truth']['n_samples'] for row in attempted if row.get('truth', {}).get('n_samples') is not None}),
                              window_class_assumptions=sorted({row['truth']['window_class_assumption'] for row in attempted if row.get('truth', {}).get('window_class_assumption')}),
                              statuses=dict(Counter(row['status'] for row in attempted))))
    fig, ax = plt.subplots(figsize=(8.1, 4.8), layout='constrained')
    cmap = plt.get_cmap('Blues', 3).copy()
    cmap.set_bad('0.91')
    image = ax.imshow(np.ma.masked_invalid(matrix), origin='lower', aspect='auto', interpolation='nearest',
                      cmap=cmap, norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3))
    present = set()
    for cell in cells:
        i, j = amplitudes.index(cell['a0_mas']), magnitudes.index(cell['g_mag'])
        text = f"{cell['passed']}/2" if cell['attempted'] else '…'
        if 0 < cell['attempted'] < 2:
            text += '†'
            present.add('partial')
        if cell['failed']:
            text += '×'
            present.add('failed')
        if cell['unavailable_total_uncertainty']:
            text += '!'
            present.add('uncertainty')
        ax.text(i, j, text, ha='center', va='center', color='white' if cell['passed'] == 2 else 'black', fontsize=14)
    axes_grid(ax, amplitudes, magnitudes, r'Injected $a_0$ [mas]', r'Host $G$ [mag]')
    cbar = fig.colorbar(image, ax=ax, ticks=[0, 1, 2], fraction=0.045, pad=0.03)
    cbar.set_label('Recoveries out of two')
    marks = {'partial': '† Partially attempted', 'failed': '× Failed / unsupported fit', 'uncertainty': '! Total uncertainty unavailable'}
    if present:
        ax.legend(handles=[Patch(facecolor='none', edgecolor='none', label=marks[key]) for key in marks if key in present],
                  loc='upper center', bbox_to_anchor=(0.5, 1.22), ncol=1, handlelength=0, fontsize=10)
    recorded_widths = {magnitude: sorted({row['truth']['n_samples'] for row in rows.values()
                                        if row.get('config', {}).get('grid_group') == 'magnitude_amplitude'
                                        and row.get('truth', {}).get('g_mag') == magnitude
                                        and row.get('truth', {}).get('n_samples') is not None}) for magnitude in magnitudes}
    width_text = '; '.join(f"G={magnitude:g}: {', '.join(str(n) for n in widths)} AL samples" if widths else
                           f'G={magnitude:g}: window width not recorded' for magnitude, widths in recorded_widths.items())
    wc2_note = (' The 12-sample WC2 geometry still uses the digitized WC1 EDR3 LSF for injection and calibration. Its WC2 profile remains an approximation.'
                if any(12 in widths for widths in recorded_widths.values()) else '')
    caption = SCOPE + (
        'Magnitude/amplitude illustration at separation 100 mas and flux ratio 0.3. Each integer is a count out of two planned histories. '
        f'Recorded window geometry: {width_text}.{wc2_note} '
        'The recovery criterion is numerical success, fitted period within 5%, and ΔBIC>10. '
        'Ellipses mark cells with no recorded attempt. A dagger marks a partially attempted cell; its denominator remains two. '
        'A cross marks cells containing numerical, execution or unsupported failures. An exclamation mark identifies unavailable total amplitude uncertainty, including active-bound or rank limitations. '
        'Uncertainty availability is displayed separately and is not an extra recovery cut. Counts are not percentages or estimates of completeness. '
        'The displayed rows are a small selection of conditional brightness examples. ' + input_suffix(run))
    paths = plotting.save_figure(fig, folder, 'magnitude_amplitude_counts', caption, overwrite)
    return paths, cells


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results')
    parser.add_argument('--outdir', required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    plotting.style()
    run = plotting.load_run(args.results)
    if run['manifest'].get('per_cell_denominator') != 2:
        raise ValueError('Expected a fixed two-history conditional grid.')
    rows = {row['realization_id']: row for row in run['rows']}
    folder = Path(args.outdir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    paths, precision = precision_maps(run, rows, folder, args.overwrite)
    paths += amplitude_scores(run, rows, folder, args.overwrite)
    count_paths, counts = magnitude_counts(run, rows, folder, args.overwrite)
    paths += count_paths
    manifest = dict(created_utc=datetime.now(timezone.utc).isoformat(), simulation_only=True,
                    source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    input_path=str(run['path']), input_snapshot_sha256=run['sha256'],
                    recorded_attempts=len(run['rows']), planned_attempts=run['manifest']['planned_attempts'],
                    amplitude_axis=dict(quantity='actual injected a0 in mas', scale='symlog', linthresh_mas=0.05,
                                        linscale=1.0, jitter=False,
                                        tick_values=sorted({case['a0'] for case in run['manifest']['design'] if case['grid_group'] == 'amplitude'})),
                    incomplete_last_line_skipped=run['partial_last_line'],
                    precision_cells=precision, magnitude_amplitude_cells=counts, outputs=paths)
    path = folder / 'sensitivity_grid_plot_manifest.json'
    if path.exists() and not args.overwrite:
        raise FileExistsError(path)
    path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps(dict(recorded_attempts=len(run['rows']), planned_attempts=run['manifest']['planned_attempts'],
                          outputs=paths, manifest=str(path)), indent=2))


if __name__ == '__main__':
    main()

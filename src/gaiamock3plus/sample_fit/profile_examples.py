"""Run two small, fixed-calibration sample-likelihood profile examples serially.

    OMP_NUM_THREADS=1 python sample_fit/profile_examples.py --calibration CAL.npz --outdir NEW_DIRECTORY --case blend
    OMP_NUM_THREADS=1 python sample_fit/profile_examples.py --calibration CAL.npz --outdir NEW_DIRECTORY --case near_span --manifest RESULTS.jsonl.design.json
    python sample_fit/profile_examples.py --outdir DIRECTORY --case both --plot-only

All windows are simulated by the frozen readiness harness. A red star represents
injected truth. Profiles include Gaussian prior penalties and hold calibration
fixed. They are conditional on the searched orbital mode, not posterior draws.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

os.environ['OMP_NUM_THREADS'] = '1'
for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

from gaiamock3plus.sample_fit import readiness_validation as validation
from gaiamock3plus.sample_fit.profile_uncertainty import profile_parameter
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs


CASES = {
    'blend': dict(prefix='fully_blended_g0_s41000', parameter='log10_f', profile_max_nfev=150),
    'partial': dict(prefix='period_1800_g0_s42000', parameter='P', profile_max_nfev=200),
}


def clean_json(value):
    if isinstance(value, np.ndarray):
        return clean_json(value.tolist())
    if isinstance(value, dict):
        return {str(key): clean_json(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean_json(item) for item in value]
    return validation.finite_json(value)


def write_json(path, value):
    with Path(path).open('x') as handle:
        json.dump(clean_json(value), handle, indent=2, allow_nan=False)
        handle.write('\n')


def select_case(rows, label):
    matches = [case for case in rows if case['geometry'] == 0 and
               ((label == 'blend' and case['scenario'] == 'fully_blended' and case['seed'] == 41000)
                or (label == 'partial' and case.get('period') == 1800.0 and case['seed'] == 42000))]
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one frozen design row for {label}; found {len(matches)}')
    return dict(matches[0])


def local_grid(fit, name, period_bounds):
    index = gs.NAMES.index(name)
    center, sigma = float(fit['p'][index]), float(fit['errors'][index])
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError(f'{name} has no finite positive local statistical uncertainty; choose an explicit scientific grid')
    values = center + np.linspace(-4., 4., 17) * sigma
    if name == 'P':
        values = np.clip(values, *period_bounds)
    values = np.unique(np.r_[values, center])
    if len(values) < 3:
        raise ValueError('Physical bounds leave fewer than three profile nodes')
    return values, dict(center=center, local_statistical_sigma=sigma, span_sigma=4., intended_fine_nodes=17)


def save_npz(path, profile, truth, fit):
    arrays = {key: np.asarray(profile[key]) for key in ('grid', 'chi2_data', 'chi2_prior', 'delta_objective',
                                                       'a0_mas', 'flux_ratio', 'period_days', 'success', 'parameters')}
    arrays.update(parameter=np.array(profile['parameter']), truth_P=np.array(truth['P']),
                  truth_f=np.array(truth['f']), truth_a0_mas=np.array(truth['a0']),
                  fit_p=fit['p'], fit_errors=fit['errors'], names=np.array(gs.NAMES))
    for key, interval in profile['confidence_intervals'].items():
        arrays['interval_' + key.replace('.', '_')] = np.array([np.nan, np.nan] if interval is None else interval)
    with Path(path).open('xb') as handle:
        np.savez_compressed(handle, **arrays)


def plot_saved(prefix):
    """Render saved numerical results. This never fits or regenerates a scene."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    style = Path(__file__).with_name('validation.mplstyle')
    if style.is_file():
        plt.style.use(style)
    else:
        plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm', 'axes.facecolor': 'white',
                             'figure.facecolor': 'white', 'axes.grid': False, 'xtick.direction': 'in',
                             'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
                             'legend.frameon': False, 'pdf.fonttype': 42})
    plt.rcParams.update({'axes.labelsize': 17, 'xtick.labelsize': 13, 'ytick.labelsize': 13, 'legend.fontsize': 11})
    with np.load(str(prefix) + '.npz', allow_pickle=False) as saved:
        arrays = {key: saved[key].copy() for key in saved.files}
    name = str(arrays['parameter'])
    flux = name == 'log10_f'
    x = 10 ** arrays['grid'] if flux else arrays['grid']
    truth_x = float(arrays['truth_f'] if flux else arrays['truth_P'])
    truth_a0 = float(arrays['truth_a0_mas'])
    success = arrays['success'].astype(bool)
    delta = np.where(success, arrays['delta_objective'], np.nan)
    a0 = np.where(success, arrays['a0_mas'], np.nan)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), layout='constrained')
    axes[0].plot(x, delta, 'o-', color='black', markersize=3.4, linewidth=0.8, label='Profile fits')
    axes[1].plot(x, a0, 'o-', color='black', markersize=3.4, linewidth=0.8)
    for ax in axes:
        ax.axvline(truth_x, color='#bd2828', linestyle=':', linewidth=1.2)
        ax.set_xlabel(r'$F_{\rm neighbor}/F_{\rm binary}$' if flux else r'$P_{\rm inner}$ [days]')
        ax.tick_params(which='both', top=True, right=True, direction='in')
        ax.minorticks_on()
        if flux and np.max(x) / np.min(x) > 3:
            ax.set_xscale('log')
    for threshold, style_value in ((1., '--'), (3.84, ':')):
        axes[0].axhline(threshold, color='0.55', linestyle=style_value, linewidth=0.9,
                        label=rf'$\Delta Q={threshold:g}$')
    finite = delta[np.isfinite(delta)]
    scale = 'linear'
    if len(finite) and np.max(finite) > 50:
        axes[0].set_yscale('symlog', linthresh=4.)
        scale = 'symlog; linear for |delta objective| <= 4'
    axes[0].set_ylabel(r'$\Delta(\chi^2_{\rm data}+\chi^2_{\rm prior})$')
    # Pad in displayed coordinates: linear padding can become almost invisible
    # above the logarithmic part of a symlog axis and clip endpoint markers.
    maximum = max(3.84, float(np.max(finite)) if len(finite) else 3.84)
    transform = axes[0].yaxis.get_transform()
    displayed = transform.transform(np.array([0.0, maximum]))
    padding = .075 * max(float(displayed[1] - displayed[0]), 1.0)
    limits = transform.inverted().transform(displayed + np.array([-padding, padding]))
    axes[0].set_ylim(*limits)
    axes[0].legend(loc='best')
    axes[1].set_ylabel(r'$a_0$ [mas]')
    axes[1].plot(truth_x, truth_a0, marker='*', markersize=12, linestyle='none', color='#bd2828', label='Injected truth', zorder=5)
    axes[1].legend(loc='best')
    axes[1].margins(y=.09)  # include the full injected-truth star near either boundary
    if np.any(~success):
        axes[0].plot(x[~success], np.full(np.sum(~success), .025), 'x', color='#bd2828',
                     transform=axes[0].get_xaxis_transform(), markersize=6, label='Failed grid node')
        axes[0].legend(loc='best')
    fig.savefig(str(prefix) + '.png', dpi=250)
    fig.savefig(str(prefix) + '.pdf')
    plt.close(fig)
    return dict(delta_axis_scale=scale, figure_visual_inspection='required_after_render')


def run_case(label, calibration, output, settings, design, provenance, override_max_nfev=None):
    case = select_case(design, label)
    spec = CASES[label]
    prefix = output / spec['prefix']
    suffixes = ('.config.json', '.fit.json', '.json', '.npz', '.png', '.pdf', '.caption.txt', '.failure.json')
    if any(Path(str(prefix) + suffix).exists() for suffix in suffixes):
        raise FileExistsError(f'Existing artifacts for {prefix}; choose a new output directory or use --plot-only')
    max_nfev = spec['profile_max_nfev'] if override_max_nfev is None else override_max_nfev
    config = dict(case=case, parameter=spec['parameter'], fitter='calibrated', settings=settings,
                  profile_max_nfev=max_nfev, period_bounds=settings['period_range'], provenance=provenance,
                  calibration_uncertainty_included=False, simulated_windows=True, n_workers=1,
                  methods='three starting directions per profile node; fixed calibration; Gaussian prior penalties retained')
    write_json(str(prefix) + '.config.json', config)
    started = time.perf_counter()
    print(f'{label}: reconstruct {case["realization_id"]}; calibrated fit max_nfev={settings["max_nfev"]}', flush=True)
    cf = gm.read_in_C_functions()
    data, truth, auxiliary = validation.make_scene(case, cf)
    row, fit, fitting_data = validation.fit_scene(data, truth, auxiliary, 'calibrated', cf, settings, calibration)
    write_json(str(prefix) + '.fit.json', dict(result=row, truth=truth, prior=auxiliary['prior'],
                                              p=None if fit is None else fit['p'],
                                              errors=None if fit is None else fit['errors'], names=gs.NAMES))
    if fit is None or not fit['success']:
        raise RuntimeError('Initial calibrated fit failed; saved fit outcome retains the failure')
    grid, grid_info = local_grid(fit, spec['parameter'], tuple(settings['period_range']))
    print(f'{label}: {len(grid)} fine grid nodes, at most {3 * len(grid) - 2} optimizer starts, max_nfev={max_nfev} per start', flush=True)
    result = profile_parameter(fit, fitting_data, cf, spec['parameter'], grid,
                               period_bounds=tuple(settings['period_range']), max_nfev=max_nfev)
    passes = [result]
    if label == 'partial' and result['interval_status']['delta_3.84'] == 'threshold_not_bracketed':
        lower, upper = settings['period_range']
        extra = np.clip(np.geomspace(.6 * grid_info['center'], 2 * grid_info['center'], 7), lower, upper)
        expanded = np.unique(np.r_[grid, extra])
        print(f'{label}: expand once to {len(expanded)} nodes from 0.6P to 2P; max_nfev={max_nfev} per start', flush=True)
        result = profile_parameter(fit, fitting_data, cf, spec['parameter'], expanded,
                                   period_bounds=tuple(settings['period_range']), max_nfev=max_nfev)
        passes.append(result)
    save_npz(str(prefix) + '.npz', result, truth, fit)
    plot_info = plot_saved(prefix)
    elapsed = time.perf_counter() - started
    baseline_days = float(np.ptp(fitting_data['t']) * 365.25)
    coverage_note = (f'This 1800-day example is near-span. The observing baseline is {baseline_days:.6f} days. ' if label == 'partial'
                     else '')
    caption = (f'Simulated {case["realization_id"]}. ' + coverage_note + 'Black points are reoptimized profile fits. '
               'The red dotted line marks the injected profile-coordinate value. The red star marks injected a0. '
               'Calibration and the supplied independent sample errors are fixed. Gaussian prior penalties, including the fixed parameter prior, enter Q. '
               'The lines at delta Q = 1 and 3.84 use the local one-parameter likelihood-ratio approximation. '
               'Intervals are conditional on the orbital mode. These curves are not posterior samples and exclude calibration uncertainty. '
               'Failed nodes remain visible and suppress interval claims. '
               f'The delta-objective axis uses {plot_info["delta_axis_scale"]}. '
               'Fonts use the serif/Computer Modern mathtext approximation.\n')
    with Path(str(prefix) + '.caption.txt').open('x') as handle:
        handle.write(caption)
    write_json(str(prefix) + '.json', dict(config=config, truth=truth, grid_construction=grid_info,
                                          profile_passes=passes, final_profile=result, plot=plot_info,
                                          elapsed_seconds=elapsed, caption=caption))
    print(f'{label}: complete in {elapsed:.1f}s; intervals={result["confidence_intervals"]}; status={result["interval_status"]}', flush=True)
    return dict(case=label, status='completed_requires_visual_inspection', prefix=str(prefix), elapsed_seconds=elapsed)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path)
    parser.add_argument('--outdir', required=True, type=Path)
    parser.add_argument('--manifest', type=Path, help='Frozen readiness design/settings sidecar; source priors are regenerated from its case seed')
    parser.add_argument('--case', choices=('blend', 'near_span', 'partial', 'both'), default='both',
                        help='partial is a legacy CLI alias for the 1800-day near-span example')
    parser.add_argument('--fit-max-nfev', type=int, help='Override the initial fit evaluation bound; default manifest value or 600')
    parser.add_argument('--profile-max-nfev', type=int, help='Override 150 (blend) / 200 (near-span) per profile start')
    parser.add_argument('--plot-only', action='store_true', help='Render existing NPZ files; no fits or scene regeneration')
    args = parser.parse_args(argv)
    labels = list(CASES) if args.case == 'both' else ['partial' if args.case == 'near_span' else args.case]
    if args.plot_only:
        for label in labels:
            print(plot_saved(args.outdir / CASES[label]['prefix']), flush=True)
        return
    if args.calibration is None or not args.calibration.is_file():
        parser.error('--calibration must identify an existing independent calibration NPZ')
    for value in (args.fit_max_nfev, args.profile_max_nfev):
        if value is not None and value < 1:
            parser.error('evaluation bounds must be positive')
    manifest = json.loads(args.manifest.read_text()) if args.manifest else None
    design = manifest['design'] if manifest else validation.design(include_sensitivity=True)
    settings = dict(n_candidates=2, n_rounds=2, period_range=[10., 10000.], max_nfev=600, window_photometry=True)
    if manifest:
        settings.update(manifest['settings'])
    if not settings['window_photometry']:
        parser.error('These examples require a manifest using per-window photometry')
    if args.fit_max_nfev is not None:
        settings['max_nfev'] = args.fit_max_nfev
    # Propagation does not change the optimum. Profiles deliberately hold calibration fixed.
    settings['propagate_calibration'] = False
    calibration_hash = hashlib.sha256(args.calibration.read_bytes()).hexdigest()
    if manifest and manifest['settings'].get('calibration_sha256') not in (None, calibration_hash):
        parser.error('Calibration fingerprint differs from the supplied frozen manifest')
    provenance = dict(calibration=str(args.calibration.resolve()), calibration_sha256=calibration_hash,
                      manifest=None if args.manifest is None else str(args.manifest.resolve()),
                      manifest_fingerprint=None if manifest is None else manifest.get('fingerprint'),
                      source_hashes=validation.source_fingerprint(),
                      profile_source_sha256=hashlib.sha256(Path(__file__).with_name('profile_uncertainty.py').read_bytes()).hexdigest(),
                      driver_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    args.outdir.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for label in labels:
        try:
            outcomes.append(run_case(label, str(args.calibration.resolve()), args.outdir, settings, design,
                                     provenance, args.profile_max_nfev))
        except Exception as error:
            outcome = dict(case=label, status='failed', error_type=type(error).__name__, message=str(error), traceback=traceback.format_exc())
            failed = args.outdir / (CASES[label]['prefix'] + '.failure.json')
            if not failed.exists():
                write_json(failed, outcome)
            outcomes.append(outcome)
            print(f'{label}: FAILED {type(error).__name__}: {error}', flush=True)
    write_json(args.outdir / ('profile_examples_' + '_'.join(labels) + '_summary.json'), dict(planned_cases=labels, outcomes=outcomes))
    if any(row['status'] == 'failed' for row in outcomes):
        raise SystemExit(1)


if __name__ == '__main__':
    main()

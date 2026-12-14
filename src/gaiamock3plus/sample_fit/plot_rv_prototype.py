"""Plot retained synthetic window/RV fits. No orbit optimization or search.

The blue RV comparison conditions on the saved window orbit and profiles only
its signed RV scale, instrument offsets and any declared linear RV trend.
"""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from astropy.table import Table

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import independent_recovery as independent
from gaiamock3plus.sample_fit import empirical_lsf as empirical
from gaiamock3plus.sample_fit import joint_rv as jr
from gaiamock3plus.sample_fit import native_plot

ROOT = Path(__file__).resolve().parents[1]
STYLE = {'font.family': 'serif', 'font.serif': ['DejaVu Serif'], 'mathtext.fontset': 'cm',
         'font.size': 11, 'axes.labelsize': 13, 'axes.titlesize': 12,
         'legend.fontsize': 9, 'legend.frameon': False, 'xtick.direction': 'in',
         'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True,
         'pdf.fonttype': 42, 'savefig.dpi': 240}
COLORS = dict(truth='#b2182b', window='#2166ac', joint='black', rv_only='0.55')


def load_results(directory):
    """Read completed ledger rows; an unfinished final line fails explicitly."""
    path = Path(directory) / 'results.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    ids = [r['case']['id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate RV case identities in ledger')
    return rows


def _group(row):
    if row.get('truth', {}).get('a0') == 0 or row['case']['id'].startswith('no_orbit_'):
        return 'no_orbit_control'
    if row['case']['id'].startswith('partial_'):
        return 'partial_orbit'
    return 'full_orbit'


def summary_counts(rows):
    """Descriptive recovery counts, with partial/no-orbit controls separated.

    Correct period means within 5 percent of nonzero injected orbital period.
    These constructed cases have no population completeness interpretation.
    """
    out = []
    for group in ('full_orbit', 'partial_orbit', 'no_orbit_control'):
        subset = [r for r in rows if _group(r) == group]
        for method in ('window', 'rv_only', 'joint'):
            fits = [r.get(method, {}) for r in subset]
            available = [f for f in fits if f.get('P') is not None]
            correct = sum(f.get('correct_period', False) for f in available)
            out.append(dict(group=group, method=method, attempted=len(subset), available=len(available),
                correct_period=None if group == 'no_orbit_control' else correct,
                wrong_period=None if group == 'no_orbit_control' else len(available) - correct,
                missing_or_failed=len(subset) - len(available),
                rank_deficient=sum(f.get('rank', 0) < f.get('n_parameters', 0) for f in available),
                period_at_bound=sum('period_at_bound' in f.get('flags', []) for f in available)))
    return Table(rows=out)


def case_table(rows):
    """Compact case-level periods and local statistical errors in days."""
    output = []
    for row in rows:
        record = dict(case_id=row['case']['id'], group=_group(row), status=row.get('status'),
                      P_truth_day=(row.get('truth', {}).get('P') if row.get('truth',{}).get('a0',0)>0 else None),
                      joint_delta_bic=row.get('diagnostic_delta_bic_joint'),
                      joint_score_above_10=bool(row.get('diagnostic_delta_bic_joint',-np.inf)>10))
        for method in ('window', 'rv_only', 'joint'):
            fit = row.get(method, {})
            record[method + '_P_day'] = fit.get('P')
            record[method + '_sigma_P_local_day'] = fit.get('sigma_P')
            record[method + '_status'] = fit.get('status', 'missing')
        record['joint_sigma_P_total_local_day'] = row.get('joint_calibration', {}).get('sigma_P_total')
        output.append(record)
    return Table(rows=output)


def load_case(directory, case_id, calibration_path, c_funcs, verify_sources=True):
    """Reconstruct only a retained simulated scene, after provenance checks."""
    directory, calibration_path = Path(directory), Path(calibration_path)
    rows = load_results(directory)
    matched = [r for r in rows if r['case']['id'] == case_id]
    if not matched:
        raise KeyError(f'{case_id} is absent from the retained ledger')
    design = json.loads((directory / 'design.json').read_text())
    digest = hashlib.sha256(calibration_path.read_bytes()).hexdigest()
    if digest != design['calibration_sha256']:
        raise ValueError('calibration differs from the RV experiment')
    checked = ('sample_fit/independent_recovery.py', 'sample_fit/readiness_validation.py', 'gaiamock_samples.py')
    mismatch = [name for name in checked if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != design['sources'][name]]
    if mismatch and verify_sources:
        raise ValueError('scene source changed since the experiment: ' + ', '.join(mismatch))
    with gzip.open(directory / (case_id + '_data.json.gz'), 'rt') as handle:
        payload = json.load(handle)
    data, truth, aux = independent.make_scene(payload['window_case'], c_funcs)
    # Compare every saved scalar/list truth field before using regenerated data.
    if independent.jsonable(truth) != payload['truth']:
        raise ValueError('regenerated window truth differs from saved truth')
    data['lsf_model'] = empirical.load_calibration(calibration_path)['model']
    window = independent.load_fit(payload['window_fit_file'])
    joint_path = directory / (case_id + '_joint.json.gz')
    joint = independent.load_fit(joint_path) if joint_path.exists() else None
    return dict(row=matched[0], payload=payload, data=data, auxiliary=aux,
                window_fit=window, joint_fit=joint, rv_fit=payload.get('rv_fit'),
                provenance=dict(source_checks_enabled=verify_sources, changed_sources=mismatch,
                    calibration_sha256=digest, regenerated_scan_sha256=aux['scan_sha256'],
                    data_file=str((directory / (case_id + '_data.json.gz')).resolve())))


def _window_rv(fit, rv, cf, trend):
    """Linear RV scale/offset fit at a fixed saved astrometric orbit."""
    p = np.asarray(fit['p'])
    _, _, w, _ = gm.get_Campbell_elements(*p[8:12])
    labels, inverse = np.unique(np.asarray(rv['instrument']), return_inverse=True)
    t = np.asarray(rv['t_day'])
    unit = gm.predict_radial_velocities(t, p[5], p[6] * p[5] / (2 * np.pi), p[7], w, 1., 0., cf)
    matrix = np.column_stack((unit, np.eye(len(labels))[inverse]))
    if trend:
        matrix = np.column_stack((matrix, t / 365.25))
    sigma = np.asarray(rv['sigma_kms'])
    coefficient, _, rank, _ = np.linalg.lstsq(matrix / sigma[:, None], np.asarray(rv['rv_kms']) / sigma, rcond=None)
    if rank != matrix.shape[1]:
        raise ValueError('window-conditioned RV scale/offset display is rank deficient')
    params = dict(amplitude_mode='free_signed', w_anchor=w, K_signed_kms=coefficient[0],
        gamma_kms=dict(zip(labels, coefficient[1:1 + len(labels)])),
        trend_kms_yr=coefficient[-1] if trend else 0.,
        time_reference={key: rv[key] for key in ('time_scale', 'reference_epoch_jd')})
    return params


def _truth_prediction(truth, rv_truth, rv, cf):
    t = np.asarray(rv['t_day'])
    curve = gm.predict_radial_velocities(t, truth['P'], truth['phi_p'] * truth['P'] / (2 * np.pi),
        truth['eccentricity'], rv_truth['w'], rv_truth['K_kms'], 0., cf)
    return curve + np.array([rv_truth['gamma_kms'][label] for label in rv['instrument']]) + rv_truth['trend_kms_yr'] * t / 365.25


def _export(fig, output_dir, stem, caption, overwrite):
    if output_dir is None:
        return
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    paths = [directory / (stem + ext) for ext in ('.png', '.pdf', '.caption.txt')]
    if not overwrite and any(path.exists() for path in paths):
        raise FileExistsError('choose a new export directory or explicitly enable overwrite')
    for path in paths[:2]:
        fig.savefig(path)
    paths[2].write_text(caption + '\n')


def plot_case(bundle, c_funcs, output_dir=None, overwrite=False, show_rv_only=True):
    """Return (figure, metadata); defaults to inline display with no writes."""
    payload = bundle['payload']
    data, window, joint = bundle['data'], bundle['window_fit'], bundle['joint_fit']
    rv, truth, rv_truth = payload['rv'], payload['truth'], payload['rv_truth']
    rv_only = bundle['rv_fit']
    selected = joint if joint is not None else window
    display = native_plot.orbit_data(selected, data, c_funcs)
    t, y, sigma = (np.asarray(rv[key]) for key in ('t_day', 'rv_kms', 'sigma_kms'))
    labels = np.unique(rv['instrument'])
    dense = np.linspace(min(t), max(t), 700)
    dense_rv = dict(rv, t_day=np.tile(dense, len(labels)), instrument=np.repeat(labels, len(dense)),
                    rv_kms=np.zeros(len(dense) * len(labels)), sigma_kms=np.ones(len(dense) * len(labels)))
    window_params = _window_rv(window, rv, c_funcs, bool(rv_truth['trend_kms_yr']))
    predictors = dict(truth=lambda v: _truth_prediction(truth, rv_truth, v, c_funcs),
                      window=lambda v: jr.predict_rv(window['p'], v, window_params, c_funcs))
    if joint is not None:
        predictors['joint'] = lambda v: jr.predict_rv(joint['p'], v, joint['rv_parameters'], c_funcs)
    if show_rv_only and rv_only is not None:
        predictors['rv_only'] = lambda v: jr.predict_rv_only(rv_only, v, c_funcs)
    curve_elements = {'truth': (truth['P'],truth['eccentricity']), 'window':(window['p'][5],window['p'][7])}
    if joint is not None:
        curve_elements['joint']=(joint['p'][5],joint['p'][7])
    if show_rv_only and rv_only is not None:
        curve_elements['rv_only']=(rv_only['parameters'][0],rv_only['parameters'][2])
    curve_resolved={name: bool(dense[1]-dense[0] < period*(1-ecc)**1.5/12)
                    for name,(period,ecc) in curve_elements.items()}
    captions = dict(truth='Injected orbit', window='Window orbit + RV scale/offsets', joint='Joint orbit', rv_only='RV-only orbit')
    for name in predictors:
        if not curve_resolved[name]: captions[name] += ' (at epochs)'

    with plt.rc_context(STYLE):
        fig = plt.figure(figsize=(11, 5.5), layout='constrained')
        layout = fig.add_gridspec(2, 2, width_ratios=(1., 1.35), height_ratios=(2.2, 1.))
        sky = fig.add_subplot(layout[:, 0])
        axis = fig.add_subplot(layout[0, 1])
        residual = fig.add_subplot(layout[1, 1], sharex=axis)
        p = np.asarray(selected['p'])
        gm.plot_2d_orbit_and_residuals(display['t'], display['psi'], display['plx_factor'],
            display['ast_obs'], display['ast_err'], p[5], p[7], p[6] * p[5] / (2 * np.pi),
            *p[:5], *p[8:12], 'dr4', c_funcs, ax=sky)
        # Keep GaiaMock's conditional projection. Make its orbit/points match
        # the common truth/window/joint color convention.
        for artist in sky.lines:
            artist.set_color('0.65')
            artist.set_alpha(.65)
            artist.set_linewidth(.7)
            artist.set_markersize(2.5)
        sky.lines[2].set_visible(False)
        for name, fit in (('window', window), ('joint', joint)):
            if fit is None:
                continue
            pp = np.asarray(fit['p'])
            phase_t = np.linspace(0, pp[5] / 365.25, 500)
            x, yy = gm.photocenter_orbit_2d_from_thiele_innes(phase_t, pp[2], pp[5], pp[7],
                pp[6] * pp[5] / (2 * np.pi), *pp[8:12], c_funcs)
            sky.plot(x, yy, color=COLORS[name], lw=1.6, label='Window' if name == 'window' else 'Joint')
        phase_t = np.linspace(0, truth['P'] / 365.25, 500)
        x, yy = gm.photocenter_orbit_2d_from_thiele_innes(phase_t, truth['plx'], truth['P'], truth['eccentricity'],
            truth['phi_p'] * truth['P'] / (2 * np.pi), *[truth[k] for k in ('A', 'B', 'F', 'G')], c_funcs)
        sky.plot(x, yy, color=COLORS['truth'], lw=1.4, label='Injected',
                 marker='*' if truth['a0'] == 0 else None, markevery=[0], ms=8)
        sky.set_xlabel(r'$\Delta\alpha\cos\delta$ [mas]', fontsize=13)
        sky.set_ylabel(r'$\Delta\delta$ [mas]', fontsize=13)
        sky.set_aspect('equal', adjustable='datalim')
        sky.legend(loc='best')
        for i, label in enumerate(labels):
            mask = np.asarray(rv['instrument']) == label
            marker = ('o', 's', '^', 'D')[i % 4]
            axis.errorbar(t[mask] / 365.25, y[mask], sigma[mask], fmt=marker, color='0.3',
                ms=3.5, lw=.8, label=f'Instrument {label}')
            for name, predictor in predictors.items():
                if curve_resolved[name]:
                    curve = np.asarray(predictor(dense_rv)).reshape(len(labels), -1)[i]
                    axis.plot(dense / 365.25, curve, color=COLORS[name],
                        ls='--' if name == 'rv_only' else '-', lw=1.2,
                        alpha=1. if i == 0 else .65)
                else:
                    axis.plot(t[mask]/365.25,np.asarray(predictor(rv))[mask],'x',
                              color=COLORS[name],ms=5,alpha=.85)
                if name != 'truth':
                    difference = y - np.asarray(predictor(rv))
                    residual.plot(t[mask] / 365.25, difference[mask], marker, color=COLORS[name],
                                  ms=3, alpha=.8, label=captions[name] if i == 0 else None)
                    if name == 'joint':
                        residual.errorbar(t[mask] / 365.25, difference[mask], sigma[mask],
                            fmt='none', ecolor='0.65', lw=.7, zorder=0)
        residual.axhline(0, color='0.5', lw=.7)
        axis.set_ylabel(r'RV [km s$^{-1}$]')
        axis.legend(loc='best', ncol=2)
        axis.tick_params(labelbottom=False)
        residual.set(xlabel=f"TCB years from JD {rv['reference_epoch_jd']:.3f}", ylabel=r'O $-$ C [km s$^{-1}$]')
        # One shared sparse model key, with offsets handled separately above.
        handles = [Line2D([], [], color=COLORS[n], ls=('--' if n == 'rv_only' else '-') if curve_resolved[n] else 'none', marker=None if curve_resolved[n] else 'x', label=captions[n]) for n in predictors]
        fig.legend(handles=handles, loc='outside upper center', ncol=2, fontsize=9)
    caption = ('Synthetic clean-primary velocities with assumed independent errors and instrument-specific zero points. '
        'RVs and residuals use observation time, with a separate curve for each instrument. '
        'The blue RV predictions fix the saved window orbit and fit only signed RV amplitude, instrument offsets and any declared trend. '
        'Grey astrometric points are conditional projections using the ' + ('joint' if joint is not None else 'window') +
        ' orbit, fitted neighbor and LSF. Their errors omit shared calibration and neighbor/orbit uncertainty. '
        'Periods, amplitudes and local uncertainties remain mode conditional. Independent LSF error transfer is separate. '
        'The joint fit uses a free signed RV amplitude and supplies no component masses. '
        'Short or sharply peaked curves unresolved by the display grid are shown as crosses only at observation epochs. '
        'The blend-spectrum toy is separate; contaminated velocities are excluded from this clean-component experiment.')
    metadata = dict(case_id=bundle['row']['case']['id'], caption=caption,
        conditional_astrometry=display['metadata'], provenance=bundle['provenance'], curve_resolved_by_display=curve_resolved,
        window_conditioned_rv_parameters=independent.jsonable(window_params),
        uncertainty='local fixed-noise/fixed-model; shared errors absent from plotted points',
        fitting_performed='only linear RV amplitude/instrument-offset/trend profiling at fixed window orbit; no orbital optimization')
    _export(fig, output_dir, metadata['case_id'], caption, overwrite)
    return fig, metadata


def plot_blend(saved_directory, output_dir=None, overwrite=False):
    """Regenerate the separate synthetic spectral toy; return two figures."""
    directory = Path(saved_directory)
    records = json.loads((directory / 'summary.json').read_text())['cases']
    with np.load(directory / 'spectra.npz', allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    from gaiamock3plus.sample_fit.rvs_blend import C_KMS
    figures = []
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True, layout='constrained')
        v = C_KMS * np.log(arrays['wavelength_vacuum_nm'] / 854.44)
        for axis, record in zip(axes, records):
            name = record['name']
            eta = arrays[name + '_al_offset_mas']
            for index, color in ((np.argmin(eta), '#2166ac'), (np.argmax(eta), '#d95f02')):
                axis.plot(v, arrays[name + '_model'][index], color=color, label=rf'$\Delta\eta={eta[index]:.0f}$ mas')
            axis.set(xlim=(-100, 120), ylim=(.58, 1.025), title=record['label'], xlabel=r'Velocity offset [km s$^{-1}$]')
            axis.legend(loc='lower left')
        axes[0].set_ylabel('Normalized flux')
        figures.append(fig)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True, layout='constrained')
        for axis, record in zip(axes, records):
            eta = arrays[record['name'] + '_al_offset_mas']
            value = [np.nan if r['rv_kms'] is None else r['rv_kms'] for r in record['single']]
            error = [np.nan if r['sigma_kms'] is None else r['sigma_kms'] for r in record['single']]
            axis.errorbar(eta, value, error, fmt='o', color=COLORS['window'], ms=3, label='Single template')
            axis.axhline(record['rv'][0], color=COLORS['truth'], lw=1.3, label='True host RV')
            double = record['double']
            if double['status'] == 'ok':
                val, err = double['rv_kms'][0], np.sqrt(double['covariance_kms2'][0][0])
                axis.axhspan(val - err, val + err, color='0.3', alpha=.15)
                axis.axhline(val, color='black', label='Two spectra')
            axis.set(title=record['label'], xlabel=r'Neighbor AL offset [mas]')
        axes[0].set_ylabel(r'Apparent RV [km s$^{-1}$]')
        axes[1].legend(loc='best')
        figures.append(fig)
    caption = (directory / 'caption.txt').read_text().strip()
    for fig, stem in zip(figures, ('blend_line_profiles', 'blend_apparent_rv')):
        _export(fig, output_dir, stem, caption, overwrite)
    return tuple(figures)

"""Bounded exact-outer-orbit window comparison with assumed external data.

    python sample_fit/outer_recovery_example.py run --out NEW_DIR --calibration CALIB.npz --limit 2
    python sample_fit/outer_recovery_example.py run --out NEW_DIR --calibration CALIB.npz
    python sample_fit/outer_recovery_example.py summary --out NEW_DIR
    python sample_fit/outer_recovery_example.py plot --out NEW_DIR

Four independent-stream simulated 10-au bound triples share their actual pixels
across linear, coupled-quadratic and exact-Keplerian fits. All three hypotheses
impose one physical parallax. The exact fit frees all eight outer parameters.
Its additional orbital/total-mass priors are assumed noisy external measurements,
not observations of a real tertiary. Data and prior objectives are reported
separately; no across-model BIC preference is claimed.

There are 13 method branches and at most 23 optimizer attempts (three exact
period starts, plus the first case with threefold broader geometric priors).
--limit counts new optimizer attempts and preserves the full planned ledger.
No per-source window cube is saved. This module never starts workers.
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

os.environ['OMP_NUM_THREADS'] = str(min(2, max(1, int(os.environ.get('OMP_NUM_THREADS', '1')))))
for _name in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import scipy
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus.sample_fit import readiness_validation as rv
from gaiamock3plus.sample_fit import keplerian_window as kw
from gaiamock3plus.sample_fit.empirical_lsf import load_calibration

VERSION = 'outer-recovery-conditional-v1'
START_FACTORS = (0.7, 1.0, 1.5)
METHODS = ('linear', 'quadratic', 'exact', 'exact_broad')


def jsonable(value):
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    return rv.finite_json(value)


def design():
    cases = []
    for geometry in range(2):
        for repeat in range(2):
            cases.append(dict(scenario='bound_curved', scene='bound_triple', neighbour_type='main_sequence',
                              m3=0.6, a_outer_au=10.0, geometry=geometry, seed=91000 + repeat,
                              independent_streams=True, realization_id=f'exact_outer_g{geometry}_r{repeat}'))
    attempts = []
    for index, case in enumerate(cases):
        for method in METHODS:
            if method == 'exact_broad' and index != 0:
                continue
            starts = range(3) if method.startswith('exact') else range(1)
            attempts.extend(dict(realization_id=case['realization_id'], method=method, start_index=start)
                            for start in starts)
    return cases, attempts


def _physical_measurement(value, sigma, rng, lower=0.0, upper=np.inf):
    """Positive/fraction external Gaussian pseudo-measurement; retain rejections."""
    for rejected in range(100):
        measured = float(value + sigma * rng.normal())
        if lower < measured < upper:
            return (measured, float(sigma)), rejected
    raise RuntimeError('Could not draw a physically supported external measurement')


def true_outer_parameters(truth):
    return dict(period=truth['p_outer_days'], phi_p=truth['outer_phi_p'], ecc=truth['outer_ecc'],
                omega=truth['outer_node_rad'], inc=truth['outer_inclination_rad'], w=truth['outer_periastron_rad'],
                a_rel_mas=truth['a_outer_au'] * truth['plx'], mass_fraction=truth['outer_mass_fraction'])


def external_measurements(case, truth, auxiliary):
    true = true_outer_parameters(truth)
    mass_rng, orbit_rng = [np.random.default_rng(child) for child in
                           np.random.SeedSequence([case['seed'], case['geometry'], 73019]).spawn(2)]
    total = truth['m1_msun'] + truth['m2_dark_msun'] + truth['m3_msun']
    mass, rejected = _physical_measurement(total, 0.25, mass_rng)
    sigmas = dict(period=0.30 * true['period'], phi_p=0.3, ecc=0.1,
                  omega=0.3, inc=0.3, w=0.3, a_rel_mas=0.20 * true['a_rel_mas'])
    orbit_prior = {key: (float(true[key] + sigmas[key] * orbit_rng.normal()), sigmas[key]) for key in sigmas}
    mu = tuple(auxiliary['outer_mass_fraction_prior'])
    return dict(true_outer=true, outer_priors=orbit_prior, total_mass_prior=mass, mass_fraction_prior=mu,
                positive_mass_measurement_rejections=rejected,
                provenance='SIMULATION: assumed independent noisy external orbit/mass measurements',
                prior_blocks_independent_by_construction=True)


def start_outer(measurements, factor):
    result = {key: pair[0] for key, pair in measurements['outer_priors'].items()}
    result['period'] *= factor
    result['mass_fraction'] = measurements['mass_fraction_prior'][0]
    original = dict(result)
    # Only the initial point is projected into physical support. Prior means stay unchanged.
    result['period'] = float(np.clip(result['period'], 365.25 + 1e-6, 1e6 - 1e-6))
    result['a_rel_mas'] = max(float(result['a_rel_mas']), 1e-5)
    result['ecc'] = float(np.clip(result['ecc'], 1e-5, 0.98))
    result['inc'] = float(np.clip(result['inc'], 1e-5, np.pi - 1e-5))
    return result, [key for key in result if result[key] != original[key]]


def array_hashes(data):
    return {key: hashlib.sha256(np.ascontiguousarray(data[key]).tobytes()).hexdigest()
            for key in ('counts', 'sigma', 'x', 't', 'psi', 'plx_factor', 'fov') if key in data}


def save_scene(path, data, truth, measurements, hashes, fingerprint):
    if path.exists():
        with np.load(path, allow_pickle=False) as old:
            if str(old['fingerprint']) != fingerprint or json.loads(str(old['pixel_hashes_json'])) != hashes:
                raise ValueError('Saved scene differs from the current matched pixels/configuration')
        return
    np.savez_compressed(path, t=data['t'], psi=data['psi'], plx_factor=data['plx_factor'],
                        window_x=data['x'][0, 0], window_counts=data['counts'][0, 0], window_sigma=data['sigma'][0, 0],
                        truth_json=np.array(rv.canonical_json(jsonable(truth))),
                        external_json=np.array(rv.canonical_json(jsonable(measurements))),
                        pixel_hashes_json=np.array(rv.canonical_json(hashes)), fingerprint=np.array(fingerprint))


ARRAY_KEYS = ('p', 'errors', 'covariance', 'free_indices', 'window_counts', 'window_background')
EXCLUDED_KEYS = ('model_counts', 'window_photometry_covariance', 'window_photometry_conditional_covariance')


def save_fit(path, fit):
    if path.exists():
        raise FileExistsError(path)
    arrays = {key: np.asarray(fit[key]) for key in ARRAY_KEYS if key in fit}
    arrays['names'] = np.array(fit['names'])
    metadata = {key: value for key, value in fit.items() if key not in ARRAY_KEYS + EXCLUDED_KEYS + ('names',)}
    arrays['metadata_json'] = np.array(rv.canonical_json(jsonable(metadata)))
    np.savez_compressed(path, **arrays)


def load_fit(path):
    with np.load(path, allow_pickle=False) as saved:
        result = json.loads(str(saved['metadata_json']))
        result.update({key: saved[key].copy() for key in ARRAY_KEYS if key in saved})
        result['names'] = saved['names'].tolist()
    return result


def fit_summary(fit, truth):
    names = fit['names']
    value = lambda key: float(fit['p'][names.index(key)])
    sigma = lambda key: float(fit['errors'][names.index(key)])
    out = dict(success=bool(fit['success']), raw_status=fit.get('status'), optimizer_status=fit.get('optimizer_status'),
               message=fit.get('message'), nfev=fit.get('nfev'), flags=fit.get('flags', []),
               chi2=fit['chi2'], chi2_prior=fit['chi2_prior'], n_samples=fit['n'],
               n_optimized=fit.get('n_optimized'), n_profiled=fit.get('n_profiled'),
               P_days=value('P'), sigma_P_days=sigma('P'), a0_mas=fit['a0_mas'], sigma_a0_statistical_mas=fit['sigma_a0_mas'],
               plx_mas=value('plx'), sigma_plx_mas=sigma('plx'), flux_ratio=fit['flux_ratio'],
               correct_inner_period=abs(value('P') / truth['P'] - 1) < 0.05,
               data_rank=fit.get('data_covariance_diagnostics', {}).get('rank'),
               prior_augmented_rank=fit.get('covariance_diagnostics', {}).get('rank'),
               free_parameters=fit.get('free_parameters'), fixed_outer_elements=fit.get('fixed_outer_elements'),
               bound_hypothesis_assumed=True, fit_dplx=False,
               uncertainty_scope='local statistical plus stated external priors; LSF calibration fixed; no global aliases tested')
    out['a0_z_statistical'] = ((fit['a0_mas'] - truth['a0']) / fit['sigma_a0_mas']
                               if np.isfinite(fit['sigma_a0_mas']) and fit['sigma_a0_mas'] > 0 else None)
    if 'outer' in fit:
        out.update(outer=fit['outer'], outer_errors=fit['outer_errors'],
                   dynamical_total_mass_msun=fit['dynamical_total_mass_msun'], inner_mass_msun=fit['inner_mass_msun'],
                   tertiary_mass_msun=fit['tertiary_mass_msun'])
    return jsonable(out)


def candidate_statuses(info):
    return [jsonable(dict(start_period_days=start, success=fit.get('success'), optimizer_status=fit.get('optimizer_status'),
                          message=fit.get('message'), nfev=fit.get('nfev'), flags=fit.get('flags'),
                          chi2=fit.get('chi2'), chi2_prior=fit.get('chi2_prior')))
            for start, fit in info.get('candidates', [])]


def best_attempt(rows, case_id, method):
    valid = [row for row in rows if row['realization_id'] == case_id and row['method'] == method
             and row.get('status') == 'success' and row.get('fit_file')]
    return min(valid, key=lambda row: row['fit']['chi2'] + row['fit']['chi2_prior']) if valid else None


def make_manifest(calibration, settings):
    cases, attempts = design()
    sources = rv.source_fingerprint()
    for name in ('sample_fit/outer_recovery_example.py', 'sample_fit/keplerian_window.py', 'sample_fit/outer_motion.py'):
        sources[name] = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
    manifest = dict(version=VERSION, simulation_only=True, design=cases, planned_attempts=attempts,
                    planned_realizations=4, planned_method_branches=13, max_optimizer_attempts=23,
                    settings=settings, source_hashes=sources, calibration_path=str(calibration),
                    calibration_sha256=hashlib.sha256(calibration.read_bytes()).hexdigest(),
                    runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__, omp_threads=os.environ['OMP_NUM_THREADS'], blas_threads=1),
                    limitations=['Constructed conditional bound triples; no real observed tertiary.',
                                 'All three models assume shared parallax; this is not a test of repaired field/bound classification.',
                                 'Exact model additionally uses assumed external orbital and total-mass measurements.',
                                 'Local statistical covariance holds the image calibration fixed.',
                                 'Multiple starts are bounded checks; distant aliases and full orbital identifiability remain unresolved.'])
    manifest['fingerprint'] = rv.digest(manifest)
    return manifest


def run(args):
    out = Path(args.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / 'fits').mkdir(exist_ok=True)
    calibration_path = Path(args.calibration).expanduser().resolve()
    settings = dict(max_nfev=args.max_nfev, n_candidates=1, n_rounds=1,
                    inner_period_bounds=[10.0, 10000.0], outer_period_bounds=[365.25, 1e6],
                    window_photometry=True, fit_dplx=False, outer_start_factors=list(START_FACTORS))
    manifest = make_manifest(calibration_path, settings)
    header = out / 'design.json'
    if header.exists():
        if json.loads(header.read_text()) != manifest:
            raise ValueError('Code/configuration/calibration/runtime changed; use a new output directory')
    else:
        header.write_text(json.dumps(manifest, indent=2) + '\n')
    ledger = out / 'attempts.jsonl'
    rows = [json.loads(line) for line in ledger.read_text().splitlines()] if ledger.exists() else []
    done = {(row['realization_id'], row['method'], row['start_index']) for row in rows}
    planned_keys = {(a['realization_id'], a['method'], a['start_index']) for a in manifest['planned_attempts']}
    if len(done) != len(rows) or not done <= planned_keys or any(row['fingerprint'] != manifest['fingerprint'] for row in rows):
        raise ValueError('Duplicate or incompatible attempt rows')
    calibration = load_calibration(calibration_path)
    cf = gm.read_in_C_functions()
    n_new = 0
    for case in manifest['design']:
        planned = [a for a in manifest['planned_attempts'] if a['realization_id'] == case['realization_id']]
        if all((a['realization_id'], a['method'], a['start_index']) in done for a in planned):
            continue
        data, truth, auxiliary = rv.make_scene(case, cf)
        data = dict(data, lsf_model=calibration['model'])
        hashes = array_hashes(data)
        measurements = external_measurements(case, truth, auxiliary)
        scene_name = case['realization_id'] + '_scene.npz'
        save_scene(out / scene_name, data, truth, measurements, hashes, manifest['fingerprint'])
        for attempt in planned:
            identity = (attempt['realization_id'], attempt['method'], attempt['start_index'])
            if identity in done:
                continue
            if args.limit is not None and n_new >= args.limit:
                return
            started = time.monotonic()
            method, start_index = attempt['method'], attempt['start_index']
            row = dict(attempt, fingerprint=manifest['fingerprint'], simulation_only=True, case=case, truth=truth,
                       imaging_prior=auxiliary['prior'], external_measurements=measurements,
                       pixel_hashes=hashes, scan_sha256=auxiliary['scan_sha256'], scene_file=scene_name,
                       shared_parallax_bound_hypothesis=True)
            fit = None
            try:
                if method in ('linear', 'quadratic'):
                    options = dict(prior=auxiliary['prior'], n_candidates=1, n_rounds=1,
                                   period_range=tuple(settings['inner_period_bounds']), window_photometry=True,
                                   fit_dplx=False, max_nfev=args.max_nfev, neighbor_motion=method)
                    if method == 'quadratic':
                        options['outer_mass_fraction'] = measurements['mass_fraction_prior']
                    fit, info = gs.search_samples(data, cf, **options)
                    row.update(search_status=info.get('status'), search_candidates=candidate_statuses(info),
                               delta_bic_inner_orbit=info.get('delta_bic'),
                               no_orbit_status={key: info.get('no_orbit', {}).get(key) for key in ('success', 'optimizer_status', 'message', 'nfev')})
                else:
                    source = best_attempt(rows, case['realization_id'], 'quadratic') or best_attempt(rows, case['realization_id'], 'linear')
                    if source is None:
                        row.update(status='blocked_no_converged_inner_start')
                    else:
                        seed_fit = load_fit(out / source['fit_file'])
                        inner_start = dict(zip(seed_fit['names'], seed_fit['p']))
                        outer_start, projected = start_outer(measurements, START_FACTORS[start_index])
                        multiplier = 3.0 if method == 'exact_broad' else 1.0
                        geometric_priors = {key: (mean, sigma * multiplier) for key, (mean, sigma) in measurements['outer_priors'].items()}
                        row.update(inner_start_source=source['fit_file'], outer_start=outer_start,
                                   initial_support_projection=projected, geometric_prior_width_multiplier=multiplier,
                                   geometric_priors_used=geometric_priors)
                        fit = kw.fit_keplerian_windows(data, inner_start, cf, outer_start, prior=auxiliary['prior'],
                                                      outer_priors=geometric_priors, total_mass_prior=measurements['total_mass_prior'],
                                                      mass_fraction_prior=measurements['mass_fraction_prior'], free_outer=kw.OUTER_KEYS,
                                                      window_photometry=True, max_nfev=args.max_nfev,
                                                      period_bounds=tuple(settings['inner_period_bounds']), outer_period_bounds=tuple(settings['outer_period_bounds']))
                if fit is not None:
                    row['fit'] = fit_summary(fit, truth)
                    row['status'] = 'success' if fit['success'] else 'numerical_failure'
                    name = f"fits/{case['realization_id']}_{method}_s{start_index}.npz"
                    if (out / name).exists():
                        row['orphaned_fit_preserved'] = name
                        retry = 1
                        base_name = name[:-4]
                        while (out / f'{base_name}_retry{retry}.npz').exists():
                            retry += 1
                        name = f'{base_name}_retry{retry}.npz'
                    save_fit(out / name, fit)
                    row['fit_file'] = name
                elif 'status' not in row:
                    row['status'] = 'numerical_failure'
            except Exception as error:
                row.update(status='exception', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(limit=5))
            row['elapsed_seconds'] = time.monotonic() - started
            row = jsonable(row)
            with ledger.open('a') as handle:
                handle.write(rv.canonical_json(row) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
            rows.append(row)
            done.add(identity)
            n_new += 1
            print(case['realization_id'], method, start_index, row['status'], round(row['elapsed_seconds'], 2), flush=True)


def selected_results(out):
    manifest = json.loads((out / 'design.json').read_text())
    rows = [json.loads(line) for line in (out / 'attempts.jsonl').read_text().splitlines()]
    selected = {}
    for case in manifest['design']:
        selected[case['realization_id']] = {method: best_attempt(rows, case['realization_id'], method) for method in METHODS}
    return manifest, rows, selected


def summarize(out):
    manifest, rows, selected = selected_results(out)
    result = dict(planned_realizations=4, planned_optimizer_attempts=23, recorded_optimizer_attempts=len(rows),
                  statuses={status: sum(row['status'] == status for row in rows) for status in sorted({r['status'] for r in rows})},
                  selected={identity: {method: None if row is None else dict(start_index=row['start_index'], fit_file=row['fit_file'], fit=row['fit'])
                                      for method, row in methods.items()} for identity, methods in selected.items()},
                  scope=manifest['limitations'])
    (out / 'summary.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, indent=2, allow_nan=False))


def plot(out):
    from gaiamock3plus.sample_fit import plot_readiness as drawing
    import matplotlib.pyplot as plt
    drawing.style()
    manifest, rows, selected = selected_results(out)
    figures = out / 'figures'
    figures.mkdir(exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.5), layout='constrained')
    for ax, case in zip(axes.flat, manifest['design']):
        methods = selected[case['realization_id']]
        local_rows = [row for row in rows if row['realization_id'] == case['realization_id']]
        true_a0 = local_rows[0]['truth']['a0'] if local_rows else None
        if true_a0 is not None:
            ax.axhline(true_a0, color='#bd2b2b', ls='--', lw=1.2)
        for x, method in enumerate(('linear', 'quadratic', 'exact')):
            row = methods[method]
            if row is None:
                ax.plot(x, 0.06, marker='x', color='0.5', transform=ax.get_xaxis_transform())
            else:
                estimate, sigma = row['fit']['a0_mas'], row['fit']['sigma_a0_statistical_mas']
                face = 'k' if row['fit']['correct_inner_period'] else 'none'
                ax.errorbar(x, estimate, sigma if sigma is not None else None, marker='o', color='k',
                            mfc=face, ms=5, capsize=3, lw=1)
                if sigma is None:
                    ax.plot(x, estimate, marker='+', color='0.5', ms=8, ls='')
        ax.set_xticks(range(3), ['Linear', 'Quadratic', 'Exact'])
        ax.set(xlim=(-0.4, 2.4), ylabel=r'Inner $a_0$ [mas]')
        ax.text(0.05, 0.94, f"{'A' if case['geometry'] == 0 else 'B'}{case['seed'] - 90999}", transform=ax.transAxes, va='top', fontsize=13)
    caption = ('SIMULATION. Four matched-pixel 10-au bound-triple realizations. Red dashed lines mark injected inner amplitudes. '
               'Error bars are local statistical plus each model\'s stated external-prior uncertainty, with calibration fixed. '
               'All models impose a shared parallax; this comparison cannot establish bound-versus-field classification. '
               'The exact model frees all eight outer parameters and adds assumed independent noisy external orbital/total-mass measurements. '
               'These differing external constraints prevent interpreting a smaller residual or interval as an independent model-selection result. '
               'The best converged exact start is selected by data plus prior chi-square, never by injected recovery. '
               'Open circles retain wrong-inner-period modes. A plus marks unavailable local Gaussian uncertainty. '
               'Missing converged methods remain crosses in a lower status strip. No population or uncertainty-coverage claim follows from four cases.')
    drawing.save_figure(fig, figures, 'inner_amplitude_comparison', caption, overwrite=True)
    first = manifest['design'][0]['realization_id']
    example = out / (first + '_scene.npz')
    if not example.exists():
        return
    with np.load(example, allow_pickle=False) as z:
        t = z['t'].copy()
        truth = json.loads(str(z['truth_json']))
    cf = gm.read_in_C_functions()
    grid = np.linspace(t.min(), t.max(), 300)
    true_outer = true_outer_parameters(truth)
    true_xy = np.array(gt.keplerian_relative_orbit(grid, true_outer['period'], true_outer['phi_p'] * true_outer['period'] / (2 * np.pi),
                                                  true_outer['ecc'], true_outer['omega'], true_outer['inc'], true_outer['w'], true_outer['a_rel_mas'], cf))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), layout='constrained')
    axes[0].plot(*true_xy, color='#bd2b2b', ls='--', lw=1.4, label='Injected')
    for method, color, label in [('quadratic', '0.45', 'Quadratic'), ('exact', '#2865a3', 'Exact'), ('exact_broad', '#26735a', 'Exact, 3× wider priors')]:
        row = selected[first][method]
        if row is None:
            continue
        fit = load_fit(out / row['fit_file'])
        if method == 'quadratic':
            nb = gs._neighbor_from_parameters(fit['p'])
            xy = np.array(gt.tertiary_offset(grid, nb['dra'], nb['ddec'], nb['pmra_rel'], nb['pmdec_rel'], nb['a_rel_ra'], nb['a_rel_dec']))
        else:
            xy = kw.outer_coordinates(fit['p'], grid, cf)['relative_xy']
        axes[0].plot(*xy, color=color, lw=1.4, label=label)
        axes[1].plot(grid, np.sqrt(np.sum((xy - true_xy) ** 2, axis=0)), color=color, lw=1.4, label=label)
    axes[0].set(xlabel=r'$\Delta\alpha\cos\delta$ [mas]', ylabel=r'$\Delta\delta$ [mas]')
    axes[0].set_aspect('equal', adjustable='datalim')
    axes[0].invert_xaxis()
    axes[0].legend(loc='best', fontsize=10)
    axes[1].set(xlabel='Time from reference epoch [yr]', ylabel='Relative-path error [mas]')
    caption = ('SIMULATION. First realization only, over its observing span. Lines are conditional best-fit trajectories, not posterior draws. '
               'The right panel compares fitted relative paths with injected truth. These fitted observables are not independent predictive tests. '
               'The threefold prior check changes only external geometric-prior widths, retaining their measured centers, masses, imaging priors and pixels. '
               'No extrapolated full orbit or physical classification is validated by agreement over this arc.')
    drawing.save_figure(fig, figures, 'outer_arc_comparison', caption, overwrite=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('run')
    p.add_argument('--out', required=True)
    p.add_argument('--calibration', required=True)
    p.add_argument('--limit', type=int)
    p.add_argument('--max-nfev', type=int, default=300)
    for name in ('summary', 'plot'):
        p = sub.add_parser(name)
        p.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    if args.command == 'run':
        if args.max_nfev < 1 or (args.limit is not None and args.limit < 1):
            parser.error('Evaluation/attempt limits must be positive.')
        run(args)
    elif args.command == 'summary':
        summarize(Path(args.out).expanduser().resolve())
    else:
        plot(Path(args.out).expanduser().resolve())


if __name__ == '__main__':
    main()

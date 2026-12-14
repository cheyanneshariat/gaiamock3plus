"""Small, resumable SIMULATION experiments for sample-level Gaia fits.

This is an engineering/scientific sensitivity design, not a population sample.
No real tertiary or released DR4 window is fitted. Run serially from the repo:

    python sample_fit/readiness_validation.py plan /new/path/design.json
    python sample_fit/readiness_validation.py run /new/path/results.jsonl --calibration calibration.npz --limit 1
    python sample_fit/readiness_validation.py summary /new/path/results.jsonl

The sidecar retains the entire planned denominator even during a partial run.
One JSONL row records every attempted realization/fitter, including exceptions.
No window arrays are saved. Optional NPZ examples contain one window and
per-transit diagnostics. Source/configuration changes require a new output path.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

# Set these before importing numpy/scipy. This harness never starts worker pools.
os.environ['OMP_NUM_THREADS'] = str(min(2, max(1, int(os.environ.get('OMP_NUM_THREADS', '2')))))
for _thread_variable in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_thread_variable] = '1'

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VERSION = 'readiness-v1'
GEOMETRIES = ((150.0, 20.0), (210.0, -35.0))
FIT_CONFIGS = ('empirical_control', 'gaia_basis', 'nominal', 'calibrated', 'calibrated_quadratic')
SOURCE_FILES = ('gaiamock_samples.py', 'gaiamock_tertiary.py', 'gaiamock.py',
                'kepler_solve_astrometry.c', 'sample_fit/readiness_validation.py')


class UnsupportedScenario(RuntimeError):
    """The selected fitter cannot represent a requested branch."""


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical_json(value).encode()).hexdigest()


def source_fingerprint(root=ROOT):
    """Hash current sources, empirical inputs, and the compiled solver if present."""
    paths = list(SOURCE_FILES)
    if (root / 'sample_fit/empirical_lsf.py').is_file():
        paths.append('sample_fit/empirical_lsf.py')
    paths += ['data/main_sequence_mass_MG.txt', 'data/tertiary_centroid_bias.npz']
    paths += [str(p.relative_to(root)) for p in sorted((root / 'data').glob('gaia_edr3_lsf_*.csv'))]
    if (root / 'kepler_solve_astrometry.so').is_file():
        paths.append('kepler_solve_astrometry.so')
    return {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in paths}


def design(include_sensitivity=False):
    """48 fixed physical/control realizations, optionally 20 sensitivity scenes.

    MS/WD bound cases include Keplerian gravity, not just photometric labels.
    Their linear-neighbor fit is a deliberately misspecified recovery test.
    WD absolute magnitudes, masses and colours are independent stated assumptions.
    Synthetic scenes deliberately allow a0 and brightness to vary independently.
    """
    cases = [
        dict(scenario='bound_ms', scene='bound_triple', m3=0.6, a_outer_au=60.0, neighbour_type='main_sequence'),
        dict(scenario='bound_cool_wd', scene='bound_triple', m3=0.6, a_outer_au=60.0, neighbour_type='white_dwarf', mg3=13.5, nu3=1.24),
        dict(scenario='bound_hot_wd', scene='bound_triple', m3=0.6, a_outer_au=60.0, neighbour_type='white_dwarf', mg3=10.5, nu3=1.72),
        dict(scenario='background', scene='synthetic_light_contamination', rho=200.0, f=0.15, dplx=-4.0, pmra_rel=12.0, pmdec_rel=-7.0),
        dict(scenario='bound_curved', scene='bound_triple', m3=0.6, a_outer_au=10.0, neighbour_type='main_sequence'),
        dict(scenario='fully_blended', scene='synthetic_light_contamination', rho=30.0, f=0.3),
        dict(scenario='no_neighbor', scene='synthetic_null_neighbor', rho=200.0, f=0.0),
        dict(scenario='no_orbit', scene='synthetic_null_orbit', rho=100.0, f=0.3, a0=0.0),
    ]
    rows = []
    for case in cases:
        for geometry in range(2):
            for repeat in range(3):
                rows.append(dict(case, geometry=geometry, seed=41000 + repeat, block='core'))
    if include_sensitivity:
        slices = [('rho', 50.0), ('rho', 400.0), ('f', 0.03), ('f', 0.5),
                  ('a0', 0.2), ('a0', 3.0), ('period', 100.0), ('period', 1800.0),
                  ('lsf_stress', True), ('window', '2d')]
        for key, value in slices:
            for geometry in range(2):
                row = dict(scenario=f'sensitivity_{key}_{value}', scene='synthetic_light_contamination',
                           rho=100.0, f=0.3, geometry=geometry, seed=42000, block='sensitivity')
                row[key] = value
                if key == 'window':
                    row['g_mag'] = 12.0
                rows.append(row)
    for row in rows:
        row['realization_id'] = f"{row['scenario']}_g{row['geometry']}_s{row['seed']}"
    return rows


def make_manifest(rows, fitters, settings, sources):
    manifest = dict(version=VERSION, simulation_only=True, n_workers=1,
                    planned_realizations=len(rows), planned_attempts=len(rows) * len(fitters),
                    design=rows, fitters=list(fitters), settings=settings, source_hashes=sources,
                    limitations=[
                        'Two fixed GaiaMock scan geometries; no population/completeness interpretation.',
                        'Digitized mean EDR3 WC1 AL profiles; FOV assignment inferred from times.',
                        'Photon/read noise only; counts_for_g sets a stated photon budget, not measured Gaia counts.',
                        'Reference calibration floor enters that photon budget; correlated Gaia errors absent.',
                        'Bound scenes include outer reflex and curvature; linear/quadratic recovery assumptions are recorded per attempt.',
                        'Quadratic bound fits use an independently perturbed mass-fraction prior and an unvalidated local Taylor approximation.',
                        'Calibration covariance transfer is local and mode-conditional; it excludes alternative periods and calibration-family error.',
                        '2D sensitivity uses separable assumed AC profile; gating/saturation absent.',
                        'Independent perturbed imaging priors; colours are supplied assumed values.',
                        'Prior-free no-neighbor discovery uses matched constant window N/B; variable-photometry discovery unsupported.',
                        'BIC threshold 10 is diagnostic; false-positive calibration is incomplete.',
                    ])
    manifest['fingerprint'] = digest(manifest)
    return manifest


def prepare_output(path, manifest):
    """Create/validate sidecar before writes; refuse mismatched or duplicate rows."""
    path = Path(path)
    sidecar = Path(str(path) + '.design.json')
    path.parent.mkdir(parents=True, exist_ok=True)
    if sidecar.exists():
        old = json.loads(sidecar.read_text())
        if old != manifest:
            raise ValueError('Stale configuration/code/calibration: choose a new output path.')
    else:
        if path.exists() and path.stat().st_size:
            raise ValueError('Existing results lack a matching design sidecar.')
        with sidecar.open('x') as handle:
            json.dump(manifest, handle, indent=2, allow_nan=False)
            handle.write('\n')
    done = set()
    planned = {(r['realization_id'], fitter) for r in manifest['design'] for fitter in manifest['fitters']}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['fingerprint'] != manifest['fingerprint']:
                raise ValueError('Result fingerprint differs from its sidecar.')
            key = (row['realization_id'], row['fitter'])
            if key not in planned:
                raise ValueError(f'Unplanned attempt {key}.')
            if key in done:
                raise ValueError(f'Duplicate attempt {key}.')
            done.add(key)
    return done


def thiele_innes(a0, omega, inc, w):
    """Canonical GaiaMock order A,B,F,G; angles in radians, a0 in mas."""
    return (a0 * (math.cos(w) * math.cos(omega) - math.sin(w) * math.sin(omega) * math.cos(inc)),
            a0 * (math.cos(w) * math.sin(omega) + math.sin(w) * math.cos(omega) * math.cos(inc)),
            -a0 * (math.sin(w) * math.cos(omega) + math.cos(w) * math.sin(omega) * math.cos(inc)),
            -a0 * (math.sin(w) * math.sin(omega) - math.cos(w) * math.cos(omega) * math.cos(inc)))


def outer_reflex(relative_x, relative_y, inner_mass, tertiary_mass):
    """Inner barycentre relative to total barycentre, with the physical minus sign."""
    fraction = tertiary_mass / (inner_mass + tertiary_mass)
    return -fraction * relative_x, -fraction * relative_y


def make_scene(case, c_funcs):
    """Generate scan geometry and simulated windows; no fitted truth start.

    One-dimensional windows use 12 AL samples for G > 16 and 18 otherwise.
    Two-dimensional windows retain 18 AL samples. The digitized WC1 LSF is
    still an assumed profile for WC2 geometry, not a WC2 calibration.
    """
    import numpy as np
    from gaiamock3plus import gaiamock as gm
    from gaiamock3plus import gaiamock_tertiary as gt
    from gaiamock3plus import gaiamock_samples as gs
    if case.get('independent_streams', False):
        streams = np.random.SeedSequence([case['seed'], case['geometry']]).spawn(4)
        scan_rng, rng, prior_rng, noise_rng = [np.random.default_rng(stream) for stream in streams]
    else:
        rng = np.random.default_rng(case['seed'])
        scan_rng = rng
        prior_rng = np.random.default_rng(case['seed'] + 100000)
        noise_rng = np.random.default_rng(case['seed'] + 200000 + case['geometry'])
    ra, dec = case['sky_position'] if 'sky_position' in case else GEOMETRIES[case['geometry']]
    table = gm.get_gost_one_position(ra, dec, 'dr4')
    table = table[scan_rng.uniform(size=len(table)) > 0.1]
    psi, pf, jd = gm.fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan',
                                        'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], table)
    t = gm.rescale_times_astrometry(jd=jd, data_release='dr4')
    t, psi, pf = (np.asarray(v, float) for v in (t, psi, pf))
    period = case.get('period', 400.0)
    plx = 5.0
    m1, m2 = 0.7, 0.6
    bound = case['scene'] == 'bound_triple'
    host_mg = float(gt.main_sequence_MG(m1))
    g_mag = host_mg + 5 * np.log10(200.0 / 10) if bound else case.get('g_mag', 15.0)
    a0 = ((m1 + m2) * (period / 365.25) ** 2) ** (1 / 3) * m2 / (m1 + m2) * plx if bound else case.get('a0', 1.5)
    phi = float(rng.uniform(0, 2 * np.pi))
    ecc = case.get('ecc', 0.3)
    angles = (rng.uniform(0, 2 * np.pi), np.arccos(rng.uniform(-1, 1)), rng.uniform(0, 2 * np.pi))
    A, B, F, G = thiele_innes(a0, *angles)
    X, Y = gt._orbit_basis(t, period, phi, ecc, c_funcs)
    x_inner, y_inner = B * X + G * Y, A * X + F * Y
    pa = float(rng.uniform(0, 2 * np.pi))
    rho = case.get('rho', 100.0)
    f = case.get('f', 0.3)
    nu = (1.48, case.get('nu3', 1.36))
    astro = (0.0, 0.0, plx, 3.0, -4.0)
    nb = dict(dra=rho * np.sin(pa), ddec=rho * np.cos(pa), flux_ratio=f,
              pmra_rel=case.get('pmra_rel', 2.0), pmdec_rel=case.get('pmdec_rel', -1.0), dplx=case.get('dplx', 0.0))
    outer_info = {}
    if bound:
        m3 = case['m3']
        a_outer = case['a_outer_au']
        p_outer = np.sqrt(a_outer ** 3 / (m1 + m2 + m3)) * 365.25
        e_outer = 0.2
        # Sufficiently hierarchical even at 10 au under this coplanar screen.
        a_inner = ((m1 + m2) * (period / 365.25) ** 2) ** (1 / 3)
        stability_limit = 2.8 * (1 + m3 / (m1 + m2)) ** 0.4 * (1 + e_outer) ** 0.4 / (1 - e_outer) ** 1.2
        if a_outer / a_inner <= stability_limit:
            raise UnsupportedScenario('Outer configuration fails the stated coplanar stability screen.')
        outer_phi = float(rng.uniform(0, 2 * np.pi))
        # Use the same orbital plane for the stated coplanar stability screen.
        Ao, Bo, Fo, Go = thiele_innes(a_outer * plx, angles[0], angles[1], 0.9)
        Xo, Yo = gt._orbit_basis(np.r_[t, 0.0], p_outer, outer_phi, e_outer, c_funcs)
        rx, ry = Bo * Xo + Go * Yo, Ao * Xo + Fo * Yo
        reflex_x, reflex_y = outer_reflex(rx[:-1], ry[:-1], m1 + m2, m3)
        astro = (reflex_x, reflex_y, plx, 3.0, -4.0)
        mg3 = float(gt.main_sequence_MG(m3)) if case['neighbour_type'] == 'main_sequence' else case['mg3']
        f = float(10 ** (-0.4 * (mg3 - host_mg)))
        nb.update(dra=rx[:-1], ddec=ry[:-1], pmra_rel=0.0, pmdec_rel=0.0, flux_ratio=f)
        prior_position = (float(rx[-1]), float(ry[-1]))
        outer_info = dict(m1_msun=m1, m2_dark_msun=m2, m3_msun=m3, mg3_assumed=mg3,
                          a_outer_au=a_outer, p_outer_days=float(p_outer), outer_ecc=e_outer,
                          outer_phi_p=outer_phi, outer_A=float(Ao), outer_B=float(Bo),
                          outer_F=float(Fo), outer_G=float(Go), outer_node_rad=float(angles[0]),
                          outer_inclination_rad=float(angles[1]), outer_periastron_rad=0.9,
                          stability_screen_ratio=float(a_outer / a_inner / stability_limit),
                          model_mismatch='Keplerian outer curvature and reflex absent from fitted linear model')
    else:
        prior_position = (float(nb['dra']), float(nb['ddec']))
    window = case.get('window', '1d')
    n_samples = 12 if window == '1d' and g_mag > 16.0 else 18
    pf_ac = gs.parallax_factor_ac(t, psi, ra, dec, pf) if window == '2d' else None
    d = gs.simulate_windows(t, psi, pf, astro, (x_inner, y_inner), nb if f > 0 else None,
                            g_mag, noise_rng, colours=nu, lsf_truth=dict(gaia_edr3=True), window=window, pf_ac=pf_ac,
                            n_samples=n_samples)
    if case.get('lsf_stress'):
        # A displaced faint optical ghost, absent from the digitized/PCA family.
        # Generate photon noise from its actual mean; never inflate sigma by an LSF residual.
        ub, un = gs._positions(t, psi, pf, astro, x_inner, y_inner, nb)
        fov = d['fov'][:, None, None]
        x = d['x']
        def ghost_profile(u, star):
            return 0.97 * gs.gaia_profile(x, u[:, None, None], nu[star], fov) + 0.03 * gs.gaia_profile(x, u[:, None, None] + 180.0, nu[star], fov)
        mean = d['n_counts'] * (ghost_profile(ub, 0) + f * ghost_profile(un, 1)) + d['background']
        d['counts'] = noise_rng.poisson(mean) + gs.READ_NOISE * noise_rng.normal(size=mean.shape)
        d['sigma'] = np.sqrt(mean + gs.READ_NOISE ** 2)
    # Positive lognormal prior measurement: stated sigma is in log10 flux.
    prior = None if f == 0 else dict(
        dra=(prior_position[0] + 5.0 * prior_rng.normal(), 5.0),
        ddec=(prior_position[1] + 5.0 * prior_rng.normal(), 5.0),
        log10_f=(float(np.log10(f) + 0.2 / np.log(10) * prior_rng.normal()), float(0.2 / np.log(10))))
    truth = dict(P=period, a0=float(a0), plx=plx, dplx=nb['dplx'], f=f, eccentricity=ecc,
                 phi_p=phi, A=float(A), B=float(B), F=float(F), G=float(G),
                 g_mag=float(g_mag), colours=list(nu), scene=case['scene'],
                 n_samples=int(d['counts'].shape[-1]), n_ccd_per_transit=int(d['counts'].shape[1]),
                 n_sample_values=int(d['counts'].size), n_counts_per_ccd=float(d['n_counts']),
                 photon_budget_model=d.get('photon_budget_model', 'reference_LSF_CRB_photon_budget'),
                 window_class_assumption=('WC2 12-sample geometry; digitized WC1 EDR3 LSF assumed' if n_samples == 12 else
                                          ('WC0 2D geometry; separable AC and digitized WC1 AL LSF assumed' if window == '2d' else
                                           'WC1 18-sample geometry with digitized EDR3 WC1 LSF')),
                 random_streams=('SeedSequence(seed,geometry), separate scan/orbit/prior/noise children' if case.get('independent_streams', False) else 'legacy shared streams'),
                 lsf_truth='digitized_EDR3_plus_3percent_180mas_ghost' if case.get('lsf_stress') else 'digitized_EDR3',
                 **outer_info)
    auxiliary = dict(inner_x=x_inner, inner_y=y_inner, prior=prior,
                     true_neighbor_position_t0_mas=prior_position,
                     n_transits=len(t), scan_sha256=hashlib.sha256(np.c_[t, psi, pf].tobytes()).hexdigest())
    if bound:
        true_fraction = case['m3'] / (m1 + m2 + case['m3'])
        auxiliary['outer_mass_fraction_prior'] = (float(true_fraction + 0.05 * prior_rng.normal()), 0.05)
        truth['outer_mass_fraction'] = true_fraction
    return d, truth, auxiliary


def configure_fitter(data, name, calibration=None):
    """Configure a fresh dictionary; calibration adapter is resolved explicitly."""
    from gaiamock3plus import gaiamock_samples as gs
    d = dict(data)
    if name == 'empirical_control':
        d['lsf_model'] = gs.lsf_model('gaia_edr3')
        return d, False
    if name == 'nominal':
        return d, False
    if name == 'gaia_basis':
        d['lsf_model'] = gs.lsf_model('table', 6, fov_shift=True, fov_shape=True, basis=gs.gaia_like_basis())
        return d, True
    if name in ('calibrated', 'calibrated_quadratic'):
        if calibration is None:
            raise UnsupportedScenario('calibrated fitter requires --calibration.')
        # The calibration module belongs to the root task, not this harness.
        from gaiamock3plus.sample_fit.empirical_lsf import load_calibration
        calibrated = load_calibration(calibration)
        d['lsf_model'] = calibrated['model']
        # Target fits use the learned profile as a fixed calibration. Root task
        # propagates independent calibration draws in separate paired runs.
        return d, False
    raise ValueError(f'Unknown fitter {name}.')


def finite_json(value):
    """JSON null represents unavailable/nonfinite scalars; status explains why."""
    import numpy as np
    if isinstance(value, dict):
        return {str(k): finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [finite_json(v) for v in value]
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(value) else None
    return value


def photometry_settings(prior, requested):
    """Prior-free null discovery uses the generator's constant window flux/background.

    Variable-flux prior-free discovery remains outside the fitter's supported
    scope. The null generator here has constant N and B, so this is a matched
    constant-photometry control, with that choice recorded on every attempt.
    """
    effective = bool(requested and prior is not None)
    return dict(requested_window_photometry=bool(requested), window_photometry=effective,
                photometry_scope='profiled_per_window' if effective else 'constant_window_flux_background',
                prior_free_variable_photometry_supported=False)


def motion_settings(fitter, truth, auxiliary, observing_span_yr):
    """No trajectory is supplied to the quadratic fit; only a noisy mass ratio."""
    bound = truth.get('scene') == 'bound_triple'
    quadratic = fitter == 'calibrated_quadratic' and bound
    mode = 'quadratic' if quadratic else 'linear'
    short_arc = bound and truth['p_outer_days'] / 365.25 > 10 * observing_span_yr
    return dict(neighbor_motion=mode,
                outer_mass_fraction=auxiliary.get('outer_mass_fraction_prior') if quadratic else None,
                bound_model_mismatch=bool(bound and (not quadratic or not short_arc)),
                bound_model_assumption='unvalidated_quadratic_short_arc_approximation' if quadratic else
                                       ('linear_neighbor_omits_outer_curvature_and_reflex' if bound else 'synthetic_linear_scene'))


def calibration_uncertainty(fit, data, c_funcs, calibration, enabled, null_orbit=False):
    """Retain scalar propagation diagnostics and never serialize covariance arrays."""
    base = dict(sigma_a0_statistical_original=fit.get('sigma_a0_mas'),
                sigma_a0_statistical=fit.get('sigma_a0_mas'), sigma_a0_calibration=None,
                sigma_a0_total=None, mode_conditional=True)
    if null_orbit or fit.get('a0_mas', 0) <= 0:
        return dict(base, status='null_orbit_boundary_uncertainty_unavailable')
    if not enabled:
        return dict(base, status='propagation_disabled')
    try:
        from gaiamock3plus.sample_fit.empirical_lsf import load_calibration, propagate_calibration
        propagated = propagate_calibration(fit, data, c_funcs, load_calibration(calibration))
        for key, value in propagated.items():
            if key.startswith('sigma_') or key in ('status', 'calibration_id', 'mode_conditional'):
                if isinstance(value, (str, bool, int, float)) or value is None:
                    base[key] = value
        if 'status' not in base:
            base['status'] = 'propagation_status_unavailable'
        return base
    except Exception as error:
        return dict(base, status='propagation_error', error_type=type(error).__name__, error=str(error))


def fit_scene(data, truth, auxiliary, fitter, c_funcs, settings, calibration=None):
    import numpy as np
    from gaiamock3plus import gaiamock_samples as gs
    d, fit_shape = configure_fitter(data, fitter, calibration)
    photo_settings = photometry_settings(auxiliary['prior'], settings['window_photometry'])
    motion = motion_settings(fitter, truth, auxiliary, float(np.ptp(d.get('t', [0.0]))))
    requested = dict(prior=auxiliary['prior'], n_candidates=settings['n_candidates'], n_rounds=settings['n_rounds'],
                     period_range=tuple(settings['period_range']), fit_lsf_shape=fit_shape,
                     fit_dplx=True, window_photometry=photo_settings['window_photometry'], max_nfev=settings['max_nfev'])
    if motion['neighbor_motion'] == 'quadratic':
        requested.update(neighbor_motion='quadratic', outer_mass_fraction=motion['outer_mass_fraction'])
    supported = inspect.signature(gs.search_samples).parameters
    missing = [key for key in ('fit_dplx', 'window_photometry', 'max_nfev') if key not in supported]
    if truth['dplx'] != 0 and 'fit_dplx' in missing:
        raise UnsupportedScenario('Sample fitter lacks differential-parallax support.')
    if photo_settings['window_photometry'] and 'window_photometry' in missing:
        raise UnsupportedScenario('Sample fitter lacks per-window photometry support.')
    if 'max_nfev' in missing:
        raise UnsupportedScenario('Sample fitter lacks requested evaluation bound.')
    if motion['neighbor_motion'] == 'quadratic' and not {'neighbor_motion', 'outer_mass_fraction'} <= set(supported):
        raise UnsupportedScenario('Sample fitter lacks coupled quadratic outer-motion support.')
    requested = {key: value for key, value in requested.items() if key in supported}
    best, info = gs.search_samples(d, c_funcs, **requested)
    if best is None:
        failed_candidates = []
        for start, fit in info.get('candidates', []):
            failed_candidates.append(dict(start_P=float(start), success=bool(fit.get('success', False)),
                                          status=fit.get('optimizer_status', fit.get('status')), message=fit.get('message'),
                                          nfev=fit.get('nfev'), flags=fit.get('flags')))
        flat = info.get('no_orbit') or {}
        return finite_json(dict(status='numerical_failure', search_status=info.get('status'),
                                search_message=info.get('message'), candidates=failed_candidates,
                                null_success=bool(flat.get('success', False)), null_status=flat.get('optimizer_status', flat.get('status')),
                                null_message=flat.get('message'), null_nfev=flat.get('nfev'),
                                correct_period=False, detected_orbit=False,
                                **motion)), None, d
    names = best['names']
    p, errors = best['p'], best['errors']
    value = lambda key: float(p[names.index(key)]) if key in names else None
    error = lambda key: float(errors[names.index(key)]) if key in names else None
    estimates = dict(P=value('P'), a0=best['a0_mas'], plx=value('plx'), dplx=value('dplx'), f=best['flux_ratio'])
    uncertainty = dict(P=error('P'), a0=best['sigma_a0_mas'], plx=error('plx'), dplx=error('dplx'), f=best['sigma_flux_ratio'])
    success = bool(best.get('success', False)) and bool(info['no_orbit'].get('success', False))
    right_period = truth['a0'] > 0 and abs(estimates['P'] / truth['P'] - 1) < 0.05
    candidates = [dict(start_P=float(start), P=float(fit['p'][names.index('P')]),
                       objective=float(fit['chi2'] + fit.get('chi2_prior', 0.0)), success=bool(fit.get('success', False)),
                       status=fit.get('optimizer_status', fit.get('status')), message=fit.get('message'), nfev=fit.get('nfev'), flags=fit.get('flags'))
                  for start, fit in info['candidates']]
    row = dict(status='success' if success else 'numerical_failure', estimates=estimates, uncertainty=uncertainty,
               uncertainty_statistical=dict(uncertainty),
               correct_period=right_period, chi2_per_sample=best['chi2'] / best['n'], n_samples=best['n'],
               delta_bic=info['delta_bic'], delta_chi2=info['delta_chi2'], detected_orbit=success and info['delta_bic'] > 10,
               null_objective=info['no_orbit']['chi2'] + info['no_orbit'].get('chi2_prior', 0.0),
               null_success=bool(info['no_orbit'].get('success', False)), candidates=candidates,
               fit_status=best.get('optimizer_status', best.get('status')), fit_message=best.get('message'),
               fit_flags=best.get('flags'), scientific_status=best.get('scientific_status'),
               chi2_per_dof=best.get('chi2_per_dof'), residual_f2=best.get('residual_f2'),
               nfev=best.get('nfev'), n_profiled=best.get('n_profiled', 0),
               covariance_rank=best.get('covariance_diagnostics', {}).get('rank'),
               covariance_n_parameters=best.get('covariance_diagnostics', {}).get('n_parameters'),
               covariance_condition=best.get('covariance_diagnostics', {}).get('condition'),
               empirical_control_matches_truth=fitter == 'empirical_control' and truth['lsf_truth'] == 'digitized_EDR3',
               **motion,
               unsupported_options=missing,
               period_at_bound=bool(estimates['P'] <= settings['period_range'][0] * 1.001 or estimates['P'] >= settings['period_range'][1] * 0.999),
               partial_orbit=bool(estimates['P'] / 365.25 > np.ptp(d['t'])))
    if best.get('outer_mass_fraction') is not None:
        row['outer_mass_fraction_estimate'] = list(best['outer_mass_fraction'])
        row['relative_acceleration_mas_yr2'] = dict(ra=value('a_rel_ra'), dec=value('a_rel_dec'))
        row['relative_acceleration_uncertainty_mas_yr2'] = dict(ra=error('a_rel_ra'), dec=error('a_rel_dec'))
        row['outer_motion_validity'] = best.get('outer_motion_validity')
    if info.get('neighbor_search') is not None:
        ns = info['neighbor_search']
        nb = ns.get('best') or {}
        row['neighbor_search'] = dict(detected=bool(ns['detected']), delta_chi2=nb.get('delta_chi2'),
                                      separation_mas=float(np.hypot(nb.get('dra', np.nan), nb.get('ddec', np.nan))))
    if fitter.startswith('calibrated'):
        propagation = calibration_uncertainty(best, d, c_funcs, calibration,
                                              enabled=settings.get('propagate_calibration', True) and success,
                                              null_orbit=truth['a0'] == 0)
        row['calibration_uncertainty'] = propagation
        for key in ('sigma_a0_statistical_original', 'sigma_a0_statistical', 'sigma_a0_calibration', 'sigma_a0_total'):
            row[key] = propagation[key]
        for parameter, sigma_name in (('a0', 'sigma_a0_total'), ('plx', 'sigma_plx_total'),
                                      ('dplx', 'sigma_dplx_total'), ('f', 'sigma_flux_ratio_total')):
            total = propagation.get(sigma_name)
            if total is not None and np.isfinite(total) and total > 0:
                uncertainty[parameter] = float(total)
        row['a0_uncertainty_basis'] = 'statistical_plus_independent_calibration_local' if propagation.get('sigma_a0_total') else 'statistical_only_calibration_unavailable'
    else:
        row['a0_uncertainty_basis'] = 'statistical_only'
    row['z_statistical'] = {key: (estimates[key] - truth[key]) / sigma
                            if estimates[key] is not None and sigma is not None and sigma > 0 else None
                            for key, sigma in row['uncertainty_statistical'].items()}
    row['z'] = {key: (estimates[key] - truth[key]) / uncertainty[key]
                if estimates[key] is not None and uncertainty[key] is not None and uncertainty[key] > 0 else None
                for key in estimates}
    if truth['a0'] == 0:
        row['z']['a0'] = None
        row['z_statistical']['a0'] = None
    return finite_json(row), best, d


def save_example(path, data, truth, auxiliary, best, c_funcs):
    """One window plus transit arrays; never save the full counts/sigma cube."""
    import numpy as np
    from gaiamock3plus import gaiamock_samples as gs
    t, psi, pf, obs, err = gs.deblended_centroids(data, best['p'], c_funcs, best.get('window_photometry', False))
    raw = gs.window_centroids(data)
    model = gs.fitted_counts(best, data, c_funcs)
    reflex_xy = gs._quadratic_reflex(t, gs._neighbor_from_parameters(best['p']))
    reflex_al = reflex_xy[0] * np.sin(psi) + reflex_xy[1] * np.cos(psi)
    # First transit/CCD, including its small 2D AC strip when applicable.
    payload = dict(t=t, psi=psi, plx_factor=pf, deblended=obs, raw_deblended=obs, centroid_error=err,
                   inner_orbit_positions=obs - reflex_al, outer_reflex_corrected=obs - reflex_al, fitted_reflex_al=reflex_al,
                   raw_centroids=raw[3], raw_centroid_error=raw[4],
                   inner_x=auxiliary['inner_x'], inner_y=auxiliary['inner_y'],
                   window_x=data['x'][0, 0], window_counts=data['counts'][0, 0],
                   window_sigma=data['sigma'][0, 0], window_model=model[0, 0],
                   parameters=best['p'], parameter_names=np.array(best['names']),
                   truth_json=np.array(canonical_json(finite_json(truth))))
    if 'z' in data:
        payload['window_z'] = data['z'][0, 0]
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path, **payload)


def summarize(rows, planned_attempts, planned_fitters=None):
    """Keep overall denominator beside period-conditional uncertainty summaries."""
    import numpy as np
    result = dict(planned_attempts=planned_attempts, recorded_attempts=len(rows),
                  remaining_attempts=planned_attempts - len(rows), status_counts=dict(Counter(r['status'] for r in rows)), by_fitter={})
    fitters = planned_fitters or sorted({row['fitter'] for row in rows})
    for fitter in fitters:
        group = [r for r in rows if r['fitter'] == fitter]
        usable = [r for r in group if r['status'] == 'success']
        correct = [r for r in usable if r.get('correct_period')]
        stats = dict(planned=planned_attempts // len(fitters), recorded=len(group),
                     successful=len(usable), correct_period=len(correct), conditional_z={},
                     a0_uncertainty_basis=dict(Counter(r.get('a0_uncertainty_basis', 'unavailable') for r in correct)))
        for key in ('P', 'a0', 'plx', 'dplx', 'f'):
            z = np.array([r['z'][key] for r in correct if r.get('z', {}).get(key) is not None])
            stats['conditional_z'][key] = dict(n=len(z), mean=float(z.mean()) if len(z) else None,
                                                rms=float(np.sqrt(np.mean(z ** 2))) if len(z) else None,
                                                within_1sigma=int(np.sum(np.abs(z) <= 1)), within_3sigma=int(np.sum(np.abs(z) <= 3)))
        result['by_fitter'][fitter] = stats
    return finite_json(result)


def run(args):
    from gaiamock3plus import gaiamock as gm
    import numpy as np
    import scipy
    settings = dict(n_candidates=args.n_candidates, n_rounds=args.n_rounds,
                    period_range=[10.0, 10000.0], window_photometry=args.window_photometry,
                    propagate_calibration=args.propagate_calibration,
                    max_nfev=args.max_nfev, calibration_sha256=None,
                    runtime=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                 omp_threads=os.environ['OMP_NUM_THREADS'], blas_threads=1))
    if args.calibration:
        settings['calibration_sha256'] = hashlib.sha256(Path(args.calibration).read_bytes()).hexdigest()
    rows = design(args.include_sensitivity)
    manifest = make_manifest(rows, args.fitters, settings, source_fingerprint())
    done = prepare_output(args.output, manifest)
    selected = [r for r in rows if not args.scenario or r['scenario'] in args.scenario]
    if args.first_per_scenario:
        seen = set()
        first = []
        for case in selected:
            if case['scenario'] not in seen:
                first.append(case)
                seen.add(case['scenario'])
        selected = first
    c_funcs = gm.read_in_C_functions()
    attempted = 0
    existing_rows = [json.loads(line) for line in Path(args.output).read_text().splitlines()] if Path(args.output).exists() else []
    saved = sum('example_path' in row for row in existing_rows)
    for case in selected:
        todo = [f for f in args.fitters if (case['realization_id'], f) not in done]
        if not todo:
            continue
        scene = None
        for fitter in todo:
            if args.limit is not None and attempted >= args.limit:
                return
            start = time.monotonic()
            row = dict(realization_id=case['realization_id'], fitter=fitter, fingerprint=manifest['fingerprint'],
                       source_hash=digest(manifest['source_hashes']), config=case, simulation_only=True)
            row['fit_settings'] = photometry_settings(None if case.get('f') == 0 else {}, settings['window_photometry'])
            try:
                if scene is None:
                    scene = make_scene(case, c_funcs)
                data, truth, auxiliary = scene
                row.update(truth=truth, prior=auxiliary['prior'], n_transits=auxiliary['n_transits'], scan_sha256=auxiliary['scan_sha256'])
                row['external_outer_mass_fraction_prior'] = auxiliary.get('outer_mass_fraction_prior')
                if auxiliary.get('outer_mass_fraction_prior') is not None:
                    row['outer_mass_fraction_prior_provenance'] = 'SIMULATION independent Gaussian measurement with assumed absolute sigma 0.05'
                row['fit_settings'] = photometry_settings(auxiliary['prior'], settings['window_photometry'])
                fitted, best, fitting_data = fit_scene(data, truth, auxiliary, fitter, c_funcs, settings, args.calibration)
                row.update(fitted)
                if args.examples and saved < args.max_examples and row['status'] == 'success':
                    Path(args.examples).mkdir(parents=True, exist_ok=True)
                    example = Path(args.examples) / f"{case['realization_id']}_{fitter}.npz"
                    try:
                        save_example(example, fitting_data, truth, auxiliary, best, c_funcs)
                        row['example_path'] = str(example.resolve())
                        saved += 1
                    except Exception as error:
                        row['example_error'] = str(error)
            except UnsupportedScenario as error:
                row.update(status='unsupported', error_type=type(error).__name__, error=str(error))
            except Exception as error:
                row.update(status='error', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc(limit=5))
            row['elapsed_seconds'] = time.monotonic() - start
            with Path(args.output).open('a') as handle:
                handle.write(canonical_json(finite_json(row)) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
            attempted += 1
            print(f"{case['realization_id']} {fitter}: {row['status']} ({row['elapsed_seconds']:.1f} s)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    p = sub.add_parser('plan')
    p.add_argument('output')
    p.add_argument('--include-sensitivity', action='store_true')
    p = sub.add_parser('run')
    p.add_argument('output')
    p.add_argument('--fitters', nargs='+', choices=FIT_CONFIGS, default=['calibrated'])
    p.add_argument('--include-sensitivity', action='store_true')
    p.add_argument('--scenario', action='append')
    p.add_argument('--first-per-scenario', action='store_true', help='Select the first realization of each named scenario for an initial bounded check.')
    p.add_argument('--limit', type=int, help='Maximum new realization/fitter attempts, not a changed planned denominator.')
    p.add_argument('--calibration')
    p.add_argument('--n-candidates', type=int, default=2)
    p.add_argument('--n-rounds', type=int, default=2)
    p.add_argument('--max-nfev', type=int, default=600)
    p.add_argument('--window-photometry', action='store_true')
    p.add_argument('--propagate-calibration', action=argparse.BooleanOptionalAction, default=True,
                   help='Transfer independent calibration covariance locally after calibrated target fits (default true).')
    p.add_argument('--examples')
    p.add_argument('--max-examples', type=int, default=2)
    p = sub.add_parser('summary')
    p.add_argument('output')
    args = parser.parse_args(argv)
    if args.command == 'plan':
        path = Path(args.output)
        with path.open('x') as handle:
            json.dump(dict(version=VERSION, design=design(args.include_sensitivity)), handle, indent=2)
            handle.write('\n')
    elif args.command == 'run':
        if args.limit is not None and args.limit < 1:
            parser.error('--limit must be positive.')
        if args.n_candidates < 1 or args.n_rounds < 1 or args.max_nfev < 1:
            parser.error('Search and evaluation bounds must be positive.')
        if any(name.startswith('calibrated') for name in args.fitters) and not args.calibration:
            parser.error('The calibrated fitter requires --calibration; select --fitters empirical_control for the explicit truth-LSF control.')
        if len(set(args.fitters)) != len(args.fitters):
            parser.error('Each fitter must appear once.')
        if args.scenario and set(args.scenario) - {r['scenario'] for r in design(args.include_sensitivity)}:
            parser.error('Unknown scenario; inspect the plan first.')
        run(args)
    else:
        manifest = json.loads(Path(str(args.output) + '.design.json').read_text())
        rows = [json.loads(line) for line in Path(args.output).read_text().splitlines()]
        print(json.dumps(summarize(rows, manifest['planned_attempts'], manifest['fitters']), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()

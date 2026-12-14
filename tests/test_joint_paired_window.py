"""Independent checks of the bound tertiary's image displacement and SB2 reflex."""

import numpy as np
import pytest
from astropy import units as u
from scipy.linalg import block_diag, solve_triangular
from scipy.optimize import brentq

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.dr4_epoch_image import TIME_MODE
from gaiamock3plus import (CompanionEvidence, assess_companion, fit_gaia_source, fit_orbits,
                           load_gaia_source, predict_paired_common_rv)
from gaiamock3plus.gaiamock_observations import REFERENCE_EPOCH_JD_TCB
from gaiamock3plus.sample_fit.native_example import read_native_mock, to_native_mock


REFERENCE = dict(time_scale='TCB', reference_epoch_jd=REFERENCE_EPOCH_JD_TCB)
SOURCE_ID = np.int64(6000000000000000001)
INNER_BETA = .41  # M2 / (M1 + M2)
AU_PER_DAY_TO_KMS = (u.au/u.day).to(u.km/u.s)


def orbital_axes(orbit):
    """Periastron and quadrature unit vectors in east, north, receding axes."""
    node, inc, w = (orbit[key] for key in ('omega', 'inc', 'w'))
    node_axis = np.array([np.sin(node), np.cos(node), 0.])
    across_node = np.array([np.cos(node)*np.cos(inc), -np.sin(node)*np.cos(inc), np.sin(inc)])
    return np.stack((np.cos(w)*node_axis + np.sin(w)*across_node,
                     -np.sin(w)*node_axis + np.cos(w)*across_node))


def relative_position(day, orbit):
    """Solve Kepler's equation by bracketing each epoch independent of GaiaMock."""
    e = orbit['ecc']
    mean = 2*np.pi*np.asarray(day, float)/orbit['period'] - orbit['phi_p']
    anomaly = np.array([brentq(lambda a: a - e*np.sin(a) - m, m-1, m+1, xtol=3e-15)
                        for m in np.atleast_1d(mean)])
    xy = np.column_stack((np.cos(anomaly)-e, np.sqrt(1-e**2)*np.sin(anomaly)))
    return orbit['a_rel_mas']*xy @ orbital_axes(orbit)


def angular_velocity(day, orbit):
    """Central difference of the 3D positions, in mas/day."""
    dt = orbit['period']*1e-6
    day = np.asarray(day, float)
    return (relative_position(day+dt, orbit) - relative_position(day-dt, orbit))/(2*dt)


def outer_reflex(day, outer, parallax):
    vz = angular_velocity(day, outer)[:, 2]
    return -outer['mass_fraction']*vz/parallax*AU_PER_DAY_TO_KMS


def make_case(inclination=1.15, *, native_tables=False):
    """Generate both observables from physical positions in the triple barycenter."""
    rng = np.random.default_rng(13809)
    plx = 27.
    outer = dict(period=847., phi_p=.83, ecc=.34, omega=.71, inc=inclination,
                 w=1.17, a_rel_mas=63., mass_fraction=.27)
    total_mass = (outer['a_rel_mas']/plx)**3/(outer['period']/365.25)**2
    inner_mass = (1.-outer['mass_fraction'])*total_mass
    pin = 13.75
    inner_rel = dict(period=pin, phi_p=1.32, ecc=.12, omega=1.08, inc=1.37, w=.24,
                     a_rel_mas=plx*(inner_mass*(pin/365.25)**2)**(1./3.))
    light_fraction = .12
    photocenter = light_fraction - INNER_BETA
    axes = photocenter*inner_rel['a_rel_mas']*orbital_axes(inner_rel)
    tangent = -outer['mass_fraction']*relative_position([0.], outer)[0]
    tangent_pm = -outer['mass_fraction']*angular_velocity([0.], outer)[0]*365.25
    inner = dict(ra=1.+tangent[0], dec=-2.+tangent[1], pmra=2.+tangent_pm[0],
                 pmdec=-3.+tangent_pm[1], plx=plx, P=pin, phi_p=inner_rel['phi_p'],
                 ecc=inner_rel['ecc'], A=axes[0, 1], B=axes[0, 0], F=axes[1, 1],
                 G=axes[1, 0], log10_f=np.log10(.45), log10_N=4.6, background=18.)
    days = np.sort(rng.uniform(-800., 900., 18))
    t = days/365.25
    psi = rng.uniform(0., 2*np.pi, len(days))
    pf = rng.uniform(-1., 1., len(days))
    baseline = np.column_stack((1.+2.*t, -2.-3.*t))
    relative = relative_position(days, outer)[:, :2]
    inner_sky = baseline - outer['mass_fraction']*relative + photocenter*relative_position(days, inner_rel)[:, :2]
    tertiary_sky = baseline + (1.-outer['mass_fraction'])*relative
    scan = np.column_stack((np.sin(psi), np.cos(psi)))
    u1 = (np.sum(inner_sky*scan, axis=1) + plx*pf)[:, None, None]
    u3 = (np.sum(tertiary_sky*scan, axis=1) + plx*pf)[:, None, None]
    x = u1 + rng.uniform(-15., 15., (len(days), 8, 1)) + gs.PIX*(np.arange(12)-5.5)
    colour = (1.49, 1.32)
    photons = rng.uniform(3e4, 5e4, (len(days), 8, 1))
    background = rng.uniform(12., 22., (len(days), 8, 1))
    counts = photons*(gs.colour_profile(x, u1, colour[0]) + .45*gs.colour_profile(x, u3, colour[1])) + background
    d = dict(t=t, psi=psi, plx_factor=pf, x=x, counts=counts, sigma=np.sqrt(counts+4.5**2),
             background=background, fov=np.where(np.arange(len(t))%2, 1, 2), nu=colour, **REFERENCE)
    fixture = to_native_mock(d, SOURCE_ID)
    windows = read_native_mock(fixture)
    windows['lsf_model'] = gs.lsf_model('colour', n_modes=0)

    rv_day = np.sort(rng.uniform(-860., 960., 43))
    inst = np.where(np.arange(len(rv_day))%2, 'north', 'south')
    common = outer_reflex(rv_day, outer, plx) + np.where(inst=='north', 5.1, -8.3)
    separation = angular_velocity(rv_day, inner_rel)[:, 2]*AU_PER_DAY_TO_KMS/plx
    velocities = np.column_stack((common-INNER_BETA*separation, common+(1.-INNER_BETA)*separation))
    sigma = rng.uniform(.15, .65, (len(rv_day), 2))
    correlation = np.where(inst=='north', -.65, .55)
    cross = correlation*sigma.prod(axis=1)
    covariance = np.zeros((len(rv_day), 2, 2))
    covariance[:, 0, 0], covariance[:, 1, 1] = sigma[:, 0]**2, sigma[:, 1]**2
    covariance[:, 0, 1] = covariance[:, 1, 0] = cross
    rv = dict(t_day=rv_day, rv_kms=velocities, covariance_kms2=covariance, instrument=inst,
              source_id=str(SOURCE_ID), components=('star 1', 'star 2'), source='simulation',
              velocity_frame='barycentric', calibration_status='declared_simulation',
              contamination_status='clean', **REFERENCE)
    options = dict(inner_start=inner, outer_start=outer, mass_fraction_prior=(outer['mass_fraction'], .05),
                   total_mass_prior=(total_mass, .2), free_inner=(), free_outer=('mass_fraction',))
    return fixture if native_tables else windows, rv, options


@pytest.fixture(scope='module')
def case():
    return make_case()


def fit_case(windows, rv, options, **kwargs):
    return fit_orbits(windows=windows, paired_rv=rv, n_orbits=2, window_model='paired_rv',
                      period_bounds=(600., 1150.), window_options=options, **kwargs)


def test_source_window_and_pair_fit_ignores_parent_centroid_likelihood():
    fixture, pairs, options = make_case(native_tables=True)
    ast = fixture['astrometry_rows']
    image = fixture['image_rows']
    for key in ('scan_pos_angle', 'parallax_factor_al'):
        ast[key] = image[key]
    ast['centroid_pos_al'] = np.full((len(ast), 10), 1000.) * u.mas
    ast['centroid_pos_error_al'] = np.ones((len(ast), 10)) * u.mas
    ast['used_by_agis_al'] = np.tile([False, False]+[True]*8, (len(ast), 1))
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=ast, epoch_image=image, paired_rv=pairs,
                              image_options=dict(time_mode=TIME_MODE, window_class='wc2',
                                                 exposure_s=fixture['exposure_s'], colours=fixture['colours'],
                                                 variance_provider=fixture['variance_provider']))
    assert source['astrometry'] is not None
    response = gs.lsf_model('colour', n_modes=0)
    result = fit_gaia_source(source, window_model='paired_rv', period_bounds=(600., 1150.),
                            window_options=dict(options, lsf_model=response))
    truth = options['outer_start']
    assert result['status'] == 'conditional_joint_fit'
    assert result['used_products'] == ('epoch_image', 'paired_rv')
    assert result['supported_periods_days'] == ()
    assert result['fit']['outer']['mass_fraction'] == pytest.approx(truth['mass_fraction'], abs=5e-8)
    assert result['fit']['n_window_samples'] == len(ast)*8*12
    assert result['fit']['n_pairs'] == len(pairs['t_day'])
    assert result['fit']['chi2'] < 1e-8
    light = result['window_evidence']
    evidence = CompanionEvidence(
        source_id=SOURCE_ID, pair=('inner pair', 'tertiary'), period_days=(830., 860.),
        companion_mass_msun=(.4, .6), reference_absolute_g_mag=(6., 6.3),
        g_light_fraction=(0., .01), association_verified=True, light_kind='upper_limit',
        mass_provenance='synthetic mass interval', light_provenance='same simulated CCD windows',
        light_status=light['light_status'])
    assessment = assess_companion(result, evidence, dwarf_dimming_mag=.65)
    assert light['epoch_astrometry_role'] == 'ccd_times_and_geometry_only'
    assert assessment['status'] == 'withheld'
    assert 'light_evidence_unvalidated_or_conditional' in assessment['reasons']


def test_independent_native_images_and_sb2_reflex_select_correct_node(case):
    windows, rv, options = case
    truth = options['outer_start']
    mirrored = dict(truth, omega=truth['omega']+np.pi, w=truth['w']+np.pi,
                    mass_fraction=.34, period=truth['period']*1.013)
    result = fit_case(windows, rv, dict(options, outer_start=mirrored,
                      free_outer=('period', 'mass_fraction'), node_ambiguity='sky_only'))
    fit = result['fit']
    assert result['route'] == 'window_paired_rv'
    assert fit['outer']['period'] == pytest.approx(truth['period'], abs=2e-5)
    assert fit['outer']['mass_fraction'] == pytest.approx(truth['mass_fraction'], abs=5e-8)
    assert fit['mass_fraction'] == pytest.approx(INNER_BETA, abs=5e-8)
    np.testing.assert_allclose(fit['model_counts'], windows['counts'], atol=3e-4)
    assert fit['chi2_window'] < 1e-8 and fit['chi2_rv'] < 1e-8
    assert fit['n_window_samples'] == windows['counts'].size
    assert fit['n_pairs'] == len(rv['t_day'])
    assert fit['degrees_of_freedom'] == (windows['counts'].size - 2*len(windows['counts'])
                                         + len(rv['t_day']) - 2 - 2 - 1)
    trial = {entry['node_branch']: entry for entry in result['details']['node_trials']}
    assert trial['mirrored']['success'] and trial['supplied']['success']
    assert trial['supplied']['objective'] > trial['mirrored']['objective'] + 100.
    new_day = np.array([-1030., -500., 12., 707., 1000.])
    instruments = ['north', 'south', 'north', 'south', 'north']
    expected = outer_reflex(new_day, truth, options['inner_start']['plx'])
    expected += np.where(np.asarray(instruments)=='north', 5.1, -8.3)
    predicted = predict_paired_common_rv(fit, new_day, instruments, time_reference=REFERENCE)
    np.testing.assert_allclose(predicted, expected, atol=3e-6)


def test_original_correlated_pair_likelihood_and_component_exchange(case):
    windows, rv, options = case
    rng = np.random.default_rng(29939)
    root = np.linalg.cholesky(rv['covariance_kms2'])
    noisy = rv['rv_kms'] + (root @ rng.normal(size=rv['rv_kms'].shape)[..., None])[..., 0]
    observed = dict(rv, rv_kms=noisy)
    fit = fit_case(windows, observed, options)['fit']
    beta = fit['mass_fraction']
    outer = fit['outer']
    n = len(noisy)
    # Fit two instrument zeros and one independent separation per epoch directly
    # in the 2n original velocities, using the full block-diagonal covariance.
    design = np.zeros((2*n, 2+n))
    design[:, :2] = np.repeat(np.column_stack((rv['instrument']=='north', rv['instrument']=='south')), 2, axis=0)
    design[0::2, 2:] = -beta*np.eye(n)
    design[1::2, 2:] = (1.-beta)*np.eye(n)
    v_outer = outer_reflex(rv['t_day'], outer, options['inner_start']['plx'])
    chol = block_diag(*root)
    target = solve_triangular(chol, (noisy-v_outer[:, None]).ravel(), lower=True)
    matrix = solve_triangular(chol, design, lower=True)
    coeff = np.linalg.lstsq(matrix, target, rcond=None)[0]
    residual = target - matrix @ coeff
    from_dense_fit = (design @ coeff).reshape(n, 2) + v_outer[:, None]
    np.testing.assert_allclose(fit['predicted_component_rvs_kms'], from_dense_fit, atol=3e-7)
    assert fit['chi2_rv'] == pytest.approx(residual @ residual, rel=3e-8)
    assert fit['chi2_window'] == pytest.approx(np.sum(((windows['counts']-fit['model_counts'])/windows['sigma'])**2))
    assert fit['chi2'] == pytest.approx(fit['chi2_window'] + fit['chi2_rv'])
    assert fit['chi2_prior'] == pytest.approx(((outer['mass_fraction']-.27)/.05)**2, abs=1e-10)
    flipped = dict(observed, components=rv['components'][::-1], rv_kms=noisy[:, ::-1],
                   covariance_kms2=rv['covariance_kms2'][:, ::-1, ::-1])
    reverse = fit_case(windows, flipped, options)['fit']
    assert reverse['mass_fraction'] == pytest.approx(1.-beta, abs=2e-7)
    assert reverse['outer']['mass_fraction'] == pytest.approx(outer['mass_fraction'], abs=2e-7)
    assert reverse['chi2'] == pytest.approx(fit['chi2'], abs=1e-7)


def test_native_clock_source_identity_and_duplicate_al(case):
    windows, rv, options = case
    assert windows['native_epoch_image'] and 'reference_epoch_jd' not in windows
    assert windows['source_id'] == SOURCE_ID
    for override in [dict(source_id=str(int(SOURCE_ID)+1)), dict(time_scale='TDB'),
                     dict(reference_epoch_jd=REFERENCE_EPOCH_JD_TCB+.25)]:
        with pytest.raises(ValueError, match='source|reference|time'):
            fit_case(windows, dict(rv, **override), options)
    with pytest.raises(ValueError, match='source|int64'):
        fit_case(windows, dict(rv, source_id=float(SOURCE_ID)), options)
    for bad_clock in (dict(time_scale='TDB'), dict(REFERENCE, time_scale='TDB')):
        with pytest.raises(ValueError, match='time|clock|TCB|reference'):
            fit_case(dict(windows, **bad_clock), dict(rv, time_scale='TDB'), options)
    derived = dict(source_id=SOURCE_ID, t_ast_yr=windows['t'], psi=windows['psi'],
                   plx_factor=windows['plx_factor'], ast_obs=np.zeros_like(windows['t']),
                   ast_err=np.ones_like(windows['t']), time_reference=REFERENCE)
    with pytest.raises(ValueError, match='original windows|AL|astrometry|centroid'):
        fit_case(windows, rv, options, astrometry=derived)


def test_face_on_sky_orbit_has_no_rv_motion_or_measured_node():
    windows, rv, options = make_case(inclination=0.)
    result = fit_case(windows, rv, dict(options, node_ambiguity='sky_only'))
    fit = result['fit']
    assert fit['mass_fraction'] == pytest.approx(INNER_BETA, abs=1e-7)
    np.testing.assert_allclose(fit['predicted_common_kms'], np.where(rv['instrument']=='north', 5.1, -8.3), atol=1e-7)
    assert result['details']['node_status'] == 'tied'
    score = [entry['objective'] for entry in result['details']['node_trials']]
    assert len(score) == 2 and np.ptp(score) < 1e-8


def test_clock_translation_preserves_the_physical_prediction(case):
    windows, rv, options = case
    original = options['outer_start']
    inner = options['inner_start']
    # Translate every date, both phases and the tangent position/proper motion.
    delta = 141.125
    reference = dict(REFERENCE, reference_epoch_jd=REFERENCE_EPOCH_JD_TCB+delta)
    shifted = {key: windows[key] for key in ('counts', 'sigma', 'x', 'psi', 'plx_factor',
                                              'background', 'nu', 'lsf_model', 'source_id')}
    shifted.update(reference, t=windows['t']-delta/365.25)
    mu = original['mass_fraction']
    old_pos, new_pos = -mu*relative_position([0., delta], original)[:, :2]
    old_pm, new_pm = -mu*angular_velocity([0., delta], original)[:, :2]*365.25
    bary_pm = np.array([inner['pmra'], inner['pmdec']]) - old_pm
    sky_origin = np.array([inner['ra'], inner['dec']]) - old_pos + delta/365.25*bary_pm + new_pos
    sky_pm = bary_pm + new_pm
    shifted_inner = dict(inner, phi_p=inner['phi_p']-2*np.pi*delta/inner['P'],
                         ra=sky_origin[0], dec=sky_origin[1], pmra=sky_pm[0], pmdec=sky_pm[1])
    shifted_outer = dict(original, phi_p=original['phi_p']-2*np.pi*delta/original['period'])
    fit = fit_case(shifted, dict(rv, **reference, t_day=rv['t_day']-delta),
                   dict(options, inner_start=shifted_inner, outer_start=shifted_outer))['fit']
    assert fit['chi2_window'] < 1e-8 and fit['chi2_rv'] < 1e-8
    expected = outer_reflex(rv['t_day'], original, inner['plx']) + np.where(rv['instrument']=='north', 5.1, -8.3)
    prediction = predict_paired_common_rv(fit, rv['t_day']-delta, rv['instrument'], time_reference=reference)
    np.testing.assert_allclose(prediction, expected, atol=3e-7)


def test_velocity_pairs_without_any_separation_leave_inner_mass_fraction_unidentified(case):
    windows, rv, options = case
    common = outer_reflex(rv['t_day'], options['outer_start'], options['inner_start']['plx'])
    common += np.where(rv['instrument']=='north', 5.1, -8.3)
    coincident = dict(rv, rv_kms=np.repeat(common[:, None], 2, axis=1))
    fit = fit_case(windows, coincident, options)['fit']
    assert fit['mass_fraction_status'] == 'unidentified'
    assert fit['chi2_rv'] < 1e-8


def test_missing_transit_covariance_is_visible_and_declared_errors_are_respected(case):
    windows, rv, options = case
    assert np.unique(windows['transit_id']).size*8 == len(windows['counts'])
    fit = fit_case(windows, rv, options)['fit']
    assert 'shared_transit_covariance_unmodelled' in fit['flags']
    with pytest.raises(ValueError, match='shared|covariance|independent'):
        fit_case(dict(windows, shared_transit_sigma_mas=.35), rv, options)


def test_wrong_directed_node_requires_review_even_when_the_windows_fit(case):
    windows, rv, options = case
    geometry = options['outer_start']
    mirror = dict(geometry, omega=geometry['omega']+np.pi, w=geometry['w']+np.pi)
    result = fit_case(windows, rv, dict(options, free_outer=(), outer_start=mirror, node_ambiguity='directed'),
                      paired_mass_fraction=INNER_BETA)
    fit = result['fit']
    assert fit['chi2_window'] < 1e-8
    assert fit['chi2_rv'] > 1e4
    assert fit['conditional_residual_quality_by_observable']['rv']['excess_residuals']
    assert result['status'] == 'fit_requires_review'


def test_failed_mirror_is_retained_as_an_unfinished_trial(case):
    windows, rv, options = case
    result = fit_case(windows, rv, dict(options, free_outer=('period', 'mass_fraction'),
                      node_ambiguity='sky_only', max_nfev=2), paired_mass_fraction=INNER_BETA)
    assert result['fit']['success'] and result['status'] == 'fit_requires_review'
    assert result['details']['node_status'] == 'incomplete'
    supplied, mirrored = result['details']['node_trials']
    assert supplied['success'] and not mirrored['success']
    assert 'predicted_common_kms' not in mirrored
    assert 'predicted_component_rvs_kms' not in mirrored
    with pytest.raises(ValueError, match='failed|converge|unsuccessful|successful'):
        predict_paired_common_rv(mirrored, rv['t_day'], rv['instrument'], time_reference=REFERENCE)


def test_velocity_separations_below_the_errors_do_not_constrain_the_mass_ratio(case):
    windows, rv, options = case
    velocities = rv['rv_kms']
    common = velocities @ [1.-INNER_BETA, INNER_BETA]
    separation = 1e-4*(velocities[:, 1] - velocities[:, 0])
    weak = dict(rv, rv_kms=np.column_stack((common-INNER_BETA*separation,
                                           common+(1.-INNER_BETA)*separation)))
    options = dict(options, free_outer=())
    result = fit_case(windows, weak, options)
    fit = result['fit']
    assert result['status'] == 'fit_requires_review'
    assert fit['mass_fraction_status'] == 'weakly_constrained'
    assert fit['reported_mass_fraction'] is None and fit['mass_ratio'] is None
    endpoints = [fit_case(windows, weak, options, paired_mass_fraction=b)['fit']['chi2_rv']-fit['chi2_rv']
                 for b in (0., 1.)]
    assert max(endpoints) < .01
    np.testing.assert_allclose(fit['mass_fraction_endpoint_delta_chi2'], endpoints, atol=1e-8)


def test_outside_image_response_only_background_costs_degrees_of_freedom(case):
    windows, rv, options = case
    empty = dict(windows, x=windows['x']+1e7, counts=np.full_like(windows['counts'], 20.))
    result = fit_case(empty, rv, dict(options, free_outer=()), paired_mass_fraction=INNER_BETA)
    fit = result['fit']
    assert np.all(fit['window_photometry_rank'] == 1)
    assert fit['n_profiled_window_parameters'] == len(windows['counts'])
    assert fit['degrees_of_freedom'] == windows['counts'].size-len(windows['counts'])+len(rv['t_day'])-2
    assert result['status'] == 'fit_requires_review'


def test_velocity_scale_tracks_tertiary_mass_fraction_and_physical_axis(case):
    windows, rv, options = case
    outer, inner = options['outer_start'], options['inner_start']
    baseline = fit_case(windows, rv, dict(options, free_outer=()), paired_mass_fraction=INNER_BETA)['fit']
    # Refit the systemic velocities for deliberately incompatible fixed geometries.
    # A free spectroscopic semiamplitude could hide all three physical changes.
    changed_geometry = [(dict(outer, mass_fraction=outer['mass_fraction']/2), inner),
                        (dict(outer, a_rel_mas=outer['a_rel_mas']/2), inner),
                        (outer, dict(inner, plx=2*inner['plx']))]
    for changed_outer, changed_inner in changed_geometry:
        fixed = dict(options, free_outer=(), outer_start=changed_outer, inner_start=changed_inner)
        fit = fit_case(windows, rv, fixed, paired_mass_fraction=INNER_BETA)['fit']
        assert fit['semiamplitude_kms'] == pytest.approx(baseline['semiamplitude_kms']/2)
        assert fit['chi2_rv'] > 100.
    different_inner_beta = fit_case(windows, rv, dict(options, free_outer=()), paired_mass_fraction=.15)['fit']
    assert different_inner_beta['semiamplitude_kms'] == pytest.approx(baseline['semiamplitude_kms'])
    assert different_inner_beta['chi2_rv'] > 100.


def test_noisy_constant_inner_separation_withholds_mass_ratio(case):
    windows, rv, options = case
    common = outer_reflex(rv["t_day"], options["outer_start"], options["inner_start"]["plx"])
    common += np.where(rv["instrument"] == "north", 5.1, -8.3)
    separation = 60.
    mean = np.column_stack((common-.42*separation, common+.58*separation))
    noise = np.random.default_rng(5).normal(size=mean.shape)
    measured = mean + np.einsum("aij,aj->ai", np.linalg.cholesky(rv["covariance_kms2"]), noise)
    options = dict(options, free_outer=())
    fit = fit_case(windows, dict(rv, rv_kms=measured), options)["fit"]
    assert fit["mass_fraction_status"] == "separation_variation_unresolved"
    assert fit["status"] == "fit_requires_review"
    assert fit["mass_ratio"] is None and fit["reported_mass_fraction"] is None
    assert not np.isfinite(fit["conditional_mass_fraction_sigma"])
    assert fit["separation_variation"]["nominal_degrees_of_freedom"] == len(mean)-2


def test_chromatic_response_requires_explicit_supported_colours(case):
    windows, rv, options = case
    for colours in (None, (1.49, np.nan)):
        with pytest.raises(ValueError, match="wavenumbers"):
            fit_case(dict(windows, nu=colours), rv, options)
    tabulated = dict(windows, lsf_model=gs.lsf_model("gaia_edr3"), nu=(.9, 1.32))
    with pytest.raises(ValueError, match="outside the supported"):
        fit_case(tabulated, rv, options)
    fit = fit_case(windows, rv, options)["fit"]
    assert tuple(windows["nu"]) == fit["effective_wavenumbers_per_micron"]

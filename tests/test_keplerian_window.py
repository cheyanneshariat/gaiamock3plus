"""Exact-orbit equations and one root-scheduled bounded conditional fit.

The last test performs optimization. Agents preparing this module run the other
equation/contract tests only; the root schedules that fit with the shared budget.
"""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus.sample_fit import keplerian_window as kw


@pytest.fixture(scope='module')
def cf():
    return gm.read_in_C_functions()


def parameters():
    inner = dict(ra=0.2, dec=-0.3, plx=10.0, pmra=0.5, pmdec=-0.2,
                 P=400.0, phi_p=0.7, ecc=0.3, A=0.5, B=0.3, F=0.2, G=-0.4,
                 log10_f=np.log10(0.3), log10_N=5.0, background=15.0)
    outer = dict(period=20 * 365.25, phi_p=0.0, ecc=0.0, omega=0.0, inc=0.0,
                 w=0.0, a_rel_mas=100.0, mass_fraction=0.4)
    return inner, outer


def test_circular_exact_path_mass_conservation_and_affine_reflex_gauge(cf):
    inner, outer = parameters()
    p = kw.pack_parameters(inner, outer)
    t = np.array([-5.0, 0.0, 5.0, 10.0])
    path = kw.outer_coordinates(p, t, cf)
    expected = 100 * np.array([np.sin(2 * np.pi * t / 20), np.cos(2 * np.pi * t / 20)])
    assert np.allclose(path['relative_xy'], expected, atol=1e-10)
    assert np.allclose(path['relative_position0_mas'], [0, 100], atol=1e-10)
    assert np.allclose(path['relative_velocity0_mas_yr'], [10 * np.pi, 0], atol=1e-10)
    assert np.isclose(path['total_mass_msun'], 2.5)
    assert np.isclose(path['inner_mass_msun'], 1.5)
    assert np.isclose(path['tertiary_mass_msun'], 1.0)
    assert np.allclose(1.5 * path['reflex_barycentric_xy'] + path['neighbor_barycentric_xy'], 0, atol=1e-12)
    assert np.allclose(path['neighbor_centered_xy'] - path['reflex_centered_xy'], expected)
    assert np.allclose(path['reflex_centered_xy'][:, 1], 0, atol=1e-12)
    # Subtracting an affine common shift changes no acceleration or relative position.
    tangent = path['relative_position0_mas'][:, None] + path['relative_velocity0_mas_yr'][:, None] * t
    assert np.allclose(path['reflex_centered_xy'], -0.4 * (expected - tangent))


def test_analytic_outer_velocity_matches_independent_native_finite_difference(cf):
    inner, outer = parameters()
    outer.update(phi_p=1.2, ecc=0.6, omega=0.8, inc=1.0, w=0.4)
    p = kw.pack_parameters(inner, outer)
    path = kw.outer_coordinates(p, np.array([0.0]), cf)
    h = 1e-4
    x, y = gt.keplerian_relative_orbit(np.array([-h, h]), outer['period'],
                                      outer['phi_p'] * outer['period'] / (2 * np.pi),
                                      outer['ecc'], outer['omega'], outer['inc'], outer['w'], outer['a_rel_mas'], cf)
    velocity = np.array([x[1] - x[0], y[1] - y[0]]) / (2 * h)
    assert np.allclose(path['relative_velocity0_mas_yr'], velocity, rtol=1e-8, atol=1e-8)


def test_exact_relative_path_is_invariant_under_reference_epoch_shift(cf):
    inner, outer = parameters()
    outer.update(phi_p=0.8, ecc=0.4, omega=0.7, inc=0.9, w=1.4)
    t = np.linspace(-3, 4, 17)
    original = kw.outer_coordinates(kw.pack_parameters(inner, outer), t, cf)
    dt = 1.3
    moved = dict(outer, phi_p=outer['phi_p'] - 2 * np.pi * 365.25 * dt / outer['period'])
    shifted = kw.outer_coordinates(kw.pack_parameters(inner, moved), t - dt, cf)
    assert np.allclose(original['relative_xy'], shifted['relative_xy'], atol=1e-10)


def independent_scene(cf, two_dimensional=False):
    """Render native Keplerian positions in a physical triple-barycenter frame.

    This oracle uses native gt.keplerian_relative_orbit and direct profiles, not
    the wrapper's coordinates or counts functions. Its tangent velocity uses a
    finite difference, independent of the wrapper's analytic derivative.
    """
    inner, outer = parameters()
    outer.update(phi_p=0.8, ecc=0.3, omega=0.4, inc=0.7, w=0.9)
    t = np.linspace(-3, 3, 28)
    rng = np.random.default_rng(7421)
    psi = rng.uniform(0, 2 * np.pi, len(t))
    pf = np.sin(2 * np.pi * t + 0.3)
    pac = np.full(len(t), 0.71)
    h = 1e-4
    xx, yy = gt.keplerian_relative_orbit(np.r_[t, -h, 0.0, h], outer['period'],
                                        outer['phi_p'] * outer['period'] / (2 * np.pi),
                                        outer['ecc'], outer['omega'], outer['inc'], outer['w'], outer['a_rel_mas'], cf)
    relative = np.array([xx[:-3], yy[:-3]])
    r0 = np.array([xx[-2], yy[-2]])
    velocity = np.array([xx[-1] - xx[-3], yy[-1] - yy[-3]]) / (2 * h)
    # Convert a linear triple-barycenter baseline to the wrapper's tangent gauge.
    barycentric_baseline = np.array([inner['ra'] + inner['pmra'] * t, inner['dec'] + inner['pmdec'] * t])
    mu = outer['mass_fraction']
    for pos, vel, offset, speed in [('ra', 'pmra', r0[0], velocity[0]), ('dec', 'pmdec', r0[1], velocity[1])]:
        inner[pos] -= mu * offset
        inner[vel] -= mu * speed
    X, Y = gt._orbit_basis(t, inner['P'], inner['phi_p'], inner['ecc'], cf)
    inner_xy = np.array([inner['B'] * X + inner['G'] * Y, inner['A'] * X + inner['F'] * Y])
    binary = barycentric_baseline - mu * relative + inner_xy
    neighbor = barycentric_baseline + (1 - mu) * relative
    al = lambda xy: xy[0] * np.sin(psi) + xy[1] * np.cos(psi) + inner['plx'] * pf
    ub, un = al(binary), al(neighbor)
    x = ub[:, None, None] + (np.arange(18)[None, None, :] - 8.5) * gs.PIX
    binary_profile = gs.pixel_profile(x, ub[:, None, None])
    neighbor_profile = gs.pixel_profile(x, un[:, None, None])
    d = dict(t=t, psi=psi, plx_factor=pf, x=x, nu=None, background=15.0)
    if two_dimensional:
        ac = lambda xy: -xy[0] * np.cos(psi) + xy[1] * np.sin(psi) + inner['plx'] * pac
        vb, vn = ac(binary), ac(neighbor)
        z = vb[:, None, None] + (np.arange(12)[None, None, :] - 5.5) * gs.AC_PIX
        binary_profile = gs.ac_profile(z, vb[:, None, None])[..., :, None] * binary_profile[..., None, :]
        neighbor_profile = gs.ac_profile(z, vn[:, None, None])[..., :, None] * neighbor_profile[..., None, :]
        d.update(z=z, window='2d', plx_factor_ac=pac)
    image = 1e5 * (binary_profile + 0.3 * neighbor_profile) + 15.0
    d.update(counts=image, sigma=np.sqrt(image + gs.READ_NOISE ** 2))
    return d, inner, outer


@pytest.mark.parametrize('two_dimensional', [False, True])
def test_exact_window_equations_match_independent_barycentric_render(cf, two_dimensional):
    d, inner, outer = independent_scene(cf, two_dimensional)
    p = kw.pack_parameters(inner, outer)
    model = kw.model_counts(p, d, cf)
    assert np.allclose(model, d['counts'], atol=2e-5, rtol=1e-10)
    profiled = kw._profile_photometry(p, d, cf)
    assert np.all(profiled['rank'] == 2)
    assert np.allclose(profiled['counts'], 1e5, rtol=1e-8)
    assert np.allclose(profiled['background'], 15, atol=1e-5)


def test_imaging_priors_use_exact_R0_and_not_old_neighbor_placeholders(cf):
    inner, outer = parameters()
    p = kw.pack_parameters(inner, outer)
    prior = dict(dra=(2.0, 4.0), ddec=(100.0, 3.0))
    expected = kw.prior_residual(p, {}, cf, prior=prior, total_mass_prior=(2.5, 0.2), mass_fraction_prior=(0.4, 0.05))
    assert np.allclose(expected, [-0.5, 0, 0, 0], atol=1e-12)
    changed = p.copy()
    changed[12:16] = [1e6, -1e6, 1e6, -1e6]
    actual = kw.prior_residual(changed, {}, cf, prior=prior, total_mass_prior=(2.5, 0.2), mass_fraction_prior=(0.4, 0.05))
    assert np.array_equal(expected, actual)


def test_correlated_mass_measurement_and_circular_angle_priors(cf):
    inner, outer = parameters()
    outer['phi_p'] = 0.1
    p = kw.pack_parameters(inner, outer)
    covariance = np.array([[0.04, 0.005], [0.005, 0.0025]])
    residual = kw.prior_residual(p, {}, cf, outer_priors={'phi_p': (2 * np.pi - 0.1, 0.2)},
                                 total_mass_prior=(2.6, 0.2), mass_fraction_prior=(0.43, 0.05), mass_prior_covariance=covariance)
    assert np.isclose(residual[0], 1.0)
    difference = np.array([-0.1, -0.03])
    assert np.isclose(residual[1:] @ residual[1:], difference @ np.linalg.inv(covariance) @ difference)
    with pytest.raises(ValueError, match='diagonal'):
        kw.prior_residual(p, {}, cf, total_mass_prior=(2.6, 0.2), mass_fraction_prior=(0.43, 0.05), mass_prior_covariance=np.eye(2))


def test_packing_replaces_quadratic_fields_and_rejects_nonphysical_orbits():
    inner, outer = parameters()
    inner.update(dra=70, ddec=20, a_rel_ra=0.2, outer_mu=0.3, dplx=-0.1)
    p = kw.pack_parameters(inner, outer)
    assert np.all(p[12:16] == 0)
    assert p[gs.NAMES.index('outer_mu')] == 0
    assert p[gs.NAMES.index('dplx')] == 0
    for key, value in [('period', 0), ('a_rel_mas', -1), ('mass_fraction', 1), ('ecc', 1), ('inc', 4)]:
        with pytest.raises(ValueError):
            kw.pack_parameters(inner, dict(outer, **{key: value}))


def test_fit_preflight_requires_uncertain_mass_information_and_no_inactive_priors(cf):
    d, inner, outer = independent_scene(cf)
    with pytest.raises(ValueError, match='total_mass_prior'):
        kw.fit_keplerian_windows(d, inner, cf, outer)
    with pytest.raises(ValueError, match='fixed/inactive'):
        kw.fit_keplerian_windows(d, inner, cf, outer, total_mass_prior=(2.5, 0.3), mass_fraction_prior=(0.4, 0.05),
                                 free_outer=('period', 'mass_fraction'), outer_priors={'ecc': (0.3, 0.1)})


def test_bounded_local_fit_varies_uncertain_elements_and_labels_fixed_subset(cf):
    """ROOT SCHEDULED OPTIMIZATION: conditional fixed-angle recovery, not global inference."""
    d, inner, outer = independent_scene(cf)
    p_truth = kw.pack_parameters(inner, outer)
    path0 = kw.outer_coordinates(p_truth, np.array([0.0]), cf)
    imaging = dict(dra=(path0['relative_position0_mas'][0] + 1.0, 5.0),
                   ddec=(path0['relative_position0_mas'][1] - 1.0, 5.0), log10_f=(np.log10(0.32), 0.08))
    geometric = dict(period=(outer['period'] * 1.03, outer['period'] * 0.2), a_rel_mas=(102.0, 10.0))
    options = dict(prior=imaging, outer_priors=geometric, total_mass_prior=(2.6, 0.3),
                   mass_fraction_prior=(0.42, 0.06), free_outer=('period', 'a_rel_mas', 'mass_fraction'), max_nfev=200)
    start_outer = dict(outer, period=outer['period'] * 1.08, a_rel_mas=outer['a_rel_mas'] * 0.95, mass_fraction=0.42)
    start_inner = dict(inner, P=inner['P'] * 1.02, A=inner['A'] * 0.95)
    reference = kw.sample_residual(p_truth, d, cf, **{k: options[k] for k in ('prior', 'outer_priors', 'total_mass_prior', 'mass_fraction_prior')})
    fitted = kw.fit_keplerian_windows(d, start_inner, cf, start_outer, **options)
    assert fitted['success'], fitted['message']
    assert fitted['chi2'] + fitted['chi2_prior'] <= reference @ reference + 1e-4
    assert fitted['outer']['period'] != start_outer['period']
    assert set(fitted['fixed_outer_elements']) == set(kw.OUTER_KEYS) - set(options['free_outer'])
    assert 'fixed_outer_element_uncertainty_omitted' in fitted['flags']
    assert fitted['native_sample_model_compatible'] is False
    assert np.isfinite(fitted['sigma_a0_mas']) and fitted['sigma_a0_mas'] > 0
    result_residual = kw.sample_residual(fitted['p'], d, cf, **{k: fitted[k] for k in ('prior', 'outer_priors', 'total_mass_prior', 'mass_fraction_prior', 'window_photometry')})
    assert np.isclose(result_residual @ result_residual, fitted['chi2'] + fitted['chi2_prior'])

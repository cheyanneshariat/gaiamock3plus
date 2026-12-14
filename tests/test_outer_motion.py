"""Pure equation tests for externally constrained outer trajectories."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit.outer_motion import outer_trajectory


@pytest.fixture(scope='module')
def cf():
    return gm.read_in_C_functions()


@pytest.fixture
def orbit():
    return dict(period=365.25 * 20, Tp=0.0, ecc=0.0, omega=0.0, inc=0.0, w=0.0, a_rel_mas=100.0)


def test_circular_native_coordinates_units_and_negative_reflex(cf, orbit):
    t = np.array([0.0, 5.0, 10.0, 15.0, 20.0])
    result = outer_trajectory(t, orbit, m_inner=2.0, m3=1.0, c_funcs=cf)
    phase = 2 * np.pi * t / 20
    assert np.allclose(result['x_rel'], 100 * np.sin(phase), atol=1e-10)
    assert np.allclose(result['y_rel'], 100 * np.cos(phase), atol=1e-10)
    assert np.allclose(result['x_reflex'], -result['x_rel'] / 3)
    assert np.allclose(result['y_reflex'], -result['y_rel'] / 3)
    for coordinate in ('x', 'y'):
        assert np.allclose(result[coordinate + '_neighbor'] - result[coordinate + '_reflex'], result[coordinate + '_rel'])
        assert np.allclose(2 * result[coordinate + '_reflex'] + result[coordinate + '_neighbor'], 0, atol=1e-12)
    assert result['mass_fraction_sigma'] is None
    assert result['status'] == 'conditional_external_orbit'
    assert not result['trajectory_uncertainty_included']


def test_reference_epoch_shift_and_eccentric_periastron(cf, orbit):
    orbit.update(ecc=0.7, Tp=365.25 * 3, inc=0.8, omega=0.4, w=1.2)
    t = np.linspace(-2, 7, 17)
    result = outer_trajectory(t, orbit, 2, 1, cf)
    shifted = dict(orbit, Tp=orbit['Tp'] - 365.25 * 1.5)
    other = outer_trajectory(t - 1.5, shifted, 2, 1, cf)
    assert np.allclose(result['x_rel'], other['x_rel'], atol=1e-10)
    assert np.allclose(result['y_rel'], other['y_rel'], atol=1e-10)
    assert np.isclose(result['periastron_mas'], 30)


def test_mass_covariance_and_correlated_reflex_derivative(cf, orbit):
    mass_cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    result = outer_trajectory(np.array([0., 1., 2.]), orbit, 2, 1, cf, mass_covariance=mass_cov)
    grad = np.array([-1., 2.]) / 9
    assert np.isclose(result['mass_fraction_sigma'], np.sqrt(grad @ mass_cov @ grad))
    assert np.allclose(result['reflex_mass_fraction_derivative'], -np.array([result['x_rel'], result['y_rel']]))
    assert np.allclose(result['reflex_sigma_xy_mas'], np.abs(result['reflex_mass_fraction_derivative']) * result['mass_fraction_sigma'])


def test_kepler_distance_mass_consistency_is_reported_without_an_arbitrary_cut(cf, orbit):
    # 100 mas at 10 mas parallax is 10 au. A 20 yr orbit implies 2.5 Msun.
    result = outer_trajectory(np.array([0.]), orbit, 2, 0.5, cf, parallax_mas=10)
    assert np.isclose(result['kepler_mass_msun'], 2.5)
    assert np.isclose(result['kepler_to_supplied_mass_ratio'], 1)
    mismatch = outer_trajectory(np.array([0.]), orbit, 2, 1, cf, parallax_mas=10)
    assert np.isclose(mismatch['kepler_to_supplied_mass_ratio'], 2.5 / 3)
    assert mismatch['hierarchical_stability'] == 'not_assessed'


@pytest.mark.parametrize('key,value', [('period', 0), ('a_rel_mas', -1), ('ecc', 1), ('inc', 180), ('Tp', np.nan)])
def test_invalid_orbit_bounds(cf, orbit, key, value):
    orbit[key] = value
    with pytest.raises(ValueError):
        outer_trajectory(np.array([0.]), orbit, 2, 1, cf)


@pytest.mark.parametrize('covariance', [np.eye(3), [[1, 0.5], [0, 1]], [[1, 0], [0, -0.1]]])
def test_invalid_mass_covariance(cf, orbit, covariance):
    with pytest.raises(ValueError):
        outer_trajectory(np.array([0.]), orbit, 2, 1, cf, mass_covariance=covariance)


def test_invalid_epochs_mass_and_distance(cf, orbit):
    for epochs in ([], [[0.]], [np.nan]):
        with pytest.raises(ValueError):
            outer_trajectory(epochs, orbit, 2, 1, cf)
    for mass in (0, -1, np.nan):
        with pytest.raises(ValueError):
            outer_trajectory(np.array([0.]), orbit, 2, mass, cf)
    with pytest.raises(ValueError):
        outer_trajectory(np.array([0.]), orbit, 2, 1, cf, parallax_mas=0)


@pytest.mark.parametrize('projection', ['al', 'ac'])
def test_quadratic_sample_coordinates_have_coupled_reflex_and_relative_curvature(projection):
    from gaiamock3plus import gaiamock_samples as gs
    t = np.array([-2., -1., 0., 1., 2.])
    psi = np.linspace(0.1, 5.3, len(t))
    pf = np.linspace(-0.8, 0.9, len(t))
    astro = (0.2, -0.4, 5., 1., -2.)
    nb = dict(dra=80., ddec=-60., pmra_rel=0.5, pmdec_rel=-0.3, dplx=0.,
              a_rel_ra=0.2, a_rel_dec=-0.1, outer_mu=0.3)
    linear = dict(nb, a_rel_ra=0., a_rel_dec=0.)
    positions = gs._positions if projection == 'al' else gs._ac_positions
    project = lambda x, y: x * np.sin(psi) + y * np.cos(psi) if projection == 'al' else -x * np.cos(psi) + y * np.sin(psi)
    binary, neighbor = positions(t, psi, pf, astro, np.zeros(len(t)), np.zeros(len(t)), nb)
    binary_linear, neighbor_linear = positions(t, psi, pf, astro, 0., 0., linear)
    qx, qy = 0.5 * nb['a_rel_ra'] * t ** 2, 0.5 * nb['a_rel_dec'] * t ** 2
    assert np.allclose(binary - binary_linear, -nb['outer_mu'] * project(qx, qy))
    assert np.allclose(neighbor - neighbor_linear, (1 - nb['outer_mu']) * project(qx, qy))
    assert np.allclose((neighbor - binary) - (neighbor_linear - binary_linear), project(qx, qy))


def _quadratic_sample_scene(cf, exact_kepler=False):
    """Independently render two point sources over a short, physically bound arc."""
    from gaiamock3plus import gaiamock_samples as gs
    rng = np.random.default_rng(981)
    t = np.linspace(-2., 2., 30)
    psi = rng.uniform(0, 2 * np.pi, len(t))
    pf = np.sin(2 * np.pi * t + 0.4)
    period_yr, total_mass, parallax, mu = 200., 3., 5., 1 / 3
    a = (total_mass * period_yr ** 2) ** (1 / 3) * parallax
    inc = 0.7
    n = 2 * np.pi / period_yr
    # For Omega=w=0, circular native coordinates are x=a sin(nt)cos(i), y=a cos(nt).
    r0 = np.array([0., a])
    velocity = np.array([a * n * np.cos(inc), 0.])
    acceleration = -n ** 2 * r0
    if exact_kepler:
        native = dict(period=period_yr * 365.25, Tp=0., ecc=0., omega=0., inc=inc, w=0., a_rel_mas=a)
        trajectory = outer_trajectory(t, native, 2., 1., cf, parallax_mas=parallax)
        rel = np.array([trajectory['x_rel'], trajectory['y_rel']])
    else:
        rel = r0[:, None] + velocity[:, None] * t + 0.5 * acceleration[:, None] * t ** 2
    binary_xy, neighbor_xy = -mu * rel, (1 - mu) * rel
    ub = binary_xy[0] * np.sin(psi) + binary_xy[1] * np.cos(psi) + parallax * pf
    un = neighbor_xy[0] * np.sin(psi) + neighbor_xy[1] * np.cos(psi) + parallax * pf
    x = ub[:, None, None] + (np.arange(18)[None, None, :] - 8.5) * gs.PIX
    image = 1e5 * (gs.pixel_profile(x, ub[:, None, None]) + 0.3 * gs.pixel_profile(x, un[:, None, None])) + 15.
    d = dict(x=x, counts=image, sigma=np.sqrt(image + gs.READ_NOISE ** 2), background=15.,
             t=t, psi=psi, plx_factor=pf, nu=None)
    start = dict(ra=-mu * r0[0], dec=-mu * r0[1], plx=parallax, pmra=-mu * velocity[0], pmdec=-mu * velocity[1],
                 dra=r0[0], ddec=r0[1], pmra_rel=velocity[0], pmdec_rel=velocity[1], P=400., ecc=0.3,
                 log10_f=np.log10(0.3), log10_N=5., background=15., a_rel_ra=acceleration[0],
                 a_rel_dec=acceleration[1], outer_mu=mu)
    return d, start


def test_zero_outer_acceleration_reduces_to_existing_linear_sample_model(cf):
    from gaiamock3plus import gaiamock_samples as gs
    d, start = _quadratic_sample_scene(cf)
    p = np.array([start.get(k, 0.) for k in gs.NAMES])
    p[[gs.NAMES.index('a_rel_ra'), gs.NAMES.index('a_rel_dec')]] = 0.
    changed = p.copy()
    changed[gs.NAMES.index('outer_mu')] = 0.
    assert np.array_equal(gs.model_counts(p, d, cf), gs.model_counts(changed, d, cf))
    assert gs.NAMES[38:42] == ['dplx', 'a_rel_ra', 'a_rel_dec', 'outer_mu']
    assert gs.NAMES[42:] == gs.REL_NAMES


@pytest.mark.parametrize('mass_prior', [None, (0., .1), (1., .1), (.3, 0.), (.3, np.inf)])
def test_quadratic_sample_fit_requires_valid_external_mass_fraction(cf, mass_prior):
    from gaiamock3plus import gaiamock_samples as gs
    d, start = _quadratic_sample_scene(cf)
    with pytest.raises(ValueError, match='outer_mass_fraction'):
        gs.fit_samples(d, start, cf, orbit=False, neighbor_motion='quadratic', outer_mass_fraction=mass_prior)


def test_coupled_quadratic_fit_and_deblending_return_reflex_free_positions(cf):
    from gaiamock3plus import gaiamock_samples as gs
    d, start = _quadratic_sample_scene(cf)
    p = np.array([start.get(k, 0.) for k in gs.NAMES])
    assert np.allclose(gs.model_counts(p, d, cf), d['counts'], atol=1e-9)
    _, _, _, observed, _ = gs.deblended_centroids(d, p, remove_outer_reflex=True)
    _, _, _, raw_observed, _ = gs.deblended_centroids(d, p)
    baseline = ((start['ra'] + start['pmra'] * d['t']) * np.sin(d['psi'])
                + (start['dec'] + start['pmdec'] * d['t']) * np.cos(d['psi']) + start['plx'] * d['plx_factor'])
    assert np.allclose(observed, baseline, atol=1e-5)
    reflex = gs.gt.along_scan_separation(d['psi'], *gs._quadratic_reflex(d['t'], gs._neighbor_from_parameters(p)))
    assert np.allclose(raw_observed - observed, reflex, atol=1e-7)
    # This Gaussian mass measurement is deliberately offset from injected mu=1/3.
    mass_prior = (0.35, 0.05)
    fitted = gs.fit_samples(d, dict(start, a_rel_dec=start['a_rel_dec'] * 0.9), cf, orbit=False,
                            neighbor_motion='quadratic', outer_mass_fraction=mass_prior, max_nfev=100)
    assert fitted['success'], fitted['message']
    assert fitted['chi2'] + fitted['chi2_prior'] <= ((1 / 3 - mass_prior[0]) / mass_prior[1]) ** 2 + 1e-5
    assert fitted['prior']['outer_mu'] == mass_prior
    assert fitted['outer_motion_validity'] == 'quadratic_outer_arc_requires_validation'
    assert np.allclose(fitted['relative_acceleration_mas_yr2'],
                       fitted['p'][[gs.NAMES.index('a_rel_ra'), gs.NAMES.index('a_rel_dec')]])
    mi = gs.NAMES.index('outer_mu')
    assert 0 < fitted['p'][mi] < 1 and fitted['errors'][mi] > 0
    residual = gs.sample_residual(fitted['p'], d, cf, prior=fitted['prior'])
    assert np.isclose(residual @ residual, fitted['chi2'] + fitted['chi2_prior'])


def test_quadratic_long_arc_improves_independent_exact_kepler_images(cf):
    from gaiamock3plus import gaiamock_samples as gs
    d, start = _quadratic_sample_scene(cf, exact_kepler=True)
    linear_start = dict(start, a_rel_ra=0., a_rel_dec=0., outer_mu=0.)
    linear = gs.fit_samples(d, linear_start, cf, orbit=False, max_nfev=150)
    # No outer orbit elements or trajectory arrays enter either fitted model.
    curved = gs.fit_samples(d, linear_start, cf, orbit=False, neighbor_motion='quadratic',
                            outer_mass_fraction=(0.35, 0.05), max_nfev=150)
    assert linear['success'] and curved['success']
    assert curved['chi2'] < 0.1 * linear['chi2']
    assert curved['p'][gs.NAMES.index('a_rel_dec')] < 0  # inward relative acceleration
    assert curved['outer_mass_fraction'][0] > 0  # opposite inner reflex follows in the image model

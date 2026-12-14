"""Readiness checks: differential parallax, linear photometry and honest failure states."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs


@pytest.fixture(scope='module')
def cf():
    return gm.read_in_C_functions()


def small_scene(cf, window='1d', n=20):
    """No orbit. Independently project two linear sky tracks into pixel profiles."""
    rng = np.random.default_rng(324)
    t = np.linspace(-2.0, 2.5, n)
    psi = rng.uniform(0, 2 * np.pi, n)
    pf = np.sin(2 * np.pi * t + 0.3)
    pac = 0.7 + 0.01 * np.cos(2 * np.pi * t)
    start = dict(ra=0.2, dec=-0.3, plx=5.0, pmra=1.0, pmdec=-0.5, P=400.0, ecc=0.3,
                 dra=130.0, ddec=-90.0, pmra_rel=0.3, pmdec_rel=-0.2, log10_f=np.log10(0.3),
                 log10_N=np.log10(2e4), background=15.0, dplx=-5.0)
    bx, by = start['ra'] + t * start['pmra'], start['dec'] + t * start['pmdec']
    nx = bx + start['dra'] + t * start['pmra_rel']
    ny = by + start['ddec'] + t * start['pmdec_rel']
    ub = bx * np.sin(psi) + by * np.cos(psi) + start['plx'] * pf
    un = nx * np.sin(psi) + ny * np.cos(psi) + (start['plx'] + start['dplx']) * pf
    x = ub[:, None, None] + (np.arange(18)[None, None, :] - 8.5) * gs.PIX + rng.normal(0, 10, (n, 1, 1))
    pb = gs.pixel_profile(x, ub[:, None, None])
    pn = gs.pixel_profile(x, un[:, None, None])
    d = dict(x=x, t=t, psi=psi, plx_factor=pf, background=15.0, nu=None)
    if window == '2d':
        vb = -bx * np.cos(psi) + by * np.sin(psi) + start['plx'] * pac
        vn = -nx * np.cos(psi) + ny * np.sin(psi) + (start['plx'] + start['dplx']) * pac
        z = vb[:, None, None] + (np.arange(12)[None, None, :] - 5.5) * gs.AC_PIX
        pb = gs.ac_profile(z, vb[:, None, None])[..., :, None] * pb[..., None, :]
        pn = gs.ac_profile(z, vn[:, None, None])[..., :, None] * pn[..., None, :]
        d.update(z=z, plx_factor_ac=pac, window='2d')
    d['counts'] = 2e4 * (pb + 0.3 * pn) + 15.0
    d['sigma'] = np.sqrt(d['counts'] + gs.READ_NOISE ** 2)
    return d, start


@pytest.mark.parametrize('window', ['1d', '2d'])
def test_differential_parallax_matches_independent_two_star_projection(cf, window):
    d, start = small_scene(cf, window)
    p = np.array([start.get(k, 0.0) for k in gs.NAMES])
    assert gs.NAMES[16:19] == ['log10_f', 'log10_N', 'background']
    assert gs.NAMES[38] == 'dplx' and len(gs.SCALE) == len(gs.NAMES)
    assert np.allclose(gs.model_counts(p, d, cf), d['counts'], atol=1e-10)
    _, _, _, deblended, _ = gs.deblended_centroids(d, p)
    expected = ((start['ra'] + d['t'] * start['pmra']) * np.sin(d['psi'])
                + (start['dec'] + d['t'] * start['pmdec']) * np.cos(d['psi']) + start['plx'] * d['plx_factor'])
    assert np.allclose(deblended, expected, atol=1e-5)
    p[gs.NAMES.index('dplx')] = 0.0
    assert np.max(np.abs(gs.model_counts(p, d, cf) - d['counts'])) > 0.1


def test_nonzero_dplx_requires_opt_in_and_inactive_width_rejected(cf):
    d, start = small_scene(cf)
    with pytest.raises(ValueError, match='fit_dplx=True'):
        gs.fit_samples(d, start, cf, orbit=False)
    start['dplx'] = 0.0
    d['nu'] = (1.4, 1.4)
    with pytest.raises(ValueError, match='fit_lsf'):
        gs.fit_samples(d, start, cf, fit_lsf=True)


@pytest.mark.parametrize('bad', ['nan', 'zero_sigma', 'shape'])
def test_invalid_window_arrays_fail_before_optimization(cf, bad):
    d, start = small_scene(cf)
    if bad == 'nan':
        d['counts'][0, 0, 0] = np.nan
    elif bad == 'zero_sigma':
        d['sigma'][0, 0, 0] = 0
    else:
        d['psi'] = d['psi'][:, None]
    with pytest.raises(ValueError):
        gs.fit_samples(d, start, cf)


def test_background_parallax_fit_recovers_shared_and_field_star_cases(cf):
    for dplx in (0.0, -5.0, 3.0):
        d, start = small_scene(cf)
        start['dplx'] = dplx
        p = np.array([start.get(k, 0.0) for k in gs.NAMES])
        d['counts'] = gs.model_counts(p, d, cf)
        shifted = dict(start, dplx=dplx + 0.2, dra=start['dra'] + 0.1)
        fit = gs.fit_samples(d, shifted, cf, orbit=False, fit_dplx=True, max_nfev=100)
        assert fit['success'], fit['message']
        assert abs(fit['p'][gs.NAMES.index('dplx')] - dplx) < 1e-4
        assert np.max(np.abs(gs.fitted_counts(fit, d, cf) - d['counts'])) < 1e-3
        assert np.isnan(fit['errors'][5])  # no orbit: no precise-looking period error


@pytest.mark.parametrize('window', ['1d', '2d'])
def test_profiled_window_photometry_recovers_different_electron_levels(cf, window):
    d, start = small_scene(cf, window, n=12)
    p = np.array([start.get(k, 0.0) for k in gs.NAMES])
    unit = p.copy()
    unit[17:19] = 0.0
    profile = gs.model_counts(unit, d, cf)
    counts = np.linspace(8e3, 3e4, 12)[:, None]
    background = np.linspace(5.0, 40.0, 12)[:, None]
    d['counts'] = gs._window_expand(d, counts) * profile + gs._window_expand(d, background)
    photo = gs._profile_window_photometry(p, d, cf)
    assert np.all(photo['rank'] == 2)
    assert np.allclose(photo['counts'], counts, rtol=1e-11)
    assert np.allclose(photo['background'], background, atol=1e-9)
    fit = gs.fit_samples(d, start, cf, orbit=False, fit_dplx=True, window_photometry=True, max_nfev=100)
    assert fit['success'], fit['message']
    assert fit['n_profiled'] == 24 and fit['n_free'] == fit['n_optimized'] + 24
    assert np.allclose(gs.fitted_counts(fit, d, cf), d['counts'], atol=1e-3)
    assert np.allclose(fit['model_counts'], gs.fitted_counts(fit, d, cf))
    residual = gs.sample_residual(fit['p'], d, cf, fit['prior'], window_photometry=True)
    assert np.isclose(residual @ residual, fit['chi2'] + fit['chi2_prior'], atol=1e-8)
    assert np.all(fit['window_counts_error'] > 0)


def test_column_normalized_covariance_detects_true_rank_and_respects_units():
    rng = np.random.default_rng(14)
    jac = rng.normal(size=(40, 3))
    cov, diag = gs._scaled_covariance(jac)
    unit_change = np.array([1e-12, 1.0, 1e12])
    altered, alt_diag = gs._scaled_covariance(jac * unit_change)
    assert diag['rank'] == alt_diag['rank'] == 3
    assert np.allclose(altered * unit_change[:, None] * unit_change[None, :], cov)
    _, singular = gs._scaled_covariance(np.c_[jac[:, 0], 2 * jac[:, 0], np.zeros(40)])
    assert singular['rank'] == 1
    assert not np.any(singular['identifiable'])


def test_profiled_covariance_matches_explicit_linear_nuisance_schur_complement(cf):
    d, start = small_scene(cf, n=12)
    fit = gs.fit_samples(d, start, cf, orbit=False, fit_dplx=True, window_photometry=True, max_nfev=100)
    assert fit['success']
    p = fit['p'].copy()
    free = fit['free_indices']
    # Derive the full physical-image Jacobian at fixed fitted N_w/B_w.
    columns = []
    for i in free:
        h = 1e-5 * max(abs(p[i]), 1.0)
        plus, minus = p.copy(), p.copy()
        plus[i] += h
        minus[i] -= h
        fplus, fminus = dict(fit, p=plus), dict(fit, p=minus)
        columns.append(((gs.fitted_counts(fplus, d, cf) - gs.fitted_counts(fminus, d, cf)) / (2 * h) / d['sigma']).ravel())
    unit = p.copy()
    unit[17:19] = 0.0
    profile = gs.model_counts(unit, d, cf)
    for w in range(len(d['t'])):
        for coefficient in (profile[w, 0], np.ones(profile.shape[-1])):
            column = np.zeros_like(profile)
            column[w, 0] = coefficient / d['sigma'][w, 0]
            columns.append(column.ravel())
    full_cov, diagnostic = gs._scaled_covariance(np.array(columns).T)
    assert diagnostic['rank'] == len(columns)
    assert np.allclose(fit['covariance'][np.ix_(free, free)], full_cov[:len(free), :len(free)], rtol=3e-3, atol=1e-7)
    assert np.allclose(fit['window_counts_error'].ravel(), np.sqrt(np.diag(full_cov)[len(free)::2]), rtol=3e-3)


@pytest.mark.parametrize('all_failed', [False, True])
def test_failed_period_candidate_cannot_be_selected(monkeypatch, cf, all_failed):
    d, _ = small_scene(cf)
    p = np.zeros(len(gs.NAMES))
    p[5], p[7], p[16], p[17], p[18] = 200, 0.3, -1, 4, 15
    observations = d['t'], d['psi'], d['plx_factor'], np.zeros(len(d['t'])), np.ones(len(d['t']))
    monkeypatch.setattr(gs, 'window_centroids', lambda data: observations)
    monkeypatch.setattr(gs, 'deblended_centroids', lambda *args: observations)
    monkeypatch.setattr(gs, '_period_candidates', lambda *args: [(100.0, 0.0, 0.3), (200.0, 0.0, 0.3)])
    monkeypatch.setattr(gm, 'get_astrometric_chi2', lambda *args: (0.0, np.zeros(9)))

    def fake_fit(data, start, funcs, orbit=True, **kwargs):
        pp = p.copy()
        pp[5] = start.get('P', 200)
        success = not orbit or (not all_failed and pp[5] == 200)
        return dict(p=pp, success=success, message='converged' if success else 'evaluation limit', nfev=2,
                    chi2=20.0 if not orbit else 0.0 if not success else 10.0, chi2_prior=0.0,
                    n_free=10 if not orbit else 17, n=data['counts'].size)

    monkeypatch.setattr(gs, 'fit_samples', fake_fit)
    best, info = gs.search_samples(d, cf, prior={'dra': (130., 5.), 'ddec': (-90., 5.)}, n_rounds=1)
    if all_failed:
        assert best is None and info['status'] == 'all_orbit_candidates_failed'
        assert np.isnan(info['delta_bic'])
    else:
        assert best['p'][5] == 200 and best['success']
        assert info['period_alternatives'][0]['message'] == 'evaluation limit'
    assert len(info['candidates']) == 2 and not info['candidates'][0][1]['success']


def test_prior_free_2d_has_explicit_unsupported_outcome(cf):
    d, _ = small_scene(cf, '2d')
    with pytest.raises(NotImplementedError, match='1D'):
        gs.find_neighbor(d, cf)


def test_per_fov_nominal_profiles_and_negative_calibration_guard():
    grid = gs._GRID01
    a = np.exp(-0.5 * (grid / 80.0) ** 2)
    b = np.exp(-0.5 * ((grid - 15.0) / 95.0) ** 2)
    basis = dict(nu=np.array([1.4]), nominal=np.array([(a + b) / 2]),
                 nominal_fov=np.array([[a], [b]]), modes=np.empty((0, len(grid))))
    model = gs.lsf_model('table', basis=basis)
    assert np.array_equal(gs._table_nominal(model, 1.4, 1), a)
    assert np.array_equal(gs._table_nominal(model, 1.4, 2), b)
    basis['nominal_fov'][0, 0, 0] = -0.1
    with pytest.raises(ValueError, match='nonnegative'):
        gs.lsf_model('table', basis=basis)


def test_twelve_sample_simulator_shape_and_reference_centroid_error():
    t = np.linspace(-1., 1., 8)
    psi = np.linspace(0., 5., 8)
    pf = np.sin(2 * np.pi * t)
    zeros = np.zeros(len(t))
    d = gs.simulate_windows(t, psi, pf, (0., 0., 5., 1., -1.), (zeros, zeros), None,
                            17.5, np.random.default_rng(28), n_samples=12)
    assert d['counts'].shape == (len(t), gs.N_CCD, 12)
    assert d['x'].shape == d['counts'].shape and d['n_samples'] == 12
    assert d['photon_budget_model'] == 'finite_reference_profile_CRB_matched_to_gaiamock'
    x = (np.arange(12) - 5.5) * gs.PIX
    profile = gs.pixel_profile(x, 0.)
    derivative = (gs.pixel_profile(x, .01) - gs.pixel_profile(x, -.01)) / .02
    photons = d['n_counts']
    error = 1 / np.sqrt(np.sum((photons * derivative) ** 2 / (photons * profile + d['background'] + gs.READ_NOISE ** 2)))
    assert np.isclose(error, gm.al_uncertainty_per_ccd_interp(17.5), rtol=1e-10)


def test_eighteen_sample_default_matches_explicit_choice_bit_for_bit():
    t = np.linspace(-1., 1., 8)
    psi = np.linspace(0., 5., 8)
    pf = np.sin(2 * np.pi * t)
    zeros = np.zeros(len(t))
    args = (t, psi, pf, (0., 0., 5., 1., -1.), (zeros, zeros), None, 15.)
    implicit = gs.simulate_windows(*args, np.random.default_rng(18))
    explicit = gs.simulate_windows(*args, np.random.default_rng(18), n_samples=18)
    for key in ('x', 'counts', 'sigma'):
        assert np.array_equal(implicit[key], explicit[key])
    assert implicit['n_counts'] == explicit['n_counts']


def test_twelve_sample_noiseless_single_star_centroid():
    t = np.linspace(-1.5, 1.5, 12)
    psi = np.linspace(.1, 5.8, len(t))
    pf = np.sin(2 * np.pi * t + .2)
    observed = (1.3 + .4 * t) * np.sin(psi) + (-.7 - .2 * t) * np.cos(psi) + 5 * pf
    x = observed[:, None, None] + (np.arange(12)[None, None, :] - 5.5) * gs.PIX + 13.
    counts = 2e4 * gs.pixel_profile(x, observed[:, None, None]) + 15.
    d = dict(t=t, psi=psi, plx_factor=pf, x=x, counts=counts, sigma=np.sqrt(counts + gs.READ_NOISE ** 2),
             background=15., nu=None, n_samples=12)
    _, _, _, fitted, error = gs.window_centroids(d)
    assert np.allclose(fitted, observed, atol=1e-7)
    assert np.all(np.isfinite(error) & (error > 0))


def test_twelve_sample_background_star_fit_with_profiled_window_photometry(cf):
    # Crop independently rendered detector samples; do not renormalize either star.
    d, start = small_scene(cf, n=16)
    for key in ('x', 'counts', 'sigma'):
        d[key] = d[key][..., 3:15].copy()
    d['n_samples'] = 12
    throughput = np.linspace(.8, 1.2, len(d['t']))[:, None, None]
    background = np.linspace(8., 25., len(d['t']))[:, None, None]
    d['counts'] = throughput * (d['counts'] - 15.) + background
    d['sigma'] = np.sqrt(d['counts'] + gs.READ_NOISE ** 2)
    d['background'] = background
    fitted = gs.fit_samples(d, dict(start, dplx=-4.9), cf, orbit=False, fit_dplx=True,
                            window_photometry=True, max_nfev=100)
    assert fitted['success'], fitted['message']
    assert abs(fitted['p'][gs.NAMES.index('dplx')] + 5.) < 1e-4
    assert np.allclose(gs.fitted_counts(fitted, d, cf), d['counts'], atol=1e-3)
    assert np.allclose(fitted['window_counts'].ravel(), 2e4 * throughput.ravel(), rtol=1e-5)
    assert np.allclose(fitted['window_background'].ravel(), background.ravel(), atol=1e-3)
    _, _, _, deblended, _ = gs.deblended_centroids(d, fitted['p'], cf, window_photometry=True)
    expected = ((start['ra'] + d['t'] * start['pmra']) * np.sin(d['psi'])
                + (start['dec'] + d['t'] * start['pmdec']) * np.cos(d['psi']) + start['plx'] * d['plx_factor'])
    assert np.allclose(deblended, expected, atol=1e-4)


@pytest.mark.parametrize('window,count', [('1d', 11), ('1d', 12.5), ('2d', 12)])
def test_unsupported_sample_counts_fail_explicitly(window, count):
    with pytest.raises(ValueError, match='samples'):
        gs.counts_for_g(15., window=window, n_samples=count)
    with pytest.raises(ValueError, match='samples'):
        gs.simulate_windows(np.array([0.]), np.array([0.]), np.array([0.]), (0., 0., 5., 0., 0.),
                            (np.array([0.]), np.array([0.])), None, 15., np.random.default_rng(5),
                            window=window, n_samples=count)

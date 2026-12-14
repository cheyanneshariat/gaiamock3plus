import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_window_scene as gt

CF = gm.read_in_C_functions()
def test_default_window_rule():
    assert [gt.default_window(g) for g in (8.0, 12.9, 13.0, 16.0, 16.1, 19.0)] == ['2d', '2d', 18, 18, 12, 12]


def test_2d_bias_needs_across_scan_offsets():
    with pytest.raises(ValueError):
        gt.centroid_bias([100.0], 0.3, window='2d')
    with pytest.raises(ValueError):
        gt.centroid_bias([100.0], 0.3, model='lindegren', window='2d', ac_mas=[0.0])


def test_2d_bias_symmetry_and_limits():
    s, ac = np.array([40.0, 150.0, 333.0]), np.array([0.0, 210.0, -640.0])
    b = gt.centroid_bias(s, 0.3, window='2d', ac_mas=ac)
    assert np.allclose(gt.centroid_bias(-s, 0.3, window='2d', ac_mas=ac), -b)            # antisymmetric in s
    assert np.allclose(gt.centroid_bias(s, 0.3, window='2d', ac_mas=-ac), b)             # symmetric in ac
    assert np.all(gt.centroid_bias([100.0, 2600.0], 0.3, window='2d', ac_mas=[3100.0, 0.0]) == 0.0)   # beyond the grid
    small = gt.centroid_bias([5.0], 0.001, window='2d', ac_mas=[0.0])[0]
    assert np.isclose(small, gt.centroid_bias([5.0], 0.002, window='2d', ac_mas=[0.0])[0] / 2)       # below the grid: proportional to f


def test_2d_bias_is_smaller_than_1d_off_axis():
    """Step-3 result in the fitter's table: a neighbour 500 mas away at the scan angle where it is 80 mas along scan pulls much less in
    the 2D windows of G < 13 than in the 1D table that was used before."""
    s, ac = 80.0, np.sqrt(500.0 ** 2 - 80.0 ** 2)
    two_d = gt.centroid_bias([s], 0.3, window='2d', ac_mas=[ac])[0]
    one_d = gt.centroid_bias([s], 0.3, window=18)[0]
    assert 0 < two_d < 0.3 * one_d


def test_2d_table_matches_window_model():
    """Linear interpolation of the 2D table against the direct gaiamock_window fit (same 4 x 4 phases) at off-grid points. Measured over
    random points (table v4, smooth settings): near the pull peak (f 0.05-0.4) max 0.07 mas, rms 0.016; f > 0.4 max 0.12 mas (2.8 %),
    rms 0.02 (work/06_window_model README)."""
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src', 'gaiamock3plus', 'tertiary_validation'))
    import make_bias_table_2d as mb
    rng = np.random.default_rng(12)
    s, ac, f = rng.uniform(0, 600, 20), rng.uniform(0, 1500, 20), 10 ** rng.uniform(-2.5, 0, 20)
    table = np.array([gt.centroid_bias([si], fi, window='2d', ac_mas=[ai])[0] for si, ai, fi in zip(s, ac, f)])
    direct = (mb.ccd_pull(s, ac, f, 'AF1', 'diffraction') + 8 * mb.ccd_pull(s, ac, f, 'AF2-9', 'diffraction')) / 9
    err = np.abs(table - direct)
    assert np.all(err[f <= 0.4] < 0.1)
    assert np.all(err[f > 0.4] < 0.1 + 0.02 * np.abs(direct[f > 0.4]))


# ---------------------------------------------------------------------------------------------------------------- several neighbours (window model)
def _scene_data(n_tr=60, seed=4):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-2.7, 2.7, n_tr))
    psi = rng.uniform(0, 2 * np.pi, n_tr)
    pf = rng.uniform(-1, 1, n_tr)
    return t, psi, pf


def test_scene_pull_matches_table_for_one_neighbour():
    """One neighbour: the window-model pull of the scene fitter (cubic LSF, smooth start, 4 phases) agrees with the 1D table to a few per cent
    away from the two-solution regime (f = 0.2, |s| >= 150 mas or small s)."""
    t, psi, pf = _scene_data()
    nb = [dict(dra=210.0, ddec=-130.0, flux_ratio=0.2)]
    _, pull = gt.add_neighbours_to_epoch_astrometry(t, psi, pf, np.zeros(len(t)), nb, window=18)
    s = gt.along_scan_separation(psi, 210.0, -130.0)
    ac = gt.across_scan_separation(psi, 210.0, -130.0)
    from gaiamock3plus import gaiamock_window as gw
    table = np.array([gt.centroid_bias([si], 0.2 * gw.relative_ac_flux(ai), window=18)[0] for si, ai in zip(s, ac)])
    assert np.max(np.abs(pull - table)) < 0.05 * np.abs(table).max() + 0.02


def test_random_phase_injection_scatters_around_the_mean():
    t, psi, pf = _scene_data(n_tr=40)
    nbs = [dict(dra=120.0, ddec=40.0, flux_ratio=0.5), dict(dra=-300.0, ddec=200.0, flux_ratio=0.2)]
    _, mean_pull = gt.add_neighbours_to_epoch_astrometry(t, psi, pf, np.zeros(len(t)), nbs)
    draws = np.array([gt.add_neighbours_to_epoch_astrometry(t, psi, pf, np.zeros(len(t)), nbs, random_phases=np.random.default_rng(k))[1] for k in range(12)])
    assert np.all(np.abs(draws.mean(0) - mean_pull) < 0.5 + 4 * draws.std(0) / np.sqrt(12))
    assert draws.std(0).max() > 0.05                                   # the phase scatter is in the data


def test_scene_fit_recovers_two_neighbours_without_orbit():
    """5-parameter model + two neighbours (window model), noise-free data with the phase-mean pull: neighbour positions and fluxes recovered
    within 3 sigma of the fit (the fit's errors include the phase spread, so the offset priors still pull a little)."""
    t, psi, pf = _scene_data(n_tr=60, seed=7)
    nbs = [dict(dra=180.0, ddec=-90.0, flux_ratio=0.3), dict(dra=-250.0, ddec=320.0, flux_ratio=0.15)]
    eta = 2.0 * np.sin(psi) - 1.0 * np.cos(psi) + 3.0 * t * np.sin(psi) - 4.0 * t * np.cos(psi) + 5.0 * pf
    obs, _ = gt.add_neighbours_to_epoch_astrometry(t, psi, pf, eta, nbs)
    priors = [dict(dra=(nb['dra'] + 4.0, 5.0), ddec=(nb['ddec'] - 4.0, 5.0), flux_ratio=(nb['flux_ratio'] * 1.15, 0.2 * nb['flux_ratio'])) for nb in nbs]
    fit = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, np.full(len(t), 0.05), CF, priors, orbit=False, window=18)
    for nb, fb in zip(nbs, fit['neighbours']):          # priors are 4 mas / 15 % off: the fit must come back within 3 of its own sigmas
        for key in ('dra', 'ddec'):
            assert abs(fb['values'][key] - nb[key]) < 3 * fb['errors'][key]
        assert abs(fb['values']['flux_ratio'] - nb['flux_ratio']) < 3 * fb['values']['flux_ratio_err']
    assert np.allclose(fit['theta'][:5], [2.0, -1.0, 5.0, 3.0, -4.0], atol=0.05)


def test_scene_model_rejects_unsupported_options():
    t, psi, pf = _scene_data(n_tr=20)
    pr = [dict(dra=(100.0, 5.0), ddec=(0.0, 5.0), flux_ratio=(0.2, 0.04))]
    with pytest.raises(ValueError):
        gt.fit_orbital_solution_with_tertiary(t, psi, pf, np.zeros(20), np.ones(20), CF, pr, orbit=False, coupling=(2.0, 0.1))
    with pytest.raises(ValueError):
        gt.fit_orbital_solution_with_tertiary(t, psi, pf, np.zeros(20), np.ones(20), CF, pr, orbit=False, bias_model='lindegren')


@pytest.mark.skipif(not os.environ.get('GAIAMOCK_SLOW_TESTS') or not HAS_SCANS, reason='slow (~1-2 min): set GAIAMOCK_SLOW_TESTS=1')
def test_backward_cascade_finds_a_bright_field_star():
    """Binary (P = 400 d, a0 = 1.5 mas, G = 15) with a bright field star (f = 0.4 at 150 mas, dplx = -4 mas, relative motion ~5 mas/yr) and a
    faint bound neighbour: the backward cascade keeps the right period, calls the field star unbound and the bound one bound."""
    np.random.seed(77)
    t, psi, pf, obs, err = gm.predict_astrometry_binary_in_terms_of_a0(ra=150., dec=20., parallax=5., pmra=3., pmdec=-4., period=400., Tp=10., ecc=0.3,
                                                                      omega=1., inc=1., w=0.5, a0_mas=1.5, phot_g_mean_mag=15., data_release='dr4', c_funcs=CF)
    x1, y1 = gt.keplerian_relative_orbit(t, 400., 10., 0.3, 1., 1., 0.5, 1.5, CF)
    nbs = [dict(dra=120.0, ddec=-90.0, flux_ratio=0.4, pmra_rel=4.0, pmdec_rel=-3.0, dplx=-4.0),
           dict(dra=-300.0, ddec=420.0, flux_ratio=0.08, pmra_rel=0.5, pmdec_rel=0.3)]
    obs, _ = gt.add_neighbours_to_epoch_astrometry(t, psi, pf, obs, nbs, (x1, y1), 18, random_phases=np.random.default_rng(3))
    priors = [dict(dra=(nb['dra'] + 3.0, 5.0), ddec=(nb['ddec'] - 3.0, 5.0), flux_ratio=(nb['flux_ratio'], 0.2 * nb['flux_ratio'])) for nb in nbs]
    gt.SCENE_FIT['two_stage'] = True
    try:
        fit, key, _ = gt.fit_neighbour_cascade(t, psi, pf, obs, err, CF, priors, window=18, strategy='backward')
    finally:
        gt.SCENE_FIT['two_stage'] = False
    assert abs(fit['theta'][5] / 400.0 - 1) < 0.05
    assert fit['unbound'] == [0]
    assert abs(fit['a0_mas'] - 1.5) < 4 * fit['sigma_a0_mas']


def test_gaia_parallax_prior_row():
    """a neighbour's Gaia parallax is a prior row on the FITTED binary parallax (linear column 4): residual (m - dplx_k - plx) / s;
    a bound neighbour (dplx = 0) pays (m - plx)^2 / s^2, so it also informs the binary's parallax"""
    data = dict(nb_parallax=[(1, 1.0, 0.2)])
    d = dict(neighbours=[dict(dplx=0.0), dict(dplx=-3.0)])
    R, tg = gt._lin_prior(9, True, False, data, d, 'linear')
    assert R.shape == (1, 9) and np.isclose(R[0, 4], 5.0) and np.count_nonzero(R) == 1
    assert np.isclose(tg[0] - R[0] @ np.array([0, 0, 0, 0, 4.0, 0, 0, 0, 0]), 0.0)        # plx = 4, dplx = -3: plx_nb = 1, no cost
    R0, tg0 = gt._lin_prior(9, True, False, data, dict(neighbours=[dict(dplx=0.0), dict(dplx=0.0)]), 'linear')
    assert np.isclose((tg0[0] - R0[0] @ np.array([0, 0, 0, 0, 5.0, 0, 0, 0, 0])) ** 2, 400.0)   # bound at plx 5: (1 - 5)^2 / 0.04
    assert gt._lin_prior(9, True, False, dict(), d, 'linear') == (None, None)
    assert np.isclose(gt._bound_parallax_penalty(dict(dplx=(-4.0, 0.5))), 64.0)
    assert gt._bound_parallax_penalty(dict(parallax=(1.0, 0.2))) == 0.0
    assert gt._bound_parallax_penalty(dict(dplx=(0.0, np.inf))) == 0.0


def test_gaia_parallax_prior_uses_fitted_binary_parallax(original_dr4_scans):
    """a bright BOUND neighbour (f = 0.5 at 156 mas) pulls the parallax of a fit without neighbours down by ~0.6 mas, so a prior centred on
    that parallax would charge the bound model ~40 (> the cascade margin of 10). With the joint prior (fitted binary parallax) the bound
    model pays ~nothing and the parallax comes out right (~15 s)."""
    np.random.seed(10)
    t, psi, pf, obs, err = gm.predict_astrometry_binary_in_terms_of_a0(ra=150., dec=20., parallax=5., pmra=3., pmdec=-4., period=400., Tp=10., ecc=0.3,
                                                                      omega=1., inc=1., w=0.5, a0_mas=1.5, phot_g_mean_mag=15., data_release='dr4', c_funcs=CF)
    x1, y1 = gt.keplerian_relative_orbit(t, 400., 10., 0.3, 1., 1., 0.5, 1.5, CF)
    obs, _ = gt.add_neighbours_to_epoch_astrometry(t, psi, pf, obs, [dict(dra=100.0, ddec=120.0, flux_ratio=0.5, pmra_rel=0.8, pmdec_rel=-0.6)], (x1, y1), 18)
    b0 = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, dict(dra=(0.0, None), ddec=(0.0, None), flux_ratio=(1e-9, None)))
    assert (5.0 - b0['theta'][2]) ** 2 / (0.05 ** 2 + b0['errors'][2] ** 2) > 10           # the fixed-reference prior would fail here
    pri = [dict(dra=(100.0, 5.0), ddec=(120.0, 5.0), flux_ratio=(0.5, 0.1), parallax=(5.0, 0.05))]
    f = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, pri, motion='linear', window=18)
    assert f['chi2_prior'] < 4.0
    assert abs(f['theta'][2] - 5.0) < 3 * f['errors'][2]
    assert abs(f['theta'][5] / 400.0 - 1) < 0.02


@pytest.mark.skipif(not os.environ.get('GAIAMOCK_SLOW_TESTS') or not HAS_SCANS, reason='slow (~2-4 min): set GAIAMOCK_SLOW_TESTS=1')
def test_backward_cascade_uses_gaia_parallax_priors():
    """Binary as above with a FAINT field star (f = 0.08 at 300 mas, dplx = -4 mas) and a bound neighbour (f = 0.3 at 200 mas). With Gaia
    parallaxes for both neighbours (1.0 +- 0.2 and 5.0 +- 0.2 mas; joint with the fitted binary parallax) the backward cascade calls the
    field star unbound and the bound one bound."""
    np.random.seed(78)
    t, psi, pf, obs, err = gm.predict_astrometry_binary_in_terms_of_a0(ra=150., dec=20., parallax=5., pmra=3., pmdec=-4., period=400., Tp=10., ecc=0.3,
                                                                      omega=1., inc=1., w=0.5, a0_mas=1.5, phot_g_mean_mag=15., data_release='dr4', c_funcs=CF)
    x1, y1 = gt.keplerian_relative_orbit(t, 400., 10., 0.3, 1., 1., 0.5, 1.5, CF)
    nbs = [dict(dra=140.0, ddec=-140.0, flux_ratio=0.3, pmra_rel=0.5, pmdec_rel=-0.3),
           dict(dra=-180.0, ddec=240.0, flux_ratio=0.08, pmra_rel=4.0, pmdec_rel=-3.0, dplx=-4.0)]
    obs, _ = gt.add_neighbours_to_epoch_astrometry(t, psi, pf, obs, nbs, (x1, y1), 18, random_phases=np.random.default_rng(4))
    priors = [dict(dra=(nb['dra'] + 3.0, 5.0), ddec=(nb['ddec'] - 3.0, 5.0), flux_ratio=(nb['flux_ratio'], 0.2 * nb['flux_ratio']),
                   parallax=(5.0 + nb.get('dplx', 0.0), 0.2)) for nb in nbs]
    gt.SCENE_FIT['two_stage'] = True
    try:
        fit, key, fits = gt.fit_neighbour_cascade(t, psi, pf, obs, err, CF, priors, window=18, strategy='backward')
    finally:
        gt.SCENE_FIT['two_stage'] = False
    assert abs(fit['theta'][5] / 400.0 - 1) < 0.05
    assert fit['unbound'] == [1]
    assert abs(fit['neighbours'][1]['values']['dplx'] + 4.0) < 0.6
    assert abs(fit['a0_mas'] - 1.5) < 4 * fit['sigma_a0_mas']

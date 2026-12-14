"""Fast tests of gaiamock_tertiary (about 20 s). Needs the compiled kepler_solve_astrometry.so and the healpix_scans/ folder (as gaiamock).
   python -m pytest -q tests/test_tertiary.py"""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt

CF = gm.read_in_C_functions()
HAS_SCANS = os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(gm.__file__)), 'healpix_scans'))


def binary_data(seed=3):
    np.random.seed(seed)
    return gm.predict_astrometry_binary_in_terms_of_a0(ra=150., dec=20., parallax=5., pmra=3., pmdec=-4., period=400., Tp=10., ecc=0.3, omega=1.,
                                                       inc=1., w=0.5, a0_mas=1.5, phot_g_mean_mag=14., data_release='dr4', c_funcs=CF)


def test_bias_small_flux_ratio_is_photocenter_shift():
    s = np.array([-20.0, -5.0, 5.0, 20.0]); f = 0.01
    assert np.allclose(gt.centroid_bias(s, f), f / (1 + f) * s, rtol=0.05)


def test_bias_is_antisymmetric_and_vanishes_far_away():
    s = np.linspace(10, 2000, 50)
    for model in ('lsf_gauss', 'lsf_diffraction'):
        assert np.allclose(gt.centroid_bias(s, 0.3, model=model), -gt.centroid_bias(-s, 0.3, model=model), atol=2e-3)   # table phases are not exactly symmetric (<= 1e-3 mas)
        assert np.all(np.abs(gt.centroid_bias([2600.0], 0.3, model=model)) < 1e-12)


def test_lindegren_option_matches_gaiamock():
    s = np.array([-150.0, 30.0, 200.0])
    assert np.allclose(gt.centroid_bias(s, 0.4, model='lindegren'), [gm.al_bias_binary(x, q=0.0, f=0.4) for x in s])


def test_fixed_neighbour_without_orbit_is_a_linear_fit():
    """Known neighbor, no free nonlinear terms: compare weighted 5p LSQ."""
    rng = np.random.default_rng(810)
    time = np.linspace(-2., 2., 80)
    angle = rng.uniform(0., 2 * np.pi, len(time))
    factor = np.cos(2 * np.pi * time)
    errors = np.full(len(time), .2)
    design = np.column_stack([np.sin(angle), np.cos(angle), factor,
                              time * np.sin(angle), time * np.cos(angle)])
    true = np.array([.1, -.3, 3., 2., -1.])
    shift = gt.centroid_bias(40 * np.sin(angle) - 20 * np.cos(angle), .2)
    observations = design @ true + shift + errors * rng.normal(size=len(time))
    expected = np.linalg.lstsq(design / errors[:, None],
                               (observations - shift) / errors, rcond=None)[0]
    prior = dict(dra=(40., None), ddec=(-20., None), flux_ratio=(.2, None))
    fit = gt.fit_orbital_solution_with_tertiary(time, angle, factor,
        observations, errors, CF, prior, orbit=False)
    assert fit['n_par'] == 5
    assert np.allclose(fit['theta'], expected, atol=1e-9)
    assert np.allclose(fit['residuals_mas'], observations - shift - design @ expected, atol=1e-9)


def test_blended_orbit_predicts_reported_shift_residuals_and_chi2():
    rng = np.random.default_rng(7549)
    t = np.sort(rng.uniform(-2, 2, 60))
    angle = rng.uniform(0, 2 * np.pi, t.size)
    pf = np.cos(2 * np.pi * t) * np.sin(angle)
    err = rng.uniform(.08, .18, t.size)
    no_shift = np.arange(t.size) % 5 == 0
    period, phase, ecc = 180., .9, .28
    x, y = gt._orbit_basis(t, period, phase, ecc, CF)
    east, north = 12*x + 4*y, 2*x - 9*y
    s, c = np.sin(angle), np.cos(angle)
    separation = (90-east)*s + (-55-north)*c
    bias = np.where(no_shift, 0., gt.centroid_bias(separation, .6))
    obs = 5*pf + east*s + north*c + bias + rng.normal(0, err)
    fit = gt.fit_orbital_solution_with_tertiary(
        t, angle, pf, obs, err, CF, dict(dra=(90., None), ddec=(-55., None), flux_ratio=(.6, None)),
        init={'orbit': (period, phase, ecc)}, no_shift=no_shift, refine_start=False, n_iter=1,
        L=np.array([160., 0., 0.]), U=np.array([200., 2*np.pi, .8]))
    ra, dec, plx, pmra, pmdec = fit['theta'][:5]
    east, north = gt.photocenter_xy(fit, t, CF)
    shift = np.where(no_shift, 0., gt.centroid_bias((90-east)*s + (-55-north)*c, .6))
    residual = obs - ((ra + pmra*t + east)*s + (dec + pmdec*t + north)*c + plx*pf + shift)
    np.testing.assert_allclose(fit['bias'], shift, atol=1e-11, rtol=0)
    np.testing.assert_allclose(fit['ast_obs_corrected'], obs-shift, atol=1e-11, rtol=0)
    np.testing.assert_allclose(fit['residuals_mas'], residual, atol=1e-11, rtol=0)
    np.testing.assert_allclose(fit['chi2'], np.sum((residual/err)**2), rtol=1e-11)
    assert abs(fit['theta'][5] - period) < 1


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_linear_solve_matches_gaiamock_c_code():
    t, psi, pf, obs, err = binary_data()
    for P, ph, e in ((400., 1., 0.3), (123., 4., 0.7)):
        c2, mu = gm.get_astrometric_chi2(t, psi, pf, obs, err, P, ph, e, CF)
        X, Y = gt._orbit_basis(t, P, ph, e, CF)
        mu2, r = gt._linear_solve(gt._design(t, psi, pf, X, Y), obs, err)
        assert np.isclose(np.sum(r ** 2), c2, rtol=1e-10) and np.allclose(mu, mu2, atol=1e-8)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_no_tertiary_reproduces_gaiamock():
    t, psi, pf, obs, err = binary_data()
    std = gm.fit_full_astrometric_cascade(t, psi, pf, obs, err, CF)
    fit = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, tertiary_prior=dict(dra=(300., None), ddec=(0., None), flux_ratio=(1e-9, None)))
    assert np.isclose(fit['theta'][5], std[10], rtol=1e-4)                       # period
    assert np.isclose(fit['a0_mas'], std[17], rtol=1e-3)
    assert np.isclose(fit['errors'][2], std[1], rtol=0.02)                        # parallax error
    assert np.isclose(fit['sigma_a0_mas'], std[18], rtol=0.02)                    # a0 error (Halbwachs et al. 2023, scaled as gaiamock)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_errors_scaled_like_gaiamock_for_bright_star():
    np.random.seed(5)       # G = 9: gaiamock adds unmodelled extra noise, and scales the errors by the goodness of fit
    t, psi, pf, obs, err = gm.predict_astrometry_binary_in_terms_of_a0(ra=40., dec=-30., parallax=10., pmra=3., pmdec=-4., period=400., Tp=10., ecc=0.3,
                                                                       omega=1., inc=1., w=0.5, a0_mas=3.0, phot_g_mean_mag=9., data_release='dr4', c_funcs=CF)
    std = gm.fit_full_astrometric_cascade(t, psi, pf, obs, err, CF)
    fit = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, tertiary_prior=dict(dra=(300., None), ddec=(0., None), flux_ratio=(1e-9, None)))
    assert np.isclose(fit['sigma_a0_mas'], std[18], rtol=0.02) and np.isclose(fit['errors'][5], std[11], rtol=0.05)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_recovers_orbit_with_blended_tertiary():
    np.random.seed(11)
    t, psi, pf, obs, err = gt.predict_astrometry_triple(150., 20., 5.0, 3.0, -4.0, 400.0, 10.0, 0.3, 1.0, 1.0, 0.5, 1.5, 14.0, 'dr4', CF,
                                                         tertiary=dict(flux_ratio=0.3, dra=120.0, ddec=-90.0))
    fit = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, tertiary_prior=dict(dra=(120.0, 10.0), ddec=(-90.0, 10.0), flux_ratio=(0.3, 0.06)))
    assert abs(fit['theta'][5] - 400.0) < 5.0
    assert abs(fit['a0_mas'] - 1.5) < 5 * fit['sigma_a0_mas']
    assert fit['F2'] < 25


def test_bound_check_and_expected_motion():
    m = gt.expected_relative_motion(rho_mas=150.0, parallax_mas=10.0, m_inner=1.6, m3=0.5)
    assert 35 < m['P_out_yr'] < 45 and m['arc_mas'] > 100
    v_circ = m['v_mas_yr']
    assert gt.bound_check(150.0, [v_circ, 0.0], 10.0, 2.1)['consistent_with_bound']
    assert not gt.bound_check(150.0, [2 * v_circ, 0.0], 10.0, 2.1)['consistent_with_bound']


PRERELEASE = os.path.expanduser('~/Desktop/Caltech/Projects/gaiamock_fitting/data/dr4_prerelease_epoch_astrometry/GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml')


@pytest.mark.skipif(not os.path.exists(PRERELEASE), reason='needs the DR4 pre-release epoch astrometry file')
def test_dr4_reader_on_prerelease_gaia4():
    from astropy.table import Table
    tab = Table.read(PRERELEASE)
    d = gt.epoch_astrometry_from_dr4(tab[tab['source_id'] == 1457486023639239296])          # Gaia-4
    a = [d[k] for k in ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err')]
    s = gm.fit_full_astrometric_cascade(*a, CF)
    assert len(a[0]) > 50 and abs(s[10] - 578.5) < 10 and abs(s[0] - 13.6) < 0.2           # period (d), parallax (mas)
    dc = gt.epoch_astrometry_from_dr4(tab[tab['source_id'] == 1457486023639239296], binned=False)
    assert len(dc['t_ast_yr']) > 5 * len(a[0])                                                # one value per CCD


def test_prior_helpers():
    main = dict(ra=150.0, dec=20.0, phot_g_mean_mag=12.0, pmra=5.0, pmdec=-8.0, parallax=10.0, pmra_error=0.05, pmdec_error=0.05, parallax_error=0.05)
    nb = dict(ra=150.0 + 0.2 / 3.6e3 / np.cos(np.radians(20.0)), dec=20.0 + 0.1 / 3.6e3, phot_g_mean_mag=13.4, pmra=7.0, pmdec=-9.0, parallax=10.1)
    pr = gt.prior_from_environment(main, nb)
    assert abs(pr['dra'][0] - 200) < 0.5 and abs(pr['ddec'][0] - 100) < 0.5 and abs(pr['flux_ratio'][0] - 10 ** (-0.56)) < 1e-3
    assert np.isclose(pr['pmra_rel'][0], 2.0) and np.isclose(pr['dplx'][0], 0.1)
    yy, xx = np.mgrid[0:102, 0:102]
    img = np.exp(-0.5 * (((xx - 50.5) * 30 - 200.0) ** 2 + ((yy - 50.5) * 30 - 100.0) ** 2) / 47.0 ** 2)
    pi, _ = gt.prior_from_residual_image(img)
    assert abs(pi['dra'][0] - 200) < 3 and abs(pi['ddec'][0] - 100) < 3


def test_no_shift_mask():
    t = np.zeros(4); psi = np.zeros(4); data = dict(t=t, psi=psi, pf=np.zeros(4), no_shift=np.array([False, True, False, True]))
    tm = gt._TertiaryModel(dict(dra=(0.0, None), ddec=(100.0, None), flux_ratio=(0.3, None)), 'none', False, None)
    b = gt._tertiary_bias(tm.p0, tm, data, 'lsf_diffraction', 18)
    assert b[0] > 1 and b[1] == 0 and b[3] == 0


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_injection_matches_simulator_and_orbit_residuals_match_gaiamock():
    S = gt.simulate_triple(150.0, 30.0, seed=2, c_funcs=CF); T, I, O = S['truth'], S['inner'], S['outer']
    np.random.seed(5)    # noise-free triple, then the same tertiary injected into the noise-free binary
    t, psi, pf, y3, _, tr = gt.predict_astrometry_triple(T['ra'], T['dec'], T['plx'], T['pmra'], T['pmdec'], T['P_in'], I['Tp'], T['e_in'], I['omega'], I['inc'],
                                                         I['w'], T['a0'], T['G_inner'], 'dr4', CF, tertiary=dict(flux_ratio=T['f'], orbit=O), return_truth=True, noise=False)
    y2 = T['pmra'] * t * np.sin(psi) + T['pmdec'] * t * np.cos(psi) + T['plx'] * pf + gt.along_scan_separation(psi, tr['x1'], tr['y1'])
    yi, tri = gt.add_tertiary_to_epoch_astrometry(t, psi, pf, y2, dict(flux_ratio=T['f'], orbit=O), CF, photocenter_xy=(tr['x1'], tr['y1']), window=tr['window'])
    assert np.allclose(yi, y3, atol=1e-9) and np.allclose(tri['bias'], tr['bias'])
    err = np.full(len(t), 0.05)
    chi2, _ = gm.get_astrometric_chi2(t, psi, pf, y3, err, 400.0, 0.5, 0.3, CF)
    r = gt.orbit_residuals(t, psi, pf, y3, err, (400.0, 0.5, 0.3), CF)
    assert np.isclose(np.sum((r / err) ** 2), chi2, rtol=1e-8)
    assert gt.model_label('linear/False') == 'linear' and gt.model_label('quadratic/True') == 'quadratic + acc.'


def test_toy_2d_reconstruction_keeps_flux_and_position():
    psi = np.radians(np.linspace(0.0, 180.0, 40, endpoint=False))
    img, half = gt.toy_2d_reconstruction(psi, [0.0, 150.0], [0.0, 90.0], [1.0, 0.3], n_iter=50, counts=1e7)
    assert abs(img.sum() - 1.3) < 0.03
    g = np.arange(-half, half + 15.0, 30.0)
    iy, ix = np.unravel_index(np.argmax(img), img.shape)
    assert abs(g[ix]) <= 30 and abs(g[iy]) <= 30
    res, _ = gt.toy_2d_reconstruction(psi, [150.0], [90.0], [0.3], known=([0.0], [0.0], [1.0]), n_iter=50, counts=1e7)
    iy, ix = np.unravel_index(np.argmax(res), res.shape)
    assert abs(g[ix] - 150) <= 30 and abs(g[iy] - 90) <= 30 and abs(res.sum() - 0.3) < 0.03


def _calibration_sources(n=60, A=0.9, w=0.4, sig_pos=2.0, seed=1):
    '''single stars with one neighbour, random scan geometry (no scanning law), true pull A * lsf_mix(w); catalogue position off by sig_pos'''
    rng = np.random.default_rng(seed); out = []
    for _ in range(n):
        m = 70; t = np.sort(rng.uniform(-2.7, 2.7, m)); psi = rng.uniform(0, 2 * np.pi, m); pf = rng.uniform(-1, 1, m)
        rho, pa, f = 10 ** rng.uniform(2.0, 2.6), rng.uniform(0, 2 * np.pi), 10 ** (-0.4 * rng.uniform(1.0, 4.0))
        x, y = rho * np.sin(pa), rho * np.cos(pa)
        s_true = gt.along_scan_separation(psi, x, y)
        err = np.full(m, 0.05)
        obs = gt._design(t, psi, pf) @ rng.normal(0, 5, 5) + A * gt.centroid_bias(s_true, f, 'lsf_mix', 18, lsf_wing=w) + err * rng.normal(size=m)
        s_cat = gt.along_scan_separation(psi, x + sig_pos * rng.normal(), y + sig_pos * rng.normal())
        out.append(dict(t_ast_yr=t, psi=psi, plx_factor=pf, ast_obs=obs, ast_err=err, s=s_cat, flux_ratio=f, multipeak=np.zeros(m, bool)))
    return out


def test_pull_calibration_recovers_amplitude_and_wing_weight():
    src = _calibration_sources()
    r = gt.fit_pull_calibration(src, window=18, sigma_nb=(2.0, 0.01, 0.01, 0.001))
    assert r['converged'] and abs(r['A'] - 0.9) < 4 * r['sigma_A'] and abs(r['w'] - 0.4) < 4 * r['sigma_w']
    assert 0.8 < r['chi2'] / r['dof'] < 1.2 and np.isnan(r['sigma_B'])            # no multipeak transits: B is not constrained
    r0 = gt.fit_pull_calibration(src, window=18, sigma_nb=None)                   # catalogue positions taken as exact: misfit
    assert r0['chi2'] / r0['dof'] > 2


def test_deblend_threshold_from_flags():
    rng = np.random.default_rng(2); s = rng.uniform(0, 600, 20000); dg = rng.uniform(0, 5, s.size)
    mp = rng.uniform(size=s.size) < 1 / (1 + np.exp(-(s - 200 - 30 * dg) / 20))
    r = gt.fit_deblend_threshold(s, mp, delta_g=dg)
    assert abs(r['d0'] - 200) < 4 * r['sigma_d0'] and abs(r['d_slope'] - 30) < 4 * r['sigma_d_slope'] and abs(r['h'] - 20) < 4 * r['sigma_h']


def test_physical_acceleration_prior_matches_bound_check():
    out = gt.physical_acceleration_prior(150.0, 1.7, m3=0.8, m_total=34.3, couple=True)
    a_max = gt.bound_check(150.0, [0.0, 0.0], 1.7, 34.3, acc_rel_mas_yr2=[0.0, 0.0])['acc_max_mas_yr2']
    assert np.isclose(out['limits']['acc_rel'], a_max) and np.isclose(out['limits']['acc_binary'] / out['limits']['acc_rel'], 0.8 / 34.3)
    assert np.isclose(out['fit']['coupling'][0], 34.3 / 0.8) and out['tertiary']['accra_rel'] == (0.0, out['limits']['acc_rel'])


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_acc_prior_and_coupling():
    t, psi, pf, obs, err = binary_data()
    prior = dict(dra=(250.0, 5.0), ddec=(-100.0, 5.0), flux_ratio=(0.05, 0.01))
    f = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, prior, bary_acc=True, acc_prior=(1e-6, 1e-6), refine_start=False)
    assert np.all(np.abs(f['bary_acc'][0]) < 1e-5) and f['chi2_prior'] >= 0           # a tight prior pins the acceleration to zero
    g = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, prior, motion='quadratic', bary_acc=True, coupling=(4.0, 0.04), refine_start=False)
    h = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, prior, motion='quadratic', bary_acc=True, refine_start=False)
    rel = np.array([g['tertiary']['values']['accra_rel'], g['tertiary']['values']['accdec_rel']])
    assert np.allclose(g['bary_acc'][0], -rel / 4.0, rtol=0.05, atol=1e-4) and g['n_par'] == h['n_par'] - 2


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_dr4_dict_input_uses_flags_with_override():
    S = gt.simulate_triple(60.0, 30.0, seed=4, c_funcs=CF)                     # 500 mas at 60 pc: many multipeak transits
    rows, _ = gt.simulate_dr4_epoch_rows(S, deblend_above=250.0, seed=4, c_funcs=CF)
    d = gt.epoch_astrometry_from_dr4(rows, binned=True)
    assert d['binned'] and d['multipeak'].any() and not d['multipeak'].all()
    arr = [d[k] for k in ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err')]
    kw = dict(motion='linear', refine_start=False)
    f_dict = gt.fit_orbital_solution_with_tertiary(d, CF, S['prior'], **kw)
    f_arr = gt.fit_orbital_solution_with_tertiary(*arr, CF, S['prior'], no_shift=d['multipeak'], **kw)
    f_off = gt.fit_orbital_solution_with_tertiary(d, CF, S['prior'], no_shift=False, **kw)
    f_arr0 = gt.fit_orbital_solution_with_tertiary(*arr, CF, S['prior'], **kw)
    assert np.isclose(f_dict['chi2'], f_arr['chi2']) and np.isclose(f_off['chi2'], f_arr0['chi2']) and not np.isclose(f_dict['chi2'], f_off['chi2'])
    x, key, _ = gt.fit_tertiary_cascade(d, CF, S['prior'], models=(('linear', False),), include_no_tertiary=False, refine_start=False)
    assert key == 'linear/False' and np.isclose(x['chi2'], f_dict['chi2'], rtol=1e-3)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_batch_runner_with_mock_fetch(tmp_path):
    S = gt.simulate_triple(150.0, 30.0, seed=2, c_funcs=CF)
    rows, _ = gt.simulate_dr4_epoch_rows(S, seed=2, c_funcs=CF, source_id=11)
    calls = []
    def fetch(sid):                                   # mock of the (not yet public) DR4 DataLink service
        calls.append(sid)
        if sid == 22:
            raise IOError('not available')
        return rows
    targets = [dict(source_id=11, label='sim', tertiary_prior=S['prior']), dict(source_id=22, label='missing')]
    kw = dict(fit_kw=dict(refine_start=False), cascade_kw=dict(models=(('linear', False),), include_no_tertiary=False), verbose=False)
    out = gt.run_batch(targets, CF, fetch, str(tmp_path / 'cache'), str(tmp_path / 'summary.ecsv'), **kw)
    assert list(out['status'][:1]) == ['ok'] and out['status'][1].startswith('fetch_error')
    assert abs(out['a0_mas'][0] - S['truth']['a0']) < 5 * out['sigma_a0_mas'][0] and np.isfinite(out['a0_model_average'][0])
    assert os.path.exists(tmp_path / 'cache' / 'epoch_astrometry_11.vot')
    n = len(calls); again = gt.run_batch(targets, CF, fetch, str(tmp_path / 'cache'), str(tmp_path / 'summary.ecsv'), **kw)
    assert len(calls) == n and len(again) == 2                                  # resume: nothing refetched or refitted


def _orbit_state(t, a, e, inc, Om, w, P, Tp):
    '''3D position and velocity on a Keplerian orbit from elements (gaiamock Thiele-Innes convention for x = Delta ra*, y = Delta dec)'''
    A = a * (np.cos(w) * np.cos(Om) - np.sin(w) * np.sin(Om) * np.cos(inc)); B = a * (np.cos(w) * np.sin(Om) + np.sin(w) * np.cos(Om) * np.cos(inc))
    F = -a * (np.sin(w) * np.cos(Om) + np.cos(w) * np.sin(Om) * np.cos(inc)); G = -a * (np.sin(w) * np.sin(Om) - np.cos(w) * np.cos(Om) * np.cos(inc))
    C, H = a * np.sin(w) * np.sin(inc), a * np.cos(w) * np.sin(inc)
    Pv, Qv = np.array([B, A, C]) / a, np.array([G, F, H]) / a
    if abs(Pv @ Qv) > 1e-12:
        Pv, Qv = np.array([B, A, -C]) / a, np.array([G, F, -H]) / a
    n = 2 * np.pi / P; E = gm.solve_kepler_eqn_on_array(M=n * (np.atleast_1d(t) - Tp), ecc=e, c_funcs=CF)
    r = a * ((np.cos(E) - e)[:, None] * Pv + (np.sqrt(1 - e ** 2) * np.sin(E))[:, None] * Qv)
    v = (a * n / (1 - e * np.cos(E)))[:, None] * (-np.sin(E)[:, None] * Pv + (np.sqrt(1 - e ** 2) * np.cos(E))[:, None] * Qv)
    return r, v


def test_keplerian_propagate_matches_elements():
    rng = np.random.default_rng(1)
    for _ in range(200):
        a, e, P = rng.uniform(20, 800), rng.uniform(0, 0.95), rng.uniform(2, 500)
        el = (a, e, np.arccos(rng.uniform(-1, 1)), rng.uniform(0, np.pi), rng.uniform(0, 2 * np.pi), P, rng.uniform(0, P))
        r0, v0 = _orbit_state(0.0, *el); t = np.linspace(-3, 40, 300); rt, _ = _orbit_state(t, *el)
        x, y = gt.keplerian_propagate(t, *r0[0], *v0[0], 4 * np.pi ** 2 * a ** 3 / P ** 2)
        assert np.max(np.hypot(x - rt[:, 0], y - rt[:, 1])) < 1e-8 * a
        k = gt.keplerian_elements_from_state(*r0[0], *v0[0], 4 * np.pi ** 2 * a ** 3 / P ** 2)
        assert abs(k['ecc'] - e) < 1e-8 and abs(k['period_yr'] / P - 1) < 1e-9
    assert np.all(np.isnan(gt.keplerian_propagate([1.0], 100.0, 0, 0, 0, 1e4, 0, 1.0)[0]))      # unbound state


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_keplerian_outer_orbit_short_period():
    S = gt.simulate_triple(60.0, 6.0, seed=7, c_funcs=CF, e_out=0.2); T = S['truth']          # P_out = 9.5 yr: cubic motion fails here
    np.random.seed(7)
    t, psi, pf, y, err, _ = gt.predict_astrometry_triple(T['ra'], T['dec'], T['plx'], T['pmra'], T['pmdec'], T['P_in'], S['inner']['Tp'], T['e_in'], S['inner']['omega'],
                                                         S['inner']['inc'], S['inner']['w'], T['a0'], T['G_inner'], 'dr4', CF,
                                                         tertiary=dict(flux_ratio=T['f'], orbit=S['outer']), return_truth=True, noise=False)
    prior = dict(S['prior'], **gt.keplerian_prior(T['rho_now'], T['plx'], T['m_inner'] + T['m3'], T['m3']))
    fc = gt.fit_orbital_solution_with_tertiary(t, psi, pf, y, err, CF, S['prior'], motion='cubic', bary_acc='jerk', refine_start=False)
    fk = gt.fit_keplerian_outer_orbit(t, psi, pf, y, err, CF, prior, fc, n_full=1)
    assert abs(fc['a0_mas'] - T['a0']) > 3 * fc['sigma_a0_mas']                                   # the polynomial fails
    assert abs(fk['a0_mas'] - T['a0']) < 3 * fk['sigma_a0_mas'] and abs(fk['mass_fraction'][0] - S['outer']['mass_fraction']) < 0.02
    assert abs(fk['outer_orbit']['period_yr'] / T['P_out_yr'] - 1) < 0.05 and fk['outer_orbit']['bound']


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_no_neighbor_prior_is_a_plain_orbit_fit():
    t, psi, pf, y, err = binary_data()
    plain = gt.fit_orbital_solution_with_tertiary(t, psi, pf, y, err, CF, None)
    explicit = gt.fit_orbital_solution_with_tertiary(t, psi, pf, y, err, CF, dict(dra=(0.0, None), ddec=(0.0, None), flux_ratio=(1e-9, None)))
    assert np.isclose(plain['a0_mas'], explicit['a0_mas']) and np.isclose(plain['theta'][5], explicit['theta'][5])
    assert plain['period_at_bound'] is False and plain['partial_orbit'] is False      # a 400 d orbit inside the 5-yr span
    fit, key, fits = gt.fit_tertiary_cascade(t, psi, pf, y, err, CF, None)
    assert key.startswith('no tertiary') and all(k == '5par' or k.startswith('no tertiary') for k in fits)


def test_bad_inputs_raise_clear_errors():
    t = np.linspace(-2.5, 2.5, 40); psi = np.linspace(0, 6, 40); pf = np.ones(40); y = np.zeros(40); err = np.full(40, 0.1)
    prior = dict(dra=(200.0, 5.0), ddec=(0.0, 5.0), flux_ratio=(0.2, 0.04))
    cases = [((t, psi, pf, np.where(t > 0, np.nan, y), err, CF, prior), 'finite'),
             ((t, psi, pf, y, np.where(t > 0, 0.0, err), CF, prior), 'positive'),
             ((t, psi[:-1], pf, y, err, CF, prior), 'same nonzero length'),
             ((t, psi, pf, y, err, CF, dict(prior, flux_ratio=(0.0, 0.1))), 'flux_ratio must be > 0'),
             ((t, psi, pf, y, err, CF, dict(dra=(200.0, 5.0), ddec=(0.0, 5.0))), 'needs flux_ratio')]
    for args, message in cases:
        with pytest.raises(ValueError, match=message):
            gt.fit_orbital_solution_with_tertiary(*args)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_dr4_reader_scan_angle_wraps_and_window_follows_magnitude():
    S = gt.simulate_triple(150.0, 30.0, seed=2, c_funcs=CF)
    rows, _ = gt.simulate_dr4_epoch_rows(S, seed=1, c_funcs=CF)
    angle = np.array(rows['scan_pos_angle'], float)
    angle[0, :5], angle[0, 5:] = 359.999, 0.001          # one transit straddles 0/360 deg
    rows['scan_pos_angle'] = angle
    d = gt.epoch_astrometry_from_dr4(rows)
    assert min(d['psi'][0], 2 * np.pi - d['psi'][0]) < 1e-4
    assert gt._window_for(dict(d, g_mag=17.0), None) == 12 and gt._window_for(dict(d, g_mag=15.0), None) == 18
    assert gt._window_for(dict(d, g_mag=17.0), 18) == 18 and gt._window_for(dict(d, g_mag=np.nan), None) == 18


def test_dr3_orbit_cuts():
    assert gt.dr3_orbit_cuts(400.0, 1.5, 0.05, 5.0, 0.03, 0.02, 1.0)
    assert not gt.dr3_orbit_cuts(400.0, 1.5, 0.05, 5.0, 0.03, 0.02, 30.0)      # F2 too large
    assert not gt.dr3_orbit_cuts(400.0, 0.2, 0.05, 5.0, 0.03, 0.02, 1.0)       # a0 / sigma = 4 < 5 (and < 158 / sqrt(400) = 7.9)
    assert not gt.dr3_orbit_cuts(40.0, 1.5, 0.05, 5.0, 0.03, 0.02, 1.0)        # short period: a0 / sigma = 30 passes, but parallax / sigma = 167 < 20000 / 40
    assert not gt.dr3_orbit_cuts(400.0, 1.5, 0.05, 5.0, 0.03, 0.3, 1.0)        # sigma_e = 0.3 > 0.079 ln 400 - 0.244 = 0.23


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_neighbor_check_pull_size_and_flags():
    t, psi, pf, y, err = binary_data()
    nb = dict(dra=(250.0, 5.0), ddec=(0.0, 5.0), flux_ratio=(0.15, 0.03), pmra_rel=2.0)
    r = gt.neighbor_check(t, psi, pf, err, nb, CF, parallax_mas=5.0, n_noise=2)
    assert r['pull_rms_mas'] > 1.0 and r['pull_rms_over_error'] > 10 and 0 <= r['fake_orbit_fraction'] <= 1 and r['n_noise'] == 2
    faint = gt.neighbor_check(t, psi, pf, err, dict(nb, flux_ratio=1e-4), CF, parallax_mas=5.0, n_noise=1)
    assert faint['pull_rms_mas'] < 0.01 * r['pull_rms_mas']
    d = dict(t_ast_yr=t, psi=psi, plx_factor=pf, ast_obs=y, ast_err=err, multipeak=np.ones(len(t), bool), binned=True, g_mag=14.0)
    assert gt.neighbor_check(d, nb, CF, parallax_mas=5.0, n_noise=1)['pull_max_mas'] == 0.0      # every window split into two peaks: no single-peak pull
    with pytest.raises(ValueError, match='neighbor needs flux_ratio'):
        gt.neighbor_check(t, psi, pf, err, dict(dra=250.0, ddec=0.0), CF, parallax_mas=5.0)
    with pytest.raises(ValueError, match='parallax_mas'):
        gt.neighbor_check(t, psi, pf, err, nb, CF)


def test_wc1dr4_table_options_and_support():
    T = gt._wc1dr4_table()
    nu = T['wc1dr4_nu']
    s = np.array([-300.0, -93.0, -20.0, 0.0, 20.0, 93.0, 300.0]); f = 0.03
    b1 = gt.centroid_bias(s, f, gt.wc1dr4_bias_model(nu[2], fov=np.ones(len(s), int)))
    b2 = gt.centroid_bias(s, f, gt.wc1dr4_bias_model(nu[2], fov=np.full(len(s), 2)))
    bm = gt.centroid_bias(s, f, gt.wc1dr4_bias_model(nu[2]))
    assert np.allclose(bm, 0.5 * (b1 + b2))
    assert np.all(np.isfinite(bm)) and abs(bm[3]) < 1e-6
    assert np.allclose(bm[[2, 4]], f / (1 + f) * s[[2, 4]], rtol=0.15)                     # small separation: photocentre shift
    assert np.allclose(gt.centroid_bias(s, 0.001, gt.wc1dr4_bias_model(nu[2])),            # below the table: proportional to f
                       0.001 / T['wc1dr4_f'][0] * gt.centroid_bias(s, T['wc1dr4_f'][0], gt.wc1dr4_bias_model(nu[2])))
    with pytest.raises(ValueError):
        gt.centroid_bias(s, f, gt.wc1dr4_bias_model(nu[0] - 0.01))                         # outside the measured colour support
    with pytest.raises(ValueError):
        gt.centroid_bias(s, f, gt.wc1dr4_bias_model(nu[2]), window=12)                     # table exists only for 18-sample WC1
    with pytest.raises(ValueError):
        gt.centroid_bias(s, f, 'lsf_wc1dr4')                                               # needs the star's colour
    with pytest.raises(ValueError):
        gt.wc1dr4_bias_model(np.nan)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans')
def test_wc1dr4_reader_fov_and_fit_recovers_injected_neighbour():
    S = gt.simulate_triple(100.0, 3.0, seed=5, c_funcs=CF, flux_ratio=0.05)
    rows, _ = gt.simulate_dr4_epoch_rows(S, seed=5, c_funcs=CF)
    rows['transit_id'][1::2] += 1 << 15                                                      # odd transits in the following FoV
    rows['nu_eff_used_in_astrometry'] = np.full(len(rows), 1.45)
    d = gt.epoch_astrometry_from_dr4(rows)
    assert set(np.unique(d['fov'])) == {1, 2} and np.all(d['fov'] == 1 + (d['transit_id'] >> 15 & 3))
    assert d['nu_eff'] == pytest.approx(1.45)
    model = gt.wc1dr4_bias_model(d)
    assert model['nu_eff'] == pytest.approx(1.45) and len(model['fov']) == len(d['t_ast_yr'])
    np.random.seed(1)                                                                        # single star + a neighbour pulled with the DR4 table
    t, psi, pf = d['t_ast_yr'], d['psi'], d['plx_factor']
    err = np.full(len(t), 0.1)
    true = dict(dra=70.0, ddec=-110.0, f=0.03)
    pull = gt.centroid_bias(gt.along_scan_separation(psi, true['dra'], true['ddec']), true['f'], model)
    obs = gt._design(t, psi, pf) @ np.array([0.2, -0.1, 5.0, 3.0, -4.0]) + pull + err * np.random.randn(len(t))
    prior = dict(dra=(100.0, np.inf), ddec=(-80.0, np.inf), flux_ratio=(0.02, np.inf))
    fit = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs, err, CF, prior, orbit=False, bias_model=model)
    v, e = fit['tertiary']['values'], fit['tertiary']['errors']
    assert abs(v['dra'] - true['dra']) < 4 * e['dra'] + 2 and abs(v['ddec'] - true['ddec']) < 4 * e['ddec'] + 2


def test_locate_from_multipeak_flags_recovers_simulated_neighbour():
    rng = np.random.default_rng(3)
    psi = rng.uniform(0, 2 * np.pi, 120)
    rho, theta = 320.0, np.radians(40.0)
    s = np.abs(rho * np.cos(psi - theta)); t = np.abs(rho * np.sin(psi - theta))
    flags = (s > 153.0) & (s < 530.0) & (t < 1060.0)
    flags ^= rng.uniform(size=len(psi)) < 0.03                                              # 3% flag noise
    r = gt.locate_from_multipeak_rho(psi, flags, smax_grid=(530.0,), tmax_grid=(1060.0,), theta_step_deg=1.0)
    assert abs((r['theta_deg'] - 40.0 + 90) % 180 - 90) < 5 and abs(r['rho_mas'] / rho - 1) < 0.2 and r['dlnL'] > 10


def test_ac_window_model_cuts_far_across_scan_and_keeps_default():
    s = np.array([-150.0, 40.0, 300.0]); f = 0.2
    base = gt.centroid_bias(s, f)
    m = gt.ac_window_bias_model('lsf_diffraction', A0=1.0, u0_mas=1000.0, w_mas=100.0)
    assert np.allclose(gt.centroid_bias(s, f, model=m, ac_mas=np.zeros(3)), base, rtol=1e-6)        # inside the window: unchanged
    assert np.all(np.abs(gt.centroid_bias(s, f, model=m, ac_mas=np.full(3, 2000.0))) < 1e-12)     # far across scan: no pull
    assert np.allclose(gt.centroid_bias(s, f, model=m, ac_mas=np.full(3, -1000.0)), 0.5 * base)   # at the edge: half, sign of u irrelevant
    assert np.allclose(gt.centroid_bias(s, f, ac_mas=np.full(3, 2000.0)), base)                   # other models ignore ac_mas
    with pytest.raises(ValueError):
        gt.centroid_bias(s, f, model=m)
    d = gt.ac_window_bias_model()
    assert d['A0'] == gt.DR4_AC_WINDOW['A0_diffraction'] and d['u0_mas'] == gt.DR4_AC_WINDOW['u0_mas']
    assert np.allclose(gt.across_scan_separation(0.3, 3.0, 4.0) ** 2 + gt.along_scan_separation(0.3, 3.0, 4.0) ** 2, 25.0)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_ac_window_fit_recovers_injected_neighbour():
    t, psi, pf, obs, err = binary_data()
    m = gt.ac_window_bias_model('lsf_diffraction', A0=0.8, u0_mas=1000.0, w_mas=300.0)
    ter = dict(dra=120.0, ddec=-60.0, flux_ratio=0.15)
    obs2, truth = gt.add_tertiary_to_epoch_astrometry(t, psi, pf, obs, ter, CF, bias_model=m)
    assert not np.allclose(obs2, obs)
    assert np.allclose(truth['bias'], gt.centroid_bias(truth['s'], 0.15, model=m, ac_mas=gt.across_scan_separation(psi, truth['x_rel'], truth['y_rel'])))
    prior = dict(dra=(120.0, 5.0), ddec=(-60.0, 5.0), flux_ratio=(0.15, 0.03))
    fit = gt.fit_orbital_solution_with_tertiary(t, psi, pf, obs2, err, CF, prior, orbit=True, bias_model=m)
    assert abs(fit['nonlinear'][0] / 400.0 - 1) < 0.05
    assert fit['chi2'] / fit['nu'] < 2.0

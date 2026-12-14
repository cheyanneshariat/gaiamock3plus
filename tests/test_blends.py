"""Fast checks of gaiamock_blends on offline simulated scans (bundled DR4 forecast geometry)."""

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_blends as gb
from gaiamock3plus import gaiamock_tertiary as gt


def _simulated(rho_mas=450.0, flux_ratio=0.3, seed=3):
    np.random.seed(seed)
    c = gm.read_in_C_functions()
    th = np.radians(137.0)
    ter = dict(flux_ratio=flux_ratio, dra=rho_mas * np.sin(th), ddec=rho_mas * np.cos(th), pmra_rel=0.5, pmdec_rel=-0.3)
    t, psi, pf, obs, err = gt.predict_astrometry_triple(120.0, -40.0, 5.0, 10.0, -5.0, 400.0, 50.0, 0.3, 1.0, 1.0, 0.5, 1.5, 14.0, 'dr4', c,
                                                       ter, bias_model=gt.ac_window_bias_model('lsf_diffraction'))
    return gb.epochs_from_arrays(t, psi, pf, obs, err, g_mag=14.0, nu_eff=1.5), ter, c


def test_window_geometry():
    d = dict(t_ast_yr=np.zeros(4), psi=np.radians([0.0, 90.0, 45.0, 0.0]), plx_factor=np.zeros(4))
    s, u = gb.neighbour_separations(d, dict(dra=0.0, ddec=500.0))       # neighbour due north
    assert np.allclose(np.abs(s), [500.0, 0.0, 500 / np.sqrt(2), 500.0], atol=1e-6)
    assert np.allclose(s ** 2 + u ** 2, 500.0 ** 2)
    far = gb.neighbour_in_window(d, dict(dra=0.0, ddec=5000.0))
    assert not far.any()


def test_compare_with_sb1_dark_companion():
    P, e, K, plx = 400.0, 0.3, 10.0, 5.0
    a1sini = gb.AU_PER_KMS_DAY * K * P * np.sqrt(1 - e ** 2) * plx
    inc = 60.0
    rec = dict(period_days=P, eccentricity=e, omega_deg=30.0 + 180.0, tp_days=50.0 + P, a0_mas=a1sini / np.sin(np.radians(inc)),
               inclination_deg=inc)
    out = gb.compare_with_sb1(rec, dict(period=P, eccentricity=e, arg_periastron=30.0, t_periastron=50.0, semi_amplitude_primary=K), plx)
    assert abs(out['period_ratio'] - 1) < 1e-12 and abs(out['d_ecc']) < 1e-12
    assert abs(out['d_omega_deg']) < 1e-9 and abs(out['d_phase']) < 1e-12        # omega modulo 180 deg, phase modulo P
    assert abs(out['size_ratio'] - 1) < 1e-9


def test_pull_recovers_orbit_that_plain_fit_misses(original_dr4_scans):
    d, ter, c = _simulated()
    out = gb.fit_blend_variants(d, ter, c, variants=('plain', 'pull_free'))
    plain, pull = out['records']
    assert pull['ok'] and abs(pull['period_days'] / 400.0 - 1) < 0.02 and abs(pull['a0_mas'] / 1.5 - 1) < 0.1
    assert pull['chi2_nu'] < 3 and 'pull_amplitude' in pull
    assert plain['chi2_nu'] > 5 * pull['chi2_nu']
    assert gb.orbit_agreement(out['records'])['n_ok'] == 2


def test_multipeak_scene_proposals():
    rng = np.random.default_rng(1)
    psi = rng.uniform(0, 2 * np.pi, 120)
    rho, th = 300.0, np.radians(40.0)
    s = np.abs(rho * np.cos(psi - th))
    mp = (s > 153.0) & (s < 530.0)
    out = gb.neighbour_prior_from_multipeak(psi, mp)
    assert len(out['scenes']) in (2, 4)                      # mirror scenes; near and far separation branches
    for sc in out['scenes']:
        assert abs(np.degrees(np.arctan2(sc['dra'][0], sc['ddec'][0])) % 180 - 40.0) < 5
        assert np.isinf(sc['flux_ratio'][1])
    rhos = [np.hypot(sc['dra'][0], sc['ddec'][0]) for sc in out['scenes']]
    assert min(abs(r / rho - 1) for r in rhos) < 0.25        # the true separation is among the proposals


def test_orbit_al_signal_matches_gaiamock_orbit_and_fit_record(original_dr4_scans):
    d, ter, c = _simulated()
    P, tp, ecc = 400.0, 50.0, 0.3
    x1, y1 = gt.keplerian_relative_orbit(d['t_ast_yr'], P, tp, ecc, 1.0, 1.0, 0.5, 1.5, c)   # same orbit as _simulated
    truth_al = gt.along_scan_separation(d['psi'], x1, y1)
    X, Y = gt._orbit_basis(d['t_ast_yr'], P, 2 * np.pi * tp / P, ecc, c)
    (B, G), (A, F) = (np.linalg.lstsq(np.c_[X, Y], v, rcond=None)[0] for v in (x1, y1))
    rec = dict(period_days=P, eccentricity=ecc, tp_days=tp, ti_mas=[A, B, F, G])
    assert np.allclose(gb.orbit_al_signal(rec, d, c), truth_al, atol=1e-9)
    pull = gb.fit_blend_variants(d, ter, c, variants=('pull_free',))['records'][0]
    resid = gb.orbit_al_signal(pull, d, c) - truth_al
    t, s, co = d['t_ast_yr'], np.sin(d['psi']), np.cos(d['psi'])
    M = np.c_[s, co, s * t, co * t, d['plx_factor']]             # orbit and five-parameter motion trade constant and linear terms
    resid = resid - M @ np.linalg.lstsq(M, resid, rcond=None)[0]
    print('orbit residual / signal', np.std(resid) / np.std(truth_al))
    assert np.std(resid) < 0.1 * np.std(truth_al)                # the fitted orbit removes > 90 % of the true orbit signal


def test_too_few_transits_fail_every_model(original_dr4_scans):
    d, ter, c = _simulated()
    keep = np.arange(len(d['t_ast_yr'])) < 9                        # 9 transits: fewer than the 12-16 model parameters
    short = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(keep) else v) for k, v in d.items()}
    out = gb.fit_blend_variants(short, ter, c)
    assert len(out['records']) == len(gb.VARIANTS)
    assert not any(r['ok'] for r in out['records'])
    assert gb.recommend(out['records']) is None


def test_recommend_search_uses_pull_models_and_significance():
    recs = [dict(variant='plain', ok=True, chi2=90.0, n_par=12, n_obs=60, chi2_nu=1.9, period_days=400.0, a0_mas=1.5, sigma_a0_mas=0.05),
            dict(variant='harmonic', ok=True, chi2=20.0, n_par=24, n_obs=60, chi2_nu=1.1, period_days=91.0, a0_mas=3.0, sigma_a0_mas=0.1),
            dict(variant='pull_free', ok=True, chi2=60.0, n_par=17, n_obs=60, chi2_nu=1.4, period_days=401.0, a0_mas=1.4, sigma_a0_mas=0.05)]
    assert gb.recommend(recs)['variant'] == 'harmonic'                # lowest BIC over every model
    best = gb.recommend_search(recs, n_in_window=30)
    assert best['variant'] == 'pull_free' and abs(best['significance'] - 1.4 / (0.05 * np.sqrt(1.4))) < 1e-9
    weak = [dict(r, sigma_a0_mas=0.5, chi2_nu=9.0) for r in recs]     # scaled a0 / sigma = 1.4 / (0.5 * 3) < 5
    assert gb.recommend_search(weak, n_in_window=30) is None
    assert gb.recommend_search(recs, n_in_window=0)['variant'] == 'harmonic'


def test_blend_jitter_depends_on_transit_offsets():
    d = dict(t_ast_yr=np.zeros(5), psi=np.radians([90.0, 0.0, 0.0, 0.0, 0.0]), plx_factor=np.zeros(5), ast_err=np.full(5, 0.03),
             multipeak=np.array([False, False, False, False, True]))
    sig = gb.blend_jitter(d, dict(dra=0.0, ddec=150.0))                 # psi = 90 deg: neighbour across scan; psi = 0: along scan
    t = gb.BLEND_JITTER_S1_V1
    assert np.isclose(sig[1], np.interp(150.0, t['s_nodes_mas'], t['sigma_mas']))
    assert sig[0] < sig[1]                                               # |s| = 0 transit has the small-offset value only
    assert np.isclose(sig[4], t['sigma_multipeak_mas'])
    assert not gb.blend_jitter(d, dict(dra=0.0, ddec=1e5))[:4].any()     # a far neighbour adds nothing
    dj = gb.with_blend_jitter(d, dict(dra=0.0, ddec=150.0))
    assert np.allclose(dj['ast_err'] ** 2, 0.03 ** 2 + sig ** 2) and np.allclose(d['ast_err'], 0.03)


def _simulated_linear(A_true=1.6, seed=5):
    '''Simulated DR4 scans: a 400-d orbit (a0 = 1.5 mas) plus A_true times the calibrated pull of a 300-mas neighbour (f = 0.1).'''
    np.random.seed(seed)
    c = gm.read_in_C_functions()
    t, psi, pf, obs, err = gm.predict_astrometry_binary_in_terms_of_a0(120.0, -40.0, 5.0, 10.0, -5.0, 400.0, 50.0, 0.3, 1.0, 1.0, 0.5, 1.5,
                                                                       12.5, 'dr4', c)
    d = gb.epochs_from_arrays(t, psi, pf, obs, err, g_mag=12.5, nu_eff=1.5)
    nb = dict(dra=300 * np.sin(np.radians(40.0)), ddec=300 * np.cos(np.radians(40.0)), flux_ratio=0.1)
    T = gb.pull_template(d, nb)
    d['ast_obs'] = d['ast_obs'] + A_true * T
    return d, nb, T, c


def test_linear_pull_profile_is_exact(original_dr4_scans):
    d, nb, T, c = _simulated_linear()
    th = (380.0, 1.1, 0.25)
    p = gb.linpull_profile(d, T, *th, c)
    mu, cov, model = gb._linear_solve(d, th, c, T, None)                 # direct 10-column weighted least squares
    chi2_direct = np.sum((d['ast_obs'] - model) ** 2 / d['ast_err'] ** 2)
    assert np.isclose(p['chi2'][0], chi2_direct, rtol=1e-6) and np.isclose(p['amplitude'][0], mu[9], rtol=1e-5)


def test_linear_pull_fit_and_posterior_recover_orbit(original_dr4_scans):
    d, nb, T, c = _simulated_linear()
    fit = gb.fit_linear_pull(d, nb, c, amplitude=None)
    rec = gb._linpull_record(fit, 'pull_lin_free', len(d['t_ast_yr']))
    assert abs(rec['period_days'] / 400.0 - 1) < 0.02 and abs(rec['a0_mas'] - 1.5) < 0.15 and abs(rec['pull_amplitude'] - 1.6) < 0.3
    plain = gb.fit_linear_pull(d, nb, c, amplitude=0.0)                    # ignoring the pull fits worse
    assert plain['chi2'] > fit['chi2'] + 25
    # rejection sampling needs a broad posterior: errors x 20 (a0 / sigma = 1.7 per transit), full search range
    post = gb.sample_linear_pull_posterior(d, T, c, amplitude=None, n_draws=300_000, P_range=(30.0, 3000.0), error_scale=20.0, seed=1)
    assert post['n_accept'] >= 100
    assert np.percentile(post['P'], 1) < 400.0 < np.percentile(post['P'], 99)
    assert np.percentile(post['a0_mas'], 1) < 1.5 < np.percentile(post['a0_mas'], 99)


def test_linear_columns_profile_is_exact_with_acceleration(original_dr4_scans):
    '''Free amplitude plus two acceleration columns with a Gaussian prior: the k = 3 exact profile equals a direct 12-column solve.'''
    d, nb, T, c = _simulated_linear()
    acc = (0.3, -0.2)                                                      # mas / yr^2
    d['ast_obs'] = d['ast_obs'] + gb.accel_columns(d) @ np.array(acc)
    th = (380.0, 1.1, 0.25)
    pri = (0.0, 0.5)
    p = gb.linpull_profile(d, T, *th, c, amplitude=None, extra=gb.accel_columns(d), extra_prior=pri)
    mu, cov, model = gb._linear_solve(d, th, c, T, None, gb.accel_columns(d), pri)
    chi2_direct = np.sum((d['ast_obs'] - model) ** 2 / d['ast_err'] ** 2)
    assert np.isclose(p['chi2'][0], chi2_direct, rtol=1e-6)
    assert np.allclose(p['extra'][0], mu[10:12], rtol=1e-4, atol=1e-6) and np.isclose(p['amplitude'][0], mu[9], rtol=1e-5)


def test_linear_pull_recovers_injected_acceleration(original_dr4_scans):
    d, nb, T, c = _simulated_linear()
    acc = np.array([0.4, -0.3])
    d['ast_obs'] = d['ast_obs'] + gb.accel_columns(d) @ acc
    fit = gb.fit_linear_pull(d, nb, c, amplitude=None, accel_sigma=1.0)
    rec = gb._linpull_record(fit, 'pull_lin_free_acc', len(d['t_ast_yr']))
    assert abs(rec['period_days'] / 400.0 - 1) < 0.02 and abs(rec['a0_mas'] - 1.5) < 0.15
    assert np.all(np.abs(fit['accel'] - acc) < 4 * fit['sigma_accel'] + 0.02)
    noacc = gb.fit_linear_pull(d, nb, c, amplitude=None)
    assert noacc['chi2'] > fit['chi2'] + 25


def test_front_door_single_neighbour_matches_linear_pull(original_dr4_scans):
    '''fit_blended_orbit with one neighbour reproduces fit_linear_pull (same template, same noise) and detects the simulated orbit.'''
    d, nb, T, c = _simulated_linear()
    out = gb.fit_blended_orbit(d, [nb], c, noise=None, acceleration=False)
    direct = gb.fit_linear_pull(d, nb, c, amplitude=None)
    rec = [r for r in out['records'] if r['variant'] == 'pull_lin_free'][0]
    assert np.isclose(rec['chi2'], direct['chi2'], rtol=1e-6)
    assert out['detected'] and out['model'] in ('pull_lin', 'pull_lin_free') and abs(out['orbit']['period_days'] / 400.0 - 1) < 0.02


def test_front_door_isolated_and_two_neighbours(original_dr4_scans):
    d, nb, T, c = _simulated_linear(A_true=0.0)
    iso = gb.fit_blended_orbit(d, [], c)
    assert iso['n_in_window'] == 0 and iso['model'] in ('plain', 'harmonic') and iso['detected']
    nb2 = dict(dra=-250.0, ddec=100.0, flux_ratio=0.05)
    d2 = dict(d, ast_obs=d['ast_obs'] + gb.pull_template(d, nb) + gb.pull_template(d, nb2))
    two = gb.fit_blended_orbit(d2, [nb, nb2], c, noise=None)
    assert np.allclose(two['T'], gb.pull_template(d, nb) + gb.pull_template(d, nb2))
    assert two['detected'] and abs(two['orbit']['period_days'] / 400.0 - 1) < 0.02
    assert all(n_['n_in_window'] > 0 for n_ in two['neighbours'])


def test_neighbour_from_gaia_geometry_and_bound_flag():
    tgt = dict(ra=10.0, dec=60.0, pmra=5.0, pmdec=-3.0, parallax=5.0, phot_g_mean_mag=12.0)
    nbr = dict(ra=10.0 + 0.3 / 3600 / np.cos(np.radians(60.0)), dec=60.0 + 0.4 / 3600, pmra=6.0, pmdec=-2.0, parallax=5.2, phot_g_mean_mag=14.5)
    nb = gb.neighbour_from_gaia(tgt, nbr)
    assert np.isclose(gb._value(nb['dra']), 300.0, rtol=1e-6) and np.isclose(gb._value(nb['ddec']), 400.0, rtol=1e-6)
    assert np.isclose(nb['rho_mas'], 500.0) and nb['bound'] and nb['dplx'] == 0.0 and nb['accel_sigma'] > 0
    assert np.isclose(gb._value(nb['flux_ratio']), 10 ** (-0.4 * 2.5))
    far = gb.neighbour_from_gaia(tgt, dict(nbr, parallax=0.5))
    assert not far['bound'] and np.isclose(far['dplx'], -4.5) and 'accel_sigma' not in far


def test_scan_image_finds_neighbour():
    """Gaia2D image from 1D scans of a simulated pair: the second peak sits at the neighbour's position."""
    rng = np.random.default_rng(1)
    n, x = 240, np.arange(-9, 9) * 58.9 + 29.45
    psi = rng.uniform(0, 2 * np.pi, n)
    dra, ddec, f = 300.0, -200.0, 0.2
    lsf = lambda u: np.exp(-0.5 * (u / 70.0) ** 2)
    eta_n = dra * np.sin(psi) + ddec * np.cos(psi)
    scans = (lsf(x[None, :]) + f * lsf(x[None, :] - eta_n[:, None])) * 1e4
    scans = rng.poisson(scans) / 1e4
    img, axis = gb.scan_image(scans, psi, lambda eta, j: lsf(x[None, :] - eta[:, None]), half=500.0, step=20.0, n_iter=60)
    iy, ix = np.unravel_index(np.argmax(img), img.shape)
    assert abs(axis[ix]) < 25 and abs(axis[iy]) < 25
    far = np.hypot(*np.meshgrid(axis, axis)) > 120
    jy, jx = np.unravel_index(np.argmax(np.where(far, img, 0)), img.shape)
    assert abs(axis[jx] - dra) <= 25 and abs(axis[jy] - ddec) <= 25


def test_clocked_orbit_recovers_a_weak_blended_orbit_and_rejects_a_wrong_clock(original_dr4_scans):
    c = gm.read_in_C_functions()
    nb = dict(dra=150.0, ddec=100.0, flux_ratio=0.4)
    d, truth = gb.simulate_blended_binary(100.0, -30.0, 11.5, 5.0, neighbour=nb, period=300.0, ecc=0.4, a0_mas=0.2, omega_deg=50.0,
                                          tp_days=120.0, seed=1, c_funcs=c)
    d = gb.with_blend_jitter(d, nb)
    T = gb.pull_template(d, nb)
    clock = dict(period=300.0, eccentricity=0.4, t_periastron=120.0, sigma_period=1.0, sigma_eccentricity=0.03, sigma_t_periastron=5.0,
                 arg_periastron=50.0)
    rec = gb.fit_clocked_orbit(d, clock, c, T=T)
    assert rec['dchi2_orbit'] > 25
    assert abs(rec['a0_mas'] - 0.2) < 3 * rec['sigma_a0_mas']
    assert abs(rec['d_omega_deg']) < 30
    wrong = dict(period=137.0, eccentricity=0.2, t_periastron=30.0)
    null = gb.fit_clocked_orbit(d, wrong, c, T=T, extra_orbits=[clock])
    assert null['dchi2_orbit'] < 20

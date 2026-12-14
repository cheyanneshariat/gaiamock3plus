"""Fast tests of gaiamock_samples (sample-level fits; a few seconds). Needs the compiled kepler_solve_astrometry.so and healpix_scans/."""
import os, sys
import numpy as np
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus import gaiamock_samples as gs

CF = gm.read_in_C_functions()
HAS_SCANS = os.path.isdir(os.path.join(os.path.dirname(os.path.abspath(gm.__file__)), 'healpix_scans'))


def test_profile_sums_to_one_and_counts_match_gaiamock_error():
    x = (np.arange(400) - 199.5) * gs.PIX
    assert abs(gs.pixel_profile(x, 13.0).sum() - 1) < 1e-6
    N = gs.counts_for_g(15.0, background=20.0)
    x18 = (np.arange(gs.N_SAMPLES) - (gs.N_SAMPLES - 1) / 2) * gs.PIX
    h = 0.01
    dP = (gs.pixel_profile(x18, h) - gs.pixel_profile(x18, -h)) / (2 * h)
    sigma = 1 / np.sqrt(np.sum((N * dP) ** 2 / (N * gs.pixel_profile(x18, 0.0) + 20.0 + gs.READ_NOISE ** 2)))
    assert np.isclose(sigma, gm.al_uncertainty_per_ccd_interp(15.0), rtol=1e-3)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_sample_fit_recovers_orbit_and_flux_ratio_from_truth_start():
    rng = np.random.default_rng(4)
    np.random.seed(4)
    t, psi, pf, _, _ = gm.predict_astrometry_binary_in_terms_of_a0(150., 20., 5., 3., -4., 400., 10., 0.3, 1., 1., 0.5, 1.5, 15., 'dr4', CF)
    x1, y1 = gt.keplerian_relative_orbit(t, 400., 10., 0.3, 1., 1., 0.5, 1.5, CF)
    nb = dict(dra=40.0, ddec=-30.0, flux_ratio=0.5, pmra_rel=2.0, pmdec_rel=-1.0, dplx=0.0)
    d = gs.simulate_windows(t, psi, pf, (0.0, 0.0, 5.0, 3.0, -4.0), (x1, y1), nb, 15.0, rng)
    phi_p = 2 * np.pi * 10. / 400.                                         # gaiamock: mean anomaly = 2 pi t / P - phi_p, Tp = 10 d
    X, Y = gt._orbit_basis(t, 400., phi_p, 0.3, CF)
    coef = np.linalg.lstsq(np.c_[X, Y], np.c_[x1, y1], rcond=None)[0]       # Thiele-Innes constants of the true orbit: x1 = B X + G Y, y1 = A X + F Y
    start = dict(ra=0.0, dec=0.0, plx=5.0, pmra=3.0, pmdec=-4.0, P=400., phi_p=phi_p, ecc=0.3, A=coef[0, 1], B=coef[0, 0], F=coef[1, 1], G=coef[1, 0],
                 dra=40.0, ddec=-30.0, pmra_rel=2.0, pmdec_rel=-1.0, log10_f=np.log10(0.5), log10_N=np.log10(d['n_counts']), background=20.0)
    fit = gs.fit_samples(d, start, CF)
    assert abs(fit['a0_mas'] - 1.5) < 3 * fit['sigma_a0_mas']
    assert abs(fit['flux_ratio'] - 0.5) < 3 * fit['sigma_flux_ratio'] and fit['sigma_flux_ratio'] < 0.02
    assert 0.95 < fit['chi2'] / fit['n'] < 1.05


def test_colour_lsf_matches_analytic_diffraction_and_widens_to_the_red():
    from scipy.ndimage import gaussian_filter1d
    d = gs.lsf_density(1.43, smear_mas=20.0)
    p = np.zeros_like(gs._GRID1)
    for lam, w in zip(gs.LAMBDA_NM, gs.photon_weights(1.43)):
        q = np.sinc(gs.APERTURE_AL_M * gs._GRID1 / 206264806.0 / (lam * 1e-9)) ** 2
        p += w * q / q.sum()
    p = np.interp(gs._GRID01, gs._GRID1, gaussian_filter1d(p, 20.0))
    p /= p.sum() * 0.1
    assert np.abs(d - p).max() < 1e-3 * p.max()
    fwhm = []
    for nu in (1.2, 1.43, 1.7):
        dd = gs.lsf_density(nu)
        w, = np.where(dd > dd.max() / 2)
        fwhm.append(gs._GRID01[w[-1]] - gs._GRID01[w[0]])
    assert fwhm[0] > fwhm[1] > fwhm[2]
    x = (np.arange(200) - 99.5) * gs.PIX
    assert abs(gs.colour_profile(x, 7.0, 1.5).sum() - 1) < 1e-6


def test_shape_modes_have_zero_area_and_no_shift():
    B = gs.lsf_basis()
    slope = np.gradient(gs.lsf_density(gs.NU_DEFAULT), 0.1)
    assert np.allclose(B['cdf'][:, -1], 0, atol=1e-8)
    for m in B['density']:
        assert abs(m @ slope) < 1e-8 * np.linalg.norm(m) * np.linalg.norm(slope)
    assert B['explained'].sum() > 0.99


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_search_samples_finds_the_period_without_a_centroid_start():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sample_fit'))
    import one_system
    d, nb, prior, truth = one_system.make_system(100.0, 0.5, 2106, CF)        # the centroid-started fit got this period wrong (42 d)
    sp = {'dra': prior['dra'], 'ddec': prior['ddec'], 'log10_f': (np.log10(prior['flux_ratio'][0]), 0.2 / np.log(10))}
    best, info = gs.search_samples(d, CF, prior=sp)
    assert abs(best['p'][5] / 400.0 - 1) < 0.05
    assert abs(best['a0_mas'] - 1.5) < 3 * best['sigma_a0_mas']
    assert info['delta_chi2'] > 100


# ---------------------------------------------------------------------------------------------------------------- 2D windows (G < 13)
def _fwhm(grid, dens):
    w, = np.where(dens > dens.max() / 2)
    return grid[w[-1]] - grid[w[0]]


def test_ac_profile_unit_area_width_and_counts():
    z = (np.arange(240) - 119.5) * gs.AC_PIX                                  # AC pixels covering +-21 arcsec
    for nu in (None, 1.3):
        assert abs(gs.ac_profile(z, 13.0, nu).sum() - 1) < 1e-6
    al = sum(np.sinc(gs.APERTURE_AL_M * gs._GRID_AC / 206264806.0 / lam) ** 2 for lam in np.linspace(450e-9, 850e-9, 9))
    ratio = _fwhm(gs._GRID_AC, gs.ac_density(None, smear_mas=0.0)) / _fwhm(gs._GRID_AC, al)
    assert abs(ratio / (gs.APERTURE_AL_M / gs.APERTURE_AC_M) - 1) < 0.01  # diffraction width scales as 1 / aperture: 1.45 / 0.50 = 2.9
    assert _fwhm(gs._GRID_AC, gs.ac_density(1.2)) > _fwhm(gs._GRID_AC, gs.ac_density(1.7))   # wider for redder stars
    # 2D counts: the AL Cramer-Rao error of a centred star in a 2D window equals gaiamock's per-CCD error
    N, bkg = gs.counts_for_g(12.0, 2.0, window='2d'), 2.0
    x = (np.arange(gs.N_SAMPLES) - (gs.N_SAMPLES - 1) / 2) * gs.PIX
    q = gs.ac_profile((np.arange(gs.N_AC) - (gs.N_AC - 1) / 2) * gs.AC_PIX, 0.0)
    dP = q[:, None] * (gs.pixel_profile(x, 0.01) - gs.pixel_profile(x, -0.01))[None, :] / 0.02
    P = q[:, None] * gs.pixel_profile(x, 0.0)[None, :]
    assert np.isclose(1 / np.sqrt(np.sum((N * dP) ** 2 / (N * P + bkg + gs.READ_NOISE ** 2))), gm.al_uncertainty_per_ccd_interp(12.0), rtol=1e-3)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_ac_sign_convention_and_parallax_factor():
    rng = np.random.default_rng(1)
    psi, x, y = rng.uniform(0, 2 * np.pi, 50), rng.normal(size=50), rng.normal(size=50)
    ac, al = gs.across_scan_separation(psi, x, y), gt.along_scan_separation(psi, x, y)
    assert np.allclose(al ** 2 + ac ** 2, x ** 2 + y ** 2)                   # (AL, AC) is a rotation of (ra*, dec)
    assert np.allclose(ac, gt.along_scan_separation(psi - np.pi / 2, x, y))   # AC = AL direction turned by +90 deg (east to north)
    assert np.isclose(gs.across_scan_separation(0.0, 1.0, 0.0), -1.0) and np.isclose(gs.across_scan_separation(np.pi / 2, 0.0, 1.0), 1.0)
    # with this convention the AC parallax factor is ~ +cos(45 deg) (solar aspect angle), as DR4's parallax_factor_ac (+0.711 to +0.716 for
    # the 12 pre-release sources); the ephemeris AL factor reproduces the scanning law's (Gaia at L2 is ~1 % further out)
    t, psi, pf, _, _ = gm.predict_astrometry_binary_in_terms_of_a0(150., 20., 5., 3., -4., 400., 10., 0.3, 1., 1., 0.5, 1.5, 12., 'dr4', CF)
    pac = gs.parallax_factor_ac(t, psi, 150., 20., pf)
    assert 0.69 < pac.mean() < 0.74 and pac.std() < 0.02
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    e = get_body_barycentric('earth', Time(t * 365.25 + 2457936.875, format='jd', scale='tcb'), ephemeris='builtin').xyz.to('AU').value
    a, dl = np.radians(150.), np.radians(20.)
    al = gt.along_scan_separation(psi, e[0] * np.sin(a) - e[1] * np.cos(a), e[0] * np.cos(a) * np.sin(dl) + e[1] * np.sin(a) * np.sin(dl) - e[2] * np.cos(dl))
    assert np.sqrt(np.mean((1.01 * al - pf) ** 2)) < 0.03 * np.sqrt(np.mean(pf ** 2))


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_2d_sample_fit_from_truth():
    rng = np.random.default_rng(5)
    np.random.seed(5)
    t, psi, pf, _, _ = gm.predict_astrometry_binary_in_terms_of_a0(150., 20., 5., 3., -4., 400., 10., 0.3, 1., 1., 0.5, 1.5, 12., 'dr4', CF)
    x1, y1 = gt.keplerian_relative_orbit(t, 400., 10., 0.3, 1., 1., 0.5, 1.5, CF)
    nb = dict(dra=250.0, ddec=-160.0, flux_ratio=0.3, pmra_rel=2.0, pmdec_rel=-1.0, dplx=0.0)
    d = gs.simulate_windows(t, psi, pf, (0.0, 0.0, 5.0, 3.0, -4.0), (x1, y1), nb, 12.0, rng, window='2d', pf_ac=gs.parallax_factor_ac(t, psi, 150., 20., pf))
    assert d['counts'].shape == (len(t), gs.N_CCD, gs.N_AC, gs.N_SAMPLES) and d['z'].shape == (len(t), gs.N_CCD, gs.N_AC)
    phi_p = 2 * np.pi * 10. / 400.
    X, Y = gt._orbit_basis(t, 400., phi_p, 0.3, CF)
    coef = np.linalg.lstsq(np.c_[X, Y], np.c_[x1, y1], rcond=None)[0]
    start = dict(ra=0.0, dec=0.0, plx=5.0, pmra=3.0, pmdec=-4.0, P=400., phi_p=phi_p, ecc=0.3, A=coef[0, 1], B=coef[0, 0], F=coef[1, 1], G=coef[1, 0],
                 dra=250.0, ddec=-160.0, pmra_rel=2.0, pmdec_rel=-1.0, log10_f=np.log10(0.3), log10_N=np.log10(d['n_counts']), background=d['background'])
    r = (d['counts'] - gs.model_counts(np.array([start.get(k, 0.0) for k in gs.NAMES]), d, CF)) / d['sigma']
    assert abs(np.mean(r ** 2) - 1) < 5 * np.sqrt(2 / r.size)                 # chi2/n = 1 at the true parameters
    fit = gs.fit_samples(d, start, CF)
    assert abs(fit['a0_mas'] - 1.5) < 3 * fit['sigma_a0_mas']
    assert abs(fit['flux_ratio'] - 0.3) < 3 * fit['sigma_flux_ratio']
    for k, v in (('dra', 250.0), ('ddec', -160.0)):
        assert abs(fit['p'][gs.NAMES.index(k)] - v) < 3 * fit['errors'][gs.NAMES.index(k)]
    assert 0.99 < fit['chi2'] / fit['n'] < 1.01
    _, _, _, obs, err = gs.window_centroids(d)                                 # one-star 2D fits: per-transit errors ~ per-CCD / sqrt(8)
    assert abs(np.median(err) / (gm.al_uncertainty_per_ccd_interp(12.0) / np.sqrt(gs.N_CCD)) - 1) < 0.1


# ---------------------------------------------------------------------------------------------------------------- neighbor search (no prior)
def _system(rho, f, seed):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sample_fit'))
    import one_system
    return one_system.make_system(rho, f, seed, CF)


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_neighbor_map_peaks_at_the_neighbor_and_not_at_its_mirror():
    d, nb, prior, truth = _system(150.0, 0.1, 31)
    ps = gs.fit_single_star(d, CF)
    assert ps['flux_ratio'] == 0.0 and not ps['orbit']
    ns = gs.find_neighbor(d, CF, p_single=ps['p'], extent_mas=500.0, pixel_mas=5.0, keep_map=True)
    m = ns['map']
    j = np.unravel_index(np.argmax(m['snr']), m['snr'].shape)
    assert np.hypot(m['dra'][j[1]] - nb['dra'], m['ddec'][j[0]] - nb['ddec']) < 10.0
    assert abs(m['amp'][j] / 0.1 - 1) < 0.2                                  # map amplitude = flux ratio (roughly)
    k = (np.argmin(np.abs(m['ddec'] + m['ddec'][j[0]])), np.argmin(np.abs(m['dra'] + m['dra'][j[1]])))
    assert m['snr'][k] < 0.2 * m['snr'][j]                                    # the window keeps the sign of the offset
    b = ns['best']
    assert ns['detected'] and not ns['ambiguous']
    assert np.hypot(b['dra'] - nb['dra'], b['ddec'] - nb['ddec']) < 3.0 and abs(b['flux_ratio'] / 0.1 - 1) < 0.05


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_find_neighbor_null_and_search_samples_without_prior():
    d, nb, prior, truth = _system(100.0, 0.0, 90003)                         # no neighbor light (f = 0)
    ns = gs.find_neighbor(d, CF, extent_mas=800.0, pixel_mas=10.0)
    assert not ns['detected'] and ns['max_map_snr'] < 5.0
    d, nb, prior, truth = _system(80.0, 0.3, 2207)
    best, info = gs.search_samples(d, CF, prior=None, n_candidates=1, n_rounds=1, neighbor_search=dict(extent_mas=500.0, pixel_mas=10.0))
    assert info['neighbor_search']['detected']
    assert abs(best['p'][5] / 400.0 - 1) < 0.05 and abs(best['a0_mas'] - 1.5) < 3 * best['sigma_a0_mas']
    assert np.hypot(best['p'][12] - nb['dra'], best['p'][13] - nb['ddec']) < 3.0 and abs(best['flux_ratio'] / 0.3 - 1) < 0.05


def _fwhm(u, y):
    i = int(np.argmax(y))
    h = y[i] / 2
    lo, hi = i, i
    while y[lo] > h:
        lo -= 1
    while y[hi] > h:
        hi += 1
    a = u[lo] + (h - y[lo]) / (y[lo + 1] - y[lo]) * (u[lo + 1] - u[lo])
    b = u[hi - 1] + (h - y[hi - 1]) / (y[hi] - y[hi - 1]) * (u[hi] - u[hi - 1])
    return b - a


def test_gaia_lsf_unit_sum_fwhm_asymmetry_and_colour_order():
    x = np.arange(-67, 68) * gs.PIX
    u = np.arange(-9.0, 9.0 + 1e-9, 0.005)
    import csv
    with open(os.path.join(gs._DATA_DIR, 'gaia_edr3_lsf_digitized.csv')) as f:
        rows = [r for r in csv.reader(f) if not r[0].startswith('#')]
    raw = {n: np.array([float(r[i]) for r in rows[1:]]) for i, n in enumerate(rows[0])}
    for fov in (1, 2):
        assert abs(gs.gaia_lsf_density(1.43, fov).sum() * 0.1 / gs.PIX - 1) < 1e-9
        sums = [gs.gaia_profile(x, ph * gs.PIX, 1.43, fov).sum() for ph in np.linspace(0, 1, 11)]
        assert np.all(np.abs(np.array(sums) - 1) < 5e-3)                     # per-sample fluxes of a long window sum to 1 at any phase
        for nu in gs.GAIA_NU:                                                # FWHM = that of the digitized table (independent reader)
            assert abs(_fwhm(u, gs.gaia_lsf(u, nu, fov)) - _fwhm(raw['u_pix'], raw['L_fov%d_nu%.2f' % (fov, nu)])) < 0.01
        mean_u = np.trapz(u * gs.gaia_lsf(u, 1.43, fov), u) / np.trapz(gs.gaia_lsf(u, 1.43, fov), u)
        assert (mean_u > 0.05) if fov == 1 else (mean_u < -0.05)              # diffraction bump on opposite sides in the two FOVs
        widths = [_fwhm(u, gs.gaia_lsf(u, nu, fov)) for nu in np.linspace(1.24, 1.72, 9)]
        assert np.all(np.diff(widths) < 0)                                   # bluer = sharper, monotonic through the interpolation
        assert np.array_equal(gs.gaia_lsf(u, 1.0, fov), gs.gaia_lsf(u, 1.24, fov))    # clamped outside 1.24-1.72
    b = gs.gaia_lsf_basis()
    area = np.trapz(b['table'], b['u'], axis=1)
    assert 0.95 < area[0] < 1.0 and np.all(np.abs(area[1:]) < 0.05 * np.trapz(np.abs(b['table'][1:]), b['u'], axis=1))
    assert np.abs(b['table'][0] - b['table'][0][::-1]).max() < 0.01 * b['table'][0].max()     # H0 even


def test_fov_from_times_and_gaia_truth_in_simulate_windows():
    day = 1 / 365.25
    minute = day / 1440
    t = np.array([0.0, 106.6 * minute, 106.6 * minute + 253.6 * minute, 30 * day, 30 * day + 106.6 * minute, 60 * day, 61 * day])
    assert list(gs.fov_from_times(t)) == [1, 2, 1, 1, 2, 1, 2]                # the last two are isolated: alternate
    assert list(gs.fov_from_times(t[::-1])) == [2, 1, 2, 1, 1, 2, 1]
    rng = np.random.default_rng(1)
    n = len(t)
    psi, pf = rng.uniform(0, 2 * np.pi, n), rng.uniform(-1, 1, n)
    nb = dict(dra=60.0, ddec=0.0, flux_ratio=0.3)
    d = gs.simulate_windows(t, psi, pf, (0.0, 0.0, 5.0, 0.0, 0.0), (np.zeros(n), np.zeros(n)), nb, 15.0, rng, colours=(1.5, 1.3),
                            lsf_truth=dict(gaia_edr3=True))
    assert list(d['fov']) == list(gs.fov_from_times(t)) and d['counts'].shape == (n, gs.N_CCD, gs.N_SAMPLES)
    d2 = gs.simulate_windows(t, psi, pf, (0.0, 0.0, 5.0, 0.0, 0.0), (np.zeros(n), np.zeros(n)), nb, 12.0, rng, colours=(1.5, 1.3),
                             lsf_truth=dict(gaia_edr3=True, fov=2), window='2d', pf_ac=pf)
    assert np.all(d2['fov'] == 2) and d2['counts'].shape == (n, gs.N_CCD, gs.N_AC, gs.N_SAMPLES)


# ---------------------------------------------------------------------------------------------------------------- fitter LSF models
def test_lsf_models_profiles_and_per_fov_slots():
    x = (np.arange(gs.N_SAMPLES) - (gs.N_SAMPLES - 1) / 2) * gs.PIX
    xx = np.stack([x, x])[:, None, :]                                       # two transits, one CCD
    d = dict(nu=(1.48, 1.36), fov=np.array([1, 2]), lsf_model=gs.lsf_model('gaia_edr3'))
    for star, nu in enumerate(d['nu']):
        prof = gs._profile(d, xx, np.array([7.0, 7.0])[:, None, None], star)
        for k, fov in enumerate((1, 2)):
            assert np.allclose(prof[k, 0], gs.gaia_profile(x, 7.0, nu, fov))
    m = gs.lsf_model('colour', 4, fov_shift=True, fov_shape=True)
    d = dict(nu=(1.43, 1.43), fov=np.array([1, 2]), lsf_model=m)
    p = np.zeros(len(gs.NAMES))
    p[gs.NAMES.index('lsf_shift2')] = 10.0
    p[gs.NAMES.index('lsf_b2')] = 0.5
    prof = gs._profile(d, xx, np.zeros((2, 1, 1)), 0, p)
    assert np.allclose(prof[0, 0], gs.colour_profile(x, 0.0, 1.43))                        # FOV1: nominal, origin 0
    assert np.allclose(prof[1, 0], gs.colour_profile(x, 10.0, 1.43, [0.0, 0.5, 0.0, 0.0]))  # FOV2: its own origin and coefficients
    assert gs._shape_names(d) == ['lsf_a1', 'lsf_a2', 'lsf_a3', 'lsf_a4', 'lsf_b1', 'lsf_b2', 'lsf_b3', 'lsf_b4']
    assert gs._shape_names(dict(nu=(1.4, 1.4))) == ['lsf_a%d' % k for k in range(1, 5)] and gs._shift_names(d) == ['lsf_shift', 'lsf_shift2']
    h = gs.gaia_h_basis()
    assert abs(h['nominal'][0].sum() * 0.1 / gs.PIX - 1) < 1e-9 and h['modes'].shape[0] == 3
    with pytest.raises(ValueError):
        gs._profile(dict(nu=(1.4, 1.4), lsf_model=m), xx, np.zeros((2, 1, 1)), 0)           # per-FOV model without d['fov']


def test_gaia_like_basis_unit_nominal_zero_area_shift_free_modes_and_held_out_training():
    b = gs.gaia_like_basis(nus=(1.24, 1.60, 1.72), n_modes=4, n_train=120, n_nominal=40)
    assert list(b['nu']) == [1.24, 1.60, 1.72] and b['nominal'].shape == (3, len(gs._GRID01))
    assert np.allclose(b['nominal'].sum(1) * 0.1 / gs.PIX, 1.0, atol=1e-6)
    assert np.all(np.abs(b['modes'].sum(1) * 0.1 / gs.PIX) < 1e-6)                          # flux-free modes
    slope = np.gradient(b['nominal'][1])
    for mode in b['modes']:
        assert abs(mode @ slope) < 0.05 * np.linalg.norm(mode) * np.linalg.norm(slope)       # nearly no pure shift (removed per colour)
    assert np.all(np.diff(b['explained']) <= 1e-12) and b['explained'][:4].sum() > 0.95
    m = gs.lsf_model('table', 2, basis=b)
    assert m['modes'].shape[0] == 2
    assert np.allclose(gs._table_nominal(m, 1.0), b['nominal'][0]) and np.allclose(gs._table_nominal(m, 1.42), 0.5 * (b['nominal'][0] + b['nominal'][1]))


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_fit_with_gaia_truth_and_true_lsf_model_and_free_binary_shape_fit():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'sample_fit'))
    import one_system
    d, nb, prior, truth = one_system.make_system(150.0, 0.3, 7, CF, colours=(1.48, 1.36), lsf_truth=dict(gaia_edr3=True))
    d['lsf_model'] = gs.lsf_model('gaia_edr3')
    p = gs.fit_single_star(d, CF)['p']
    free = gs.fit_free_binary(d, p, nb=np.array([nb['dra'], nb['ddec'], nb['pmra_rel'], nb['pmdec_rel'], np.log10(0.3)]))
    assert abs(10 ** free['nb'][4] / 0.3 - 1) < 0.02 and np.hypot(free['nb'][0] - nb['dra'], free['nb'][1] - nb['ddec']) < 2.0
    d['lsf_model'] = gs.lsf_model('colour', 4, fov_shift=True, fov_shape=True)
    shape = gs.fit_free_binary(d, p, fit_lsf_shape=True)
    plain = gs.fit_free_binary(d, p)
    assert len(shape['lsf_coeffs']) == 8 and np.any(shape['lsf_coeffs'] != 0) and shape['chi2'] < plain['chi2']


@pytest.mark.skipif(not HAS_SCANS, reason='needs healpix_scans/')
def test_keplerian_neighbor_follows_curved_relative_orbit_that_linear_motion_misses():
    """A 120 mas pair with a 6-yr relative orbit: the keplerian option recovers the relative position at the end of the data; a linear
    neighbor does not and fits the windows worse."""
    rng = np.random.default_rng(7)
    np.random.seed(7)
    t, psi, pf, _, _ = gm.predict_astrometry_binary_in_terms_of_a0(150., 20., 40., 3., -4., 400., 10., 0.3, 1., 1., 0.5, 0.01, 13., 'dr4', CF)
    rel = dict(rel_P_yr=6.0, rel_tp_yr=0.7, rel_ecc=0.3, rel_A=90.0, rel_B=-40.0, rel_F=30.0, rel_G=80.0, rel_q=0.35)
    nb = dict(dra=0.0, ddec=0.0, flux_ratio=0.6, **rel)
    zeros = np.zeros_like(t)
    d = gs.simulate_windows(t, psi, pf, (0.0, 0.0, 40.0, 3.0, -4.0), (zeros, zeros), nb, 13.0, rng)
    t_end = float(t.max())
    east_end, north_end = gs.relative_orbit_offset(np.array([t_end]), *(rel[k] for k in gs.REL_NAMES[:7]))
    sep_true, pa_true = float(np.hypot(east_end, north_end)[0]), float(np.degrees(np.arctan2(east_end, north_end))[0] % 360)
    # starts from a coarse track: the true relative positions in four 1.2-yr windows, rounded to 5 mas (a stand-in for local static fits)
    tc = np.linspace(t.min() + 0.4, t.max() - 0.4, 4)
    e_tr, n_tr = gs.relative_orbit_offset(tc, *(rel[k] for k in gs.REL_NAMES[:7]))
    starts = gs.relative_orbit_starts(tc, np.round(e_tr / 5) * 5, np.round(n_tr / 5) * 5, n=3)
    base = dict(ra=0.0, dec=0.0, plx=40.0, pmra=3.0, pmdec=-4.0, log10_f=np.log10(0.5), log10_N=np.log10(d['n_counts']), background=20.0)
    fits = [gs.fit_samples(d, dict(base, **{k: v for k, v in s.items() if k != 'track_rss'}), CF, orbit=False, neighbor_motion='keplerian',
                           max_nfev=400) for s in starts]
    kep = min(fits, key=lambda f: f['chi2'])
    e0, n0 = gs.relative_orbit_offset(np.array([0.0]), *(rel[k] for k in gs.REL_NAMES[:7]))
    lin = gs.fit_samples(d, dict(base, dra=float(e0[0]), ddec=float(n0[0])), CF, orbit=False, max_nfev=400)
    sep, pa = (float(v[0]) for v in gs.relative_position_at(kep, t_end))
    sep_l, pa_l = (float(v[0]) for v in gs.relative_position_at(lin, t_end))
    assert abs(sep - sep_true) < 2.0 and abs((pa - pa_true + 180) % 360 - 180) < 1.0
    assert abs(sep_l - sep_true) > 3 * abs(sep - sep_true)
    assert kep['chi2'] < lin['chi2'] - 100 and 0.9 < kep['chi2'] / kep['n'] < 1.1
    assert abs(kep['relative_orbit']['rel_q'] - 0.35) < 0.1
    assert 'keplerian_relative_orbit_elements_unvalidated' in kep['flags']

'''Fast tests of the DR4 noise option and the emulated DPAC chain (dr4_chain.py).'''
import math
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import gaiamock as gm  # noqa: E402
from gaiamock3plus import dr4_chain as dc  # noqa: E402

needs_scans = pytest.mark.skipif(not os.path.exists(os.path.join(os.path.dirname(gm.__file__), 'healpix_scans')),
                                 reason='healpix_scans not available')


def test_noise_table_reproduces_prerelease_knots():
    s, c = dc.dr4_al_noise_per_ccd(8.97)
    assert abs(s - 0.060) < 1e-6 and abs(c - 0.083) < 1e-6
    s, c = dc.dr4_al_noise_per_ccd(30.0)          # clamped at the faint end
    assert abs(s - 4.325) < 1e-6


def test_noise_increases_monotonically_faintward_of_g14():
    g = np.linspace(14.1, 20.4, 30)
    tot = np.hypot(*dc.dr4_al_noise_per_ccd(g))
    assert np.all(np.diff(tot) > 0)


def test_visibility_periods_counts_four_day_gaps():
    t = np.array([0.0, 1.0, 2.0, 10.0, 11.0, 30.0]) / 365.25
    assert dc.visibility_periods(t) == 3


def test_gof_is_near_zero_for_expected_chi2():
    assert abs(dc.gof_F2(100.0, 100)) < 0.2


def test_dpac_bin_rejects_outlier_ccd_and_short_transits():
    ccd = dict(transit=np.array([0] * 9 + [1] * 4), t_ast_yr=np.zeros(13), psi=np.zeros(13), plx_factor=np.zeros(13),
               w=np.array([0.0] * 8 + [10.0] + [0.0] * 4), err=np.ones(13))
    b = dc.dpac_bin(ccd)
    assert len(b['w']) == 1            # transit 1 has only 4 CCDs (< 5)
    assert b['n_ccd'][0] == 8          # the 10-sigma CCD is clipped
    assert abs(b['w'][0]) < 1e-12


def test_bic_includes_l0_term():
    sig = np.full(10, 0.5)
    assert abs(dc.bic(10.0, 2, sig) - (10.0 + 2 * math.log(10) + 2 * np.sum(np.log(math.sqrt(2 * math.pi) * sig)))) < 1e-9


@needs_scans
def test_single_star_is_consistent_and_gets_no_published_solution():
    c = gm.read_in_C_functions()
    rng = np.random.default_rng(11)
    geom = dc.scan_geometry(200.0, 20.0, rng)
    sig = dc.photocentre_al(geom, (0, 0, 8.0, 3.0, -2.0), [], c)
    ccd = dc.simulate_ccd_epochs(geom, sig, 13.0, rng)
    out = dc.nss_outcome(ccd, c, rng)
    assert 0.85 < out['agis']['uwe'] < 1.15
    # a valid but unpublished OrbitalPoorlyConstrained (spurious, a0/sigma << 1) is allowed, as in DPAC's description
    assert not out['published']


@needs_scans
def test_clear_orbit_is_published_as_orbital():
    c = gm.read_in_C_functions()
    rng = np.random.default_rng(5)
    geom = dc.scan_geometry(120.0, -30.0, rng)
    orbit = dict(P=300.0, Tp=50.0, e=0.3, a0=0.3, inc=1.0, Omega=0.5, omega=1.2)
    sig = dc.photocentre_al(geom, (0, 0, 10.0, 5.0, -3.0), [orbit], c)
    ccd = dc.simulate_ccd_epochs(geom, sig, 12.0, rng)
    out = dc.nss_outcome(ccd, c, rng)
    assert out['outcome'] == 'Orbital' and out['published']
    assert abs(out['orbit']['P'] - 300.0) < 10.0
    assert abs(out['orbit']['a0'] - 0.3) < 5 * out['orbit']['sigma_a0'] + 0.02


@needs_scans
def test_bootstrap_refits_a_well_supported_orbit():
    c = gm.read_in_C_functions()
    rng = np.random.default_rng(5)
    geom = dc.scan_geometry(120.0, -30.0, rng)
    truth = dict(P=300.0, Tp=50.0, e=0.3, a0=0.5, inc=1.0, Omega=0.5, omega=1.2)
    signal = dc.photocentre_al(geom, (0, 0, 10.0, 5.0, -3.0), [truth], c)
    ccd = dc.simulate_ccd_epochs(geom, signal, 12.0, rng)
    result = dc.nss_outcome(ccd, c, rng, return_binned=True, optimizer='periodogram_multistart_v2')
    report = dc.bootstrap_orbit_reliability(result['binned'], result['orbit'], c,
                                            np.random.default_rng(14), n_resamples=20)
    assert report['n_valid'] == 20
    assert report['passed']
    assert report['P_16'] < result['orbit']['P'] < report['P_84']
    assert report['a0_16'] < result['orbit']['a0'] < report['a0_84']
    missing = dict(result['orbit'], sigma_P=np.nan)
    report = dc.bootstrap_orbit_reliability(result['binned'], missing, c,
                                            np.random.default_rng(14), n_resamples=20)
    assert report['passed'] is None


def test_bootstrap_preserves_rows_and_vetoes_unstable_period(monkeypatch):
    n = 60
    time = np.arange(n, dtype=float)
    binned = dict(t_ast_yr=time, psi=time + 1, plx_factor=-time, w=2 * time, err=np.ones(n))
    orbit = dict(P=100.0, sigma_P=1.0, a0=1.0, sigma_a0=.1, jitter=.2, rejected_transit=1,
                 P_min=10.0, P_max=1000.0, optimizer='unused')

    def alternate_period(samples, err, c_funcs, p_min, p_max, optimizer):
        t = samples['t_ast_yr']
        assert len(t) == n - 1
        assert len(np.unique(t)) < len(t)
        assert 1 not in t
        np.testing.assert_array_equal(samples['psi'], t + 1)
        np.testing.assert_array_equal(samples['plx_factor'], -t)
        np.testing.assert_array_equal(samples['w'], 2 * t)
        np.testing.assert_allclose(err, np.hypot(1, .2))
        return np.array([0, 0, 1, 0, 0, 170, .1, 0, 1, 0, 0, .5], float), 60.0

    monkeypatch.setattr(dc, '_search_orbit', alternate_period)
    report = dc.bootstrap_orbit_reliability(binned, orbit, None, np.random.default_rng(24), n_resamples=8)
    assert report['n_valid'] == 8
    assert not report['passed']
    assert report['P_max_offset_sigma'] == 70.0


def test_campbell_errors_do_not_use_indefinite_covariance():
    cov = np.eye(12)
    cov[8, 9] = cov[9, 8] = 2.0
    assert np.all(np.isnan(dc._campbell_errors(np.ones(12), cov, np.random.default_rng(14))))


@pytest.mark.parametrize('result_period, expected', [(10000.00000000001, True), (10000.01, None)])
def test_bootstrap_distinguishes_roundoff_at_the_period_bound(monkeypatch, result_period, expected):
    time = np.arange(60, dtype=float)
    binned = dict(t_ast_yr=time, psi=time + 1, plx_factor=-time, w=2 * time, err=np.ones_like(time))
    orbit = dict(P=10000., sigma_P=1.0, a0=1.0, sigma_a0=.1, jitter=.2, rejected_transit=None,
                 P_min=10.0, P_max=10000.0, optimizer='unused')

    def period_at_bound(*args):
        return np.array([0, 0, 1, 0, 0, result_period, .1, 0, 1, 0, 0, .5], float), 60.0

    monkeypatch.setattr(dc, '_search_orbit', period_at_bound)
    result = dc.bootstrap_orbit_reliability(binned, orbit, None, np.random.default_rng(24), n_resamples=4)
    assert result['passed'] is expected
    if expected:
        assert result['P_16'] == result['P_84'] == 10000.


@needs_scans
def test_refit_all_preserves_catalogue_outcome_outside_lists(monkeypatch):
    c = gm.read_in_C_functions()
    rng = np.random.default_rng(5)
    geom = dc.scan_geometry(120.0, -30.0, rng)
    truth = dict(P=300.0, Tp=50.0, e=0.3, a0=0.3, inc=1.0, Omega=0.5, omega=1.2)
    signal = dc.photocentre_al(geom, (0, 0, 10.0, 5.0, -3.0), [truth], c)
    ccd = dc.simulate_ccd_epochs(geom, signal, 12.0, rng)
    monkeypatch.setattr(dc, 'input_lists', lambda *args: [])
    nominal = dc.nss_outcome(ccd, c, rng)
    refit = dc.nss_outcome(ccd, c, rng, refit_all=True, optimizer='periodogram_multistart_v2')
    assert nominal['outcome'] == refit['outcome'] == 'not_in_input'
    assert not refit['published']
    assert abs(refit['orbit']['P'] - 300.0) < 10.0
    assert refit['orbit']['publication_fails'] == []

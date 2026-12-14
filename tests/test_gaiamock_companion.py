"""Tests of the companion-aware orbit fit (gaiamock_companion): noise model, Student-t scale, neighbour motion, orbit recovery."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_blends as gb
from gaiamock3plus import gaiamock_companion as gc


@pytest.fixture(scope='module')
def c_funcs():
    return gm.read_in_C_functions()


def _host(c_funcs, neighbour=None, period=None, a0_mas=0.0, seed=2, g_mag=13.0, parallax=10.0):
    return gb.simulate_blended_binary(100.0, -30.0, g_mag, parallax, neighbour=neighbour, period=period, ecc=0.3, a0_mas=a0_mas,
                                      tp_days=50.0, pmra=40.0, pmdec=-25.0, seed=seed, c_funcs=c_funcs)


def test_excess_noise_is_zero_without_a_neighbour_and_grows_near_one(bundled_dr4_scans, c_funcs):
    nb = dict(dra=300.0, ddec=200.0, flux_ratio=0.3)
    d, _ = _host(c_funcs, nb)
    mp = np.asarray(d['multipeak'], bool)
    ex, nu = gc.excess_noise(d, [])                   # multipeak transits keep their constant term even without a catalogued neighbour
    assert np.all(ex[~mp] == 0) and np.all(nu[~mp] == gc.NOISE_S1_V2['nu_isolated'])
    assert np.all(ex[mp] == gc.NOISE_S1_V2['sigma_multipeak_mas'])
    ex, nu = gc.excess_noise(d, [nb])
    s, _ = gb.neighbour_separations(d, nb)
    w = gb.neighbour_in_window(d, nb) & ~np.asarray(d['multipeak'], bool)
    assert w.sum() > 5
    assert np.all(ex[w] > 0)
    assert np.median(ex[w & (np.abs(s) < 300)]) >= np.median(ex[w & (np.abs(s) > 600)]) if np.any(w & (np.abs(s) > 600)) else True


def test_t_scale_recovers_the_injected_excess_noise_scale():
    rng = np.random.default_rng(4)
    n, nu = 4000, 3.0
    err, ex = np.full(n, 0.1), np.full(n, 0.3)
    for k_true in (0.5, 1.0, 2.0):
        r = np.sqrt(err ** 2 + (k_true * ex) ** 2) * rng.standard_t(nu, n)
        assert abs(gc._t_scale(r, err, ex, np.full(n, nu)) / k_true - 1) < 0.1


def test_motion_hypotheses():
    nb = dict(dra=(300.0, 2.0), ddec=(0.0, 2.0), flux_ratio=(0.2, 0.02))
    h = gc.neighbour_motion_hypotheses(nb, 10.0, 50.0, -20.0, field_parallax=0.5)
    assert h['common']['dplx'] == 0.0 and h['common']['pmra_rel'][0] == 0.0
    assert h['field']['dplx'] == pytest.approx(-9.5)
    assert h['field']['pmra_rel'][0] == -50.0 and h['field']['pmdec_rel'][0] == 20.0


@pytest.mark.parametrize('kind', ['common', 'field'])
def test_choose_neighbour_motion_picks_the_true_motion(bundled_dr4_scans, c_funcs, kind):
    base = dict(dra=400.0, ddec=-300.0, flux_ratio=0.5)
    truth = gc.neighbour_motion_hypotheses(base, 10.0, 40.0, -25.0)[kind]
    d, _ = _host(c_funcs, truth, seed=7)
    hyp = gc.neighbour_motion_hypotheses(base, 10.0, 40.0, -25.0)
    best, chi2 = gc.choose_neighbour_motion(d, {k: [v] for k, v in hyp.items()})
    assert best == kind
    assert abs(chi2['common'] - chi2['field']) > 10


def test_companion_aware_fit_recovers_an_orbit_and_rejects_a_null(bundled_dr4_scans, c_funcs):
    nb = dict(dra=700.0, ddec=300.0, flux_ratio=0.25)
    d, _ = _host(c_funcs, nb, period=300.0, a0_mas=1.5, seed=11)
    out = gc.fit_companion_aware(d, [nb], c_funcs, keep_fits=False, period_bounds=(20.0, 3000.0))
    assert out['secure']
    assert abs(out['orbit']['period_days'] / 300.0 - 1) < 0.05
    assert abs(out['orbit']['a0_mas'] - 1.5) < 4 * out['orbit']['sigma_a0_mas'] + 0.1
    assert out['sigma_factor'] >= 1.0
    d0, _ = _host(c_funcs, nb, seed=12)
    null = gc.fit_companion_aware(d0, [nb], c_funcs, keep_fits=False, period_bounds=(20.0, 3000.0))
    assert not null['secure']

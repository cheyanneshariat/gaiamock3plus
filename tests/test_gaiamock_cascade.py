"""Hidden-tertiary cascade: a simulated triple is found, kept and given a covering outer-mass limit; an outer orbit
alone gives no kept inner orbit; the decision rules, RV check and parallax-bias fill behave as documented."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_cascade as gc
from gaiamock3plus.orbit_examples import compact_example

PARALLAX = 10.0                                      # mas, fixed in orbit_examples._al


@pytest.fixture(scope="module")
def c_funcs():
    return gm.read_in_C_functions()


def _epoch(data):
    return {k: np.asarray(getattr(data, k), float) for k in gc.KEYS}


def _fm(a0, P):
    return (a0 / PARALLAX) ** 3 / (P / 365.25) ** 2


def test_design_matrix_and_likelihood_match_gaiamock(c_funcs):
    data, _, _ = compact_example((23.0, 900.0), (0.6, 3.0), (0.1, 0.3))
    t, psi, pf, y, e = _epoch(data).values()
    for P, phi, ecc in ((900.0, 1.0, 0.3), (37.0, 4.0, 0.6)):
        chi2, mu = gm.get_astrometric_chi2(t, psi, pf, y, e, P, phi, ecc, c_funcs)
        D = gc.orbit_design(t, psi, pf, P, phi, ecc, c_funcs) / e[:, None]
        sol, *_ = np.linalg.lstsq(D, y / e, rcond=None)
        assert np.sum((D @ sol - y / e) ** 2) == pytest.approx(chi2, rel=1e-9)
        assert np.allclose(sol, mu, atol=1e-9)
        assert gc._lnlike([t, psi, pf, y, e], [P], [phi], [ecc])[0] == pytest.approx(-0.5 * chi2, rel=1e-9)


def test_simulated_triple_is_kept_and_outer_limit_covers_truth(c_funcs):
    data, _, _ = compact_example((23.0, 900.0), (0.6, 3.0), (0.1, 0.3))
    out = gc.run_cascade(_epoch(data), source_id=123, G=12.0, c_funcs=c_funcs, options=gc.search_options(False))
    assert out["selected"] == "two_orbits" and out["two_signal"] and out["thresholds_pass"]
    assert out["vet"]["P_in"] == pytest.approx(23.0, rel=0.002)
    assert out["keep"] == dict(keep=True, tier="gold", reasons=[])
    assert out["holdout"]["passed"]
    o = out["outer"]
    assert o["outer_status"] == "ok" and o["ess"] > 3000
    assert o["P_q50"] == pytest.approx(900.0, rel=0.02)
    assert o["fm_q00135"] < _fm(3.0, 900.0) < o["fm_q84"] * 1.1


def test_outer_orbit_alone_gives_no_kept_inner_orbit(c_funcs):
    data, _, _ = compact_example((900.0,), (3.0,), (0.3,))
    out = gc.run_cascade(_epoch(data), source_id=7, G=12.0, c_funcs=c_funcs, options=gc.search_options(False),
                         holdout=False, outer=False)
    assert not out["keep"]["keep"]


def test_partial_outer_orbit_gives_a_conservative_mass_limit(c_funcs):
    data, _, truth = compact_example((6000.0,), (6.0,), (0.3,), partial_phase=True)
    t, psi, pf, y, e = _epoch(data).values()
    s = gc.outer_mass_limit(t, psi, pf, y, e, P_in=20.0, start=(6000.0, 0.3, 0.0, np.nan), c_funcs=c_funcs,
                            n_prior=40000, n_round=10000, ess_min=1500, n_resample=3000)
    assert s["ess"] > 1500
    assert 0 < s["fm_q00135"] < _fm(6.0, 6000.0)
    assert s["P_q16"] > 0.5 * np.ptp(t) * 365.25           # an orbit longer than about half the baseline


def _vet(**changes):
    v = dict(vet_status="ok", basic=True, jackknife_pass=True, flag_scan_window=False, flag_plx_sig=False,
             dchi2_alt=100.0, dbic_scan=50.0, dchi2_alt_pair=None, P_in=20.0)
    v.update(changes)
    return v


def test_keep_rules():
    assert gc.keep_inner_orbit(_vet(), 80) == dict(keep=True, tier="gold", reasons=[])
    assert gc.keep_inner_orbit(_vet(dchi2_alt_pair=10.0, P_alt_pair=[7.0, 300.0]), 80)["tier"] == "silver"
    outer_only = gc.keep_inner_orbit(_vet(dchi2_alt_pair=10.0, P_alt_pair=[20.2, 900.0]), 80)
    assert outer_only["tier"] == "gold" and "outer_period_ambiguous" in outer_only["reasons"]
    assert gc.keep_inner_orbit(_vet(dchi2_alt_pair=40.0, P_alt_pair=[7.0, 300.0]), 80)["tier"] == "gold"
    assert gc.keep_inner_orbit(_vet(), 29)["tier"] == "rejected"
    assert "few_transits" in gc.keep_inner_orbit(_vet(), 45)["reasons"]
    short = gc.keep_inner_orbit(_vet(P_in=1.7), 80)
    assert short["tier"] == "needs_confirmation" and not short["keep"]
    assert gc.keep_inner_orbit(_vet(P_in=1.7), 80, confirmed_by="rv")["tier"] == "gold"
    for bad in (dict(basic=False), dict(jackknife_pass=False), dict(flag_scan_window=True), dict(flag_plx_sig=True),
                dict(dchi2_alt=24.0), dict(dbic_scan=9.0), dict(vet_status="vet_error")):
        assert gc.keep_inner_orbit(_vet(**bad), 80)["tier"] == "rejected"


def test_rv_period_check_finds_the_inner_period_and_not_noise():
    rng = np.random.default_rng(3)
    t = np.sort(rng.uniform(0, 1900, 25))
    err = np.full(t.size, 1.0)
    rv = 15.0 * np.sin(2 * np.pi * t / 12.3 + 0.4) + 3.0 * np.sin(2 * np.pi * t / 800.0) + rng.normal(0, err)
    hit = gc.rv_period_check(t, rv, err, 12.3, P_out=800.0)
    assert hit["confirmed"] and hit["P_rv"] == pytest.approx(12.3, rel=0.01)
    miss = gc.rv_period_check(t, rng.normal(0, err), err, 12.3)
    assert not miss["confirmed"]
    assert not gc.rv_period_check(t[:8], rv[:8], err[:8], 12.3)["confirmed"]          # too few RVs
    assert gc.rv_expected_dchi2(1.0, 10.0, 12.3, 0.1, err) > 100 > gc.rv_expected_dchi2(0.01, 10.0, 12.3, 0.1, err)


def test_parallax_bias_fill_and_period_comparison():
    G = np.r_[np.full(12, 10.1), np.full(12, 12.6)]
    c = np.r_[np.full(12, 1.1), np.full(12, np.nan)]
    b = np.r_[np.full(12, -0.03), np.full(12, -0.05)]
    cells = gc.parallax_bias_cells(G, c, b)
    assert gc.fill_parallax_bias(10.1, 1.1, -0.02, cells) == (-0.02, "gaia_source")
    assert gc.fill_parallax_bias(10.1, 1.1, 0.0, cells) == (pytest.approx(-0.03), "cell_median_G_bprp")
    assert gc.fill_parallax_bias(12.6, np.nan, np.nan, cells) == (pytest.approx(-0.05), "cell_median_G")
    assert gc.fill_parallax_bias(18.0, 2.0, np.nan, cells)[1] == "median_all"
    assert gc.compare_periods(1050.0, 1000.0) and not gc.compare_periods(1150.0, 1000.0)

"""Inner-orbit vetting of two-signal fits: a real triple is repaired and kept, a scan-angle artefact is rejected."""
from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_vetting as vt
from gaiamock3plus.gaiamock_orbits import search_orbits
from gaiamock3plus.orbit_examples import compact_example


@pytest.fixture(scope="module")
def c_funcs():
    return gm.read_in_C_functions()


def test_alias_is_repaired_and_real_inner_orbit_passes(c_funcs):
    data, _, _ = compact_example((23.0, 900.0), (0.6, 3.0), (0.1, 0.3))
    first = search_orbits(data, (1.0, 3000.0), n_orbits=2, c_funcs=c_funcs)["best"]
    fit, info = vt.repair_two_orbit_fit(data, fit=first, c_funcs=c_funcs)
    assert fit.chi2_al <= first.chi2_al
    periods = sorted(o.period_days for o in fit.orbits)
    assert periods[0] == pytest.approx(23.0, rel=0.002)
    assert periods[1] == pytest.approx(900.0, rel=0.02)
    result = vt.vet_inner_orbit(data, fit, c_funcs=c_funcs)
    assert result["ref_consistent"] and result["basic"] and result["jackknife_pass"]
    assert result["dchi2_alt"] > 25 and result["dbic_scan"] > 10 and result["kareem_alt_scan"]
    assert vt.gold(result)


def test_scan_angle_signal_is_not_an_inner_orbit(c_funcs):
    outer, _, _ = compact_example((900.0,), (3.0,), (0.3,))
    fake = replace(outer, ast_obs=outer.ast_obs + 0.25 * np.sin(3 * outer.psi) - 0.2 * np.cos(3 * outer.psi))
    first = search_orbits(fake, (1.0, 3000.0), n_orbits=2, c_funcs=c_funcs)["best"]
    fit, _ = vt.repair_two_orbit_fit(fake, first, c_funcs=c_funcs)
    result = vt.vet_inner_orbit(fake, fit, c_funcs=c_funcs)
    assert result["dbic_scan"] < 0
    assert not result["kareem_alt_scan"] and not vt.gold(result)


def test_flags_and_visit_groups():
    assert vt.in_scan_window(91.0) and not vt.in_scan_window(60.0) and not vt.in_scan_window(np.nan)
    data, _, _ = compact_example((), (), ())
    order = np.random.default_rng(1).permutation(data.t_ast_yr.size)
    shuffled = replace(data, **{k: np.asarray(getattr(data, k))[order] for k in
                                ("t_ast_yr", "psi", "plx_factor", "ast_obs", "ast_err")})
    labels = vt.visit_groups(shuffled)
    t = np.asarray(shuffled.t_ast_yr)
    for g in np.unique(labels):
        inside = np.sort(t[labels == g]) * 365.25
        assert np.all(np.diff(inside) <= 4.0)
    assert len(np.unique(labels)) > 10


def test_prewhitening_seed_recovers_a_missed_inner_orbit(c_funcs):
    data, _, _ = compact_example((23.0, 900.0), (0.6, 3.0), (0.1, 0.3))
    wrong = search_orbits(data, [(3.0, 8.0), (400.0, 600.0)], n_orbits=2, c_funcs=c_funcs)["best"]
    one = search_orbits(data, (1.0, 3000.0), n_orbits=1, c_funcs=c_funcs)["best"]
    fit, info = vt.repair_two_orbit_fit(data, wrong, seeds=(one.orbits[0],), c_funcs=c_funcs)
    assert info["repaired"]
    periods = sorted(o.period_days for o in fit.orbits)
    assert periods[0] == pytest.approx(23.0, rel=0.002) and periods[1] == pytest.approx(900.0, rel=0.02)


def test_refine_from_orbits_moves_a_nested_model_to_the_better_pair(c_funcs):
    data, _, _ = compact_example((23.0, 900.0), (0.6, 3.0), (0.1, 0.3))
    right = search_orbits(data, [(20.0, 26.0), (700.0, 1100.0)], n_orbits=2, c_funcs=c_funcs)["best"]
    wrong = search_orbits(data, [(3.0, 8.0), (400.0, 600.0)], n_orbits=2, motion_order=2, c_funcs=c_funcs)["best"]
    fit, improved = vt.refine_from_orbits(data, wrong, right.orbits, motion_order=2, c_funcs=c_funcs)
    assert improved and fit.n_parameters == wrong.n_parameters
    assert min(o.period_days for o in fit.orbits) == pytest.approx(23.0, rel=0.002)


def test_repair_reports_the_best_different_period_pair(c_funcs):
    data, _, _ = compact_example((23.0, 900.0), (0.6, 3.0), (0.1, 0.3))
    wrong = search_orbits(data, [(3.0, 8.0), (400.0, 600.0)], n_orbits=2, c_funcs=c_funcs)["best"]
    fit, info = vt.repair_two_orbit_fit(data, wrong, c_funcs=c_funcs)
    assert info["repaired"]
    assert info["chi2_alt_pair"] is not None and info["chi2_alt_pair"] - fit.chi2_al > 25
    ref = sorted(o.period_days for o in fit.orbits)
    assert max(abs(np.log(a / b)) for a, b in zip(sorted(info["P_alt_pair"]), ref)) > 0.05

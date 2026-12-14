"""Mutual inclinations and stability of two-orbit fits."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_triples as tri
from gaiamock3plus.gaiamock_orbits import _photocenter_summary, search_orbits
from gaiamock3plus.orbit_examples import compact_example


def test_angles_match_the_fitter_convention():
    rng = np.random.default_rng(5)
    for _ in range(20):
        ti = rng.normal(0, 1, 4)
        ours = tri.angles_from_thiele_innes(*ti)
        ref = _photocenter_summary(ti, None)
        assert ours[0] == pytest.approx(ref["a0_mas"])
        assert ours[1] == pytest.approx(ref["inclination_deg"])
        assert ours[2] == pytest.approx(np.degrees(ref["node_radians"]))
        assert ours[3] == pytest.approx(np.degrees(ref["argument_periastron_radians"]))


def test_mutual_inclination_identities():
    j, j_flip = tri.mutual_inclinations(60., 30., 60., 30.)
    assert j == pytest.approx(0., abs=1e-6) and j_flip == pytest.approx(120.)
    j, j_flip = tri.mutual_inclinations(20., 10., 50., 100.)
    assert j == pytest.approx(j_flip)          # nodes 90 deg apart: both solutions agree


def test_mardling_aarseth_boundary_matches_the_published_form():
    p_in, m_in, m3, e, incl = 10., 1.6, 0.8, .3, 40.
    y = 2.8 * (1 + m3 / m_in) ** .4 * (1 + e) ** .4 * (1 - e) ** -1.2 * (1 - .3 * incl / 180.)
    p_out_min = p_in * y ** 1.5 * np.sqrt(m_in / (m_in + m3))
    assert tri.mardling_aarseth_ratio(p_in, p_out_min, e, m_in, m3, incl) == pytest.approx(1.)
    assert tri.mardling_aarseth_ratio(p_in, 2 * p_out_min, e, m_in, m3, incl) > 1.


def test_two_orbit_fit_gives_the_true_mutual_inclination():
    data, _, truth = compact_example()
    fit = search_orbits(data, [(40., 200.), (500., 2600.)], n_orbits=2, c_funcs=gm.read_in_C_functions())["best"]
    elements = sorted(truth["orbits"], key=lambda o: o["period"])
    j_true, j_true_flip = tri.mutual_inclinations(*(np.degrees(v) for o in elements
                                                    for v in (o["inclination"], o["node"] % np.pi)))
    result = tri.mutual_inclination_from_fit(fit, data)
    assert not result["resolved"]
    for key, true in (("J_deg", j_true), ("J_flipped_deg", j_true_flip)):
        sigma = (result[key]["hi"] - result[key]["lo"]) / 2
        assert abs(result[key]["median"] - true) < 3 * sigma

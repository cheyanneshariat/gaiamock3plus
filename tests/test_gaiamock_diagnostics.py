"""DPAC-comparable diagnostics: real orbits pass, scan-angle artefacts are flagged."""
from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_diagnostics as dg
from gaiamock3plus.gaiamock_orbits import search_orbits
from gaiamock3plus.orbit_examples import compact_example

REF = {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}


@pytest.fixture(scope="module")
def c_funcs():
    return gm.read_in_C_functions()


def test_real_orbit_passes_and_scan_angle_signal_is_flagged(c_funcs):
    data, _, _ = compact_example((173.,), (1.7,), (.23,))
    fit = search_orbits(data, (45., 2600.), c_funcs=c_funcs)["best"]
    real = dg.orbit_validation_statistics(data, fit, c_funcs=c_funcs)
    assert real["dbic_k0"] > 100 and real["dbic_k1_hp"] > 0 and not real["artefact_warning"]
    span = np.ptp(data.t_ast_yr) * 365.25
    assert abs(real["dfreq_h3"]) * span < .1
    assert real["semi_major_axis_h3"] == pytest.approx(real["semi_major_axis"], rel=.05)

    static, _, _ = compact_example((), (), ())
    fake = replace(static, ast_obs=static.ast_obs + 1.2 * np.sin(3 * static.psi) - .8 * np.cos(3 * static.psi))
    spurious = search_orbits(fake, (45., 2600.), c_funcs=c_funcs)["best"]
    flagged = dg.orbit_validation_statistics(fake, spurious, c_funcs=c_funcs)
    assert flagged["artefact_warning"]
    assert flagged["dbic_k0"] < 0 and 3 in flagged["best_k0_model"]["scan_harmonics"]


def test_rv_jackknife_keeps_a_clean_period(c_funcs):
    rng = np.random.default_rng(8)
    t = np.sort(rng.uniform(-900, 900, 30))
    v = gm.predict_radial_velocities(t, 64., 10., .2, 1., 15., 0., c_funcs) + rng.normal(0, .8, t.size)
    rv = dict(t_day=t, rv_kms=v + 3., sigma_kms=np.full(t.size, .8), instrument=np.full(t.size, "gaia_rvs"),
              component="A", source="simulation", contamination_status="clean",
              calibration_status="declared_simulation", velocity_frame="barycentric", **REF)
    result = dg.rv_jackknife(rv, (5., 500.), time_reference=REF, c_funcs=c_funcs)
    assert result["periods_days"][0] == pytest.approx(64., rel=.01)
    assert result["n_refits"] == 30 and result["fraction_same_period"][0] > .95


def test_photometric_period_check():
    rng = np.random.default_rng(9)
    t = np.sort(rng.uniform(0, 2000, 120))
    err = np.full(t.size, .002)
    noise = 1 + rng.normal(0, .002, t.size)
    ellipsoidal = noise + .004 * np.cos(4 * np.pi * t / 31.7)
    assert dg.photometric_period_check(t, ellipsoidal, err, 31.7)["period_in_photometry"]
    assert not dg.photometric_period_check(t, noise, err, 31.7)["period_in_photometry"]

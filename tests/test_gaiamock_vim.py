"""Variability-induced motion models (SIMULATION)."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_vim as vim
from gaiamock3plus.gaiamock_orbits import ALData, fit_fixed
from gaiamock3plus.orbit_examples import sky_and_velocity


def _base(seed, n=120):
    rng = np.random.default_rng(seed)
    day = np.sort(rng.uniform(-1050, 950, n))
    psi = rng.uniform(-np.pi, np.pi, n)
    pf = np.sin(2 * np.pi * day / 365.25) * np.sin(psi) + .4 * np.cos(2 * np.pi * day / 365.25) * np.cos(psi)
    w = 5. * pf + (8 * day / 365.25) * np.sin(psi) - (3 * day / 365.25) * np.cos(psi)
    return rng, day, psi, pf, w


def test_vimf_recovers_the_offset_of_an_eclipsing_binarys_third_light():
    rng, day, psi, pf, w = _base(1)
    phase = (day / 2.73) % 1
    flux = np.where(np.abs(phase - .2) < .04, .55, 1.) * (1 + rng.normal(0, .003, day.size))
    reference = flux.mean()
    w = w + (reference / flux - 1) * (3. * np.sin(psi) - 2. * np.cos(psi)) + rng.normal(0, .1, day.size)
    data = ALData(day / 365.25, psi, pf, w, np.full(day.size, .1))
    fit = fit_fixed(vim.with_vim(data, flux, "VIMF"))
    assert fit.parameters["vim_d_ra_mas"] == pytest.approx(3., abs=.1)
    assert fit.parameters["vim_d_dec_mas"] == pytest.approx(-2., abs=.1)
    assert fit.bic < fit_fixed(data).bic - 100


def test_vimo_recovers_the_flux_factor_of_a_variable_star_orbit():
    rng, day, psi, pf, w = _base(2, n=140)
    flux = 1 + .35 * np.sin(2 * np.pi * day / 13.7 + .4) + rng.normal(0, .003, day.size)
    reference = flux.mean()
    orbit = dict(period=410., eccentricity=.2, epoch=60., node=1.0, inclination=1.1, argument=2.3)
    east, north, _, _ = sky_and_velocity(day, axis=2.0, **orbit)
    factor = 1 - .6 * reference / flux
    w = w + factor * (east * np.sin(psi) + north * np.cos(psi)) + rng.normal(0, .08, day.size)
    data = ALData(day / 365.25, psi, pf, w, np.full(day.size, .08))
    result = vim.fit_vim_models(data, flux, period_bounds=(100., 2000.), c_funcs=gm.read_in_C_functions())
    assert result["preferred"] == "VIMO"
    v = result["vimo"]
    assert v["flux_factor_cms"] == pytest.approx(.6, abs=.05)
    assert v["cms_interval_dchi2_1"][0] - .03 < .6 < v["cms_interval_dchi2_1"][1] + .03
    assert v["period_days"] == pytest.approx(410., rel=.02)
    assert v["a_variable_mas"] == pytest.approx(2.0, rel=.08)
    assert result["bic"]["VIMO"] < result["bic"]["orbit"] - 20

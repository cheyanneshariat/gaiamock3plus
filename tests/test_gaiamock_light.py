"""Photocentre-to-primary scale from joint AL + RV fits (SIMULATION)."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_light import joint_covariance, light_fraction_from_scale, photocentre_scale
from gaiamock3plus.gaiamock_orbits import ALData, search_orbits
from gaiamock3plus.orbit_examples import sky_and_velocity

AU_KM = 149597870.7
REF = {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}
OUTER = dict(period=780., eccentricity=.35, epoch=-150., node=2.1, inclination=np.radians(55.), argument=4.)


def _data(seed, alpha_p):
    rng = np.random.default_rng(seed)
    day = np.sort(rng.uniform(-1050, 950, 115))
    psi = rng.uniform(-np.pi, np.pi, day.size)
    pf = np.sin(2 * np.pi * day / 365.25) * np.sin(psi) + .4 * np.cos(2 * np.pi * day / 365.25) * np.cos(psi)
    east, north, _, _ = sky_and_velocity(day, axis=alpha_p * .3 * 4., **OUTER)
    al = ALData(day / 365.25, psi, pf, 4. * pf + east * np.sin(psi) + north * np.cos(psi)
                + rng.normal(0, .1, day.size), np.full(day.size, .1), REF)
    t_rv = np.sort(rng.choice(day, 40, replace=False))
    _, _, _, v = sky_and_velocity(t_rv, axis=.3, **OUTER)
    rv = dict(t_day=t_rv, rv_kms=15. + v * AU_KM / 86400 + rng.normal(0, .3, 40), sigma_kms=np.full(40, .3),
              instrument=np.full(40, "gaia_rvs"), component="primary", source="simulation",
              contamination_status="clean", calibration_status="declared_simulation",
              velocity_frame="barycentric", **REF)
    return al, rv


@pytest.mark.parametrize("alpha_true", [1.0, 0.6])
def test_scale_recovers_the_photocentre_fraction(alpha_true):
    c = gm.read_in_C_functions()
    al, rv = _data(31, alpha_true)
    fit = search_orbits(al, (600., 1000.), n_orbits=1, rv=rv, c_funcs=c)["best"]
    cov = joint_covariance(fit, al, rv, c_funcs=c)
    assert cov["chi2_check"] == pytest.approx(cov["chi2_fit"], rel=1e-9)
    assert "orbit0:cos_inclination" in cov["names"]
    (result,) = photocentre_scale(fit, al, rv, c_funcs=c)
    assert result["alpha_p_16"] - .05 < alpha_true < result["alpha_p_84"] + .05
    assert (abs(result["z_dark"]) < 3) == (alpha_true == 1.0)
    with_bias = photocentre_scale(fit, al, rv, parallax_bias_mas=-0.04, c_funcs=c)[0]
    assert with_bias["alpha_p_median"] < result["alpha_p_median"]


def test_light_fraction_relation():
    assert light_fraction_from_scale(1.0, .3) == pytest.approx(0.)
    assert light_fraction_from_scale(.5, .3) == pytest.approx(.15)
    assert light_fraction_from_scale(.5, .3, same_side=False) == pytest.approx(.45)

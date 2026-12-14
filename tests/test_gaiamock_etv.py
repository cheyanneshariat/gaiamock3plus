"""Joint outer-orbit fits of Gaia AL positions, eclipse times and systemic RVs (SIMULATION)."""
import numpy as np
import pytest

from gaiamock3plus.gaiamock_etv import AU_KM, AU_LIGHT_SECONDS, EclipseTimes, fit_eclipse_timing_orbit
from gaiamock3plus.gaiamock_orbits import ALData
from gaiamock3plus.orbit_examples import sky_and_velocity

TAU = 2 * np.pi
ORBIT = dict(period=700.0, eccentricity=0.3, epoch=120.0, node=1.1, inclination=np.radians(60.0), argument=2.0)
A1_AU, PARALLAX = 0.9, 3.0


def _system(seed, light_ratio=1.0, with_al=True, n_rv=0):
    rng = np.random.default_rng(seed)
    al = None
    if with_al:
        day = np.sort(rng.uniform(-1050, 950, 115))
        psi = rng.uniform(-np.pi, np.pi, day.size)
        plx = np.sin(TAU * day / 365.25 + .8) * np.sin(psi) + .4 * np.cos(TAU * day / 365.25 + .5) * np.cos(psi)
        east, north, _, _ = sky_and_velocity(day, axis=A1_AU * PARALLAX * light_ratio, **ORBIT)
        w = (.3 + 4 * day / 365.25) * np.sin(psi) + (-.2 - 7 * day / 365.25) * np.cos(psi) + PARALLAX * plx
        w += east * np.sin(psi) + north * np.cos(psi) + rng.normal(0, .1, day.size)
        al = ALData(day / 365.25, psi, plx, w, np.full(day.size, .1))
    cycles = np.sort(rng.choice(np.arange(-900, 1000), 60, replace=False)).astype(float)
    cycles[::3] += .5
    t_geo = .37 + 2.7 * cycles
    _, _, depth, _ = sky_and_velocity(t_geo, axis=A1_AU, **ORBIT)
    t_obs = t_geo + (depth * AU_LIGHT_SECONDS + rng.normal(0, 20., cycles.size)) / 86400.
    etv = EclipseTimes(t_obs, cycles, np.full(cycles.size, 20.), 2.7 * (1 + 2e-7), .3703,
                       np.where(cycles % 1 == 0, "primary", "secondary"))
    rv = None
    if n_rv:
        t_rv = np.sort(rng.uniform(-1500, 1500, n_rv))
        _, _, _, rate = sky_and_velocity(t_rv, axis=A1_AU, **ORBIT)
        rv = dict(t_day=t_rv, rv_kms=-12. + rate * AU_KM / 86400. + rng.normal(0, 1., n_rv),
                  sigma_kms=np.ones(n_rv))
    return al, etv, rv


def _close(value, truth, error, n=4.):
    assert abs(value - truth) < n * error


@pytest.mark.parametrize("light_ratio", [1.0, 0.6])
def test_joint_al_and_eclipse_timing_recover_orbit_and_light_ratio(light_ratio):
    al, etv, rv = _system(7, light_ratio=light_ratio, n_rv=10)
    result = fit_eclipse_timing_orbit(al, etv, rv, period_bounds=(30., 4000.), max_grid_size=1200)
    fit = result["best"]
    _close(fit["period_days"], 700., fit["errors"]["period_days"])
    _close(fit["eccentricity"], .3, fit["errors"]["eccentricity"])
    # omega is that of the eclipsing binary's own orbit; its sign is fixed by the eclipse delays
    _close((fit["omega_rad"] - 2.0 + np.pi) % TAU - np.pi, 0., fit["errors"]["omega_rad"])
    amplitude = A1_AU * np.sin(ORBIT["inclination"]) * AU_LIGHT_SECONDS
    _close(fit["parameters"]["A_ltte_s"], amplitude, fit["errors"]["A_ltte_s"])
    _close(fit["cos_inclination"], .5, fit["errors"]["cos_inclination"])
    ratio = result["derived"]["photocentre_to_barycentre_ratio"]
    assert ratio["lo"] - .03 < light_ratio < ratio["hi"] + .03
    assert result["modes"][1]["delta_chi2"] > 100


def test_eclipse_timing_alone_gives_line_of_sight_orbit():
    _, etv, _ = _system(3, with_al=False)
    result = fit_eclipse_timing_orbit(None, etv, period_bounds=(30., 4000.), max_grid_size=1200)
    fit = result["best"]
    _close(fit["period_days"], 700., fit["errors"]["period_days"])
    assert fit["cos_inclination"] is None
    assert "a1_sin_i_au" in result["derived"] and "a1_au" not in result["derived"]


def test_eclipse_times_need_consistent_cycle_numbers():
    with pytest.raises(ValueError, match="quarter period"):
        EclipseTimes(np.array([0., 2.7, 5.4]), np.array([0., 1., 3.]), np.ones(3), 2.7, 0.)


def test_fit_orbits_routes_eclipse_times_and_tests_the_dark_third_body():
    from gaiamock3plus import fit_orbits
    options = dict(period_bounds=(30., 4000.), etv_options=dict(max_grid_size=1200, light_fraction=1.0))
    al, etv, _ = _system(11)
    dark = fit_orbits(al, eclipse_times=etv, **options)
    assert dark["route"] == "along_scan_eclipse_timing"
    assert dark["status"] == "provisional_orbits"
    tied = dark["details"]["tied"]
    assert tied["delta_chi2_vs_free"] < 9.
    assert abs(tied["a1_au"] - A1_AU) < 4 * tied["a1_au_error"]
    assert abs(tied["parameters"]["parallax_true_mas"] - PARALLAX) < 4 * tied["errors"]["parallax_true_mas"]
    al, etv, _ = _system(11, light_ratio=.6)
    luminous = fit_orbits(al, eclipse_times=etv, **options)["details"]["tied"]
    assert luminous["delta_chi2_vs_free"] > 25.
    with pytest.raises(ValueError, match="eclipse-timing route"):
        fit_orbits(al, eclipse_times=etv, n_orbits=2)


def test_parallax_bias_enters_the_photocentre_ratio():
    al, etv, _ = _system(7)
    bias = -0.05
    shifted = ALData(al.t_ast_yr, al.psi, al.plx_factor, al.ast_obs + bias * al.plx_factor, al.ast_err)
    result = fit_eclipse_timing_orbit(shifted, etv, period_bounds=(30., 4000.), max_grid_size=1200,
                                      parallax_bias_mas=bias)
    ratio = result["derived"]["photocentre_to_barycentre_ratio"]
    assert ratio["lo"] - .03 < 1.0 < ratio["hi"] + .03


@pytest.mark.parametrize("light_ratio, dark_ok", [(1.0, True), (0.6, False)])
def test_tied_light_test_works_with_rvs_alone(light_ratio, dark_ok):
    al, _, rv = _system(21, light_ratio=light_ratio, n_rv=20)
    result = fit_eclipse_timing_orbit(al, None, rv, period_bounds=(30., 4000.), max_grid_size=1200,
                                      light_fraction=1.0)
    tied = result["tied"]
    assert (tied["delta_chi2_vs_free"] < 9.) == dark_ok
    assert "A_rv_s" in result["best"]["parameters"]
    ratio = result["derived"]["photocentre_to_barycentre_ratio"]
    assert ratio["lo"] - .05 < light_ratio < ratio["hi"] + .05

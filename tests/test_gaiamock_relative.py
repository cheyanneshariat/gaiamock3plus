import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_orbits import ALData, Orbit
from gaiamock3plus.gaiamock_relative import RelativeAstrometry, fit_relative_astrometry


REFERENCE = {"reference_epoch_jd": 2457936.875, "time_scale": "TCB"}
OPTIONS = {"n_period_starts": 3, "max_nfev": 160}


@pytest.fixture(scope="module")
def c_funcs():
    return gm.read_in_C_functions()


def _sky(t, orbit, elements, c_funcs):
    return np.column_stack(gm.photocenter_orbit_2d_from_thiele_innes(
        t / 365.25, 10., orbit.period_days, orbit.eccentricity, orbit.tp_days, *elements, c_funcs))


def _simulate(c_funcs, ratio, *, add_other=False, full_covariance=False):
    rng = np.random.default_rng(47112)
    anchor = Orbit(172.1, .42, 31.7)
    relative_ti = [4.2, -2.3, .6, -3.1]
    rel_day = np.sort(rng.uniform(-890, -20, 23))
    relative = _sky(rel_day, anchor, relative_ti, c_funcs)
    cov_epoch = np.array([[.04**2, .0030], [.0030, .1**2]])
    cov = np.kron(np.eye(rel_day.size), cov_epoch)
    if full_covariance:
        cov += .018**2
    rel_measurements = relative + rng.multivariate_normal(np.zeros(relative.size), cov).reshape(-1, 2)
    relative_data = RelativeAstrometry(rel_day / 365.25, *rel_measurements.T,
                                       cov if full_covariance else np.tile(cov_epoch, (len(rel_day), 1, 1)),
                                       ("Star A", "Star B"), "Synthetic resolved imaging", "K", REFERENCE)
    day = np.sort(rng.uniform(-170, 1650, 122))
    psi = rng.uniform(-np.pi, np.pi, len(day))
    plx = np.sin(2 * np.pi * day / 365.25 + .2) * np.sin(psi)
    plx += np.cos(2 * np.pi * day / 365.25 - .4) * np.cos(psi)
    baseline = 12.3 * plx + 4.4 * day / 365.25 * np.sin(psi) - 9.5 * day / 365.25 * np.cos(psi)
    direction = np.column_stack((np.sin(psi), np.cos(psi)))
    photo = np.sum(_sky(day, anchor, relative_ti, c_funcs) * direction, axis=1) * ratio
    if add_other:
        other = Orbit(651., .2, 125.)
        other_ti = [1.1, -.5, 1.4, -1.65]
        photo += np.sum(_sky(day, other, other_ti, c_funcs) * direction, axis=1)
    sigma = np.full_like(day, .04)
    obs = baseline + photo + rng.normal(0., sigma)
    data = ALData(day / 365.25, psi, plx, obs, sigma, REFERENCE)
    return data, relative_data, anchor


def test_signed_relative_orientation_and_full_covariance(c_funcs):
    data, relative, truth = _simulate(c_funcs, -.28, full_covariance=True)
    result = fit_relative_astrometry(data, relative, (65, 320), c_funcs=c_funcs, options=OPTIONS)
    fit = result["best"]
    assert fit.relative_orbit.period_days == pytest.approx(truth.period_days, abs=.45)
    assert fit.relative_orbit.eccentricity == pytest.approx(truth.eccentricity, abs=.019)
    assert fit.signed_photocenter_ratio == pytest.approx(-.28, abs=.01)
    assert 0 < fit.signed_photocenter_ratio_sigma < .01
    assert fit.local_rank == fit.n_parameters == 13
    assert fit.photocenter_elements["a0_mas"] == pytest.approx(
        abs(fit.signed_photocenter_ratio) * fit.relative_elements["a0_mas"])
    assert fit.photocenter_elements["A"] == pytest.approx(
        fit.signed_photocenter_ratio * fit.relative_elements["A"])
    assert result["provenance"]["pair"] == ("Star A", "Star B")
    measured = np.column_stack((relative.east_mas, relative.north_mas))
    residual = (measured - fit.predicted_relative_mas).ravel()
    np.testing.assert_allclose(fit.chi2_relative, residual @ np.linalg.solve(relative.covariance_mas2, residual))
    np.testing.assert_allclose(fit.chi2_al, np.sum(((data.ast_obs - fit.predicted_al_mas) / data.ast_err)**2))
    assert len(result["trials"]) >= len(result["relative_modes"])
    assert result["period_assessment"]["al_photocenter_status"] == "candidate"


def test_reversing_pair_order_inverts_ratio_and_preserves_al(c_funcs):
    data, relative, _ = _simulate(c_funcs, -.28)
    inputs = (relative.t_rel_yr, -relative.east_mas, -relative.north_mas, relative.covariance_mas2)
    reversed_pair = RelativeAstrometry(*inputs, relative.pair[::-1], relative.source, relative.band,
                                       relative.time_reference)
    original = fit_relative_astrometry(data, relative, (135, 220), c_funcs=c_funcs, options=OPTIONS)["best"]
    changed = fit_relative_astrometry(data, reversed_pair, (135, 220), c_funcs=c_funcs, options=OPTIONS)["best"]
    assert changed.signed_photocenter_ratio == pytest.approx(-original.signed_photocenter_ratio, abs=2e-7)
    np.testing.assert_allclose(original.predicted_al_mas, changed.predicted_al_mas, atol=2e-6)


def test_canceled_photocenter_and_independent_second_al_orbit(c_funcs):
    data, relative, _ = _simulate(c_funcs, 0., add_other=True)
    mask = data.t_ast_yr > -.25
    result = fit_relative_astrometry(data, relative, (70, 320), other_period_bounds=(330, 900),
                                      mask=mask, c_funcs=c_funcs, options=OPTIONS)
    fit = result["best"]
    assess = result["period_assessment"]
    assert fit.valid and fit.optimizer_success and fit.n_parameters == 20
    assert fit.relative_orbit.period_days == pytest.approx(172.1, abs=.5)
    assert fit.other_orbit.period_days == pytest.approx(651., rel=.01)
    assert abs(fit.signed_photocenter_ratio) < 2 * fit.signed_photocenter_ratio_sigma
    assert assess["al_photocenter_status"] == "weak_signal"
    assert assess["other_delta_bic"] > 100
    assert assess["other"]["reported_period_days"] == fit.other_orbit.period_days
    assert int(fit.mask.sum()) == int(mask.sum())
    np.testing.assert_allclose(fit.baseline_al_mas + fit.relative_orbit_al_mas + fit.other_orbit_al_mas,
                               fit.predicted_al_mas)


def test_relative_covariance_and_clock_validation(c_funcs):
    data, rel, _ = _simulate(c_funcs, .25)
    with pytest.raises(ValueError, match="positive definite"):
        RelativeAstrometry(rel.t_rel_yr, rel.east_mas, rel.north_mas,
                            np.zeros_like(rel.covariance_mas2), rel.pair, rel.source, rel.band, REFERENCE)
    different = RelativeAstrometry(rel.t_rel_yr, rel.east_mas, rel.north_mas, rel.covariance_mas2,
                                   rel.pair, rel.source, rel.band, REFERENCE | {"time_scale": "TDB"})
    with pytest.raises(ValueError, match="same declared"):
        fit_relative_astrometry(data, different, (70, 320), c_funcs=c_funcs, options=OPTIONS)


def test_relative_and_al_daily_aliases_stay_visible(c_funcs):
    rng = np.random.default_rng(92312)
    first = Orbit(2.8)
    alias = 1. / (1. - 1. / first.period_days)
    day = np.sort(rng.choice(np.arange(-90, 120), 73, replace=False)).astype(float)
    psi = rng.uniform(-np.pi, np.pi, len(day))
    plx = rng.uniform(-1., 1., len(day))
    ti = [4., -2., -.5, 3.]
    direction = np.column_stack((np.sin(psi), np.cos(psi)))
    al = .2 * np.sum(_sky(day, first, ti, c_funcs) * direction, axis=1) + 6. * plx
    data = ALData(day / 365.25, psi, plx, al, np.full_like(day, .05), REFERENCE)
    rel_day = np.sort(rng.choice(np.arange(-360, -180), 54, replace=False)).astype(float)
    offsets = _sky(rel_day, first, ti, c_funcs)
    blocks = np.repeat((np.eye(2) * .05**2)[None], rel_day.size, axis=0)
    relative = RelativeAstrometry(rel_day / 365.25, *offsets.T, blocks, ("A", "B"),
                                  "Synthetic daily imaging", "K", REFERENCE)
    result = fit_relative_astrometry(data, relative, (1.40, 3.03), c_funcs=c_funcs, options=OPTIONS)
    periods = [mode.relative_orbit.period_days for mode in result["modes"]]
    assert any(abs(period - first.period_days) < .005 for period in periods)
    assert any(abs(period - alias) < .005 for period in periods)
    report = result["period_assessment"]["relative"]
    assert report["reported_period_days"] is None
    assert "competing_period" in report["reasons"]

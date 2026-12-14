from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_orbits as go


REFERENCE = {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}


@pytest.fixture(scope="module")
def c_funcs():
    return gm.read_in_C_functions()


def _geometry():
    rng = np.random.default_rng(802)
    day = np.sort(rng.uniform(-620, 1160, 106))
    psi = rng.uniform(-np.pi, np.pi, len(day))
    plx = np.sin(2 * np.pi * day / 365.25 + .8) * np.sin(psi)
    plx += .4 * np.cos(2 * np.pi * day / 365.25 + .5) * np.cos(psi)
    return day, psi, plx


def _baseline(day, psi, plx):
    return (.2 + 11 * day / 365.25) * np.sin(psi) + (-.4 - 8 * day / 365.25) * np.cos(psi) + 10 * plx


def _sky_al(day, psi, orbit, a0, inc, node, w, c_funcs):
    a = a0 * (np.cos(w) * np.cos(node) - np.sin(w) * np.sin(node) * np.cos(inc))
    b = a0 * (np.cos(w) * np.sin(node) + np.sin(w) * np.cos(node) * np.cos(inc))
    f = -a0 * (np.sin(w) * np.cos(node) + np.cos(w) * np.sin(node) * np.cos(inc))
    g = -a0 * (np.sin(w) * np.sin(node) - np.cos(w) * np.cos(node) * np.cos(inc))
    x, y = gm.photocenter_orbit_2d_from_thiele_innes(
        day / 365.25, 10., orbit.period_days, orbit.eccentricity, orbit.tp_days, a, b, f, g, c_funcs)
    return x * np.sin(psi) + y * np.cos(psi)


def test_unrestricted_fixed_orbit_matches_native_weighting_and_annual_sign(c_funcs):
    day, psi, plx = _geometry()
    orbit = go.Orbit(75., .42, 11.)
    sigma = np.linspace(.03, .12, len(day))
    noise = np.random.default_rng(451).normal(0., sigma)
    signal = _sky_al(day, psi, orbit, 1.6, 1.2, .4, .6, c_funcs)
    observed = _baseline(day, psi, plx) + signal + noise
    data = go.ALData(day / 365.25, psi, plx, observed, sigma)
    fit = go.fit_fixed(data, (orbit,), c_funcs=c_funcs)
    elements = [orbit.period_days, 2 * np.pi * orbit.tp_days / orbit.period_days, orbit.eccentricity]
    native = gm.get_residuals_12par_solution(data.t_ast_yr, psi, plx, observed, sigma, elements, c_funcs)
    np.testing.assert_allclose(fit.predicted_al_mas, native, atol=2e-10)
    assert fit.valid and fit.rank == 9
    assert fit.parameters["parallax_mas"] == pytest.approx(10., abs=.04)
    assert fit.orbit_parameters[0]["a0_mas"] == pytest.approx(1.6, abs=.035)


@pytest.mark.parametrize("flux_ratio, status", [(0.34, "photocenter_candidate"), (0.5, "photocenter_undetected")])
def test_detached_eclipses_with_and_without_outside_photocenter(flux_ratio, status):
    day, psi, plx = _geometry()
    period, epoch, inclination = 3.21, .29, 88.9
    mass_fraction, a_rel_mas = .5, 1.2
    a_rel_r_sun, radius_sum_r_sun = 11.5, 1.9
    assert a_rel_r_sun * np.cos(np.radians(inclination)) < radius_sum_r_sun
    halfwidth = period / (2 * np.pi) * np.arcsin(np.sqrt(
        ((radius_sum_r_sun / a_rel_r_sun)**2 - np.cos(np.radians(inclination))**2)
        / np.sin(np.radians(inclination))**2))
    phase = (day - epoch) / period
    longitude = 2 * np.pi * phase + np.pi / 2
    in_primary = abs(phase - np.rint(phase)) < halfwidth / period
    in_secondary = abs(phase - np.rint(phase - .5) - .5) < halfwidth / period
    f2 = np.full(len(day), flux_ratio)
    f1 = 1. - f2
    f1[in_primary] *= .55
    f2[in_secondary] *= .55
    node = .9
    north = np.cos(node) * np.cos(longitude) - np.sin(node) * np.sin(longitude) * np.cos(np.radians(inclination))
    east = np.sin(node) * np.cos(longitude) + np.cos(node) * np.sin(longitude) * np.cos(np.radians(inclination))
    photocenter = a_rel_mas * (f2 / (f1 + f2) - mass_fraction) * (east * np.sin(psi) + north * np.cos(psi))
    sigma = np.full_like(day, .03)
    noise = np.random.default_rng(201).normal(0., sigma)
    data = go.ALData(day / 365.25, psi, plx, _baseline(day, psi, plx) + photocenter + noise,
                     sigma, REFERENCE)
    eclipse = go.EclipseEphemeris(period, epoch, 2 * halfwidth, 2 * halfwidth,
                                   np.array([[1e-11, -4e-10], [-4e-10, 4e-7]]), inclination, REFERENCE)
    report = go.fit_known_eclipse(data, eclipse, exposure_days=44 / 86400)
    assert report["status"] == status
    assert np.count_nonzero(in_primary | in_secondary) > 2
    assert not np.any(report["mask"] & (in_primary | in_secondary))
    assert all(np.array_equal(report[k].mask, report["mask"])
               for k in ("baseline", "free_geometry", "eclipse_geometry"))
    orbit = report["preferred"].orbit_parameters[0]
    assert orbit["a0_mas"] == pytest.approx(a_rel_mas * abs(flux_ratio - mass_fraction), abs=.025)
    if flux_ratio == mass_fraction:
        assert .015 < orbit["a0_upper_95_conditional_mas"] < .045


def test_secondary_eclipse_exposure_and_correlated_epoch_mask():
    t = np.array([-100.33, -.295, 5.241, 100.33, 110.29, 110.41])
    phase_data = go.ALData(t / 365.25, np.zeros(t.size), np.zeros(t.size), np.zeros(t.size), np.ones(t.size))
    te = go.EclipseEphemeris(10., 0., .4, .4, np.array([[.0001, -.0005], [-.0005, .0026]]))
    mask = go.eclipse_mask(phase_data, te, exposure_days=.08, timing_sigma=1.)
    assert list(mask) == [False, True, False, True, False, True]
    bad = go.EclipseEphemeris(10., 0., .4, .4, time_reference=REFERENCE)
    with pytest.raises(ValueError, match="same declared"):
        go.eclipse_mask(phase_data, bad)


def test_acceleration_and_jerk_fit_in_native_units():
    day, psi, plx = _geometry()
    yr = day / 365.25
    sigma = np.ones_like(day)
    acceleration = .6 * yr**2 / 2 * np.sin(psi) - 2 * yr**2 / 2 * np.cos(psi)
    jerk = -.2 * yr**3 / 6 * np.sin(psi) + .4 * yr**3 / 6 * np.cos(psi)
    data = go.ALData(yr, psi, plx, _baseline(day, psi, plx) + acceleration + jerk, sigma)
    fit = go.fit_fixed(data, motion_order=3)
    assert fit.valid and fit.n_parameters == 9
    assert fit.chi2 < 1e-22
    assert fit.parameters["acceleration_north_mas_yr2"] == pytest.approx(-2.)
    assert fit.parameters["jerk_east_mas_yr3"] == pytest.approx(-.2)


def test_blind_two_orbits_and_original_epoch_refit(c_funcs):
    day, psi, plx = _geometry()
    first, second = go.Orbit(42.5, .23, -3.7), go.Orbit(631, .3, 156)
    signal = (_sky_al(day, psi, first, 1.4, 1.5, .4, 2.0, c_funcs)
              + _sky_al(day, psi, second, 3.3, .9, 1.2, .4, c_funcs))
    noise = np.random.default_rng(22).normal(0., .065, day.size)
    data = go.ALData(day / 365.25, psi, plx, _baseline(day, psi, plx) + signal + noise,
                     np.full_like(day, .065))
    result = go.search_orbits(data, ((28, 91), (300, 880)), n_orbits=2, c_funcs=c_funcs,
                              options={"n_period_starts": 4, "max_pair_starts": 9})
    best = result["best"]
    assert best.valid and best.n_parameters == 19
    assert [o.period_days for o in best.orbits] == pytest.approx([42.5, 631.], rel=.015)
    assert [o["a0_mas"] for o in best.orbit_parameters] == pytest.approx([1.4, 3.3], abs=.07)
    assert {p["search_order"] for p in result["trials"]} == {(0, 1), (1, 0)}
    assert all(r["status"] == "candidate_localized" for r in result["period_assessment"])
    np.testing.assert_allclose(best.baseline_al_mas + sum(best.orbit_al_mas), best.predicted_al_mas)


@pytest.mark.parametrize("tail_solver_fails", [False, True])
def test_long_arc_does_not_localize_period(c_funcs, monkeypatch, tail_solver_fails):
    if tail_solver_fails:
        original_refine = go._Problem.refine

        def report_tail_failure(problem, seed, **kwargs):
            fit = original_refine(problem, seed, **kwargs)
            if kwargs.get("fixed_periods"):
                return replace(fit, optimizer_success=False)
            return fit

        monkeypatch.setattr(go._Problem, "refine", report_tail_failure)

    day, psi, plx = _geometry()
    truth = go.Orbit(4900, .2, 510)
    signal = _sky_al(day, psi, truth, 11, 1.5, .4, 2.0, c_funcs)
    noise = np.random.default_rng(23).normal(0., .06, day.size)
    data = go.ALData(day / 365.25, psi, plx, _baseline(day, psi, plx) + signal + noise,
                     np.full_like(day, .06))
    result = go.search_orbits(data, (840, 9500), c_funcs=c_funcs,
                              options={"n_period_starts": 3, "max_nfev": 180, "tail_checks": 4})
    orbit = result["period_assessment"][0]
    assert orbit["reported_period_days"] is None
    assert "partial_phase_coverage" in orbit["reasons"]
    tail = orbit["long_period_tail"]
    assert "long_period_tail_open" in orbit["reasons"]
    assert any(point["evaluated_delta_upper_bound"] < 9 for point in tail)
    if tail_solver_fails:
        assert "tail_search_unresolved" in orbit["reasons"]
        assert all(not point["valid"] and point["delta_objective"] is None for point in tail)
        assert any(attempt["status"] == "optimizer_failure"
                   for point in tail for attempt in point["trials"])
    else:
        assert any(point["valid"] and point["delta_objective"] < 9 for point in tail)


def test_blind_aliases_from_daily_sampling(c_funcs):
    rng = np.random.default_rng(913)
    day = np.sort(rng.choice(np.arange(-80, 120), 90, replace=False)).astype(float)
    psi = rng.uniform(-np.pi, np.pi, len(day))
    plx = rng.uniform(-1., 1., len(day))
    period = 2.8
    alias = 1. / (1. - 1. / period)
    signal = _sky_al(day, psi, go.Orbit(period), .4, .8, .5, -.6, c_funcs)
    sigma = np.full_like(day, .03)
    data = go.ALData(day / 365.25, psi, plx, _baseline(day, psi, plx) + signal, sigma)
    result = go.search_orbits(data, (1.35, 3.15), c_funcs=c_funcs,
                              options={"n_period_starts": 5, "max_nfev": 180})
    os = result["period_assessment"][0]
    assert os["status"] == "ambiguous_period"
    periods = [m.orbits[0].period_days for m in result["modes"]]
    assert any(np.isclose(periods, period, atol=.006))
    assert any(np.isclose(periods, alias, atol=.006))
    assert os["reported_period_days"] is None


def _component_rv(t, velocity):
    return dict(t_day=t, rv_kms=velocity, sigma_kms=np.full_like(t, .15),
                instrument=np.where(np.arange(t.size) % 2, "B", "A"),
                component="star 1", source="simulation", contamination_status="clean",
                calibration_status="declared_simulation", velocity_frame="barycentric", **REFERENCE)


def test_both_rv_signals_and_outer_only_al_share_geometry(c_funcs):
    day, psi, plx = _geometry()
    eclipse = go.EclipseEphemeris(12., 2.2, .12, .12, inclination_deg=89., time_reference=REFERENCE)
    inner, outer = eclipse.native_orbit(), go.Orbit(547., .4, 180.)
    outer_w = -.52
    outer_al = _sky_al(day, psi, outer, 3.3, 1.2, .6, outer_w, c_funcs)
    al = go.ALData(day / 365.25, psi, plx, _baseline(day, psi, plx) + outer_al,
                   np.full_like(day, .04), REFERENCE)
    narrow_bounds = (355., 700.)
    rng = np.random.default_rng(9301)
    trv = np.sort(rng.uniform(-430., 1140., 82))
    offsets = np.where(np.arange(trv.size) % 2, -3.6, 9.)
    inner_rv = gm.predict_radial_velocities(trv, inner.period_days, inner.tp_days, 0., 0., 31., 0., c_funcs)
    outer_rv = gm.predict_radial_velocities(trv, outer.period_days, outer.tp_days, outer.eccentricity,
                                           outer_w, 6.5, 0., c_funcs)
    rv = _component_rv(trv, offsets + inner_rv + outer_rv)
    mask = go.eclipse_mask(al, eclipse)
    result = go.search_orbits(al, narrow_bounds, n_orbits=2, anchors=(eclipse,), rv=rv,
                              al_orbit_indices=(1,), mask=mask, c_funcs=c_funcs,
                              options={"n_period_starts": 3})
    fit = result["best"]
    assert fit.valid and fit.optimizer_success
    assert fit.chi2 < 1e-7
    assert fit.orbits[0].period_days == pytest.approx(12.)
    assert fit.orbits[1].period_days == pytest.approx(547., rel=1e-6)
    assert fit.orbit_parameters[0]["K_signed_kms"] == pytest.approx(31., abs=1e-5)
    assert abs(fit.orbit_parameters[1]["K_signed_kms"]) == pytest.approx(6.5, abs=1e-5)
    assert fit.rv_parameters["gamma:A"] == pytest.approx(9.)
    assert fit.rv_parameters["gamma:B"] == pytest.approx(-3.6)
    assert "a0_mas" not in fit.orbit_parameters[0]
    assert result["period_assessment"][0]["al_support"] == "omitted"
    assert result["period_assessment"][0]["rv_support"] == "candidate"
    all_al = go.search_orbits(al, narrow_bounds, n_orbits=2, anchors=(eclipse,), rv=rv,
                             mask=mask, c_funcs=c_funcs, options={"n_period_starts": 3})
    assert all_al["period_assessment"][0]["al_support"] == "weak_signal"
    assert all_al["period_assessment"][0]["rv_support"] == "candidate"
    assert go.fit_fixed(al, (outer,), rv=rv, c_funcs=c_funcs).chi2_rv > 1000
    fit_rv = go.fit_fixed(None, (eclipse, outer), rv=rv, time_reference=REFERENCE, c_funcs=c_funcs)
    assert fit_rv.chi2_rv < 1e-7
    assert fit_rv.predicted_al_mas.size == 0


def test_rank_time_reference_and_contamination_handling():
    day = np.linspace(0, 100, 30)
    zeros = np.zeros(day.size)
    data = go.ALData(day / 365.25, zeros, zeros, zeros, np.ones(day.size), REFERENCE)
    assert not go.fit_fixed(data).valid
    report = go.search_orbits(data, (10., 60.))
    assert report["status"] == "numerical_failure"
    assert report["best"] is None
    rv = _component_rv(day, zeros)
    invalid = rv | {"contamination_status": "mixed"}
    with pytest.raises(ValueError, match="clean"):
        go.fit_fixed(data, (go.Orbit(10.),), rv=invalid)
    wrong_epoch = rv | {"reference_epoch_jd": REFERENCE["reference_epoch_jd"] + 1.0}
    with pytest.raises(ValueError, match="reference epoch"):
        go.fit_fixed(data, (go.Orbit(10.),), rv=wrong_epoch)


def test_uncertain_eclipse_timing_adjusts_conjunction_with_same_masks(c_funcs):
    day, psi, plx = _geometry()
    actual = go.EclipseEphemeris(8.755, .23, .08, .08, inclination_deg=89.,
                                 time_reference=REFERENCE)
    ephemeris = go.EclipseEphemeris(8.75, .21, .08, .08, covariance=np.diag([.004**2, .1**2]),
                                    inclination_deg=89., time_reference=REFERENCE)
    sigma = np.full_like(day, .02)
    signal = _sky_al(day, psi, actual.native_orbit(), .63, np.radians(89.), .8, 0., c_funcs)
    data = go.ALData(day / 365.25, psi, plx, _baseline(day, psi, plx) + signal, sigma, REFERENCE)
    result = go.fit_known_eclipse(data, ephemeris)
    orbit = result["preferred"].orbits[0]
    assert np.count_nonzero(result["mask"]) > len(day) // 2
    assert orbit.period_days == pytest.approx(actual.period_days, abs=.0004)
    assert orbit.tp_days + orbit.period_days / 4 == pytest.approx(actual.primary_epoch_days, abs=.012)
    assert result["preferred"].timing_penalty > .5
    assert result["preferred"].timing_penalty < 5.
    assert result["geometry_delta_objective"] < 1.


def test_rv_scan_angle_terms_and_quartic_trend(c_funcs):
    rng = np.random.default_rng(77)
    t = np.sort(rng.uniform(-1000., 1000., 60))
    psi = rng.uniform(-np.pi, np.pi, t.size)
    years = t / 365.25
    orbit = go.Orbit(140., .2, 30.)
    kepler = gm.predict_radial_velocities(t, orbit.period_days, orbit.tp_days, orbit.eccentricity, .9, 12., 0.,
                                          c_funcs)
    trend = 1.5 * years - .4 * years**2 / 2 + .3 * years**3 / 6 - .2 * years**4 / 24
    scan = .8 * np.sin(psi) - .5 * np.cos(psi) + .3 * np.sin(2 * psi)
    rv = _component_rv(t, 4. + kepler + trend + scan)
    rv.update(psi=psi, scan_harmonics=(1, 2))
    fit = go.fit_fixed(None, (orbit,), rv=rv, time_reference=REFERENCE, rv_trend_order=4, c_funcs=c_funcs)
    p = fit.parameters
    assert fit.chi2 < 1e-12
    assert p["rv_trend_kms_yr"] == pytest.approx(1.5) and p["rv_snap_kms_yr4"] == pytest.approx(-.2)
    assert p["rv_jerk_kms_yr3"] == pytest.approx(.3)
    assert p["rv_scan_sin_1_kms"] == pytest.approx(.8) and p["rv_scan_cos_1_kms"] == pytest.approx(-.5)
    assert p["rv_scan_sin_2_kms"] == pytest.approx(.3)
    found = go.search_orbits(None, (60., 400.), rv=rv, time_reference=REFERENCE, rv_trend_order=4,
                             c_funcs=c_funcs)["best"]
    assert found.orbits[0].period_days == pytest.approx(140., rel=1e-4)
    with pytest.raises(ValueError, match="scan angle 'psi'"):
        go.fit_fixed(None, (orbit,), rv=dict(rv, psi=None), time_reference=REFERENCE, c_funcs=c_funcs)
    with pytest.raises(ValueError, match="1 to 4"):
        go.fit_fixed(None, (orbit,), rv=rv, time_reference=REFERENCE, rv_trend_order=5, c_funcs=c_funcs)

"""NSS adapter: conventions checked against the DPAC model equations written out independently."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_nss as nss
from gaiamock3plus.gaiamock_orbits import ALData


@pytest.fixture(scope="module")
def c_funcs():
    return gm.read_in_C_functions()


def _true_anomaly(t_day, period, e, tp):
    mean = 2 * np.pi * (t_day - tp) / period
    anomaly = mean.copy()
    for _ in range(60):
        anomaly = anomaly - (anomaly - e * np.sin(anomaly) - mean) / (1 - e * np.cos(anomaly))
    return 2 * np.arctan2(np.sqrt(1 + e) * np.sin(anomaly / 2), np.sqrt(1 - e) * np.cos(anomaly / 2))


def _dpac_orbit_al(t_day, theta, p):
    """Arenou et al. (2026, Eq. 7, draft), Campbell form, written out as printed."""
    nu = _true_anomaly(t_day, p["period"], p["eccentricity"], p["t_periastron"])
    e, w = p["eccentricity"], np.radians(p["arg_periastron"])
    node, i = np.radians(p["pos_ascending_node"]), np.radians(p["inclination"])
    r = p["semi_major_axis"] * (1 - e ** 2) / (1 + e * np.cos(nu))
    east = r * (np.cos(nu + w) * np.sin(node) + np.sin(nu + w) * np.cos(node) * np.cos(i))
    north = r * (np.cos(nu + w) * np.cos(node) - np.sin(nu + w) * np.sin(node) * np.cos(i))
    return np.sin(theta) * east + np.cos(theta) * north


ORBITAL = dict(source_id=11, solution_id=1, solution_type="Orbital", period=412.3, eccentricity=0.37,
               t_periastron=-55.0, semi_major_axis=0.84, inclination=63.0, pos_ascending_node=117.0,
               arg_periastron=251.0, parallax=6.1, pmra=10., pmdec=-3.)


def test_campbell_orbit_matches_dpac_equation(c_funcs):
    rng = np.random.default_rng(1)
    t_day = np.sort(rng.uniform(-1000, 1000, 80))
    theta = rng.uniform(-np.pi, np.pi, t_day.size)
    solution = nss.solution_from_row(ORBITAL, table="nss_two_body_orbit")
    assert solution.family == "astrometric_orbit" and solution.orbits[0].role == "astrometric"
    ours = nss.orbital_signal_al(solution, t_day / 365.25, theta, c_funcs)
    np.testing.assert_allclose(ours, _dpac_orbit_al(t_day, theta, ORBITAL), atol=1e-9)
    # published Thiele-Innes columns take precedence and give the same signal
    a, b, f, g = nss.thiele_innes_from_campbell(0.84, 63.0, 117.0, 251.0)
    with_ti = dict(ORBITAL, a_thiele_innes=a, b_thiele_innes=b, f_thiele_innes=f, g_thiele_innes=g)
    same = nss.orbital_signal_al(nss.solution_from_row(with_ti, table="nss_two_body_orbit"), t_day / 365.25,
                                 theta, c_funcs)
    np.testing.assert_allclose(same, ours, atol=1e-12)


def test_rv_models_match_damerdji_equation(c_funcs):
    t = np.linspace(-900, 900, 57)
    row = dict(source_id=12, solution_type="SB1SB1", period=2.216, eccentricity=0.1, t_periastron=0.3,
               arg_periastron=40., semi_amplitude_primary=31., period2=862., eccentricity2=0.4,
               t_periastron2=-100., arg_periastron2=200., semi_amplitude_primary2=7.5,
               center_of_mass_velocity=-12.)
    solution = nss.solution_from_row(row, table="nss_multiple_orbits")
    assert solution.family == "rv_two_signals" and len(solution.orbits) == 2
    expected = -12. + sum(
        k * (np.cos(_true_anomaly(t, p, e, tp) + np.radians(w)) + e * np.cos(np.radians(w)))
        for p, e, tp, w, k in ((2.216, .1, .3, 40., 31.), (862., .4, -100., 200., 7.5)))
    np.testing.assert_allclose(nss.predict_rv(solution, t, c_funcs=c_funcs), expected, atol=1e-9)


def test_rv_trend_conventions_and_scan_angle_terms(c_funcs):
    t = np.linspace(-900, 900, 11)
    row = dict(source_id=13, solution_type="TrendSB1ScanAngleK1", mean_velocity=5., first_derivative_velocity=1e-3,
               second_derivative_velocity=2e-6, velocity_scan_angle_sine1=0.4, velocity_scan_angle_cosine1=-0.2)
    solution = nss.solution_from_row(row, table="nss_non_linear_spectro")
    assert any("not verified" in note for note in solution.notes)
    with pytest.raises(ValueError, match="scan angles"):
        nss.predict_rv(solution, t, c_funcs=c_funcs)
    psi = np.linspace(0, 3, t.size)
    plain = nss.predict_rv(solution, t, psi=psi, c_funcs=c_funcs)
    taylor = nss.predict_rv(solution, t, psi=psi, trend_convention="taylor", c_funcs=c_funcs)
    np.testing.assert_allclose(plain, 5. + 1e-3 * t + 2e-6 * t ** 2 + .4 * np.sin(psi) - .2 * np.cos(psi))
    np.testing.assert_allclose(taylor - plain, -1e-6 * t ** 2)


def test_jerkcolour_parametrisation_maps_onto_gaiamock_terms():
    row = dict(source_id=14, solution_type="JerkColour", acceleration_ra=0.8, acceleration_dec=-0.3,
               derivative_acceleration_ra=0.05, derivative_acceleration_dec=0.02)
    terms = nss.acceleration_terms(nss.solution_from_row(row, table="nss_acceleration_astro"))
    dt = np.linspace(-2.7, 2.7, 9)
    for axis, g, gdot in (("east", .8, .05), ("north", -.3, .02)):
        dpac = g / 2 * (dt ** 2 - 1.5 ** 2) + gdot / 6 * (dt ** 2 - 2.0 ** 2) * dt
        ours = (terms[f"acceleration_{axis}_mas_yr2"] * dt ** 2 / 2 + terms[f"jerk_{axis}_mas_yr3"] * dt ** 3 / 6
                + terms[f"position_shift_{axis}_mas"] + terms[f"pm_shift_{axis}_mas_yr"] * dt)
        np.testing.assert_allclose(ours, dpac, atol=1e-12)


def test_collect_keeps_every_row_and_marks_the_supplementary_run():
    tables = {"nss_two_body_orbit": [ORBITAL, dict(source_id=11, solution_type="EclipsingBinary", period=3.1)],
              "nss_multiple_orbits_supp": [dict(source_id=11, solution_type="SB1SB1", period=3.1,
                                                semi_amplitude_primary=20., period2=400.,
                                                semi_amplitude_primary2=5.)],
              "nss_vim_fl": [dict(source_id=15, solution_type="VIMF")]}
    grouped = nss.collect_solutions(tables)
    assert [s.solution_type for s in grouped[11]] == ["Orbital", "EclipsingBinary", "SB1SB1"]
    assert grouped[11][2].run == "supp" and grouped[11][2].table == "nss_multiple_orbits"
    assert grouped[11][1].orbits == () and "not converted" in grouped[11][1].notes[0]
    assert "no VIM model" in grouped[15][0].notes[0]


def test_correlation_vector_is_decoded_column_major():
    names = nss.CORRELATION_ORDER["OrbitalAlternativeMultiple"]
    m = len(names)
    vector = np.arange(m * (m - 1) // 2) / 1000.
    solution = nss.solution_from_row(dict(source_id=16, solution_type="OrbitalAlternativeMultiple",
                                          correlations=vector), table="nss_multiple_orbits")
    matrix, order = nss.correlation_matrix(solution)
    assert order == names and matrix[0, 1] == 0. and matrix[0, 2] == .001 and matrix[1, 2] == .002
    assert np.allclose(matrix, matrix.T)
    assert nss.correlation_matrix(nss.solution_from_row(ORBITAL, table="nss_two_body_orbit")) is None


def test_refit_with_published_elements_recovers_the_orbit(c_funcs):
    rng = np.random.default_rng(3)
    t_day = np.sort(rng.uniform(-1050, 950, 110))
    psi = rng.uniform(-np.pi, np.pi, t_day.size)
    plx = np.sin(2 * np.pi * t_day / 365.25) * np.sin(psi) + .4 * np.cos(2 * np.pi * t_day / 365.25) * np.cos(psi)
    solution = nss.solution_from_row(ORBITAL, table="nss_two_body_orbit")
    signal = nss.orbital_signal_al(solution, t_day / 365.25, psi, c_funcs)
    observed = 6.1 * plx + (10. * t_day / 365.25) * np.sin(psi) + signal + rng.normal(0, .05, t_day.size)
    result = nss.refit_published_elements(solution, ALData(t_day / 365.25, psi, plx, observed,
                                                           np.full(t_day.size, .05)), c_funcs=c_funcs)
    ours, published = result["comparison"]["orbit0:a0_mas"]
    assert abs(ours - published) < .03
    assert abs(result["comparison"]["parallax_mas"][0] - 6.1) < .03


def test_sb1sb1_row_seeds_a_joint_triple_fit(c_funcs):
    """Inner orbit in RVs only, outer orbit in AL and RVs (SIMULATION)."""
    from gaiamock3plus.orbit_examples import sky_and_velocity
    au_km, ref = 149597870.7, {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}
    inner = dict(period=6.3, eccentricity=.05, epoch=1.1, node=.4, inclination=np.radians(80.), argument=.7)
    outer = dict(period=780., eccentricity=.35, epoch=-150., node=2.1, inclination=np.radians(55.), argument=4.)
    rng = np.random.default_rng(104)
    day = np.sort(rng.uniform(-1050, 950, 115))
    psi = rng.uniform(-np.pi, np.pi, day.size)
    pf = np.sin(2 * np.pi * day / 365.25) * np.sin(psi) + .4 * np.cos(2 * np.pi * day / 365.25) * np.cos(psi)
    east, north, _, _ = sky_and_velocity(day, axis=1.2, **outer)
    al = ALData(day / 365.25, psi, pf, 4. * pf + east * np.sin(psi) + north * np.cos(psi)
                + rng.normal(0, .1, day.size), np.full(day.size, .1), ref)
    t_rv = np.sort(rng.choice(day, 40, replace=False))
    _, _, _, v_in = sky_and_velocity(t_rv, axis=.0203, **inner)
    _, _, _, v_out = sky_and_velocity(t_rv, axis=.3, **outer)
    rv = dict(t_day=t_rv, rv_kms=15. + (v_in + v_out) * au_km / 86400 + rng.normal(0, 1.5, 40),
              sigma_kms=np.full(40, 1.5), instrument=np.full(40, "gaia_rvs"), component="primary",
              source="simulation", contamination_status="clean", calibration_status="declared_simulation",
              velocity_frame="barycentric", **ref)
    row = dict(source_id=1, solution_type="SB1SB1", period=6.36, eccentricity=.05, semi_amplitude_primary=35.,
               period2=765., eccentricity2=.3, semi_amplitude_primary2=3.7, center_of_mass_velocity=15.)
    orbital = nss.solution_from_row(dict(source_id=1, solution_type="Orbital", period=781.), table="nss_two_body_orbit")
    out = nss.fit_triple_from_rv_solution(nss.solution_from_row(row, table="nss_multiple_orbits"), al, rv,
                                          astrometric_solution=orbital, c_funcs=c_funcs)
    fit = out["result"]["best"]
    assert out["al_orbit_index"] == 1
    assert fit.orbits[0].period_days == pytest.approx(6.3, rel=2e-3)
    assert fit.orbits[1].period_days == pytest.approx(780., rel=.01)
    assert "a0_mas" not in fit.orbit_parameters[0]
    assert fit.orbit_parameters[1]["a0_mas"] == pytest.approx(1.2, abs=.08)
    assert abs(fit.orbit_parameters[0]["K_signed_kms"]) == pytest.approx(35., abs=1.5)
    assert fit.orbit_parameters[1]["inclination_deg"] == pytest.approx(55., abs=6.)
    with pytest.raises(ValueError, match="matches neither"):
        bad = nss.solution_from_row(dict(source_id=1, solution_type="Orbital", period=300.), table="nss_two_body_orbit")
        nss.fit_triple_from_rv_solution(nss.solution_from_row(row, table="nss_multiple_orbits"), al, rv,
                                        astrometric_solution=bad, c_funcs=c_funcs)

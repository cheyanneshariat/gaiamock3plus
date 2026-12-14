from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import (CompanionEvidence, assess_companion, fit_system, outer_mass_light_solutions,
                           primary_rv_companion_mass)
from gaiamock3plus.gaiamock_companions import _light_floor
from gaiamock3plus.gaiamock_orbits import ALData, fit_fixed
from gaiamock3plus.gaiamock_tertiary import main_sequence_MG
from gaiamock3plus.orbit_examples import compact_example, faint_companion_example, sky_and_velocity, window_example


BOUNDS = (45., 2600.)


def test_baseline_trend_and_scan_angle_models():
    static, _, _ = compact_example((), (), ())
    compare = dict(period_bounds=BOUNDS)
    ordinary = fit_system(static, **compare)
    assert ordinary["motion_status"] == "no_motion_supported"
    assert ordinary["supported_periods_days"] == ()

    extra = 1.5 * static.t_ast_yr**2 * np.sin(static.psi)
    acceleration = fit_system(replace(static, ast_obs=static.ast_obs+extra), **compare)
    assert acceleration["motion_status"] == "motion_supported"
    assert acceleration["orbit_status"] == "trend_without_localized_orbit"
    assert acceleration["supported_periods_days"] == ()

    extra = 1.7*np.sin(3*static.psi) - .5*np.cos(5*static.psi)
    scan = fit_system(replace(static, ast_obs=static.ast_obs+extra), **compare)
    assert scan["motion_status"] == "scan_angle_alternative"
    assert scan["supported_periods_days"] == ()
    k = "scan_sin_3_mas"
    estimate = scan["models"]["scan_angle"]["fit"].parameters[k]
    same_noise = ordinary["models"]["scan_angle"]["fit"].parameters[k]
    assert estimate-same_noise == pytest.approx(1.7, abs=1e-10)


def test_partial_arc_cannot_be_reported_as_localized():
    data, _, _ = compact_example((3390.,), (9.,), (.27,))
    result = fit_system(data, period_bounds=(450., 6500.))
    assert result["supported_periods_days"] == ()
    assert result["orbit_status"] in ("trend_without_localized_orbit", "orbit_unresolved", "partial_orbit")


def test_period_aliases_remain_diagnostic():
    from gaiamock3plus.orbit_examples import sky_and_velocity

    rng = np.random.default_rng(913)
    days = np.sort(rng.choice(np.arange(-80, 120), 90, replace=False)).astype(float)
    angles = rng.uniform(-np.pi, np.pi, len(days))
    parallax = rng.uniform(-1, 1, len(days))
    east, north, _, _ = sky_and_velocity(days, 2.8, 0., 0., .7, 1., .9, .85)
    signal = east*np.sin(angles) + north*np.cos(angles)
    astrometry = ALData(days/365.25, angles, parallax, signal+5*parallax, np.full(len(days), .03))
    system = fit_system(astrometry, period_bounds=(1.35, 3.15))
    assert system["supported_periods_days"] == ()
    assert system["motion_status"] == "motion_supported"
    assert system["orbit_status"] == "ambiguous_period"
    assert any("competing_period" in a["reasons"] for model in system["models"].values()
               for a in model["assessment"])


def test_reports_one_or_two_finite_search_periods_and_keeps_alternatives():
    one, _, _ = compact_example((173.,), (1.7,), (.23,))
    a = fit_system(one, period_bounds=BOUNDS, max_orbits=2)
    assert a["supported_periods_days"] == pytest.approx([173.], rel=.01)
    assert a["second_status"] == "not_supported"
    assert "one_orbit_and_scan_angle" in a["models"]

    two, _, _ = compact_example()
    b = fit_system(two, period_bounds=BOUNDS, max_orbits=2)
    assert b["supported_periods_days"] == pytest.approx((83., 1040.), rel=.01)
    assert b["second_status"] == "supported"
    assert len(b["period_assessments"]) == 2


def test_optional_motion_starts_use_the_same_two_orbit_likelihood():
    data, _, _ = compact_example()
    standard = fit_system(data, period_bounds=BOUNDS, max_orbits=2,
                          search_options={"backend": "native"})
    added = fit_system(data, period_bounds=BOUNDS, max_orbits=2,
                       search_options={"backend": "native", "motion_pair_starts": 6})
    fits = [result["models"]["two_orbits"] for result in (standard, added)]
    assert not any(p.get("origin") == "one_orbit_with_motion" for p in fits[0]["search"]["coarse_profiles"])
    assert any(p.get("origin") == "one_orbit_with_motion" for p in fits[1]["search"]["coarse_profiles"])
    for result, model in zip((standard, added), fits):
        fit = model["fit"]
        replay = fit_fixed(data, fit.orbits)
        assert replay.chi2 == pytest.approx(fit.chi2, rel=1e-7)
        assert sorted(result["supported_periods_days"]) == pytest.approx([83., 1040.], rel=.01)


@pytest.mark.parametrize("rv_outer_axis, report_outer", [(0., False), (600., True)])
def test_second_period_needs_phase_coverage_in_an_observable_with_signal(rv_outer_axis, report_outer):
    rng = np.random.default_rng(23)
    clock = dict(time_scale="TCB", reference_epoch_jd=2457936.875)
    day = np.sort(rng.uniform(-215, 215, 92))
    psi = rng.uniform(-np.pi, np.pi, len(day))
    parallax = rng.uniform(-1, 1, len(day))
    rv_day = np.sort(rng.uniform(-975, 985, 77))
    inner = (77., .20, 19., .3, 1.1, .6)
    outer = (550., .22, -90., .7, .95, 1.2)
    east_inner, north_inner, _, _ = sky_and_velocity(day, *inner, 1.3)
    east_outer, north_outer, _, _ = sky_and_velocity(day, *outer, 4.1)
    position = ((east_inner+east_outer)*np.sin(psi) + (north_inner+north_outer)*np.cos(psi)
                + 4.*parallax + rng.normal(0, .035, len(day)))
    data = ALData(day/365.25, psi, parallax, position, np.full(len(day), .035), clock)
    _, _, _, velocity_inner = sky_and_velocity(rv_day, *inner, 120.)
    _, _, _, velocity_outer = sky_and_velocity(rv_day, *outer, rv_outer_axis)
    rv = dict(t_day=rv_day, rv_kms=25.+velocity_inner+velocity_outer,
              sigma_kms=np.full(len(rv_day), .15), instrument=np.full(len(rv_day), "simulated"),
              component="visible star", source="simulation", contamination_status="clean",
              calibration_status="declared_simulation", velocity_frame="barycentric", **clock)

    system = fit_system(data, rv=rv, max_orbits=2, period_bounds=(45., 800.))
    short, long = sorted(system["models"]["two_orbits"]["assessment"], key=lambda row: row["period_days"])
    assert short["reported_period_days"] == pytest.approx(77., rel=.01)
    assert long["al_support"] == "candidate"
    assert long["phase_coverage_by_observable"]["al"]["cycles"] < 1
    assert long["phase_coverage_by_observable"]["rv"]["cycles"] > 3
    if report_outer:
        assert long["rv_support"] == "candidate"
        assert system["orbit_status"] == "two_orbits_supported"
        assert sorted(system["supported_periods_days"]) == pytest.approx((77., 550.), rel=.02)
    else:
        assert long["rv_support"] == "weak_signal"
        assert "partial_phase_coverage" in long["reasons"]
        assert long["reported_period_days"] is None
        assert system["second_status"] == "unresolved"
        assert system["supported_periods_days"] == ()


def test_scan_terms_reverse_with_measured_al():
    data, _, _ = compact_example((), (), ())
    first = fit_fixed(data, scan_harmonics=(3, 5))
    reversed_data = ALData(data.t_ast_yr, data.psi+np.pi, -data.plx_factor, -data.ast_obs,
                           data.ast_err, data.time_reference)
    inverse = fit_fixed(reversed_data, scan_harmonics=(3, 5))
    np.testing.assert_allclose(first.predicted_al_mas, -inverse.predicted_al_mas, atol=1e-11)
    with pytest.raises(ValueError, match="scan harmonics"):
        fit_fixed(data, scan_harmonics=(2,))


def test_clean_rv_trend_uses_same_velocity_errors_and_clock():
    _, rv, _ = compact_example(include_rv=True)
    years = rv["t_day"]/365.25
    level = np.where(rv["instrument"] == "A", 20., 18.)
    velocities = dict(rv, rv_kms=level+4*years+.5*years**2)
    result = fit_system(rv=velocities, period_bounds=BOUNDS)
    assert result["route"] == "rv"
    assert result["orbit_status"] == "trend_without_localized_orbit"
    assert result["fit"].rv_parameters["rv_trend_kms_yr"] == pytest.approx(4.)
    assert result["fit"].rv_parameters["rv_curvature_kms_yr2"] == pytest.approx(1.)
    assert result["fit"].time_reference.keys() == {"time_scale", "reference_epoch_jd"}


def test_small_al_sample_yields_unsupported_search():
    data, _, _ = compact_example((), (), ())
    sparse = ALData(data.t_ast_yr[::14], data.psi[::14], data.plx_factor[::14],
                    data.ast_obs[::14], data.ast_err[::14], data.time_reference)
    result = fit_system(sparse, period_bounds=BOUNDS)
    assert result["supported_periods_days"] == ()
    assert result["orbit_status"] in ("orbit_search_unresolved", "not_assessed")


def test_window_route_keeps_conditional_candidate_and_source(monkeypatch):
    import gaiamock3plus

    images, ast, _, _ = window_example(n_ccd=1)
    fit = {"host": "target"}
    def native(data, *, windows, period_bounds, window_options, c_funcs):
        assert data is ast and windows is images
        assert period_bounds == BOUNDS
        return dict(route="window_scene", status="provisional_scene_orbit", fit=fit,
                    details=dict(period_days=230., host="target", period_origin="blind_window_search"))

    monkeypatch.setattr(gaiamock3plus, "fit_orbits", native)
    system = fit_system(ast, windows=images, period_bounds=BOUNDS, max_orbits=2)
    assert system["diagnostics"]["candidate_period_days"] == 230.
    assert system["supported_periods_days"] == ()
    assert system["second_status"] == "not_supported_by_window_scene"
    assert system["fit"] is fit


def test_mass_function_recovers_physical_masses_and_propagates_draws():
    from scipy.constants import astronomical_unit

    visible = 1.34
    companion = np.array([.15, .53, 1.4, 8.])
    period, ecc = 700., .26
    inclinations = np.array([88., 68., 122., 13.])
    tau = period*86400
    relative_m = (1.3271244e20*(visible+companion)*(tau/(2*np.pi))**2)**(1/3)
    bary_a_au = relative_m/astronomical_unit * companion/(visible+companion)
    k = 2*np.pi*bary_a_au/tau*astronomical_unit*np.sin(np.deg2rad(inclinations))
    k /= 1000*np.sqrt(1-ecc**2)
    np.testing.assert_allclose(primary_rv_companion_mass(period, ecc, inclinations, k, visible), companion)
    assert primary_rv_companion_mass(period, ecc, 80., 0, visible) == 0.
    with pytest.raises(ValueError, match="physical"):
        primary_rv_companion_mass(period, ecc, 0., 2., visible)


def test_outer_mass_light_keeps_both_photocenter_branches():
    from scipy.constants import astronomical_unit

    reference, companion, parallax = 1.34, .53, 5.
    period, ecc, inc = 700., .26, 68.
    fraction = companion/(reference+companion)
    axis_au = (1.3271244e20*(reference+companion)*(period*86400/(2*np.pi))**2)**(1/3) / astronomical_unit
    # With argument zero the line-of-sight speed at periastron is K*(1+e).
    _, _, _, depth_rate = sky_and_velocity([0.], period, ecc, 0., .78, np.deg2rad(inc), 0., axis_au)
    k = abs(depth_rate[0]) * fraction * astronomical_unit / (86400*1000*(1+ecc))
    injected = np.array([0., .12, fraction, .63])
    semimajor = np.abs(injected-fraction)*axis_au*parallax
    result = outer_mass_light_solutions(period, ecc, inc, k, reference, parallax, semimajor)
    np.testing.assert_allclose(result['companion_mass_msun'], companion, rtol=1e-12)
    np.testing.assert_allclose(result['relative_a_mas'], axis_au*parallax, rtol=1e-12)
    np.testing.assert_allclose(result['g_light_fraction'][:3, 0], injected[:3], atol=1e-13)
    assert result['g_light_fraction'][0, 1] == pytest.approx(2*fraction)
    assert result['g_light_fraction'][2, 1] == pytest.approx(fraction)
    assert result['g_light_fraction'][-1, 1] == pytest.approx(.63)
    assert not result['physically_allowed'][-1, 0]
    assert result['g_light_fraction'][-1, 0] < 0.
    assert not np.any(outer_mass_light_solutions(period, ecc, inc, k, reference, parallax,
                                                axis_au*parallax)['physically_allowed'])
    with pytest.raises(ValueError, match='positive parallax and RV amplitude'):
        outer_mass_light_solutions(period, ecc, inc, 0., reference, parallax, 2.)


@pytest.fixture(scope="module")
def labelled_case():
    al, rv, truth = faint_companion_example()
    system = fit_system(al, rv=rv, period_bounds=(180., 1900.), source_id="mock-KK")
    magnitude = truth["reference_absolute_g_mag"]
    evidence = CompanionEvidence(
        source_id="mock-KK", pair=("K pair barycentre", "tertiary"), period_days=(690., 710.),
        companion_mass_msun=(.49, .57), reference_absolute_g_mag=(magnitude-.08, magnitude+.08),
        g_light_fraction=(0, .01), light_kind="upper_limit", light_status="validated_independent",
        association_verified=True, mass_provenance="independent synthetic mass interval",
        light_provenance="separate synthetic G image")
    assert system["fit"].parameters["parallax_mas"] == pytest.approx(truth["parallax_mas"], abs=.15)
    return system, evidence


def test_contrast_exclusion_and_luminous_controls(labelled_case):
    system, evidence = labelled_case
    faint = assess_companion(system, evidence, dwarf_dimming_mag=.65)
    assert faint["status"] == "both_ordinary_models_excluded"
    assert faint["light_kind"] == "upper_limit"
    assert faint["multiplicity_status"] == "unconstrained_by_this_test"
    shallow = replace(evidence, g_light_fraction=(0, .03))
    result = assess_companion(system, shallow, dwarf_dimming_mag=.65)
    assert result["status"] == "one_ordinary_model_excluded"
    assert result["models"]["ordinary_pair"]["status"] == "not_excluded"
    ordinary = replace(evidence, g_light_fraction=(.07, .13), light_kind="measurement")
    assert assess_companion(system, ordinary, dwarf_dimming_mag=.65)["status"] == "ordinary_models_not_excluded"
    uncertain = replace(evidence, companion_mass_msun=(.30, .63))
    assert assess_companion(system, uncertain, dwarf_dimming_mag=.65)["status"] != "both_ordinary_models_excluded"
    outside = replace(evidence, companion_mass_msun=(5.8, 8.))
    assert assess_companion(system, outside, dwarf_dimming_mag=.65)["status"] == "incomplete_stellar_comparison"


@pytest.mark.parametrize("changes,reason", [
    (dict(source_id="other"), "target_id_unverified"),
    (dict(pair=("other star", "tertiary")), "reference_component_mismatch"),
    (dict(association_verified=False), "component_association_unverified"),
    (dict(period_days=(10., 20.)), "no_unique_supported_period_for_the_pair"),
    (dict(g_light_fraction=None), "missing_light_evidence"),
    (dict(light_status="ccd_conditional"), "light_evidence_unvalidated_or_conditional"),
    (dict(mass_provenance=""), "missing_dynamical_mass_evidence"),
])
def test_withholds_incomplete_or_inconsistent_evidence(labelled_case, changes, reason):
    system, evidence = labelled_case
    r = assess_companion(system, replace(evidence, **changes), dwarf_dimming_mag=.65)
    assert r["status"] == "withheld"
    assert reason in r["reasons"]
    assert r["models"] == {}


def test_centroid_blend_or_weak_rv_requires_review(labelled_case):
    system, evidence = labelled_case
    blended = assess_companion(dict(system, source_status="blend_unchecked"), evidence, dwarf_dimming_mag=.65)
    assert "centroid_blend_unchecked" in blended["reasons"]
    weak = dict(system["period_assessments"][0], rv_support="weak_signal")
    rejected = assess_companion(dict(system, period_assessments=(weak,)), evidence, dwarf_dimming_mag=.65)
    assert rejected["status"] == "withheld"
    assert "shared_motion_not_supported_in_both_observables" in rejected["reasons"]


def test_sampled_pair_light_floor_is_conservative_across_dwarf_table():
    for low in (.15, .25, .35, .49, 1.9, 3.):
        total = np.linspace(low, low+.1, 50)[:, None]
        smaller = .075 + (total/2-.075)*np.linspace(0, 1, 1001)
        mg = main_sequence_MG(smaller)
        other = main_sequence_MG(total-smaller)
        ratio = 10**(-.4*(mg+.65-6.30)) + 10**(-.4*(other+.65-6.30))
        fraction = ratio/(1+ratio)
        assert _light_floor((low, low+.1), 6.30, .65, True) <= np.nanmin(fraction)+1e-12



def test_motion_from_another_source_cannot_pass_joint_light_assessment(labelled_case):
    _, evidence = labelled_case
    al, rv, _ = faint_companion_example()
    rng = np.random.default_rng(123)
    stationary = dict(rv, rv_kms=18. + rng.normal(0., rv["sigma_kms"]))
    system = fit_system(al, rv=stationary, period_bounds=(180., 1900.), source_id=evidence.source_id)
    result = assess_companion(system, evidence, dwarf_dimming_mag=.65)
    assert result["status"] == "withheld"
    assert any(reason in result["reasons"] for reason in (
        "shared_motion_not_supported_in_both_observables", "no_unique_supported_period_for_the_pair"))


def test_inner_orbit_with_outer_jerk_selects_orbit_and_jerk():
    # An inner orbit plus a strongly curved outer arc (acceleration and jerk).
    inner, _, _ = compact_example((173.,), (1.7,), (.23,))
    t, psi = inner.t_ast_yr, inner.psi
    arc = (1.2 * t**2 / 2 - 0.9 * t**3 / 6) * np.sin(psi) + (-0.8 * t**2 / 2 + 1.1 * t**3 / 6) * np.cos(psi)
    system = fit_system(replace(inner, ast_obs=inner.ast_obs + arc), period_bounds=BOUNDS, max_orbits=2)
    assert {"one_orbit_and_jerk", "two_orbits_and_acceleration"} <= set(system["models"])
    assert system["selected_model"] == "one_orbit_and_jerk"
    assert system["supported_periods_days"] == pytest.approx([173.], rel=.01)

from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import _al_exposure_days, as_al_data, fit_orbits
from gaiamock3plus.orbit_examples import compact_example, eclipsing_example, relative_example, window_example


def test_fit_selects_no_orbit_and_two_orbits_from_data():
    options = dict(n_orbits="auto", period_bounds=(12., 3200.))
    static, _, _ = compact_example((), (), ())
    assert fit_orbits(static, **options)["details"]["selected_model"] == "five_parameters"

    data, _, _ = compact_example()
    result = fit_orbits(data, **options)
    assert result["details"]["selected_model"] == "two_orbits"
    assert set(result["details"]["orbital"]) == {
        "one_orbit", "one_orbit_and_acceleration", "one_orbit_and_jerk",
        "two_orbits", "two_orbits_and_acceleration"}
    assert abs(sorted(o.period_days for o in result["fit"].orbits)[0]-83) < .2


def test_preferred_period_is_withheld_if_original_measurements_fit_poorly():
    data, _, _ = compact_example((173.2,), (1.3,), (.28,))
    data = replace(data, ast_err=data.ast_err*0.15)
    result = fit_orbits(data, period_bounds=(10., 2300.))
    assert result["fit"] is not None
    assert result["status"] == "fit_requires_review"
    assessment = result["details"]["period_assessment"][0]
    assert assessment["reported_period_days"] is None
    assert "excess_residuals" in assessment["reasons"]


def test_binned_visit_includes_ccd_integration_time():
    ids = np.array([2**58+1, 2**58+2], np.int64)
    astrometry = dict(binned=True, transit_id=ids, t_ast_yr=np.array([0., 1.]),
                      ccd_data=dict(transit_id=np.repeat(ids, 2),
                                    t_ast_yr=np.array([-1e-6, 1e-6, 1.-2e-6, 1.+2e-6])))
    expected_s = np.array([4.42, 4.42]) + 2*365.25*86400*np.array([1e-6, 2e-6])
    np.testing.assert_allclose(np.asarray(_al_exposure_days(astrometry))*86400, expected_s)
    data, ephemeris, truth = eclipsing_example()
    result = fit_orbits(data, eclipse=ephemeris)
    assert np.all(~result["details"]["mask"][truth["in_eclipse"]])


def test_mixed_source_windows_and_residual_data_are_rejected():
    with pytest.raises(ValueError, match="different source IDs"):
        fit_orbits(dict(source_id=2**58+1), windows=dict(source_id=2**58+2))
    with pytest.raises(ValueError, match="measured local-plane"):
        as_al_data(dict(metadata=dict(coordinate_kind="residual")))


def test_public_relative_route_uses_original_relative_offsets():
    data, relative, injected = relative_example()
    result = fit_orbits(data, relative_astrometry=relative, n_orbits=2, period_bounds=(20., 3000.))
    fit = result["fit"]
    assert result["route"] == "along_scan_relative"
    assert fit.relative_orbit.period_days == pytest.approx(injected["visual"]["period"], rel=0.01)
    assert fit.other_orbit.period_days == pytest.approx(injected["other"]["period"], rel=0.01)
    assert fit.predicted_relative_mas.shape == (len(relative.t_rel_yr), 2)


def test_window_fit_ignores_same_photon_centroids(monkeypatch):
    from gaiamock3plus.sample_fit import scene_orbits

    windows, observed, external, _ = window_example(n_ccd=1)
    proposal = {k: external[k] for k in ("label", "source_ids", "nu", "mean")}

    def driver(data, cf, scenes, *, search_options):
        assert data is windows
        assert scenes == [proposal]
        assert search_options == {"period_bounds": (30., 2000.)}
        return dict(fit=None, status="orbit_not_preferred_by_diagnostic_score")

    monkeypatch.setattr(scene_orbits, "fit_window_scene_orbits", driver)
    result = fit_orbits(observed, windows=windows, period_bounds=(30., 2000.),
                        window_options=dict(scene_proposals=[proposal]))
    assert result["route"] == "window_scene"
    assert result["fit"] is None


def test_rv_trend_follows_motion_order_unless_overridden():
    data, rv, _ = compact_example((173.,), (1.7,), (.23,), include_rv=True)
    options = dict(rv=rv, period_bounds=(45., 2600.))
    trended = fit_orbits(data, motion_order=2, **options)["fit"]
    assert "rv_trend_kms_yr" in trended.parameters
    assert "acceleration_east_mas_yr2" in trended.parameters
    plain = fit_orbits(data, motion_order=2, rv_trend_order=0, **options)["fit"]
    assert "rv_trend_kms_yr" not in plain.parameters
    with pytest.raises(ValueError, match="rv_trend_order"):
        fit_orbits(data, rv_trend_order=5, **options)


def test_fitted_al_jitter_recovers_injected_extra_noise():
    data, _, _ = compact_example((173.,), (1.7,), (.23,))
    extra = 0.25
    noisy = replace(data, ast_obs=data.ast_obs + np.random.default_rng(4).normal(0., extra, data.ast_obs.size))
    result = fit_orbits(noisy, period_bounds=(45., 2600.), al_jitter_mas="fit")
    jitter = result["details"]["al_jitter"]["jitter_mas"]
    assert jitter == pytest.approx(extra, rel=.3)
    assert abs(result["fit"].orbits[0].period_days - 173.) < 3.
    fixed = fit_orbits(noisy, period_bounds=(45., 2600.), al_jitter_mas=jitter)
    assert fixed["fit"].chi2 == pytest.approx(result["fit"].chi2, rel=1e-6)
    with pytest.raises(ValueError, match="al_jitter_mas"):
        fit_orbits(noisy, al_jitter_mas=-1.)
    with pytest.raises(ValueError, match="explicit orbit count"):
        fit_orbits(noisy, n_orbits="auto", al_jitter_mas="fit")


def test_dr4_parallax_bias_sign_matches_cygnus_x1():
    from gaiamock3plus.gaiamock_companions import corrected_parallax
    value, error = corrected_parallax(0.4575, 0.0087, -0.0495)
    assert value == pytest.approx(0.507)
    assert error == pytest.approx(np.hypot(0.0087, 0.007))

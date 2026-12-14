"""Exercise the public double-lined velocity route and its reporting rules."""
import numpy as np
import pytest
from astropy import units as u

from gaiamock3plus import fit_orbits, predict_paired_common_rv
from test_paired_rv import measurements


def synthetic_pairs(time, motion, *, seed=119, noise=True):
    rng = np.random.default_rng(seed)
    group = rng.choice(["A", "B"], size=len(time))
    d = rng.uniform(-90., 90., size=len(time))
    beta = .42
    common = motion + np.where(group == "A", 8., 10.)
    clean = np.column_stack((common + beta*d, common - (1.-beta)*d))
    covariance = np.broadcast_to([[.03, -.009], [-.009, .05]], (len(time), 2, 2)).copy()
    observed = clean
    if noise:
        observed = observed + (np.linalg.cholesky(covariance) @ rng.normal(size=(*clean.shape, 1)))[..., 0]
    data, _, _ = measurements()
    data.update(t_day=time, instrument=group, rv_kms=observed, covariance_kms2=covariance)
    return data, beta


def keplerian_motion(t, period, ecc, periastron, amplitude=2.):
    m = 2*np.pi*(t-periastron)/period
    eccentric = m.copy()
    for _ in range(18):
        eccentric -= (eccentric-ecc*np.sin(eccentric)-m) / (1.-ecc*np.cos(eccentric))
    nu = 2*np.arctan2(np.sqrt(1.+ecc)*np.sin(eccentric/2.),
                      np.sqrt(1.-ecc)*np.cos(eccentric/2.))
    return amplitude * (np.cos(nu + .8) + ecc*np.cos(.8))


def search(data, bounds, **kwargs):
    return fit_orbits(paired_rv=data, period_bounds=bounds,
                      search_options={"max_grid_size": 350, "n_period_starts": 5, "tail_checks": 3},
                      **kwargs)


def test_public_blind_paired_rv_fit_and_label_reversal():
    t = np.sort(np.random.default_rng(238).uniform(-800., 780., 48))
    data, beta = synthetic_pairs(t, keplerian_motion(t, 392., .27, 12.))
    result = search(data, (60., 1400.))
    assert result["route"] == "paired_rv"
    assert result["status"] == "provisional_orbits"
    assessment, = result["details"]["period_assessment"]
    assert assessment["reported_period_days"] == pytest.approx(392., abs=5.)
    assert result["fit"]["mass_fraction"] == pytest.approx(beta, abs=.001)
    assert result["fit"]["orbit"].eccentricity == pytest.approx(.27, abs=.08)
    assert result["fit"]["semiamplitude_kms"] == pytest.approx(2., abs=.25)
    assert result["fit"]["degrees_of_freedom"] == len(t)-8
    reference = {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}
    for fitted in (result["fit"], *result["details"]["baselines"].values()):
        prediction = predict_paired_common_rv(fitted, t, data["instrument"], time_reference=reference)
        np.testing.assert_allclose(prediction, fitted["predicted_common_kms"], atol=2e-12)
    with pytest.raises(ValueError, match="same declared time reference"):
        predict_paired_common_rv(result["fit"], t, data["instrument"],
                                 time_reference=dict(reference, time_scale="TDB"))
    assert result["details"]["baselines"]["constant"]["chi2"] > result["fit"]["chi2"]
    swap = dict(data, components=data["components"][::-1], rv_kms=data["rv_kms"][:, ::-1],
                covariance_kms2=data["covariance_kms2"][:, ::-1, ::-1])
    flipped = search(swap, (60., 1400.))["fit"]
    assert flipped["mass_ratio"] == pytest.approx(1./result["fit"]["mass_ratio"], rel=2e-7)
    np.testing.assert_allclose(flipped["predicted_common_kms"], result["fit"]["predicted_common_kms"],
                               atol=2e-6)


def test_weak_outer_and_linear_motion_are_withheld():
    t = np.sort(np.random.default_rng(192).uniform(-390., 470., 42))
    faint = keplerian_motion(t, 275., .21, 12., amplitude=.03)
    data, beta = synthetic_pairs(t, .003*t + faint, seed=443)
    fit = search(data, (60., 2300.), paired_mass_fraction=beta)
    assessment, = fit["details"]["period_assessment"]
    assert fit["fit"]["mass_fraction_status"] == "fixed"
    assert fit["fit"]["degrees_of_freedom"] == len(t)-7
    assert assessment["reported_period_days"] is None
    assert assessment["delta_bic_by_baseline"]["trend"] < 6.
    assert assessment["status"] == "weak_signal" or assessment["status"] == "fit_requires_review"


@pytest.mark.parametrize("n_starts", [1, 5])
def test_regular_cadence_exposes_mirror_alias(n_starts):
    t = np.arange(40.) * 8.
    true, alias = 23., 1/(1./8. - 1./23.)
    data, _ = synthetic_pairs(t, 2.*np.cos(2*np.pi*t/true+.2), noise=False)
    result = fit_orbits(paired_rv=data, period_bounds=(11., 28.),
                        search_options={"max_grid_size": 350, "n_period_starts": n_starts})
    assessment, = result["details"]["period_assessment"]
    assert assessment["status"] == "ambiguous_period"
    assert assessment["reported_period_days"] is None
    values = [assessment["period_days"], *assessment["alternatives_days"]]
    assert any(abs(p-true) < .015 for p in values)
    assert any(abs(p-alias) < .015 for p in values)


def test_both_boundaries_are_probed_with_a_narrow_search_range():
    t = np.sort(np.random.default_rng(77).uniform(-800., 800., 44))
    data, _ = synthetic_pairs(t, keplerian_motion(t, 414., .22, 12.), noise=False)
    fit = search(data, (413.9, 414.1))
    assessment, = fit["details"]["period_assessment"]
    assert assessment["reported_period_days"] is None
    assert "period_bound_open" in assessment["reasons"]
    assert len(assessment["fixed_period_checks"]) == 2
    assert all(p["evaluated_delta_chi2_upper_bound"] < 1. for p in assessment["fixed_period_checks"])


def test_partial_orbit_can_hold_a_significant_curvature_without_a_period():
    t = np.sort(np.random.default_rng(118).uniform(-132., 168., 36))
    data, _ = synthetic_pairs(t, keplerian_motion(t, 560., .22, 27., amplitude=8.), noise=False)
    fit = search(data, (145., 1800.))
    assessment, = fit["details"]["period_assessment"]
    assert assessment["reported_period_days"] is None
    assert "partial_phase_coverage" in assessment["reasons"]
    assert assessment["delta_bic_by_baseline"]["trend"] > 6.


def test_public_route_rejects_overlapping_observations_and_unrelated_keywords():
    data, _ = synthetic_pairs(np.arange(25.), np.zeros(25))
    with pytest.raises(ValueError, match="velocity pairs alone"):
        fit_orbits(paired_rv=data, rv=data)
    with pytest.raises(ValueError, match="velocity pairs alone"):
        fit_orbits(paired_rv=data, n_orbits=2)
    with pytest.raises(ValueError, match="requires paired_rv"):
        fit_orbits(paired_mass_fraction=.4)
    with pytest.raises(ValueError, match="between zero and one"):
        search(data, (1., 20.), paired_mass_fraction=1.)
    with pytest.raises(ValueError, match="distinct dates"):
        search(dict(data, t_day=np.zeros(25)), (1., 20.))


def test_requested_profile_refits_pairs_without_expanding_grid():
    t = np.sort(np.random.default_rng(77).uniform(-800., 800., 44))
    data, beta = synthetic_pairs(t, keplerian_motion(t, 414., .22, 12.), noise=False)
    profile_days = np.array([415., 413., 414., 414.])*24.*u.hour
    answer = search(data, (160., 1200.), paired_profile_periods=profile_days, paired_mass_fraction=beta)
    profile = answer["details"]["requested_period_profile"]
    assert profile["reference_period_days"] == pytest.approx(414., rel=1e-7)
    assert profile["reference_check"]["delta_chi2"] == pytest.approx(0., abs=1e-8)
    assert not profile["reference_beaten"]
    points = profile["points"]
    assert [r["period_days"] for r in points] == [413., 414., 415.]
    assert [r["mass_fraction"] for r in points] == [beta]*3
    assert all(r["valid"] and r["chi2"] == r["chi2_rv"] for r in points)
    assert points[1]["delta_chi2"] == pytest.approx(0., abs=1e-8)
    assert min(points[0]["delta_chi2"], points[2]["delta_chi2"]) > .01
    assert any(r["stage"] == "requested_period_profile" for r in answer["details"]["trials"])


def test_requested_profile_preserves_feasible_results_after_optimizer_exhaustion():
    t = np.sort(np.random.default_rng(591).uniform(-800., 800., 42))
    data, _ = synthetic_pairs(t, keplerian_motion(t, 414., .28, 12.))
    fit = fit_orbits(paired_rv=data, period_bounds=(200., 800.), paired_profile_periods=[414.],
                     search_options=dict(n_period_starts=1, max_nfev=1))
    assert fit["fit"] is None
    profile = fit["details"]["requested_period_profile"]
    [point] = profile["points"]
    assert profile["reference_chi2"] is None and profile["reference_check"] is None
    assert not point["valid"] and point["chi2"] is None and point["delta_chi2"] is None
    assert np.isfinite(point["evaluated_chi2_upper_bound"])
    assert any(r["status"] == "optimizer_failure" for r in fit["details"]["trials"])


def test_requested_period_can_beat_an_underresolved_blind_search():
    t = np.sort(np.random.default_rng(9).uniform(-750., 780., 24))
    true_period = 113.52
    data, beta = synthetic_pairs(t, keplerian_motion(t, true_period, .73, 12., amplitude=6.))
    result = fit_orbits(paired_rv=data, period_bounds=(43., 900.), paired_mass_fraction=beta,
                        paired_profile_periods=[true_period],
                        search_options=dict(max_grid_size=12, n_period_starts=1, max_nfev=80))
    profile = result["details"]["requested_period_profile"]
    assert profile["reference_check"]["prior_trial_chi2"] == profile["reference_chi2"]
    assert profile["reference_check"]["evaluated_delta_chi2_upper_bound"] <= 0.
    assert profile["reference_beaten"]
    assert profile["points"][0]["evaluated_delta_chi2_upper_bound"] < -100.
    assessment, = result["details"]["period_assessment"]
    assert "better_requested_period_trial" in assessment["reasons"]
    assert assessment["reported_period_days"] is None


def test_rejects_requested_profile_on_wrong_route_outside_bounds_or_masked():
    data, _ = synthetic_pairs(np.arange(25.), np.zeros(25))
    with pytest.raises(ValueError, match="requires paired_rv"):
        fit_orbits(paired_profile_periods=[10.])
    with pytest.raises(ValueError, match="within the search bounds"):
        search(data, (10., 20.), paired_profile_periods=[9.])
    with pytest.raises(ValueError, match="contains masked"):
        search(data, (10., 20.), paired_profile_periods=np.ma.array([11., 12.], mask=[True, False]))

"""Compare the paired velocity profile with the full Gaussian least squares."""
import numpy as np
import pytest
from astropy import units as u
from astropy.table import MaskedColumn
from scipy.linalg import block_diag, solve_triangular

from gaiamock3plus.gaiamock_orbits import _linear_fit
from gaiamock3plus.sample_fit.paired_rv import PairedRVProfile


REFERENCE = dict(time_scale="TCB", reference_epoch_jd=2457936.875)


def measurements(noiseless=False, beta=.37):
    rng = np.random.default_rng(31111)
    time = np.sort(rng.uniform(-750., 800., 64))
    labels = np.where(np.arange(len(time)) % 2, "A", "B")
    motion = 2.*np.sin(2*np.pi*time/607.) + np.where(labels == "A", 4., -7.)
    inner_now = 18*np.sin(2*np.pi*time/16.2)+8*np.sin(2*np.pi*time/11.6)
    primary = motion + beta*inner_now
    secondary = motion - (1.-beta)*inner_now
    velocities = np.column_stack((primary, secondary))
    e1 = rng.uniform(.09, .25, len(time))
    e2 = rng.uniform(.15, .5, len(time))
    covariance = np.zeros((len(time), 2, 2))
    covariance[:, 0, 0] = e1**2
    covariance[:, 1, 1] = e2**2
    covariance[:, 0, 1] = covariance[:, 1, 0] = (.6 - 1.2*(labels == "B"))*e1*e2
    if not noiseless:
        velocities += (np.linalg.cholesky(covariance) @ rng.normal(size=(len(time), 2, 1)))[..., 0]
    row = dict(t_day=time, rv_kms=velocities, covariance_kms2=covariance, instrument=labels,
               components=("K1", "K2"), contamination_status="clean", source="simulation",
               calibration_status="declared_simulation", velocity_frame="barycentric", **REFERENCE)
    return row, np.sin(2*np.pi*time/607.)[:,None], beta


@pytest.mark.parametrize("beta",[0.,.29,.37,.76,1.])
def test_exact_profile_matches_dense_pair_and_instrument_likelihood(beta):
    data, shape, _ = measurements()
    pairs = PairedRVProfile(data)
    result = pairs.fit(shape, mass_fraction=beta)
    n = len(data["t_day"])
    pair_residual_basis = np.zeros((2*n, n))
    pair_residual_basis[0::2] = beta*np.eye(n)
    pair_residual_basis[1::2] = -(1.-beta)*np.eye(n)
    common = np.column_stack((data["instrument"] == "A", data["instrument"] == "B", shape))
    matrix = np.column_stack((np.repeat(common, 2, axis=0), pair_residual_basis))
    root = np.linalg.cholesky(block_diag(*data["covariance_kms2"]))
    x = solve_triangular(root, matrix, lower=True)
    y = solve_triangular(root, data["rv_kms"].ravel(), lower=True)
    coeff = np.linalg.lstsq(x,y,rcond=None)[0]
    residual = y-x@coeff
    np.testing.assert_allclose(result["chi2"], residual @ residual, rtol=4e-12)
    np.testing.assert_allclose(result["coefficients"], coeff[:3], rtol=4e-12)
    np.testing.assert_allclose(result["conditional_linear_covariance"],
                               np.linalg.inv(x.T@x)[:3,:3], rtol=4e-12)


def test_fitted_profile_recovers_mass_ratio_and_flux_independent_common_motion():
    data, shape, beta = measurements(noiseless=True)
    original = PairedRVProfile(data).fit(shape)
    reverse = dict(data, components=("K2", "K1"), rv_kms=data["rv_kms"][:,::-1],
                   covariance_kms2=data["covariance_kms2"][:,::-1,::-1])
    flipped = PairedRVProfile(reverse).fit(shape)
    np.testing.assert_allclose(original["mass_fraction"], beta, rtol=3e-8)
    np.testing.assert_allclose(flipped["mass_ratio"], 1/original["mass_ratio"], rtol=3e-8)
    np.testing.assert_allclose(flipped["predicted_common_kms"], original["predicted_common_kms"], atol=1e-7)
    np.testing.assert_allclose(original["coefficients"], [4.,-7.,2.], atol=1e-7)
    assert original["degrees_of_freedom"] == 60


@pytest.mark.parametrize("collinear", [False, True])
def test_batched_mass_grid_matches_scalar_weighted_projection(collinear):
    data, shape, _ = measurements()
    pairs = PairedRVProfile(data)
    common = np.column_stack((shape, shape if collinear else data["t_day"]/365.25))
    design = pairs.design(common)
    fractions = np.linspace(0., 1., 33)
    reference = []
    for beta in fractions:
        _, residual, _, _ = _linear_fit(design, *pairs.project(beta))
        reference.append(residual @ residual)
    np.testing.assert_allclose(pairs._grid_chi2(design, fractions), reference, rtol=3e-13, atol=1e-10)


def test_unidentified_mass_ratio_and_ambiguous_measurements_are_explicit():
    data, shape, _ = measurements(noiseless=True)
    same = np.repeat(np.where(data["instrument"]=="A",4.,-7.)[:,None], 2, axis=1)
    flat = PairedRVProfile(dict(data, rv_kms=same)).fit()
    assert np.max(flat["mass_fraction_endpoint_delta_chi2"]) < 1e-20
    assert flat["mass_ratio"] is None and flat["mass_fraction_status"] == "unidentified"
    assert flat["degrees_of_freedom"] == len(same)-2
    with pytest.raises(ValueError, match="full rank"):
        PairedRVProfile(data).fit(np.ones_like(shape))
    with pytest.raises(ValueError, match="consisten|component names"):
        PairedRVProfile(dict(data, components=("K1","K1")))
    with pytest.raises(ValueError, match="positive definite"):
        PairedRVProfile(dict(data, covariance_kms2=np.zeros_like(data["covariance_kms2"])))
    with pytest.raises(ValueError, match="clean"):
        PairedRVProfile(dict(data, contamination_status="blended"))
    with pytest.raises(ValueError, match="reference epoch"):
        PairedRVProfile(data, dict(REFERENCE, time_scale="TDB"))


@pytest.mark.parametrize("beta",[.012,.99])
def test_mass_fraction_search_refines_inside_both_endpoint_grid_cells(beta):
    data, shape, _ = measurements(noiseless=True, beta=beta)
    fit = PairedRVProfile(data).fit(shape)
    assert fit["mass_fraction_status"] == "fitted"
    assert fit["mass_fraction"] == pytest.approx(beta, abs=2e-8)


@pytest.mark.parametrize("bad_label",[None, np.nan, " "])
def test_missing_instrument_does_not_gain_a_free_zero_point(bad_label):
    data, _, _ = measurements()
    instrument = data["instrument"].astype(object)
    instrument[0] = bad_label
    with pytest.raises(ValueError, match="instrument label"):
        PairedRVProfile(dict(data, instrument=instrument))


def test_distinct_component_labels_after_whitespace_cleanup():
    data, _, _ = measurements()
    with pytest.raises(ValueError, match="distinct"):
        PairedRVProfile(dict(data, components=("K1", " K1 ")))


def separated_zero_point_data(add_noise):
    data, _, _ = measurements()
    time = data["t_day"]
    labels = data["instrument"]
    phase = np.cos(2*np.pi*time / 11.2 + .4) + .16
    trend = (time/365.25)[:, None]
    offset = np.column_stack((np.where(labels == "A", 4., -7.),
                              np.where(labels == "A", 5., -7.8)))
    observed = offset + phase[:, None]*np.array([31., -53.]) + .26*trend
    if add_noise:
        rng = np.random.default_rng(33190)
        observed += (np.linalg.cholesky(data["covariance_kms2"])
                     @ rng.normal(size=(*observed.shape, 1)))[..., 0]
    return dict(data, rv_kms=observed), phase, trend


def test_fixed_phase_separate_offsets_match_dense_pair_likelihood():
    data, phase, trend = separated_zero_point_data(add_noise=True)
    fit = PairedRVProfile(data).fit_phase_basis(phase, trend, basis_provenance="independent simulation")
    primary = data["instrument"] == "A"
    design = np.zeros((2*len(phase), 7))
    design[0::2, :2] = np.column_stack((primary, ~primary))
    design[1::2, 2:4] = np.column_stack((primary, ~primary))
    design[:, 4] = np.repeat(trend.ravel(), 2)
    design[0::2, 5] = phase
    design[1::2, 6] = -phase
    full_covariance = block_diag(*data["covariance_kms2"])
    normalized = np.linalg.solve(full_covariance, design)
    expected_covariance = np.linalg.inv(design.T @ normalized)
    coeff = expected_covariance @ normalized.T @ data["rv_kms"].ravel()
    delta = data["rv_kms"].ravel() - design @ coeff
    assert fit["status"] == "fit"
    assert fit["degrees_of_freedom"] == 2*len(phase)-7
    np.testing.assert_allclose(fit["chi2"], delta @ np.linalg.solve(full_covariance, delta))
    np.testing.assert_allclose(fit["coefficients"], coeff, rtol=1e-10)
    np.testing.assert_allclose(fit["conditional_linear_covariance"], expected_covariance,
                               rtol=1e-10, atol=1e-14)
    ratio_gradient = np.array([1/coeff[-1], -coeff[-2]/coeff[-1]**2])
    assert fit["conditional_mass_ratio_sigma"] == pytest.approx(
        np.sqrt(ratio_gradient @ expected_covariance[-2:, -2:] @ ratio_gradient))


def test_fixed_phase_swap_sign_and_rank_degeneracy():
    data, phase, trend = separated_zero_point_data(add_noise=False)
    profile = PairedRVProfile(data)
    fit = profile.fit_phase_basis(phase, trend, basis_provenance="independent simulation")
    assert fit["mass_ratio"] == pytest.approx(31./53.)
    np.testing.assert_allclose(fit["component_offsets_kms"]["A"], [4., 5.])
    np.testing.assert_allclose(fit["component_offsets_kms"]["B"], [-7., -7.8])
    bad = profile.fit_phase_basis(-phase, trend, basis_provenance="wrong sign control")
    assert bad["status"] == "nonphysical_amplitudes"
    assert bad["mass_ratio"] is None
    swap = dict(data, components=data["components"][::-1], rv_kms=data["rv_kms"][:, ::-1],
                covariance_kms2=data["covariance_kms2"][:, ::-1, ::-1])
    reversed_fit = PairedRVProfile(swap).fit_phase_basis(
        -phase, trend, basis_provenance="independent simulation")
    assert reversed_fit["mass_ratio"] == pytest.approx(1./fit["mass_ratio"])
    with pytest.raises(ValueError, match="full rank"):
        profile.fit_phase_basis(phase, phase[:, None], basis_provenance="rank control")
    with pytest.raises(ValueError, match="full rank"):
        profile.fit_phase_basis(np.ones_like(phase), trend, basis_provenance="rank control")


def test_fixed_phase_predicts_ordered_components_and_shared_uncertainty():
    data, phase, trend = separated_zero_point_data(add_noise=False)
    profile = PairedRVProfile(data)
    fit = profile.fit_phase_basis(phase, trend, basis_provenance="independent simulation")
    estimated = profile.predict_phase_basis(fit, phase, trend, covariance=True)
    np.testing.assert_allclose(estimated["predicted_component_rvs_kms"], data["rv_kms"], atol=1e-10)
    covariance = estimated["conditional_mean_covariance_kms2"]
    assert covariance.shape == (2*len(phase), 2*len(phase)) and covariance[0, 2] != 0.
    np.testing.assert_allclose(covariance, covariance.T, atol=1e-14)
    swap = PairedRVProfile(dict(data, components=data["components"][::-1]))
    with pytest.raises(ValueError, match="fitted component order"):
        swap.predict_phase_basis(fit, phase, trend)
    unseen = PairedRVProfile(dict(data, instrument=np.full(len(phase), "C")))
    with pytest.raises(ValueError, match="fitted component offsets"):
        unseen.predict_phase_basis(fit, phase, trend)
    with pytest.raises(ValueError, match="common-motion columns"):
        profile.predict_phase_basis(fit, phase)


@pytest.mark.parametrize("field", ["t_day", "rv_kms", "covariance_kms2", "instrument"])
def test_masked_native_rows_require_explicit_pair_selection(field):
    data, _, _ = measurements()
    data[field] = MaskedColumn(data[field])
    data[field].mask[0] = True
    with pytest.raises(ValueError, match=f"{field} contains masked values"):
        PairedRVProfile(data)


def test_fixed_phase_masks_and_declared_units():
    data, phase, trend = separated_zero_point_data(add_noise=False)
    converted = dict(data, rv_kms=data["rv_kms"]*1e3*u.m/u.s,
                     covariance_kms2=data["covariance_kms2"]*1e6*u.m**2/u.s**2,
                     t_day=data["t_day"]*24*u.hour)
    profile = PairedRVProfile(converted)
    np.testing.assert_allclose(profile.time_days, data["t_day"], atol=1e-12)
    fit = profile.fit_phase_basis(phase*100*u.percent, trend, basis_provenance="unit check")
    np.testing.assert_allclose(fit["semiamplitudes_kms"], [31., 53.])
    masked = np.ma.array(phase, mask=np.arange(len(phase)) == 0)
    with pytest.raises(ValueError, match="phase_basis contains masked values"):
        profile.predict_phase_basis(fit, masked, trend)
    with pytest.raises(ValueError, match="common_columns contains masked values"):
        profile.fit_phase_basis(phase, masked[:, None], basis_provenance="mask check")
    with pytest.raises(ValueError, match="dimensionless"):
        profile.fit_phase_basis(phase*u.km/u.s, basis_provenance="wrong unit check")
    with pytest.raises(ValueError, match="common_columns needs dimensionless"):
        profile.predict_phase_basis(fit, phase, trend*u.year)
    scaled = profile.fit_phase_basis(phase, trend*100*u.percent, basis_provenance="unit check")
    np.testing.assert_allclose(scaled["coefficients"], fit["coefficients"], atol=1e-12)

import numpy as np
import pytest
from scipy.linalg import cholesky, solve_triangular

from gaiamock3plus.sample_fit.multi_source import _linear_photometry
from gaiamock3plus.sample_fit.transit_noise import TransitNoise


@pytest.mark.parametrize("width,ccd_count", [(12, 1), (18, 2)])
def test_profiled_transit_covariance_matches_dense_gls(width, ccd_count):
    rng = np.random.default_rng(781)
    shape = (4, ccd_count, width)
    profile = rng.uniform(.05, 1., shape)
    sigma = rng.uniform(.5, 4., shape)
    derivative = rng.normal(0., 8., shape)
    counts = 150. * profile + 16. + rng.normal(0., 2., shape)
    visits = np.array([2**56+1, 2**56+2, 2**56+1, 2**56+2], dtype=np.int64)
    spec = dict(sigma_mas=.35, direction_e_per_mas=derivative,
                calibration_id="dense check", provenance="independent synthetic directions")
    data = dict(counts=counts, sigma=sigma, transit_id=visits, transit_noise=spec)
    noise = TransitNoise(data)
    base = _linear_photometry(profile, data)
    shifted = _linear_photometry(profile, dict(data, counts=noise.direction))
    actual = noise.profile(base, shifted)
    for visit in np.unique(visits):
        use = visits == visit
        errors = sigma[use].ravel()
        v = noise.direction[use].ravel() / errors
        design = np.zeros((len(v), 4 * ccd_count))
        for ccd, block in enumerate(profile[use].reshape(-1, width)):
            design[ccd*width:(ccd+1)*width, 2*ccd:2*ccd+2] = np.c_[block, np.ones(width)]
        chol = cholesky(np.eye(len(errors)) + np.outer(v, v), lower=True)
        matrix = solve_triangular(chol, design/errors[:, None], lower=True)
        y = solve_triangular(chol, counts[use].ravel()/errors, lower=True)
        beta = np.linalg.lstsq(matrix, y, rcond=None)[0]
        expected = y - matrix @ beta
        np.testing.assert_allclose(actual["model"][use].ravel(), design @ beta, rtol=1e-11)
        np.testing.assert_allclose((actual["whitened_residual"][use]**2).sum(), expected@expected, rtol=1e-11)
        np.testing.assert_allclose(actual["counts"][use].ravel(), beta[::2], rtol=1e-11)
        full_covariance = np.linalg.inv(matrix.T @ matrix)
        for n, block in enumerate(actual["conditional_covariance"][use].reshape(-1, 2, 2)):
            np.testing.assert_allclose(block, full_covariance[2*n:2*n+2, 2*n:2*n+2], rtol=1e-11)

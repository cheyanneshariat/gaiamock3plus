"""Sample contamination must not propagate into an otherwise usable CCD."""

import numpy as np

from gaiamock3plus.sample_fit.robust_al_centroid import fit_fixed_sky_centroids


def test_robust_fixed_sky_centroid_on_clean_spiked_and_masked_windows():
    x = np.broadcast_to(np.arange(-5, 7) * 58.933, (3, 12))
    truth = np.array([[16.], [16.], [16.]])

    def render(position, magnitude):
        offset = x - position
        return np.exp(-.5*(offset/54.)**2) + .04*np.exp(-.5*((offset-38.)/110.)**2)

    secondary = .06*np.exp(-.5*((x - 235.)/63.)**2)
    sky = np.full_like(x, 80.)
    counts = 4500.*(render(truth, 17.) + secondary) + sky
    counts[1:, 1] += 3000.
    area = np.ones_like(x)
    area[2, 1] = 0.
    counts[2, 1] = np.nan
    data = dict(data=counts, sky=sky, area=area, anchor=truth-3., fitting=render,
                g=17., fixed_sky=True, read_noise=4.4)
    robust = fit_fixed_sky_centroids(data, secondary)
    gaussian = fit_fixed_sky_centroids(data, secondary, df=np.inf)
    assert robust["converged"].all() and gaussian["converged"].all()
    true = truth.ravel()
    robust_error = np.abs(robust["centre"].ravel() - true)
    gaussian_error = np.abs(gaussian["centre"].ravel() - true)
    np.testing.assert_allclose(robust_error[[0, 2]], 0., atol=.001)
    assert robust_error[1] < gaussian_error[1] / 10.
    assert 0 < robust["sample_weight"][1, 1] < gaussian["sample_weight"][1, 1]
    assert robust["sample_weight"][2, 1] == 0.
    assert np.isfinite(robust["scale_mas"]).all()

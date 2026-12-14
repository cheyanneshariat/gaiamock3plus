"""Fit-free checks for combining conditional CCD residuals in orbit figures."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaiamock3plus.sample_fit import native_plot as plotting


def dummy_prediction(p, t, psi, pf, c_funcs):
    return t**2 + 3 * np.sin(psi) + 2 * pf


def display_case(monkeypatch, transit_ids=True):
    t = np.array([1.0, 2.0, 3.0, 4.0])
    psi = np.deg2rad([359.0, 20.0, 1.0, 22.0])
    pf = np.array([0.1, 0.2, 0.3, 0.4])
    residual = np.array([1.0, 2.0, 3.0, 4.0])
    error = np.array([1.0, 2.0, 2.0, 1.0])
    p = np.arange(12, dtype=float) * 0.1
    p[5:8] = [400.0, 0.7, 0.3]
    obs = dummy_prediction(p, t, psi, pf, None) + residual
    fit = dict(p=p, success=True, window_photometry=True)
    data = dict(counts=np.ones((4, 1, 18)))
    if transit_ids:
        # Consecutive integers beyond float64's exact-integer range must remain
        # different groups. Deliberately interleave their CCD observations.
        data['transit_id'] = np.array([2**57 + 1, 2**57, 2**57 + 1, 2**57], dtype=np.int64)

    def centroids(d, parameters, cf, window_photometry, remove_outer_reflex):
        assert d is data
        assert window_photometry
        assert remove_outer_reflex
        np.testing.assert_array_equal(parameters, p)
        return t.copy(), psi.copy(), pf.copy(), obs.copy(), error.copy()

    monkeypatch.setattr(plotting.gs, 'deblended_centroids', centroids)
    monkeypatch.setattr(plotting, '_inner_prediction', dummy_prediction)
    return fit, data, (t, psi, pf, obs, error)


def test_inverse_variance_grouping_preserves_residuals_and_exact_ids(monkeypatch):
    fit, data, arrays = display_case(monkeypatch)
    result = plotting.orbit_data(fit, data, None)
    t, psi, pf, obs, error = arrays
    assert result['transit_id'].dtype == np.int64
    np.testing.assert_array_equal(result['transit_id'], [2**57 + 1, 2**57])
    np.testing.assert_array_equal(result['n_combined_centroids'], [2, 2])
    np.testing.assert_allclose(result['t'], [1.4, 3.6])
    np.testing.assert_allclose(result['plx_factor'], [0.14, 0.36])
    np.testing.assert_allclose(result['residuals_mas'], [1.4, 3.6])
    np.testing.assert_allclose(result['ast_err'], np.sqrt(1 / 1.25))
    expected_angle = np.arctan2(0.8 * np.sin(psi[0]) + 0.2 * np.sin(psi[2]),
                                0.8 * np.cos(psi[0]) + 0.2 * np.cos(psi[2])) % (2 * np.pi)
    assert np.isclose(result['psi'][0], expected_angle)
    model = dummy_prediction(fit['p'], result['t'], result['psi'], result['plx_factor'], None)
    np.testing.assert_allclose(result['ast_obs'] - model, [1.4, 3.6])
    # Averaging full positions would move a nonlinear model's residual.
    assert not np.isclose(result['ast_obs'][0], 0.8 * obs[0] + 0.2 * obs[2])
    assert result['metadata']['n_fitted_ccd_windows'] == 4
    assert result['metadata']['n_display_points'] == 2
    assert result['metadata']['fitted_all_input_ccd_samples']
    assert not result['metadata']['shared_calibration_errors_plotted']
    assert not result['metadata']['fit_repeated']


def test_scan_angle_wrap_is_circular(monkeypatch):
    fit, data, arrays = display_case(monkeypatch)
    arrays[4][:] = 1.0

    def centroids(*args, **kwargs):
        return arrays

    monkeypatch.setattr(plotting.gs, 'deblended_centroids', centroids)
    result = plotting.orbit_data(fit, data, None)
    assert min(abs(result['psi'][0]), abs(result['psi'][0] - 2 * np.pi)) < 1e-12


def test_no_native_ids_or_disabled_combination_preserves_existing_points(monkeypatch):
    fit, data, arrays = display_case(monkeypatch, transit_ids=False)
    result = plotting.orbit_data(fit, data, None)
    for name, original in zip(('t', 'psi', 'plx_factor', 'ast_obs', 'ast_err'), arrays):
        np.testing.assert_array_equal(result[name], original)
    assert result['transit_id'] is None
    assert not result['metadata']['display_combined_by_transit']
    fit, data, arrays = display_case(monkeypatch)
    result = plotting.orbit_data(fit, data, None, combine_transits=False)
    np.testing.assert_array_equal(result['ast_obs'], arrays[3])
    np.testing.assert_array_equal(result['transit_id'], data['transit_id'])
    assert result['metadata']['n_display_points'] == 4


def test_float_transit_ids_and_undefined_mean_angles_are_rejected(monkeypatch):
    fit, data, arrays = display_case(monkeypatch)
    data['transit_id'] = data['transit_id'].astype(float)
    with pytest.raises(ValueError, match='exact integer'):
        plotting.orbit_data(fit, data, None)
    data['transit_id'] = np.array([1, 2, 1, 2], dtype=np.int64)
    arrays[1][[0, 2]] = [0, np.pi]
    arrays[4][:] = 1
    monkeypatch.setattr(plotting.gs, 'deblended_centroids', lambda *a, **k: arrays)
    with pytest.raises(ValueError, match='circular mean'):
        plotting.orbit_data(fit, data, None)


def test_native_wrapper_passes_inner_parameter_order_and_preserves_axes(monkeypatch):
    fit, data, _ = display_case(monkeypatch)
    calls = []

    class Axes:
        def set_aspect(self, value, adjustable):
            assert (value, adjustable) == ('equal', 'datalim')

    ax = Axes()
    monkeypatch.setattr(plotting.gm, 'plot_2d_orbit_and_residuals',
                        lambda *args, **kwargs: calls.append((args, kwargs)))
    returned, display = plotting.plot_orbit(fit, data, None, ax=ax)
    assert returned is ax
    assert len(calls) == 1
    args, kwargs = calls[0]
    assert kwargs['ax'] is ax
    assert args[5] == 400.0
    assert args[6] == 0.3
    assert args[7] == pytest.approx(0.7 * 400 / (2 * np.pi))
    np.testing.assert_array_equal(args[8:13], fit['p'][:5])
    np.testing.assert_array_equal(args[13:17], fit['p'][8:12])
    assert args[17] == 'dr4'
    assert len(display['t']) == 2

"""Algebraic oracles; these tests perform no astrophysical fits or period searches."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit.profile_uncertainty import profile_parameter


def oracle(monkeypatch):
    p = np.zeros(len(gs.NAMES))
    p[0], p[1], p[5], p[7], p[16] = 16 / 9, 3., 400., .3, -1.
    fit = dict(p=p, success=True, orbit=False, free_indices=np.array([0, 1]),
               prior={'ra': (0., 2.)}, window_photometry=False)
    d = dict(counts=np.zeros((1, 1, 2)))

    def residual(p, d, cf, prior=None, window_photometry=False):
        data = [(p[0] - 2) + (p[1] - 3), (p[0] - 2) - (p[1] - 3)]
        rows = [(p[gs.NAMES.index(k)] - v[0]) / v[1] for k, v in (prior or {}).items()]
        return np.r_[data, rows]

    monkeypatch.setattr(gs, 'sample_residual', residual)
    return fit, d, residual


def test_parabolic_profile_retains_fixed_coordinate_prior_and_brackets_intervals(monkeypatch):
    fit, d, _ = oracle(monkeypatch)
    grid = fit['p'][0] + np.linspace(-1.5, 1.5, 37)
    result = profile_parameter(fit, d, None, 'ra', grid)
    expected_delta = 2.25 * (grid - 16 / 9) ** 2
    assert np.all(result['success'])
    assert np.allclose(result['delta_objective'], expected_delta, atol=1e-9)
    assert np.allclose(result['chi2_prior'], grid ** 2 / 4)
    assert np.allclose(result['parameters'][:, 1], 3)
    ci = result['confidence_intervals']['delta_1']
    assert np.allclose(ci, [16 / 9 - 2 / 3, 16 / 9 + 2 / 3], atol=1e-8)
    ci95 = result['confidence_intervals']['delta_3.84']
    assert np.allclose(ci95, [16 / 9 - np.sqrt(3.84) / 1.5, 16 / 9 + np.sqrt(3.84) / 1.5], atol=0.002)
    assert all(any(row['start'] == 'original_fit' for row in rows) for rows in result['attempts'])
    assert any(row['start'] == 'left_neighbor' for row in result['attempts'][-1])
    assert any(row['start'] == 'right_neighbor' for row in result['attempts'][0])
    assert not result['calibration_uncertainty_included'] and not result['global_alias_search']


def test_failed_nodes_are_preserved_and_suppress_confidence_intervals(monkeypatch):
    fit, d, original = oracle(monkeypatch)
    grid = fit['p'][0] + np.linspace(-1.5, 1.5, 9)

    def with_failure(p, *args, **kwargs):
        if p[0] == grid[-1]:
            raise FloatingPointError('oracle domain failure')
        return original(p, *args, **kwargs)

    monkeypatch.setattr(gs, 'sample_residual', with_failure)
    result = profile_parameter(fit, d, None, 'ra', grid)
    assert not result['success'][-1]
    assert np.isnan(result['delta_objective'][-1])
    assert 'oracle domain failure' in result['message'][-1]
    assert len(result['attempts'][-1]) >= 2
    assert all(value is None for value in result['confidence_intervals'].values())
    assert result['interval_status']['delta_1'] == 'failed_grid_nodes'


def test_insufficient_grid_does_not_invent_confidence_bounds(monkeypatch):
    fit, d, _ = oracle(monkeypatch)
    grid = fit['p'][0] + np.linspace(-.1, .1, 5)
    result = profile_parameter(fit, d, None, 'ra', grid)
    assert all(value is None for value in result['confidence_intervals'].values())
    assert result['interval_status']['delta_1'] == 'threshold_not_bracketed'


def test_disconnected_alias_regions_do_not_receive_one_interval(monkeypatch):
    fit, d, _ = oracle(monkeypatch)
    fit['p'][0], fit['p'][1], fit['prior'] = 1., 0., {}
    monkeypatch.setattr(gs, 'sample_residual', lambda p, *args, **kwargs: np.array([3 * (p[0] ** 2 - 1), p[1]]))
    result = profile_parameter(fit, d, None, 'ra', np.linspace(-2, 2, 41))
    assert result['confidence_intervals']['delta_1'] is None
    assert result['interval_status']['delta_1'] == 'disconnected_profile_regions'


def test_known_period_alias_suppresses_mode_confidence_claim(monkeypatch):
    fit, d, _ = oracle(monkeypatch)
    fit['flags'] = ['period_alias']
    result = profile_parameter(fit, d, None, 'ra', fit['p'][0] + np.linspace(-2, 2, 17))
    assert result['known_alias_ambiguity']
    assert result['interval_status']['delta_1'] == 'alias_ambiguity'


def test_outside_physical_grid_bounds_remains_an_explicit_failed_node(monkeypatch):
    fit, d, _ = oracle(monkeypatch)
    fit['free_indices'] = np.array([0, 7])
    result = profile_parameter(fit, d, None, 'ecc', [-.1, .0, .3, 1.])
    assert result['success'].tolist() == [False, True, True, False]
    assert result['attempts'][0][0]['status'] == 'outside_parameter_bounds'


def test_inactive_or_derived_profile_coordinate_is_rejected(monkeypatch):
    fit, d, _ = oracle(monkeypatch)
    for name in ('a0_mas', 'P'):
        with pytest.raises(ValueError):
            profile_parameter(fit, d, None, name, [100, 200, 300])


def test_unsampled_known_minimum_prevents_interpolated_precision_claim(monkeypatch):
    fit, d, _ = oracle(monkeypatch)
    # Both crossings lie within this broad grid, but it skips the known minimum.
    result = profile_parameter(fit, d, None, 'ra', fit['p'][0] + np.array([-2., -.5, .5, 2.]))
    assert not result['minimum_sampled']
    assert result['interval_status']['delta_1'] == 'minimum_not_sampled'
    assert result['confidence_intervals']['delta_1'] is None

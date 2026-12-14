import copy
import numpy as np
import pytest
from gaiamock3plus.sample_fit import window_inference as wi


def data():
    return dict(counts=np.ones((2, 1, 18)), window='1d')


def fit():
    p = np.zeros(42)
    p[5] = 400.
    return dict(success=True, p=p, flags=[], scientific_status='within_declared_model')


def test_unpreferred_orbit_never_exposes_a_precise_period(monkeypatch):
    monkeypatch.setattr(wi.pi, 'infer_period', lambda *a, **kw: pytest.fail('unnecessary profile'))
    result = wi.assess_window_fit(fit(), {'delta_bic': 4.}, data(), None, {})
    assert result['reporting']['period_days'] is None
    assert result['reporting']['sigma_days'] is None
    assert not result['reporting']['reliable']


@pytest.mark.parametrize('marker', [{'calibration_uncertainty_complete': False},
                                  {'calibration_uncertainty_complete': np.bool_(False)},
                                  {'lsf_transfer_id': 'origin-fit'}, {'n_neighbors': 2},
                                  {'variable_neighbor': True}, {'finite_chromatic_inner_binary': True}])
def test_known_unsupported_scene_or_missing_covariance_stays_explicit(marker):
    d = dict(data(), **marker)
    result = wi.fit_window_orbit(d, None, {}, prior={'dra': (1., 1.)})
    assert result['fit'] is None
    assert not result['period']['reporting']['reliable']


def test_excess_residuals_withhold_a_period_even_with_large_score(monkeypatch):
    monkeypatch.setattr(wi.pi, 'infer_period', lambda *a, **kw: pytest.fail('bad image model'))
    f = fit()
    f['flags'] = ['excess_sample_residuals']
    result = wi.assess_window_fit(f, {'delta_bic': 1000.}, data(), None, {})
    assert result['status'] == 'image_model_requires_review'


@pytest.mark.parametrize('flag', ['shared_transit_covariance_unmodelled', 'neighbor_discovery_requires_calibration'])
def test_known_unvalidated_measurement_terms_are_not_hidden(flag):
    f = fit()
    f['flags'] = [flag]
    result = wi.assess_window_fit(f, {'delta_bic': 1000.}, data(), None, {})
    assert result['status'] == 'measurement_model_requires_validation'


def test_open_profile_remains_open_and_native_parameters_survive(monkeypatch):
    f = fit()
    before = copy.deepcopy(f)
    inference = dict(status='open_period_support', reporting=dict(reliable=False,
        period_days=None, sigma_days=None, supported_ranges={'3.84': [{'upper_open': True}]}))
    monkeypatch.setattr(wi.pi, 'infer_period', lambda *a, **kw: inference)
    result = wi.assess_window_fit(f, {'delta_bic': 80.}, data(), None, {})
    assert result is inference
    np.testing.assert_array_equal(before['p'], f['p'])
    assert result['reporting']['supported_ranges']['3.84'][0]['upper_open']

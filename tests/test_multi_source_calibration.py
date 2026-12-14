"""Bounded ensemble accounting and independent calibration provenance checks."""
import copy

import numpy as np
import pytest

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as empirical
from gaiamock3plus.sample_fit import multi_source as multi
from gaiamock3plus.sample_fit import multi_source_calibration as calibrated


@pytest.fixture
def inputs():
    grid = np.array([1.48])
    mean = np.zeros(14)
    scales = np.r_[np.full(12, .003), .02, .02]
    covariance = scales[:, None] * (.8*np.eye(14) + .2) * scales[None, :]
    model = empirical._table_from_parameters(grid, mean[:12].reshape(2, 1, 6), mean[12:])
    model['calibration_id'] = 'independent-training-hash'
    calibration = dict(parameters=mean, covariance=covariance, nu_grid=grid, model=model,
        metadata=dict(success=True, data_rank=24, data_parameters=24,
            source_labels=['isolated-a', 'isolated-b'], data_sha256=model['calibration_id']))
    n = 12
    x = np.broadcast_to((np.arange(18)-8.5)*gs.PIX, (n, 1, 18)).copy()
    data = dict(t=np.linspace(-1, 1, n), psi=np.linspace(0, 6, n),
        plx_factor=np.linspace(-1, 1, n), x=x, counts=np.ones_like(x), sigma=np.ones_like(x),
        fov=1+np.arange(n)%2, lsf_model=model)
    catalog = dict(source_ids=['star0', 'star1'], nu=np.full(2, 1.48),
        mean=np.array([[90., -70., 0., 0., 0., -.3]]), covariance=np.eye(6))
    provenance = dict(identity_namespace='simulation independent source identities',
        calibration_source_ids={'isolated-a': 'training-a', 'isolated-b': 'training-b'},
        scene_source_ids={'star0': 'scene-a', 'star1': 'scene-b'},
        independence_statement='Distinct stars and independent noise streams; simulation only.')
    offsets = np.stack((np.linspace(-.3, .3, 14), np.linspace(.2, -.1, 14)))
    return data, catalog, calibration, offsets, provenance


def result(choice='star1', period=400., status='provisional_host_preference'):
    hosts = []
    for label in ('star0', 'star1'):
        p = np.zeros(18)
        p[5] = period + (10. if label == 'star0' else 0.)
        hosts.append(dict(host=label, fit=dict(success=True, p=p, objective=10.)))
    return dict(status=status, chosen_host=choice, hosts=hosts,
                null=dict(success=True, objective=500.), failed_attempts=[])


def run(inputs, **kwargs):
    data, catalog, calibration, offsets, provenance = inputs
    return calibrated.search_calibration_ensemble(data, None, catalog, calibration,
        offsets, provenance=provenance, **kwargs)


def test_complete_correlated_probes_share_one_lsf_and_identical_target(monkeypatch, inputs):
    data, catalog, calibration, offsets, provenance = inputs
    original_counts = data['counts'].copy()
    original_curve = data['lsf_model']['nominal_fov'].copy()
    calls = []

    def search(updated, c_funcs, supplied_catalog, **kwargs):
        assert updated['counts'] is data['counts']
        assert updated['sigma'] is data['sigma']
        assert updated['x'] is data['x']
        assert supplied_catalog is catalog
        assert kwargs == {'max_nfev': 9, 'retry_max_nfev': 17}
        calls.append(updated['lsf_model'])
        return result(period=399.+len(calls))

    monkeypatch.setattr(multi, 'search_hosts', search)
    output = run(inputs, search_kwargs=dict(max_nfev=9, retry_max_nfev=17))
    assert output['chosen_host'] == 'star1'
    assert output['n_requested'] == output['n_numerically_complete'] == 3
    assert output['host_period_sensitivity']['star1'] == dict(
        n_available=3, n_requested=3, minimum_days=400., maximum_days=402.)
    assert not output['calibrated_host_probability']
    assert not output['period_confidence_interval']
    factor = np.linalg.cholesky(calibration['covariance'])
    for member, model in zip(output['members'], calls):
        expected = calibration['parameters']+factor@member['whitened_offset']
        np.testing.assert_allclose(member['calibration_parameters'], expected, atol=0)
        expected_model = empirical._table_from_parameters(calibration['nu_grid'],
            expected[:12].reshape(2, 1, 6), expected[12:])
        np.testing.assert_array_equal(model['nominal_fov'], expected_model['nominal_fov'])
    assert not np.array_equal(calls[0]['nominal_fov'], calls[1]['nominal_fov'])
    np.testing.assert_array_equal(data['counts'], original_counts)
    np.testing.assert_array_equal(data['lsf_model']['nominal_fov'], original_curve)
    provenance['independence_statement'] = 'changed after call'
    assert output['provenance']['independence_statement'] != provenance['independence_statement']


@pytest.mark.parametrize('failure, expected', [
    ('host_flip', 'calibration_sensitive_host_choice'),
    ('null', 'host_withheld_by_calibration_member'),
    ('numerical', 'incomplete_calibration_sensitivity'),
    ('exception', 'incomplete_calibration_sensitivity'),
    ('missing_host', 'incomplete_calibration_sensitivity'),
    ('null_failed', 'incomplete_calibration_sensitivity'),
    ('malformed_period', 'incomplete_calibration_sensitivity'),
])
def test_no_selection_from_disagreement_or_discarded_member(monkeypatch, inputs, failure, expected):
    calls = []

    def search(*args, **kwargs):
        calls.append(True)
        candidate = result()
        if len(calls) != 2:
            return candidate
        if failure == 'host_flip':
            candidate['chosen_host'] = 'star0'
        elif failure == 'null':
            candidate.update(chosen_host=None, status='orbit_not_preferred_by_diagnostic_score')
        elif failure == 'numerical':
            candidate['failed_attempts'] = [{'status': 'optimizer_limit'}]
        elif failure == 'exception':
            raise RuntimeError('bounded numerical failure')
        elif failure == 'missing_host':
            candidate['hosts'].pop()
        elif failure == 'null_failed':
            candidate.update(null=None, chosen_host=None, status='null_failed')
        elif failure == 'malformed_period':
            candidate['hosts'][0]['fit']['p'][5] = np.nan
        return candidate

    monkeypatch.setattr(multi, 'search_hosts', search)
    output = run(inputs)
    assert output['chosen_host'] is None
    assert output['status'] == expected
    assert len(calls) == len(output['members']) == 3
    if failure == 'exception':
        assert output['members'][1]['error'] == 'RuntimeError: bounded numerical failure'
        assert output['host_period_sensitivity']['star1']['n_available'] == 2


@pytest.mark.parametrize('bad', [
    'overlap', 'incomplete_training_ids', 'incomplete_target_ids', 'missing_declaration',
    'namespace', 'rank', 'bound', 'failed_calibration', 'identity', 'mean_mismatch',
    'covariance', 'incomplete_covariance', 'transfer', 'unsupported_color',
    'zero_probe', 'duplicate_probe', 'empty_probes', 'short_probe', 'nan_probe',
])
def test_invalid_calibration_or_provenance_rejected_before_search(monkeypatch, inputs, bad):
    data, catalog, calibration, offsets, provenance = copy.deepcopy(inputs)
    if bad == 'overlap':
        provenance['calibration_source_ids']['isolated-a'] = 'scene-b'
    elif bad == 'incomplete_training_ids':
        provenance['calibration_source_ids'].pop('isolated-a')
    elif bad == 'incomplete_target_ids':
        provenance['scene_source_ids'].pop('star0')
    elif bad == 'missing_declaration':
        provenance.pop('independence_statement')
    elif bad == 'namespace':
        provenance['identity_namespace'] = ''
    elif bad == 'rank':
        calibration['metadata']['data_rank'] -= 1
    elif bad == 'bound':
        calibration['metadata']['active_bounds'] = [0]
    elif bad == 'failed_calibration':
        calibration['metadata']['success'] = False
    elif bad == 'identity':
        data['lsf_model']['calibration_id'] = 'other'
    elif bad == 'mean_mismatch':
        calibration['parameters'][0] = .1
    elif bad == 'covariance':
        calibration['covariance'][0, 0] = -1.
    elif bad == 'incomplete_covariance':
        data['calibration_uncertainty_complete'] = False
    elif bad == 'transfer':
        calibration['metadata']['lsf_transfer_id'] = 'unknown-origin-covariance'
    elif bad == 'unsupported_color':
        catalog['nu'][1] = 1.9
    elif bad == 'zero_probe':
        offsets[0] = 0.
    elif bad == 'duplicate_probe':
        offsets[0] = offsets[1]
    elif bad == 'empty_probes':
        offsets = offsets[:0]
    elif bad == 'short_probe':
        offsets = offsets[:, :-1]
    elif bad == 'nan_probe':
        offsets[0, 0] = np.nan
    monkeypatch.setattr(multi, 'search_hosts', lambda *a, **k: pytest.fail('must reject before fitting'))
    with pytest.raises((ValueError, np.linalg.LinAlgError)):
        run((data, catalog, calibration, offsets, provenance))


def test_no_random_draws_or_probe_selection_from_target(monkeypatch, inputs):
    monkeypatch.setattr(multi, 'search_hosts', lambda *a, **k: result())
    state = np.random.get_state()
    first, second = run(inputs), run(inputs)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    for a, b in zip(first['members'], second['members']):
        np.testing.assert_array_equal(a['calibration_parameters'], b['calibration_parameters'])


@pytest.mark.parametrize('resolved', [True, False])
def test_retry_history_preserved_and_only_unresolved_failure_blocks(monkeypatch, inputs, resolved):
    candidate = result()
    failure = dict(stage='local_orbit', status='optimizer_limit')
    candidate['failed_attempts'] = [failure]
    candidate['unresolved_failures'] = [] if resolved else [failure]
    monkeypatch.setattr(multi, 'search_hosts', lambda *a, **k: copy.deepcopy(candidate))
    output = run(inputs)
    assert output['chosen_host'] == ('star1' if resolved else None)
    assert output['n_numerically_complete'] == (3 if resolved else 0)
    assert all(member['result']['failed_attempts'] == [failure] for member in output['members'])

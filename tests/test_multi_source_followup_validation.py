"""Scientific bookkeeping and independent-input checks; no numerical searches."""
import copy

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import multi_source as ms
from gaiamock3plus.sample_fit import multi_source_followup_validation as fv


@pytest.fixture(scope='module')
def cf():
    return gm.read_in_C_functions()


def test_balanced_design_and_all_denominators_preserved():
    cases = fv.design()
    signals = [case for case in cases if case['kind'] == 'matched']
    assert len(cases) == len({case['identity'] for case in cases}) == 12
    assert len({case['seed'] for case in cases}) == 12
    assert len(signals) == 9
    for host in range(3):
        subset = [case for case in signals if case['host'] == host]
        assert {case['separation_mas'] for case in subset} == {45., 110., 185.}
        assert {case['flux_regime'] for case in subset} == {0, 1, 2}
    empty = fv.summarize([])
    assert empty['groups']['matched']['planned_denominator'] == 9
    assert empty['groups']['matched']['outcomes']['pending'] == 9
    rows = [dict(case=signals[0], status='resource_stopped'),
            dict(case=signals[1], status='exception')]
    partial = fv.summarize(rows)['groups']['matched']
    assert partial['outcomes']['pending'] == 7
    assert partial['outcomes']['resource_stopped'] == 1
    assert partial['outcomes']['exception'] == 1
    assert sum(partial['outcomes'].values()) == 9


def test_generator_does_not_call_fitted_prediction_and_is_reproducible(cf, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError('truth generation called fitted model')
    monkeypatch.setattr(ms, 'scene_prediction', forbidden)
    case = fv.design()[0]
    a = fv.generate(case, cf)
    b = fv.generate(case, cf)
    for key in fv.DATA_KEYS:
        np.testing.assert_array_equal(a[0][key], b[0][key])
    np.testing.assert_array_equal(a[1]['mean'], b[1]['mean'])
    assert a[0]['counts'].shape == (32, 4, 18)
    assert not np.array_equal(a[0]['counts'][:, 0], a[0]['counts'][:, 1])
    np.testing.assert_allclose(a[3]['true_mean'], a[3]['true_components'].sum(axis=0)+20.)
    assert np.min(a[3]['true_mean']) > 0


def test_catalog_full_covariance_and_symmetric_control(cf):
    data, cat, truth, extra = fv.generate(fv.design()[0], cf)
    diagonal = np.diag([3., 3., .3, .3, .4, .08])**2
    np.testing.assert_array_equal(cat['covariance'][:6, :6], 2*diagonal)
    np.testing.assert_array_equal(cat['covariance'][:6, 6:], diagonal)
    assert not np.array_equal(cat['mean'], truth['relative_parameters'])
    symmetric = next(case for case in fv.design() if case['kind'] == 'symmetric')
    data, cat, truth, extra = fv.generate(symmetric, cf)
    np.testing.assert_array_equal(cat['mean'], np.zeros((1, 6)))
    np.testing.assert_array_equal(cat['nu'], [1.48, 1.48])
    # Swapping only the true orbital identity preserves the noiseless sum.
    swapped = dict(symmetric, host=0)
    other = fv.generate(swapped, cf)
    np.testing.assert_array_equal(extra['true_mean'], other[3]['true_mean'])
    np.testing.assert_array_equal(data['counts'], other[0]['counts'])


def test_lsf_challenge_and_null_remain_distinct(cf):
    wrong = next(case for case in fv.design() if case['kind'] == 'lsf_mismatch')
    distorted = fv.generate(wrong, cf)
    matched = fv.generate(dict(wrong, kind='matched'), cf)
    assert not np.array_equal(distorted[3]['true_mean'], matched[3]['true_mean'])
    np.testing.assert_array_equal(distorted[0]['x'], matched[0]['x'])
    np.testing.assert_array_equal(distorted[1]['mean'], matched[1]['mean'])
    null = fv.generate(next(case for case in fv.design() if case['kind'] == 'null'), cf)
    assert null[2]['period_days'] is None
    assert null[2]['a0_mas'] == 0
    assert np.all(null[3]['true_sky_x'] == 0)


def test_saved_input_integrity_detects_modified_photons(tmp_path):
    row = fv.prepare(fv.design()[0], tmp_path)
    data, catalog = fv.load_inputs(fv.jsonable(row))
    assert data['counts'].shape == (32, 4, 18)
    with pytest.raises(ValueError, match='overwrite'):
        fv.prepare(fv.design()[0], tmp_path)
    corrupted = copy.deepcopy(row)
    corrupted['input_hashes']['counts'] = 'wrong'
    with pytest.raises(ValueError, match='arrays changed'):
        fv.load_inputs(corrupted)


def test_continued_failure_history_does_not_override_search_status():
    case = fv.design()[0]
    row = dict(case=case, status='completed', search=dict(chosen_host='star0',
        status='provisional_host_preference', hosts=[], ranking=[],
        failed_attempts=[dict(resolution='resolved_by_continuation')], unresolved_failures=[]))
    assessment = fv.outcome(row)
    assert assessment['host_outcome'] == 'correct'
    assert assessment['true_host_fit'] is None
    summary = fv.summarize([row])['groups']['matched']
    assert summary['outcomes']['correct'] == 1
    assert summary['true_host_fits_available'] == 0
    assert summary['planned_denominator'] == 9

"""Bounded scientific invariance and failure-accounting tests of the prototype."""
import copy

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import multi_source as ms

CF = gm.read_in_C_functions()


def scene(n=3, identical=False, samples=18):
    rng = np.random.default_rng(340)
    t = np.linspace(-1.6, 1.7, 16)
    psi = rng.uniform(0, 2*np.pi, len(t))
    pf = np.sin(2*np.pi*t)*np.cos(psi)+.3*np.cos(2*np.pi*t)*np.sin(psi)
    mean = np.array([[70.+30*j, -40.+20*j, .3*j, -.2*j, -.4*j, -.3-.1*j]
                     for j in range(n-1)])
    if identical:
        mean[:] = 0.
    cat = dict(source_ids=[f'star{i}' for i in range(n)],
        nu=np.full(n, 1.48) if identical else np.linspace(1.36, 1.60, n),
        mean=mean, covariance=np.diag(np.tile([3., 3., .2, .2, .1, .03], n-1)**2))
    p = np.r_[[.3, -.4, 5., 1.2, -.8, 400., .4, .3, .7, 1., -.6, .5], mean.ravel()]
    center = (p[0]+p[3]*t)*np.sin(psi)+(p[1]+p[4]*t)*np.cos(psi)+p[2]*pf
    x = center[:, None, None]+(np.arange(samples)-(samples-1)/2)*gs.PIX
    d = dict(t=t, psi=psi, plx_factor=pf, x=x, counts=np.zeros_like(x),
        sigma=np.full_like(x, 3.), fov=1+np.arange(len(t))%2,
        lsf_model=gs.lsf_model('gaia_edr3'), n_samples=samples)
    profile = ms.scene_prediction(p, d, CF, cat, None)['profile']
    d['counts'] = 20000.*profile+7.
    return d, cat, p


def test_two_source_matches_existing_native_counts_and_photometry():
    d, cat, p = scene(2)
    native = np.zeros(len(gs.NAMES))
    native[:12] = p[:12]
    native[12:16] = p[12:16]
    native[16] = p[17]
    native[17:19] = np.log10(23000.), 8.
    native[gs.NAMES.index('dplx')] = p[16]
    configured = dict(d, nu=cat['nu'])
    ours = ms.scene_prediction(p, d, CF, cat, 0)
    np.testing.assert_allclose(23000.*ours['profile']+8., gs.model_counts(native, configured, CF), rtol=1e-13, atol=1e-10)
    ours_photo = ms.profile_photometry(p, d, CF, cat, 0)
    native_photo = gs._profile_window_photometry(native, configured, CF)
    for key in ('model', 'counts', 'background', 'conditional_covariance', 'rank'):
        np.testing.assert_allclose(ours_photo[key], native_photo[key], rtol=1e-11, atol=1e-9)


def test_source_permutation_preserves_images_and_host_identity():
    d, cat, p = scene(3)
    before = ms.scene_prediction(p, d, CF, cat, 'star1')
    swapped = copy.deepcopy(cat)
    swapped['source_ids'] = ['star0', 'star2', 'star1']
    swapped['nu'] = cat['nu'][[0, 2, 1]]
    swapped['mean'] = cat['mean'][[1, 0]]
    indices = np.r_[6:12, 0:6]
    swapped['covariance'] = cat['covariance'][np.ix_(indices, indices)]
    packed = np.r_[p[:12], p[18:24], p[12:18]]
    after = ms.scene_prediction(packed, d, CF, swapped, 'star1')
    np.testing.assert_allclose(before['profile'], after['profile'], atol=1e-15)
    np.testing.assert_allclose(before['positions'], after['positions'][[0, 2, 1]])


def test_reference_source_change_preserves_absolute_positions_and_counts():
    d, cat, p = scene(3)
    old = ms.scene_prediction(p, d, CF, cat, 'star2')
    # Re-reference every affine astrometric coordinate and every flux ratio to
    # old star1. The orbital host and its own photocenter orbit stay physical.
    order = [1, 0, 2]
    relative = np.vstack((np.zeros(6), p[12:].reshape(-1, 6)))
    pivot = relative[1]
    changed = (relative-relative[1])[order[1:]]
    new_p = p.copy()
    new_p[:5] += pivot[[0, 1, 4, 2, 3]]
    new_p[12:] = changed.ravel()
    new_cat = dict(source_ids=[cat['source_ids'][j] for j in order],
        nu=cat['nu'][order], mean=changed, covariance=np.eye(12))
    new = ms.scene_prediction(new_p, d, CF, new_cat, 'star2')
    np.testing.assert_allclose(new['positions'], old['positions'][order], atol=1e-13)
    np.testing.assert_allclose(old['profile'], old['relative_flux'][1]*new['profile'], atol=1e-15)


def test_full_covariance_catalog_enters_exactly_once():
    d, cat, p = scene(3)
    rng = np.random.default_rng(5)
    matrix = rng.normal(size=(12, 12))
    cat['covariance'] = matrix@matrix.T+np.eye(12)
    cat['mean'] += rng.normal(size=(2, 6))
    residual = ms.scene_residual(p, d, CF, cat, None)
    delta = p[12:]-cat['mean'].ravel()
    expected = delta@np.linalg.solve(cat['covariance'], delta)
    assert residual.size == d['counts'].size+12
    assert np.dot(residual[-12:], residual[-12:]) == pytest.approx(expected, rel=1e-12)
    assert np.dot(residual[:-12], residual[:-12]) < 1e-20


def test_photometry_rank_and_nonpositive_counts_are_explicit():
    d, _, _ = scene(2)
    result = ms._linear_photometry(np.zeros_like(d['counts']), d)
    assert np.all(result['rank'] == 1)
    assert np.all(result['counts'] == 0.)
    assert np.all(np.isfinite(result['model']))


def test_identical_sources_have_exact_competing_host_image_symmetry():
    d, cat, p = scene(2, identical=True)
    a = ms.scene_prediction(p, d, CF, cat, 'star0')
    b = ms.scene_prediction(p, d, CF, cat, 'star1')
    np.testing.assert_allclose(a['profile'], b['profile'], rtol=0., atol=0.)
    # Identical minima must retain ambiguity even with decisive orbital support.
    null = dict(objective=500., n_free=40)
    fit = dict(success=True, objective=10., chi2=10., chi2_prior=0., n_free=47,
               n=1000, flags=[])
    selection = ms._select(null, [dict(host=i, fit=dict(fit)) for i in cat['source_ids']], [], 2)
    assert selection['chosen_host'] is None
    assert selection['status'] == 'host_ambiguous'
    assert selection['gap'] == 0.


def test_derivative_errors_project_out_window_flux_and_background():
    d, cat, p = scene(2)
    photo = ms.profile_photometry(p, d, CF, cat, None)
    null = dict(p=p)
    first = ms.host_shift_diagnostic(null, d, CF, cat, 1)
    # Pure nuisance changes cannot produce a first-order inferred host shift.
    d['counts'] += 41.*photo['profile']+2.
    second = ms.host_shift_diagnostic(null, d, CF, cat, 1)
    assert np.all(first['valid'])
    assert np.all(np.isfinite(first['error']))
    np.testing.assert_allclose(first['shift'], 0., atol=1e-10)
    np.testing.assert_allclose(second['shift'], 0., atol=1e-10)


def test_null_fit_counts_all_profiled_nuisance_parameters_and_preserves_input():
    d, cat, p = scene(2, samples=12)
    before = copy.deepcopy(d)
    fit = ms.fit_scene(d, CF, cat, None, start=p, max_nfev=5)
    assert fit['success']
    assert fit['chi2'] < 1e-15
    assert fit['chi2_prior'] < 1e-15
    assert fit['n_profiled'] == 2*np.prod(d['counts'].shape[:2])
    assert fit['n_free'] == 5+6+fit['n_profiled']
    assert np.all(fit['p'][8:12] == 0.)
    np.testing.assert_array_equal(d['counts'], before['counts'])
    assert fit['uncertainty_status'] == 'conditional_local_gaussian'


@pytest.mark.parametrize('bad', ['duplicate', 'singular', 'shape', 'two_d'])
def test_reject_invalid_catalog_or_response(bad):
    d, cat, p = scene(2)
    if bad == 'duplicate':
        cat['source_ids'] = ['a', 'a']
    elif bad == 'singular':
        cat['covariance'][:] = 0.
    elif bad == 'shape':
        cat['mean'] = np.zeros((1, 5))
    else:
        d['window'] = '2d'
    with pytest.raises(ValueError):
        ms.scene_prediction(p, d, CF, cat, None)


def test_search_preserves_failed_hosts_and_never_selects_incomplete_search(monkeypatch):
    d, cat, p = scene(3)
    budgets = []
    def fake_fit(data, cf, catalog, host=None, **options):
        budgets.append((host, options['max_nfev']))
        return dict(p=p, success=True, objective=500. if host is None else 10.+float(host),
                    chi2=500. if host is None else 10., chi2_prior=0., n_free=40 if host is None else 47,
                    n=1000, flags=[], message='completed')
    def fake_candidates(*args):
        return [(300., .2, .1)]
    def fake_linear(*args):
        return 1., np.array([0., 0., 0., 0., 5., 1., .2, .3, .4])
    original = ms.host_shift_diagnostic
    def fail_second(null, data, cf, catalog, host):
        if host == 1:
            raise ValueError('deliberate candidate diagnostic failure')
        return original(null, data, cf, catalog, host)
    monkeypatch.setattr(ms, 'fit_scene', fake_fit)
    monkeypatch.setattr(ms.gs, '_period_candidates', fake_candidates)
    monkeypatch.setattr(ms.gm, 'get_astrometric_chi2', fake_linear)
    monkeypatch.setattr(ms, 'host_shift_diagnostic', fail_second)
    result = ms.search_hosts(d, CF, cat, n_candidates=0, max_nfev=17, seed=919)
    assert result['chosen_host'] is None
    assert result['status'] == 'incomplete_host_period_search'
    assert result['failed_attempts'][0]['host'] == 'star1'
    assert result['failed_attempts'][0]['stage'] == 'period_candidates'
    assert len(result['hosts']) == 3
    assert [b for _, b in budgets] == [17, 17, 17]
    assert result['seed'] == 919
    assert result['hosts'][1]['fit'] is None


def epoch_catalog(cat, epoch=.6):
    result = copy.deepcopy(cat)
    result.update(position_epoch_years=epoch, position_parallax_factors=np.array([.7, -.2]),
                  position_passband='G')
    return result


@pytest.mark.parametrize('host', [0, 1, 2])
def test_epoch_positions_apply_host_orbit_to_correct_relative_rows(host):
    _, cat, p = scene(3)
    cat = epoch_catalog(cat)
    p[7] = 0.
    # A circular orbit gives an independent analytic epoch prediction.
    phase = 2*np.pi*cat['position_epoch_years']*365.25/p[5]-p[6]
    orbit = np.array([p[9]*np.cos(phase)+p[11]*np.sin(phase),
                      p[8]*np.cos(phase)+p[10]*np.sin(phase)])
    expected = p[12:].reshape(2, 6).copy()
    expected[:, :2] += expected[:, 2:4]*.6 + expected[:, 4, None]*np.array([.7, -.2])
    if host == 0:
        expected[:, :2] -= orbit
    else:
        expected[host-1, :2] += orbit
    observed_before = cat['mean'].copy()
    cov_before = cat['covariance'].copy()
    residual = ms.catalog_residual(p, cat, host=host, c_funcs=CF)
    actual = np.linalg.cholesky(cat['covariance'])@residual
    np.testing.assert_allclose(actual, (expected-cat['mean']).ravel(), atol=1e-13)
    np.testing.assert_array_equal(cat['mean'], observed_before)
    np.testing.assert_array_equal(cat['covariance'], cov_before)
    # All four non-position columns keep their baseline interpretation.
    np.testing.assert_allclose(actual.reshape(2, 6)[:, 2:], 0., atol=1e-14)


def test_epoch_zero_retains_nonzero_orbital_position():
    _, cat, p = scene(3)
    cat = epoch_catalog(cat, epoch=0.)
    p[7] = 0.
    orbital = ms.catalog_residual(p, cat, host=0, c_funcs=CF)
    static = ms.catalog_residual(p, cat, host=None)
    difference = (np.linalg.cholesky(cat['covariance'])@(orbital-static)).reshape(2, 6)
    expected = -np.array([p[9]*np.cos(p[6])-p[11]*np.sin(p[6]),
                          p[8]*np.cos(p[6])-p[10]*np.sin(p[6])])
    assert np.linalg.norm(expected) > .1
    np.testing.assert_allclose(difference[:, :2], np.tile(expected, (2, 1)), atol=1e-13)


def test_default_catalog_residual_is_exactly_backward_compatible():
    _, cat, p = scene(3)
    cat['mean'] += .1
    expected = ms.solve_triangular(np.linalg.cholesky(cat['covariance']),
                                  p[12:]-cat['mean'].ravel(), lower=True)
    for host in (None, 0, 'star2'):
        np.testing.assert_array_equal(ms.catalog_residual(p, cat, host=host, c_funcs=CF), expected)


@pytest.mark.parametrize('metadata', [
    dict(position_epoch_years=.5),
    dict(position_parallax_factors=[.2, .3]),
    dict(position_passband='G'),
    dict(position_epoch_years=.5, position_parallax_factors=[.2, .3]),
    dict(position_epoch_years=.5, position_parallax_factors=[.2, .3], position_passband='K'),
    dict(position_epoch_years=[.5], position_parallax_factors=[.2, .3], position_passband='G'),
    dict(position_epoch_years=np.nan, position_parallax_factors=[.2, .3], position_passband='G'),
    dict(position_epoch_years=.5, position_parallax_factors=[.2], position_passband='G'),
    dict(position_epoch_years=.5, position_parallax_factors=[np.inf, .3], position_passband='G'),
])
def test_reject_partial_malformed_or_non_G_epoch_metadata(metadata):
    _, cat, p = scene(2)
    cat.update(metadata)
    with pytest.raises(ValueError):
        ms.catalog_residual(p, cat, host=0, c_funcs=CF)


def test_epoch_catalog_full_covariance_objective_is_permutation_invariant():
    _, cat, p = scene(3)
    cat = epoch_catalog(cat)
    rng = np.random.default_rng(19)
    a = rng.normal(size=(12, 12))
    cat['covariance'] = a@a.T+np.eye(12)
    cat['mean'] += rng.normal(size=(2, 6))
    before = ms.catalog_residual(p, cat, host='star1', c_funcs=CF)
    swapped = copy.deepcopy(cat)
    swapped['source_ids'] = ['star0', 'star2', 'star1']
    swapped['nu'] = cat['nu'][[0, 2, 1]]
    swapped['mean'] = cat['mean'][[1, 0]]
    indices = np.r_[6:12, 0:6]
    swapped['covariance'] = cat['covariance'][np.ix_(indices, indices)]
    packed = np.r_[p[:12], p[18:24], p[12:18]]
    after = ms.catalog_residual(packed, swapped, host='star1', c_funcs=CF)
    assert before@before == pytest.approx(after@after, rel=1e-12)


@pytest.mark.parametrize('bad_candidates', [[], [None], [('malformed', .1, .3)]])
def test_empty_or_malformed_candidates_are_retained_and_later_hosts_continue(monkeypatch, bad_candidates):
    d, cat, p = scene(3)
    budgets = []
    def fake_fit(data, cf, catalog, host=None, **options):
        budgets.append(host)
        return dict(p=p, success=True, objective=500. if host is None else 10.+float(host),
            chi2=500. if host is None else 10., chi2_prior=0.,
            n_free=40 if host is None else 47, n=1000, flags=[], message='completed')
    call_count = [0]
    def candidates(*args):
        call_count[0] += 1
        return bad_candidates if call_count[0] == 1 else [(300., .2, .1)]
    monkeypatch.setattr(ms, 'fit_scene', fake_fit)
    monkeypatch.setattr(ms.gs, '_period_candidates', candidates)
    monkeypatch.setattr(ms.gm, 'get_astrometric_chi2',
        lambda *args: (1., np.array([0., 0., 0., 0., 5., 1., .2, .3, .4])))
    result = ms.search_hosts(d, CF, cat, n_candidates=0, max_nfev=17)
    assert result['chosen_host'] is None
    assert result['status'] == 'incomplete_host_period_search'
    assert len(result['failed_attempts']) == 1
    assert result['failed_attempts'][0]['host'] == 'star0'
    assert result['hosts'][0]['fit'] is None
    assert result['hosts'][1]['fit']['success']
    assert result['hosts'][2]['fit']['success']
    assert budgets == [None, 1, 2]


def test_epoch_position_residual_is_used_in_joint_scene_objective():
    d, cat, p = scene(3)
    cat = epoch_catalog(cat)
    r = ms.scene_residual(p, d, CF, cat, host=0)
    expected = ms.catalog_residual(p, cat, host=0, c_funcs=CF)
    np.testing.assert_array_equal(r[-12:], expected)
    assert np.linalg.norm(expected) > 0.


def continuation_search(monkeypatch, failed_host=1, retry_outcome='success',
                        terminal='finite', retry_max_nfev=23, flags=(), ambiguous=False):
    """Controlled numerical stops isolate restart and scientific gate behavior."""
    d, cat, p = scene(2)
    calls = []
    counts = {}
    def fake_fit(data, cf, catalog, host=None, **options):
        counts[host] = counts.get(host, 0)+1
        calls.append((host, copy.deepcopy(options)))
        fail_first = host == failed_host and counts[host] == 1
        retry = host == failed_host and counts[host] == 2
        if retry and retry_outcome == 'exception':
            raise RuntimeError('continuation failed explicitly')
        packed = p.copy()
        packed[0] += .75
        objective = 500. if host is None else (10. if host == 0 or ambiguous else 100.)
        if fail_first and terminal == 'nonfinite':
            packed[0] = np.nan
        if fail_first and terminal == 'outside_bounds':
            packed[5] = 1.
        if fail_first and terminal == 'wrong_shape':
            packed = packed[:-1]
        success = not fail_first and not (retry and retry_outcome == 'limit')
        if retry and retry_outcome == 'worse':
            objective += 1.
        return dict(p=packed, success=success, objective=objective,
            chi2=objective, chi2_prior=0., n_free=40 if host is None else 47,
            n=1000, flags=list(flags), message='completed' if success else 'evaluation limit',
            optimizer_status=1 if success else (-1 if terminal == 'other_failure' else 0),
            nfev=options['max_nfev'])
    monkeypatch.setattr(ms, 'fit_scene', fake_fit)
    monkeypatch.setattr(ms.gs, '_period_candidates', lambda *a: [(300., .2, .1)])
    monkeypatch.setattr(ms.gm, 'get_astrometric_chi2',
        lambda *a: (1., np.array([0., 0., 0., 0., 5., 1., .2, .3, .4])))
    result = ms.search_hosts(d, CF, cat, n_candidates=0, max_nfev=17,
                             retry_max_nfev=retry_max_nfev)
    return result, calls


def test_continuation_preserves_failed_endpoint_and_resolves_only_completed_trial(monkeypatch):
    result, calls = continuation_search(monkeypatch)
    attempts = result['hosts'][1]['attempts']
    assert [c[1]['max_nfev'] for c in calls] == [17, 17, 17, 23]
    assert result['max_nfev_per_trial'] == 40
    assert result['retry_max_nfev'] == 23
    assert len(attempts) == 2
    assert attempts[0]['fit']['success'] is False
    assert attempts[0]['fit']['objective'] == 100.
    assert attempts[1]['continuation_of'] == 0
    assert attempts[0]['candidate_index'] == attempts[1]['candidate_index'] == 0
    assert attempts[0]['period_start'] == attempts[1]['period_start'] == (300., .2, .1)
    np.testing.assert_array_equal(calls[-1][1]['start'], attempts[0]['fit']['p'])
    np.testing.assert_array_equal(attempts[1]['start'], attempts[0]['fit']['p'])
    assert calls[-1][1]['period_bounds'] == calls[-2][1]['period_bounds']
    assert len(result['failed_attempts']) == 1
    assert result['failed_attempts'][0]['resolution'] == 'resolved_by_continuation'
    assert result['failed_attempts'][0]['resolved_by'] == 1
    assert result['unresolved_failures'] == []
    assert result['chosen_host'] == 'star0'
    assert result['global_mode_completeness'] is False


@pytest.mark.parametrize('outcome', ['limit', 'exception', 'worse'])
def test_unresolved_continuation_retains_both_attempts_and_withholds_host(monkeypatch, outcome):
    result, calls = continuation_search(monkeypatch, retry_outcome=outcome)
    assert len(calls) == 4
    assert len(result['hosts'][1]['attempts']) == 2
    assert len(result['failed_attempts']) == len(result['unresolved_failures']) == 2
    assert all(f['resolution'] == 'unresolved' for f in result['failed_attempts'])
    assert result['hosts'][1]['fit'] is None
    assert result['chosen_host'] is None
    assert result['status'] == 'incomplete_host_period_search'
    if outcome == 'worse':
        assert result['hosts'][1]['attempts'][1]['fit']['success']
        assert not result['hosts'][1]['attempts'][1]['usable']


@pytest.mark.parametrize('terminal', ['nonfinite', 'outside_bounds', 'wrong_shape', 'other_failure'])
def test_continuation_requires_finite_in_bounds_evaluation_limited_endpoint(monkeypatch, terminal):
    result, calls = continuation_search(monkeypatch, terminal=terminal)
    assert len(calls) == 3
    assert len(result['hosts'][1]['attempts']) == 1
    assert len(result['unresolved_failures']) == 1
    assert result['chosen_host'] is None


def test_zero_retry_budget_preserves_original_search_cost_and_failure_gate(monkeypatch):
    result, calls = continuation_search(monkeypatch, retry_max_nfev=0)
    assert [c[1]['max_nfev'] for c in calls] == [17, 17, 17]
    assert result['max_nfev_per_trial'] == 17
    assert len(result['failed_attempts']) == 1
    assert result['unresolved_failures'] == result['failed_attempts']
    assert result['chosen_host'] is None


def test_null_continuation_keeps_history_and_supplies_common_converged_null(monkeypatch):
    result, calls = continuation_search(monkeypatch, failed_host=None)
    assert [c[0] for c in calls] == [None, None, 0, 1]
    assert len(result['null_attempts']) == 2
    assert result['null_attempts'][0]['fit']['success'] is False
    assert result['null']['success']
    assert result['failed_attempts'][0]['stage'] == 'null'
    assert result['failed_attempts'][0]['resolved_by'] == 1
    assert result['unresolved_failures'] == []
    assert result['chosen_host'] == 'star0'


def test_unresolved_null_stops_all_dependent_host_trials(monkeypatch):
    result, calls = continuation_search(monkeypatch, failed_host=None, retry_outcome='limit')
    assert [c[0] for c in calls] == [None, None]
    assert len(result['null_attempts']) == 2
    assert result['hosts'] == []
    assert result['status'] == 'null_failed'
    assert len(result['unresolved_failures']) == 2


@pytest.mark.parametrize('flag', ['excess_sample_residuals', 'active_parameter_bound',
                                 'period_at_bound', 'partial_orbit', 'rank_deficient'])
def test_resolved_continuation_does_not_relax_scientific_review_gates(monkeypatch, flag):
    result, _ = continuation_search(monkeypatch, flags=(flag,))
    assert result['unresolved_failures'] == []
    assert result['chosen_host'] is None
    assert result['status'] == 'fit_requires_review'


def test_resolved_continuation_preserves_equal_host_ambiguity(monkeypatch):
    result, _ = continuation_search(monkeypatch, ambiguous=True)
    assert result['unresolved_failures'] == []
    assert result['gap'] == 0.
    assert result['chosen_host'] is None
    assert result['status'] == 'host_ambiguous'


@pytest.mark.parametrize('budget', [-1, 1.5, True, np.nan])
def test_reject_invalid_continuation_budget(budget):
    d, cat, _ = scene(2)
    with pytest.raises(ValueError, match='retry_max_nfev'):
        ms.search_hosts(d, CF, cat, retry_max_nfev=budget)


def test_real_solver_continues_evaluation_limited_null_from_saved_endpoint():
    d, cat, p = scene(2)
    p[0] += .3
    attempts, failures = [], []
    fit = ms._fit_with_continuation(d, CF, cat, None, None, 'null',
        attempts, failures, None, (400., .4, .3), (30., 2000.), 1, 20, start=p)
    assert fit is not None and fit['success']
    assert len(attempts) == 2
    assert attempts[0]['fit']['optimizer_status'] == 0
    assert attempts[0]['fit']['objective'] > 100.
    assert fit['objective'] < 1e-8
    assert sum(a['fit']['nfev'] for a in attempts) <= 21
    np.testing.assert_array_equal(attempts[1]['start'], attempts[0]['fit']['p'])
    assert failures[0]['resolution'] == 'resolved_by_continuation'

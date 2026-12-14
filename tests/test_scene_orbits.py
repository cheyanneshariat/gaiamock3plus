"""Checks on the CCD likelihood, source proposals and multimode reporting."""
import importlib.util

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import multi_source as multi
from gaiamock3plus.sample_fit import scene_orbits as scene
from gaiamock3plus.sample_fit import window_holdout
from gaiamock3plus.sample_fit.scanlib_adapter import propose_scanlib_scenes, sample_grids


CF = gm.read_in_C_functions()


def synthetic_scene(n_stars, seed=541, *, ccds=2, orbit=True, same_color=False, period_days=400.):
    """Simulate raw sample means independently of the new scene predictor."""
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-2.5, 2.5, 32))
    psi = rng.uniform(0, 2*np.pi, len(t))
    sp, cp = np.sin(psi), np.cos(psi)
    pf = np.cos(2*np.pi*t)*sp + np.sin(2*np.pi*t)*cp
    fields = 1+np.arange(len(t))%2
    primary = (3.+2.*t)*sp+(-4.-1.*t)*cp+5.*pf
    relatives = np.array([[145., -80., 1.2, -1.1, .8, np.log10(.42)],
                          [-180., -130., -1.7, 2.2, -.7, np.log10(.23)]])[:n_stars-1]
    colors = ([1.48]*3 if same_color else [1.48, 1.36, 1.56])[:n_stars]
    x = (primary[:, None, None] + rng.uniform(-15., 15., (len(t), ccds, 1))
         + (np.arange(18)-8.5)*gs.PIX)
    data = dict(t=t, psi=psi, plx_factor=pf, fov=fields, x=x, background=15.,
                lsf_model=gs.lsf_model('gaia_edr3'))
    p = np.r_[[3., -4., 5., 2., -1., period_days, .3, .25, 3., 4., -.9, 3.],
              relatives.ravel()]
    host = n_stars-1
    m = 2*np.pi*t*365.25/p[5] - p[6]
    E = gm.solve_kepler_eqn_on_array(m, p[7], CF)
    X, Y = np.cos(E)-p[7], np.sqrt(1-p[7]**2)*np.sin(E)
    shift = (p[9]*X+p[11]*Y)*sp + (p[8]*X+p[10]*Y)*cp
    q = np.zeros_like(x)
    for j, (ra, dec, pmra, pmdec, plx, logf) in enumerate(np.vstack([np.zeros(6), relatives])):
        u = primary + (ra+pmra*t)*sp + (dec+pmdec*t)*cp + plx*pf
        if orbit and j == host:
            u += shift
        q += 10**logf*gs.gaia_profile(x, u[:, None, None], colors[j], fields[:, None, None])
    mean = 60000.*q + data['background']
    sigma = np.sqrt(mean + 5.**2)
    data.update(counts=mean + rng.normal(0., sigma), sigma=sigma)
    proposal = dict(label=f'scene_{n_stars}', source_ids=[f'star{j}' for j in range(n_stars)],
                    nu=colors, mean=relatives+np.array([4., -3., 0., 0., 0., .03]))
    return data, proposal, p, primary


def test_same_photon_scene_proposal_has_no_extra_likelihood():
    d, proposal, p, _ = synthetic_scene(3)
    first = dict(proposal, score=1e12)
    second = dict(proposal, mean=proposal['mean']+10., score=1e-12)
    cats = [scene._scenes([candidate], None)[0]['catalog'] for candidate in (first, second)]
    residuals = [multi.scene_residual(p, d, CF, catalog, 'star2') for catalog in cats]
    assert residuals[0].size == d['counts'].size
    np.testing.assert_array_equal(*residuals)
    with pytest.raises(ValueError, match='independent image measurements'):
        scene._scenes([dict(proposal, covariance=np.eye(12))], None)
    with pytest.raises(ValueError, match='explicitly declare independent'):
        scene._scenes([proposal], {proposal['label']: dict(relationship='same_photons')})


def test_dated_g_image_appends_its_measured_astrometry_once():
    d, proposal, p, _ = synthetic_scene(3)
    time, pf = .6, [.32, -.46]
    expected_positions = p[12:].reshape(2, 6).copy()
    expected_positions[:, :2] += expected_positions[:, 2:4]*time + expected_positions[:, 4, None]*pf
    m = 2*np.pi*time*365.25/p[5]-p[6]
    e = gm.solve_kepler_eqn_on_array(np.array([m]), p[7], CF)[0]
    X, Y = np.cos(e)-p[7], np.sqrt(1-p[7]**2)*np.sin(e)
    expected_positions[1, :2] += [p[9]*X+p[11]*Y, p[8]*X+p[10]*Y]
    measured = expected_positions.copy()
    measured[:, 0] += [1.2, -.8]
    measured[:, 1] += [1., .5]
    indices = [0, 1, 6, 7]
    C = np.diag([1.1, .9, .8, 1.2])
    C[1, 2] = C[2, 1] = .12
    independent = dict(relationship='independent', measurement_id='synthetic-image-epoch0',
        independence_statement='Separate generating photons', observer='synthetic observatory',
        position_epoch_years=time, position_parallax_factors=pf, position_passband='G',
        mean=measured, covariance=C, measured_indices=indices)
    catalog = scene._scenes([proposal], {proposal['label']: independent})[0]['catalog']
    r = multi.scene_residual(p, d, CF, catalog, 'star2')
    assert len(r) == d['counts'].size + len(indices)
    offset = (expected_positions-measured).ravel()[indices]
    assert r[-4:] @ r[-4:] == pytest.approx(offset @ np.linalg.solve(C, offset))


def test_disjoint_gaia_position_on_public_window_route():
    from gaiamock3plus import fit_orbits

    d, proposal, truth, _ = synthetic_scene(2)
    first = 2**60
    d['transit_id'] = first + np.arange(len(d['t']), dtype=np.int64)*2
    measured = np.array(proposal['mean'], copy=True)
    measured[0, :2] = truth[12:14] + [1., -.5]
    prior = dict(relationship='disjoint_gaia_visits', measurement_id='separate-images',
                 independence_statement='Separate synthetic draws with a known fixed response',
                 gaia_transit_ids=[str(first+3), str(first+1)], mean=measured,
                 measured_indices=[0, 1], covariance=[[4., 1.], [1., 2.]])
    label = proposal['label']
    options = dict(scene_proposals=[proposal], independent_measurements={label: prior},
                   search_options=dict(fixed_orbit=tuple(truth[5:8]), max_nfev=80))
    result = fit_orbits(windows=d, method='windows', window_options=options, c_funcs=CF)
    used = result['details']['proposals'][0]
    assert used['measurement']['gaia_transit_ids'] == (str(first+1), str(first+3))
    assert prior['gaia_transit_ids'] == [str(first+3), str(first+1)]
    residual = multi.scene_residual(truth, d, CF, used['catalog'], 'star1')
    delta = truth[12:14]-measured[0,:2]
    assert residual.size == d['counts'].size+2
    assert residual[-2:]@residual[-2:] == pytest.approx(delta@np.linalg.solve(prior['covariance'],delta))
    # The validation transit is excluded from training but still cannot enter the prior.
    options['predictive_validation'] = dict(provenance='Separate visits', heldout_transit_ids=d['transit_id'][::4])
    for relation in ('disjoint_gaia_visits','independent'):
        options['independent_measurements'] = {label: dict(prior,relationship=relation,
                                                          gaia_transit_ids=[str(d['transit_id'][4])])}
        with pytest.raises(ValueError, match='overlaps fitted or reserved'):
            fit_orbits(windows=d, method='windows', window_options=options, c_funcs=CF)
    for bad in ([], [str(first+1)]*2, [float(first+1)], None):
        bad_prior = dict(prior, gaia_transit_ids=bad)
        with pytest.raises(ValueError):
            scene._scenes([proposal],{label:bad_prior},d)
    with pytest.raises(ValueError,match='exact transit IDs'):
        scene._scenes([proposal],{label:prior},{k:v for k,v in d.items() if k!='transit_id'})


def test_native_ccd_flattening_and_first_sample_origin():
    d, proposal, p, primary = synthetic_scene(3)
    n, ccds, samples = d['counts'].shape
    flattened = dict(d, **{k: np.repeat(d[k], ccds) for k in ('t', 'psi', 'plx_factor', 'fov')})
    for key in ('counts', 'sigma', 'x'):
        flattened[key] = d[key].reshape(n*ccds, 1, samples)
    flattened.update(transit_id=np.repeat(np.arange(n, dtype=np.int64)+2**60, ccds),
                     native_epoch_image=True)
    cat = scene._scenes([proposal], None)[0]['catalog']
    r = multi.scene_residual(p, d, CF, cat, 'star2')
    np.testing.assert_allclose(r, multi.scene_residual(p, flattened, CF, cat, 'star2'),
                               rtol=1e-12, atol=1e-11)
    grids, origin = sample_grids(d, primary)
    np.testing.assert_array_equal(grids[..., 0], 0.)
    np.testing.assert_allclose(grids + origin[..., None], d['x']-primary[:, None, None],
                               rtol=0., atol=1e-12)
    search = dict(fixed_orbit=tuple(p[5:8]), max_nfev=80)
    outcome = scene.fit_window_scene_orbits(flattened, CF, [proposal], search_options=search)
    assert outcome['n_visits'] == n
    assert outcome['n_ccd_windows'] == n*ccds
    assert outcome['n_samples'] == n*ccds*samples
    assert outcome['status'] == 'fit_requires_review'
    assert outcome['host'] is None
    best = outcome['response_members'][0]['retained_modes'][0]['fit']
    assert 'shared_transit_covariance_unmodelled' in best['flags']
    assert best['component_counts'].shape == (3, n*ccds, 1, samples)
    provenance = dict(kind='synthetic', generator='Independent Gaussian synthetic_scene draws',
                      independent_ccd_noise=True, shared_transit_offsets=False)
    simulation = scene.fit_window_scene_orbits(flattened, CF, [proposal], search_options=search,
                                                simulation_provenance=provenance)
    assert simulation['status'] == 'provisional_scene_orbit'
    assert simulation['host'] == 'star2'
    assert simulation['simulation_provenance'] == provenance
    assert 'shared_transit_covariance_unmodelled' in simulation['fit']['flags']
    np.testing.assert_array_equal(simulation['fit']['p'], best['p'])
    with pytest.raises(ValueError, match='must declare synthetic'):
        scene.fit_window_scene_orbits(flattened, CF, [proposal], search_options=search,
            simulation_provenance=dict(provenance, shared_transit_offsets=True))


def test_isolated_scene_blind_fit():
    d, proposal, truth, _ = synthetic_scene(1, seed=542)
    result = scene.fit_window_scene_orbits(d, CF, [proposal],
        search_options=dict(period_bounds=(30., 2000.), n_candidates=0, max_nfev=80,
                            retry_max_nfev=80))
    assert result['status'] == 'provisional_scene_orbit'
    assert result['host'] == 'star0'
    assert result['period_days'] == pytest.approx(truth[5], rel=.02)
    assert result['fit']['chi2_prior'] == 0.
    assert not result['period_confidence_interval']


def test_fixed_short_period_uses_the_same_samples_for_two_source_counts():
    d, proposal, truth, _ = synthetic_scene(2, seed=542, period_days=11.4)
    isolated = dict(label='one_source', source_ids=['star0'], nu=[1.48], mean=[])
    result = scene.fit_window_scene_orbits(d, CF, [isolated, proposal],
        search_options=dict(fixed_orbit=tuple(truth[5:8]), max_nfev=80, retry_max_nfev=80))
    assert result['period_origin'] == 'fixed_external'
    assert result['host'] == 'star1'
    assert result['period_days'] == truth[5]
    trials = result['response_members'][0]['trials']
    assert {tuple(trial['source_ids']) for trial in trials} == {('star0',), ('star0', 'star1')}
    assert all(trial['fit']['n'] == d['counts'].size and trial['chi2_independent'] == 0.
               for trial in trials)


def test_alternate_period_starts_cross_responses_and_keep_aliases(monkeypatch):
    d, proposal, p, _ = synthetic_scene(1)

    def fit(host, period, objective):
        pp = p.copy()
        pp[5] = period
        return dict(p=pp, success=True, objective=objective, n_optimized=5 if host is None else 12,
                    n=d['counts'].size, chi2=objective, chi2_prior=0., flags=[], host=host)

    def search(data, c_funcs, catalog, period_bounds=(30., 2000.), n_candidates=1,
               max_nfev=200, seed=0, retry_max_nfev=0, *, fixed_period=None, fixed_orbit=None):
        start_period = 47. if data['lsf_model']['number'] == 0 else 408.
        null = dict(attempt_index=0, fit=fit(None, 400., 200.), usable=True)
        trial = dict(attempt_index=0, fit=fit('star0', start_period, 100.), usable=True)
        return dict(null_attempts=[null], hosts=[dict(host='star0', attempts=[trial])],
                    unresolved_failures=[])

    def cross(data, c_funcs, catalog, host, label, stage, attempts, failures,
              candidate_index, period_start, period_bounds, max_nfev, retry_max_nfev,
              start=None, *, fixed_period=None, fixed_orbit=None):
        attempts.append(dict(attempt_index=0, fit=fit(host, start[5], 104.026), usable=True))

    monkeypatch.setattr(multi, 'search_hosts', search)
    monkeypatch.setattr(multi, '_fit_with_continuation', cross)
    responses = [dict(label=f'profile_{j}', lsf_model=dict(d['lsf_model'], number=j)) for j in range(2)]
    result = scene.fit_window_scene_orbits(d, CF, [proposal], responses=responses)
    assert result['status'] == 'period_ambiguous'
    assert result['host'] is None and result['period_days'] is None
    for member in result['response_members']:
        assert {row['period_days'] for row in member['retained_modes']} == {47., 408.}
        assert len(member['scenes'][0]['cross_response_attempts']) == 1
        assert member['retained_modes'][1]['delta_score'] == pytest.approx(4.026)


def test_blind_prediction_withholds_when_reserved_visits_show_no_motion():
    data, proposal, truth, _ = synthetic_scene(2, seed=542)
    data['transit_id'] = np.arange(len(data['t']), dtype=np.int64) + 2**60
    validation = dict(provenance='Independent synthetic response and scene starts', holdout_every=4)
    args = dict(search_options=dict(period_bounds=(30., 2000.), n_candidates=1, max_nfev=100,
                                    retry_max_nfev=100), predictive_validation=validation,
                simulation_provenance=dict(kind='synthetic', independent_ccd_noise=True,
                                           shared_transit_offsets=False, generator='synthetic_scene'))
    predicted = scene.fit_window_scene_orbits(data, CF, [proposal], **args)
    report = predicted['predictive_validation']
    assert predicted['host'] == 'star1'
    assert predicted['period_days'] == pytest.approx(truth[5], rel=.02)
    assert report['status'] == 'passed'
    assert report['responses'][0]['delta_chi2_vs_static'] > 0.
    assert len(report['heldout_transit_ids']) == 8
    assert all(trial['fit']['n'] == 24*2*18 for trial in predicted['response_members'][0]['trials'])

    static = synthetic_scene(2, seed=542, orbit=False)[0]
    reserved = np.isin(data['transit_id'], np.asarray(report['heldout_transit_ids'], np.int64))
    different = dict(data, counts=data['counts'].copy(), sigma=data['sigma'].copy())
    different['counts'][reserved] = static['counts'][reserved]
    different['sigma'][reserved] = static['sigma'][reserved]
    contradicted = scene.fit_window_scene_orbits(different, CF, [proposal], **args)
    assert contradicted['predictive_validation']['training_status'] == 'provisional_scene_orbit'
    assert contradicted['status'] == 'heldout_prediction_failed'
    assert contradicted['host'] is None and contradicted['period_days'] is None
    assert contradicted['predictive_validation']['responses'][0]['delta_chi2_vs_static'] < 0.
    first = predicted['response_members'][0]['modes']
    second = contradicted['response_members'][0]['modes']
    assert len(first) == len(second)
    for left, right in zip(first, second):
        assert left['score'] == right['score']
        np.testing.assert_array_equal(left['fit']['p'], right['fit']['p'])


def test_holdout_keeps_all_ccds_from_each_exact_transit_together():
    visits = np.arange(16, dtype=np.int64) + 2**60
    transit_ids = np.repeat(visits, 2)
    direction = np.arange(32*18.).reshape(32, 1, 18)
    data = dict(t=np.repeat(np.linspace(-2., 2., 16), 2), transit_id=transit_ids,
                transit_noise=dict(direction_e_per_mas=direction))
    test, report = window_holdout.split_transits(data, provenance='geometry-only split')
    assert np.array_equal(test[::2], test[1::2])
    assert report['heldout_transit_ids'] == tuple(map(str, visits[::4]))
    np.testing.assert_array_equal(window_holdout.select_windows(data, test)['transit_noise']['direction_e_per_mas'],
                                  direction[test])
    with pytest.raises(ValueError, match='exact'):
        window_holdout.split_transits(data, provenance='test', heldout_transit_ids=visits[::4].astype(float))
    with pytest.raises(ValueError, match='distinct retained'):
        window_holdout.split_transits(data, provenance='test', heldout_transit_ids=[visits[0]]*4)
    all_data = dict(origin='scanlib_same_windows', transit_ids=tuple(map(str, visits)))
    with pytest.raises(ValueError, match='training transits only'):
        window_holdout.validate_scene_provenance([dict(proposal_provenance=all_data)], report)
    training = dict(all_data, transit_ids=report['training_transit_ids'])
    window_holdout.validate_scene_provenance([dict(proposal_provenance=training)], report)


def test_holdout_requires_preference_beyond_one_transit(monkeypatch):
    data = dict(transit_id=np.arange(4, dtype=np.int64)+2**60, counts=np.ones((4, 1, 18)))
    orbit = dict(host='moving', period_days=390., scene_label='pair', costs=np.full(4, 10.))
    static = dict(host=None, period_days=None, scene_label='pair', costs=np.array([25., 9., 9., 9.]))
    monkeypatch.setattr(window_holdout, '_score_mode', lambda mode, *args: mode['costs'])
    score = window_holdout.assess_predictions(dict(label='test', modes=[orbit, static]), data, CF, {}, 0.)
    assert score['delta_chi2_vs_static'] == 12.
    assert score['min_delta_chi2_without_one_visit'] == -3.
    assert score['reason'] == 'preference_depends_on_one_visit'


@pytest.mark.skipif(importlib.util.find_spec('scanlib') is None, reason='optional pinned scanlib')
@pytest.mark.parametrize('n_stars,seed', [(2, 541), (3, 542)])
def test_scanlib_on_two_fixed_synthetic_scenes(n_stars, seed):
    d, _, truth, _ = synthetic_scene(n_stars, seed, ccds=1, orbit=False, same_color=True)
    isolated = dict(source_ids=['star0'], nu=[1.48], mean=[], constraint_mode='proposal_only')
    primary = multi.fit_scene(d, CF, isolated)['positions'][0]
    result = propose_scanlib_scenes(d, 'star0', 1.48, primary_al_mas=primary, margins=[15., 15.])
    proposal = result['proposals'][-1]
    positions = truth[12:].reshape(-1, 6)[:, :2]
    for position in positions:
        errors = np.linalg.norm(proposal['mean'][:, :2]-position, axis=1)
        assert errors.min() < 20.
    assert len(result['proposals']) >= n_stars
    assert not result['independent_measurement']

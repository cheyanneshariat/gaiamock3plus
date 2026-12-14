"""Known-support examples test the reporting decision independently of truth cuts."""
import copy
import numpy as np
import pytest

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import period_inference as pi


def linear_period(monkeypatch):
    p = np.zeros(len(gs.NAMES))
    p[5], p[7], p[8], p[11] = 410., .3, 1., .5
    fit = dict(success=True, p=p, free_indices=np.array([5]), prior={},
               window_photometry=False, orbit_score_delta_bic=100., errors=np.ones(len(p)))
    covariance = np.eye(14)
    covariance[12, 12] = 36.
    calibration = dict(parameters=np.zeros(14), covariance=covariance,
        nu_grid=np.array([1.48]), metadata=dict(success=True, data_rank=14,
        data_parameters=14, data_sha256='linear'))
    data = dict(counts=np.array([400.]), lsf_model=dict(calibration_id='linear'))
    monkeypatch.setattr(pi.cp.empirical, '_table_from_parameters',
                        lambda nu, shape, shift: dict(offset=shift[0]))
    monkeypatch.setattr(gs, 'sample_residual', lambda p, d, cf, **kw:
                        (d['counts'] - p[5] - d['lsf_model']['offset']) / 4.)
    return fit, data, calibration


def test_full_calibration_profile_retains_native_fit_and_shared_error_floor(monkeypatch):
    fit, data, cal = linear_period(monkeypatch)
    original = copy.deepcopy(fit)
    result = pi.infer_period(fit, data, None, cal, period_bounds=(200., 800.),
                            n_grid=5, local_points=5, max_nfev=30, crossing_refinements=4)
    assert pi.reliable_period(result) == pytest.approx(400., abs=1e-4)
    assert result['best_refit']['covariance'][0, 0] == pytest.approx(52., rel=1e-5)
    assert result['best_refit']['calibration_z'].shape == (14,)
    assert np.allclose(result['delta_objective'], (result['grid_days']-400.)**2/52., atol=1e-4)
    assert result['reporting']['sigma_days'] is None
    assert result['reporting']['delta_1_asymmetric_errors_days'] is not None
    for key in ('p', 'errors', 'free_indices'):
        assert np.array_equal(fit[key], original[key])
    assert result['original_period_days'] == 410.
    assert result['searched_domain_days'].tolist() == [200., 800.]


def test_disconnected_and_domain_open_support_is_not_lost():
    ranges = pi.supported_ranges([10., 20., 30., 40., 50., 60.], [0., 0., 8., 0., 0., 0.], 3.84)
    assert len(ranges) == 2
    assert ranges[0]['lower_open'] and not ranges[0]['upper_open']
    assert ranges[1]['upper_open'] and not ranges[1]['lower_open']
    assert ranges[1]['upper_days'] == 60.
    assert ranges[1]['upper_reason'] == 'searched_domain_boundary'
    assert ranges[0]['upper_bracket_days'] == [20., 30.]


def test_failed_node_leaves_two_unresolved_components():
    ranges = pi.supported_ranges([10., 20., 30., 40., 50.], [8., 0., np.nan, 0., 8.], 1.)
    assert len(ranges) == 2
    assert ranges[0]['upper_open'] and ranges[0]['upper_reason'] == 'failed_node'
    assert ranges[1]['lower_open'] and ranges[1]['lower_reason'] == 'failed_node'


def reporting_fixture(delta, score=100.):
    grid = np.array([10., 20., 30., 40., 50.])
    return dict(best_refit={'p':np.zeros(len(gs.NAMES))},
        best_refit_period_days=20., original_period_days=20.,
        best_refit_consistent_with_profile=True, settings=dict(thresholds=[1.,3.84], score_threshold=10.),
        support={str(level):pi.supported_ranges(grid,delta,level) for level in (1.,3.84)},
        nodes=[dict(success=True) for x in grid], mode_attempts=[dict(success=True)],
        native_candidate_outcomes=[], score=dict(delta_bic=score),
        support_interpretation='finite-search approximation')


@pytest.mark.parametrize('delta,score,reason', [
    ([10.,0.,10.,0.,10.],100.,'disconnected_period_support'),
    ([10.,0.,0.,0.,0.],100.,'open_period_support'),
    ([10.,0.,10.,10.,10.],-.745,'orbit_not_preferred_by_diagnostic_score')])
def test_no_scalar_or_gaussian_for_alias_tail_or_rejected_signal(delta,score,reason):
    result = reporting_fixture(delta,score)
    report = pi.summarize_period(result)
    assert not report['reliable']
    assert report['period_days'] is None and report['sigma_days'] is None
    assert reason in report['reasons']
    result['reporting'] = report
    assert pi.reliable_period(result) is None


def test_native_failed_candidate_is_retained_and_gates_reporting(monkeypatch):
    fit,data,cal = linear_period(monkeypatch)
    info = dict(candidates=[(90.,dict(success=False,message='iteration limit'))])
    result = pi.infer_period(fit,data,None,cal,search_info=info,
        period_bounds=(200.,800.),n_grid=5,local_points=3,max_nfev=30)
    assert result['native_candidate_outcomes'][0]['message'] == 'iteration limit'
    assert 'incomplete_numerical_search' in result['reporting']['reasons']
    assert pi.reliable_period(result) is None


def test_serialized_failed_candidate_can_have_no_start_period(monkeypatch):
    fit,data,cal=linear_period(monkeypatch)
    info=dict(candidates=[(None,dict(success=False,message='period search failed'))])
    result=pi.infer_period(fit,data,None,cal,search_info=info,
        period_bounds=(200.,800.),n_grid=5,local_points=3,max_nfev=30)
    assert result['native_candidate_outcomes'][0]['start_period_days'] is None
    assert 'incomplete_numerical_search' in result['reporting']['reasons']


def test_all_failed_modes_have_explicit_status(monkeypatch):
    fit,data,cal = linear_period(monkeypatch)
    monkeypatch.setattr(pi.cp,'calibrated_fit',lambda *a,**k:dict(success=False,status=0,message='limit',nfev=2))
    result = pi.infer_period(fit,data,None,cal,max_nfev=2)
    assert result['status'] == 'all_mode_refits_failed'
    assert result['mode_attempts'][0]['message'] == 'limit'
    assert pi.reliable_period(result) is None
    assert result['reporting']==dict(status='all_mode_refits_failed',reasons=['all_mode_refits_failed'],
        reliable=False,period_days=None,sigma_days=None,supported_ranges={})


def test_candidate_free_refit_can_replace_original_without_overwriting_it(monkeypatch):
    fit,data,cal = linear_period(monkeypatch)
    candidate = dict(fit, p=fit['p'].copy())
    candidate['p'][5] = 600.
    result = pi.infer_period(fit,data,None,cal,search_info=dict(candidates=[(600.,candidate)]),
        period_bounds=(200.,800.),n_grid=5,local_points=3,max_nfev=30)
    assert len(result['mode_attempts']) == 2
    assert result['native_candidate_outcomes'][0]['source'] == 'full_native_candidate'
    assert result['best_refit_period_days'] == pytest.approx(400.,abs=1e-4)
    assert fit['p'][5] == 410.


def test_two_actual_calibrated_likelihood_modes_are_reported_separately(monkeypatch):
    fit,data,cal = linear_period(monkeypatch)
    fit['p'][5] = 210.
    other = dict(fit,p=fit['p'].copy())
    other['p'][5] = 590.
    monkeypatch.setattr(gs,'sample_residual',lambda p,d,cf,**kw:
        np.array([(p[5]-200.)*(p[5]-600.)/1200. - d['lsf_model']['offset']/4.]))
    result = pi.infer_period(fit,data,None,cal,search_info=dict(candidates=[(590.,other)]),
        period_bounds=(100.,1000.),n_grid=9,local_points=5,max_nfev=40)
    assert len(result['support']['3.84']) == 2
    assert 'disconnected_period_support' in result['reporting']['reasons']
    assert pi.reliable_period(result) is None
    assert result['reporting']['delta_1_asymmetric_errors_days'] is None


def test_joint_calibration_null_score_uses_same_observed_likelihood(monkeypatch):
    fit,data,cal = linear_period(monkeypatch)
    fit['orbit_score_delta_bic'] = -.745
    null = dict(fit,p=fit['p'].copy(),free_indices=np.array([],int))
    null['p'][5] = 100.
    result = pi.infer_period(fit,data,None,cal,search_info=dict(no_orbit=null,candidates=[]),
        period_bounds=(100.,800.),n_grid=5,local_points=3,max_nfev=40)
    assert result['null_refit']['success']
    assert result['score']['delta_bic'] == pytest.approx(300.**2/52.,rel=1e-5)
    assert result['score']['source'] == 'joint_calibration_penalized_BIC_diagnostic'
    assert pi.reliable_period(result) == pytest.approx(400.,abs=1e-4)


def test_incomplete_instrument_covariance_is_rejected(monkeypatch):
    fit,data,cal = linear_period(monkeypatch)
    data['calibration_uncertainty_complete'] = False
    with pytest.raises(ValueError,match='omitted calibration uncertainty'):
        pi.infer_period(fit,data,None,cal)


def test_coarse_support_exposes_brackets_and_withholds_interpolated_errors():
    result = reporting_fixture([10.,0.,10.,10.,10.])
    result['best_refit_period_days'] = 20.
    report = pi.summarize_period(result)
    assert report['reliable']
    assert report['delta_1_asymmetric_errors_days'] is None
    assert report['delta_1_crossing_brackets_days'] == dict(lower_days=[10.,20.],upper_days=[20.,30.])


def test_lower_profile_node_gets_a_separate_free_coordinate_refit(monkeypatch):
    fit,data,cal=linear_period(monkeypatch)
    def basin(fit,data,cf,calibration,*,start=None,fixed=None,**kwargs):
        p=np.array(fit['p'] if start is None else start['p'],copy=True)
        p[5]=fixed['P'] if fixed else (500. if p[5]>450. else 400.)
        return dict(success=True,status=1,message='known two-start example',nfev=1,p=p,
            free_indices=np.array([] if fixed else [5],int),errors=np.array([] if fixed else [10.]),
            calibration_z=np.zeros(14),objective=(p[5]-500.)**2/100.)
    monkeypatch.setattr(pi.cp,'calibrated_fit',basin)
    result=pi.infer_period(fit,data,None,cal,period_bounds=(100.,700.),
        broad_grid=[100.,400.,500.,700.],local_points=3,crossing_refinements=0)
    assert result['original_period_days']==410.
    assert result['mode_attempts'][0]['fit']['p'][5]==400.
    assert result['best_refit_period_days']==500.
    assert result['repair_attempts'][0]['fit']['p'][5]==500.
    assert result['best_refit_consistent_with_profile']
    assert fit['p'][5]==410.


def test_final_polish_sees_lower_nodes_created_by_crossing_refinement(monkeypatch):
    fit,data,cal=linear_period(monkeypatch)
    def objective(period):
        return 99.9998 if period==350. else 100.+(period-400.)**2/2500.
    def known_fit(fit,data,cf,calibration,*,start=None,fixed=None,**kwargs):
        p=np.array(fit['p'] if start is None else start['p'],copy=True)
        p[5]=fixed['P'] if fixed else (350. if p[5]==350. else 400.)
        return dict(success=True,status=1,message='known refinement example',nfev=1,p=p,
            free_indices=np.array([] if fixed else [5],int),errors=np.array([] if fixed else [125.]),
            calibration_z=np.zeros(14),objective=objective(p[5]))
    monkeypatch.setattr(pi.cp,'calibrated_fit',known_fit)
    result=pi.infer_period(fit,data,None,cal,period_bounds=(200.,800.),
        broad_grid=[200.,300.,400.,600.,800.],local_points=3,crossing_refinements=2)
    assert result['repair_attempts']==[]
    assert len(result['post_refinement_polish_attempts'])==1
    assert result['best_refit_period_days']==350.
    assert result['best_refit_consistent_with_profile']
    assert result['best_refit_sampled_on_profile']
    assert pi.reliable_period(result)==350.
    assert result['final_polish_provenance']['new_local_grids'] is False


def test_cached_finalization_retains_old_nodes_report_and_strict_criterion(monkeypatch):
    fit,data,cal=linear_period(monkeypatch)
    result=pi.infer_period(fit,data,None,cal,period_bounds=(200.,800.),n_grid=5,local_points=3)
    original_good=copy.deepcopy(result['best_refit'])
    result['best_refit']=dict(result['best_refit'],objective=result['best_refit']['objective']+.0002)
    pi._refresh_profile(result)
    result['reporting']=pi.summarize_period(result)
    result['status']=result['reporting']['status']
    assert not result['reporting']['reliable']
    old_nodes=[(n['period_days'],n['fit']['objective']) for n in result['nodes'] if n['success']]
    monkeypatch.setattr(pi.cp,'calibrated_fit',lambda *a,**k:copy.deepcopy(original_good))
    updated=pi.finalize_period(result,fit,data,None,cal)
    assert updated['reporting']['reliable']
    assert updated['previous_reporting']==result['reporting']
    assert result['status']=='profile_minimum_requires_free_refit'
    assert all(any(n['period_days']==period and n['fit']['objective']<=objective
        for n in updated['nodes'] if n['success']) for period,objective in old_nodes)
    assert updated['post_refinement_polish_attempts'][0]['target_period_free']


def test_high_custom_threshold_cannot_merge_away_canonical_period_ambiguity():
    result=reporting_fixture([200.,0.,20.,0.,200.])
    grid=[10.,20.,30.,40.,50.]
    result['settings']['thresholds']=[1.,3.84,100.]
    result['support']['100.0']=pi.supported_ranges(grid,[200.,0.,20.,0.,200.],100.)
    assert len(result['support']['3.84'])==2
    assert len(result['support']['100.0'])==1
    report=pi.summarize_period(result)
    assert not report['reliable'] and report['period_days'] is None
    assert 'disconnected_period_support' in report['reasons']


def test_every_requested_broader_support_level_can_withhold_a_scalar():
    result=reporting_fixture([200.,0.,80.,50.,200.])
    grid=[10.,20.,30.,40.,50.]
    result['settings']['thresholds']=[1.,3.84,60.,100.]
    result['support']['60.0']=pi.supported_ranges(grid,[200.,0.,80.,50.,200.],60.)
    result['support']['100.0']=pi.supported_ranges(grid,[200.,0.,80.,50.,200.],100.)
    assert len(result['support']['3.84'])==1
    assert len(result['support']['60.0'])==2
    assert len(result['support']['100.0'])==1
    assert 'disconnected_period_support' in pi.summarize_period(result)['reasons']


@pytest.mark.parametrize('kwargs',[dict(period_bounds=(0,10)),dict(n_grid=2),
    dict(max_nfev=0),dict(broad_grid=[10,8,400]),dict(thresholds=[np.nan])])
def test_invalid_search_settings_fail_before_numerical_work(monkeypatch,kwargs):
    fit,data,cal = linear_period(monkeypatch)
    with pytest.raises(ValueError):
        pi.infer_period(fit,data,None,cal,**kwargs)

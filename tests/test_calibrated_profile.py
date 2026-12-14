import numpy as np
import pytest
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import calibrated_profile as cp


def setup_linear(monkeypatch, n=1):
    p=np.zeros(len(gs.NAMES))
    p[5],p[7],p[8],p[11]=400.,.3,1.,.5
    fit=dict(success=True,p=p,free_indices=np.array([0]),prior={},window_photometry=False)
    metadata=dict(success=True,data_rank=14,data_parameters=14,data_sha256='example')
    covariance=np.eye(14)
    covariance[12,12]=4.
    calibration=dict(parameters=np.zeros(14),covariance=covariance,nu_grid=np.array([1.48]),metadata=metadata)
    data=dict(counts=np.full(n,3.),lsf_model=dict(calibration_id='example'))
    monkeypatch.setattr(cp.empirical,'_table_from_parameters',lambda nu,coeff,shift:dict(offset=shift[0]))
    def residual(p,d,cf,prior,window_photometry):
        return np.r_[d['counts']-p[0]-d['lsf_model']['offset'],
                     [(p[gs.NAMES.index(k)]-mean)/sigma for k,(mean,sigma) in prior.items()]]
    monkeypatch.setattr(gs,'sample_residual',residual)
    return fit,data,calibration


def test_shared_calibration_nuisance_matches_independent_linear_solution(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    result=cp.calibrated_fit(fit,data,None,cal)
    assert result['success']
    assert result['p'][0]==pytest.approx(3.,abs=1e-6)
    assert result['covariance'][0,0]==pytest.approx(5.,rel=1e-5)
    fixed=cp.calibrated_fit(fit,data,None,cal,fixed={'ra':1.})
    assert fixed['objective']==pytest.approx(4/5,rel=1e-5)


def test_more_windows_leave_shared_calibration_floor(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch,n=25)
    result=cp.calibrated_fit(fit,data,None,cal)
    assert result['covariance'][0,0]==pytest.approx(4+1/25,rel=1e-5)


def test_mismatched_calibration_identity_rejected(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    data['lsf_model']['calibration_id']='other'
    with pytest.raises(ValueError,match='identities'):
        cp.calibrated_fit(fit,data,None,cal)


def test_fixed_target_prior_is_retained_once_with_calibration_penalty(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    fit['prior']={'ra':(0.,2.)}
    central=cp.calibrated_fit(fit,data,None,cal)
    assert central['p'][0]==pytest.approx(4/3,abs=1e-6)
    assert central['objective']==pytest.approx(1.,rel=1e-6)
    fixed=cp.calibrated_fit(fit,data,None,cal,fixed={'ra':1.})
    assert fixed['objective']==pytest.approx(1.05,rel=1e-6)
    assert fixed['chi2_target_prior']==pytest.approx(.25)
    assert fixed['objective']==pytest.approx(fixed['chi2_data']+fixed['chi2_target_prior']+fixed['chi2_calibration'])


@pytest.mark.parametrize('bad', ['active_calibration_bound','RV_input','nonfinite_target','nonfinite_fixed','duplicate_LSF','invalid_limit','invalid_period'])
def test_invalid_local_gaussian_inputs_are_rejected(monkeypatch,bad):
    fit,data,cal=setup_linear(monkeypatch)
    kwargs={}
    if bad=='active_calibration_bound': cal['metadata']['active_bounds']=[0]
    elif bad=='RV_input': fit['n_rv']=4
    elif bad=='nonfinite_target': fit['p'][0]=np.nan
    elif bad=='nonfinite_fixed': kwargs['fixed']={'ra':np.nan}
    elif bad=='duplicate_LSF': fit['free_indices']=np.array([0,gs.NAMES.index('lsf_shift')])
    elif bad=='invalid_limit': kwargs['max_nfev']=None
    else: kwargs['period_bounds']=(-1.,1e4)
    with pytest.raises(ValueError): cp.calibrated_fit(fit,data,None,cal,**kwargs)


def test_null_target_direction_receives_no_zero_variance_precision(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    fit['free_indices']=np.array([0,1])
    result=cp.calibrated_fit(fit,data,None,cal)
    assert result['covariance_diagnostics']['rank']<result['n_optimized']
    assert np.isnan(result['covariance'][1,1]) and np.isnan(result['errors'][1])


def test_profile_inserts_calibration_free_minimum_and_recovers_shared_floor(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    requested=np.array([-3.,0.,2.,4.,6.,9.])  # deliberately omit the central ra=3
    result=cp.profile_calibrated(fit,data,None,cal,'ra',requested)
    assert np.array_equal(result['requested_grid'],requested)
    assert result['minimum_sampled']
    assert result['baseline']['p'][0] in result['grid']
    assert np.allclose(result['delta_objective'],(result['grid']-3.)**2/5.,atol=1e-6)
    interval=result['intervals']['1.0']['interval']
    assert interval is not None
    assert interval[0]<3.<interval[1]
    assert all(node['success'] for node in result['nodes'])


def test_known_alias_suppresses_profile_intervals(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    fit['flags']=['period_alias']
    result=cp.profile_calibrated(fit,data,None,cal,'ra',[-3.,0.,3.,6.,9.])
    assert result['known_alias_ambiguity']
    assert all(row['interval'] is None and row['status']=='alias_ambiguity' for row in result['intervals'].values())


def test_failed_node_keeps_attempts_and_suppresses_intervals(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    original=gs.sample_residual
    def failure(p,*args,**kwargs):
        if p[0]==9.: raise FloatingPointError('retained domain failure')
        return original(p,*args,**kwargs)
    monkeypatch.setattr(gs,'sample_residual',failure)
    result=cp.profile_calibrated(fit,data,None,cal,'ra',[-3.,0.,3.,6.,9.])
    failed=[node for node in result['nodes'] if node['value']==9.][0]
    assert not failed['success']
    assert all('retained domain failure' in row['error'] for row in failed['attempts'])
    assert result['intervals']['1.0']['status']=='failed_grid_nodes'


def test_tiny_nonzero_whitened_warm_start_preserves_calibration_profile_floor(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    start=dict(p=fit['p'].copy(),calibration_z=np.full(len(cal['parameters']),1e-10))
    result=cp.calibrated_fit(fit,data,None,cal,fixed={'ra':9.},start=start)
    assert result['success']
    assert result['objective']==pytest.approx(36/5,rel=1e-6)
    assert result['residual_evaluations']>result['nfev']
    assert len(result['calibration_z'])==len(cal['parameters'])


def test_raw_and_whitened_coordinates_preserve_correlated_gaussian_objective_and_covariance(monkeypatch):
    fit,data,cal=setup_linear(monkeypatch)
    cal['covariance'][0,12]=cal['covariance'][12,0]=1.5
    raw=cp.calibrated_fit(fit,data,None,cal,calibration_coordinates='standardized_raw')
    white=cp.calibrated_fit(fit,data,None,cal,calibration_coordinates='whitened')
    assert raw['success'] and white['success']
    assert np.allclose(raw['p'],white['p'],atol=1e-6)
    assert np.allclose(raw['covariance'],white['covariance'],rtol=1e-5,atol=1e-7)
    assert raw['objective']==pytest.approx(white['objective'],abs=1e-10)
    for method in ('standardized_raw','whitened'):
        fixed=cp.calibrated_fit(fit,data,None,cal,fixed={'ra':9.},start=raw,calibration_coordinates=method)
        assert fixed['success']
        assert fixed['objective']==pytest.approx(36/5,rel=1e-6)
        assert np.allclose(fixed['calibration_parameters'],
            cal['parameters']+np.linalg.cholesky(cal['covariance'])@fixed['calibration_z'])
        assert np.linalg.norm(fixed['calibration_z'])**2==pytest.approx(fixed['chi2_calibration'])


def test_coordinate_change_preserves_lsf_and_reuses_unchanged_endpoint_curves():
    nu=np.array([1.3,1.48,1.65])
    n_shape=2*len(nu)*len(cp.empirical.CENTERS_MAS)
    scale=np.r_[np.full(n_shape,.02),.3,.3]
    covariance=scale[:,None]*(.8*np.eye(len(scale))+.2)*scale[None,:]
    factor=np.linalg.cholesky(covariance)
    raw=np.linspace(-.2,.2,len(scale))
    parameters=scale*raw
    whitened=np.linalg.solve(factor,parameters)
    def table(parameters):
        return cp.empirical._table_from_parameters(nu,
            parameters[:n_shape].reshape(2,len(nu),-1),parameters[n_shape:])
    assert np.allclose(table(parameters)['nominal_fov'],
                       table(factor@whitened)['nominal_fov'],rtol=1e-12,atol=1e-14)
    def gradient_misses(transform):
        cp.empirical._endpoint_curve.cache_clear()
        table(np.zeros(len(scale)))
        for i in range(len(scale)):
            step=np.zeros(len(scale))
            step[i]=1e-4
            table(transform(step))
        return cp.empirical._endpoint_curve.cache_info().misses
    raw_misses=gradient_misses(lambda r:scale*r)
    white_misses=gradient_misses(lambda z:factor@z)
    assert raw_misses<white_misses/2


def test_required_color_endpoints_preserve_actual_sample_profiles():
    rng=np.random.default_rng(724)
    grid=np.array(gs.GAIA_NU)
    coefficient=rng.normal(0,.015,(2,len(grid),len(cp.empirical.CENTERS_MAS)))
    shift=np.array([.2,-.3])
    full=cp.empirical._table_from_parameters(grid,coefficient,shift)
    colors=[(1.48,1.36),(1.24,1.72),(1.48,1.48)]
    colors.extend(rng.uniform(grid[0],grid[-1],(4,2)))
    x=np.linspace(-500.,500.,61)
    for pair in colors:
        weights=np.array([cp.empirical._colour_weights(nu,grid) for nu in pair])
        indices=np.flatnonzero(np.any(weights!=0,axis=0))
        reduced=cp.empirical._table_from_parameters(grid[indices],coefficient[:,indices],shift)
        for nu in pair:
            for field in (1,2):
                assert np.allclose(gs._model_profile_fov(full,x,23.,nu,None,field),
                    gs._model_profile_fov(reduced,x,23.,nu,None,field),rtol=1e-13,atol=1e-15)


@pytest.mark.parametrize('colors',[(1.48,1.36),(1.29,1.67)])
def test_color_reduction_preserves_full_correlated_fit_profile_and_target_covariance(monkeypatch,colors):
    # A scalar additive detector offset probes real LSF sample predictions.
    # This is a numerical likelihood comparison, not an orbital recovery test.
    grid=np.array(gs.GAIA_NU)
    n_shape=2*len(grid)*len(cp.empirical.CENTERS_MAS)
    scale=np.r_[np.full(n_shape,.02),.3,.3]
    covariance=scale[:,None]*(.9*np.eye(len(scale))+.1)*scale[None,:]
    parameters=np.linspace(-.005,.005,len(scale))
    cal=dict(parameters=parameters,covariance=covariance,nu_grid=grid,
        metadata=dict(success=True,data_rank=len(scale),data_parameters=len(scale),data_sha256='actual_lsf'))
    p=np.zeros(len(gs.NAMES))
    p[0],p[5],p[7],p[8],p[11]=2.,400.,.3,1.,.5
    fit=dict(success=True,p=p,free_indices=np.array([0]),prior={},window_photometry=False)
    x=np.linspace(-250.,250.,18)
    def predicted(model,offset):
        return np.array([offset+100*(gs._model_profile_fov(model,x,0.,colors[0],None,fov)
            +.3*gs._model_profile_fov(model,x,80.,colors[1],None,fov)) for fov in (1,2)])
    model=cp.empirical._table_from_parameters(grid,parameters[:n_shape].reshape(2,len(grid),-1),parameters[n_shape:])
    data=dict(counts=predicted(model,3.),nu=colors,lsf_model=dict(calibration_id='actual_lsf'))
    monkeypatch.setattr(gs,'sample_residual',lambda p,d,cf,**kw:
        (d['counts']-predicted(d['lsf_model'],p[0])).ravel())
    reduced=cp.calibrated_fit(fit,data,None,cal,target_color_optimization=True,max_nfev=30)
    full=cp.calibrated_fit(fit,data,None,cal,target_color_optimization=False,max_nfev=30)
    assert reduced['success'] and full['success']
    assert len(reduced['calibration_z'])==len(full['calibration_z'])==62
    assert reduced['n_optimized']==full['n_optimized']==63
    assert reduced['calibration_parameters_with_target_derivative']<62
    assert reduced['residual_evaluations']<full['residual_evaluations']
    assert reduced['p'][0]==pytest.approx(full['p'][0],abs=1e-6)
    assert reduced['objective']==pytest.approx(full['objective'],abs=1e-8)
    assert np.allclose(reduced['covariance'],full['covariance'],rtol=2e-5,atol=1e-8)
    for value in (1.,5.):
        reduced_fixed=cp.calibrated_fit(fit,data,None,cal,fixed={'ra':value},target_color_optimization=True,max_nfev=30)
        full_fixed=cp.calibrated_fit(fit,data,None,cal,fixed={'ra':value},target_color_optimization=False,max_nfev=30)
        assert reduced_fixed['success'] and full_fixed['success']
        assert reduced_fixed['objective']==pytest.approx(full_fixed['objective'],rel=1e-6,abs=1e-7)


@pytest.mark.parametrize('metadata',[dict(calibration_uncertainty_complete=False),
    dict(calibration_uncertainty_complete=np.bool_(False)),
    dict(lsf_transfer_id='extended',calibration_uncertainty_complete=True)])
@pytest.mark.parametrize('entry',['fit','profile'])
def test_direct_calibration_helpers_reject_incomplete_extended_covariance(monkeypatch,metadata,entry):
    fit,data,cal=setup_linear(monkeypatch)
    data.update(metadata)
    with pytest.raises(ValueError,match='extended calibration uncertainty'):
        if entry=='fit':
            cp.calibrated_fit(fit,data,None,cal)
        else:
            cp.profile_calibrated(fit,data,None,cal,'ra',[-3.,0.,3.,6.])

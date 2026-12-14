"""Algebraic profile oracles; no astrophysical fit or campaign is run."""
from copy import deepcopy
import numpy as np
import pytest

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import joint_period_profile as profile

REFERENCE = dict(time_scale='TCB', reference_epoch_jd=2457936.875)


def oracle(monkeypatch, target=100., use_prior=True):
    p = np.zeros(len(gs.NAMES))
    p[0], p[5], p[7] = 2., 100., .3
    params = dict(amplitude_mode='free_signed', K_signed_kms=3., gamma_kms={'A':1.,'B':-1.},
                  trend_kms_yr=0., w_anchor=.6, jitter_kms=0., time_reference=REFERENCE)
    fit = dict(success=True,p=p,free_indices=np.array([0,5]),prior={'P':(100.,20.)} if use_prior else {},
               window_photometry=False,rv_parameters=params,n_window_optimized=2,
               joint_parameter_names=['ra','P','K_signed_kms','gamma:A','gamma:B'])
    data = dict(counts=np.zeros(2))
    shape = np.array([-1.,-.3,.5,1.2])
    rv = dict(t_day=np.arange(4.),rv_kms=3*shape+np.array([1.,-1.,1.,-1.]),sigma_kms=np.ones(4),
              instrument=np.array(['A','B','A','B']),component='primary',source='simulation',
              contamination_status='clean',calibration_status='declared_simulation',velocity_frame='barycentric',**REFERENCE)

    def residual(p,params,data,rv,cf,prior=None,window_photometry=False):
        window=np.array([p[0]+.02*(p[5]-target)-2.,p[0]-2.])
        penalty=[(p[gs.NAMES.index(k)]-mean)/sigma for k,(mean,sigma) in (prior or {}).items()]
        gamma=np.array([params['gamma_kms'][label] for label in rv['instrument']])
        model=params['K_signed_kms']*shape+gamma+.3*(p[5]-100.)
        return np.r_[window,penalty,(rv['rv_kms']-model)/rv['sigma_kms']]

    monkeypatch.setattr(profile.jr,'joint_residual',residual)
    return fit,data,rv


def test_grid_uses_saved_period_and_no_truth_coordinate():
    p=np.zeros(len(gs.NAMES));p[5]=100.
    grid=profile.default_grid({'p':p})
    assert len(grid)==17 and grid[0]==85 and grid[-1]==120
    assert np.allclose(np.diff(grid),35/16)
    assert 100 not in grid  # no automatic center/truth insertion


def test_fixed_period_prior_and_all_rv_nuisances_are_reoptimized(monkeypatch):
    fit,data,rv=oracle(monkeypatch)
    grid=profile.default_grid(fit)
    result=profile.profile_period(fit,data,rv,None,grid,max_nfev=30)
    expected=.0027*(grid-100.)**2
    assert np.all(result['success'])
    assert np.allclose(result['objective'],expected,atol=1e-8)
    for node in result['nodes']:
        P=node['period_days'];fitted=node['fit']
        assert fitted['p'][5]==P
        assert fitted['p'][0]==pytest.approx(2.-.01*(P-100),abs=1e-6)
        assert fitted['rv_parameters']['K_signed_kms']==pytest.approx(3.,abs=1e-6)
        assert fitted['rv_parameters']['gamma_kms']['A']==pytest.approx(1.-.3*(P-100),abs=1e-6)
        assert fitted['chi2_prior']==pytest.approx((P-100.)**2/400.,abs=1e-9)
        assert fitted['objective']==pytest.approx(fitted['chi2_window_data']+fitted['chi2_prior']+fitted['chi2_rv'])
    assert not result['calibration_uncertainty_included']
    assert 'confidence_intervals' not in result
    assert all(any(row['start']=='saved_best' for row in node['attempts']) for node in result['nodes'])
    assert any(row['start']=='previous_node' for row in result['nodes'][-1]['attempts'])


def test_failed_nodes_and_all_attempt_messages_are_retained(monkeypatch):
    fit,data,rv=oracle(monkeypatch)
    original=profile.jr.joint_residual
    def failed(p,*args,**kwargs):
        if p[5]==120.: raise FloatingPointError('retained trial-period failure')
        return original(p,*args,**kwargs)
    monkeypatch.setattr(profile.jr,'joint_residual',failed)
    result=profile.profile_period(fit,data,rv,None,profile.default_grid(fit),max_nfev=30)
    assert result['status']=='completed_with_failed_nodes'
    assert not result['success'][-1] and np.isnan(result['objective'][-1])
    attempts=result['nodes'][-1]['attempts']
    assert len(attempts)==2 and all('retained trial-period failure' in row['message'] for row in attempts)


def test_lower_objective_candidate_retains_full_restart_state(monkeypatch):
    fit,data,rv=oracle(monkeypatch,target=110.,use_prior=False)
    result=profile.profile_period(fit,data,rv,None,profile.default_grid(fit),max_nfev=30)
    assert result['best_candidate_improves_saved']
    best=result['best_candidate']
    assert abs(best['p'][5]-110)<2.
    assert best['objective']<result['baseline']['objective']
    assert best['rv_parameters']['amplitude_mode']=='free_signed'
    assert any(np.array_equal(row['p'],best['p']) for row in result['minima'])


def test_tiny_rv_warm_start_parameters_keep_resolvable_derivatives(monkeypatch):
    fit,data,rv=oracle(monkeypatch)
    fit['rv_parameters']['gamma_kms']={'A':1e-16,'B':-1e-16}
    grid=profile.default_grid(fit)
    result=profile.profile_period(fit,data,rv,None,grid,max_nfev=30)
    assert np.all(result['success'])
    assert np.allclose(result['objective'],.0027*(grid-100.)**2,atol=1e-8)
    assert result['residual_evaluations']>result['optimizer_reported_total_nfev']


def test_physical_amplitude_or_changed_likelihood_is_rejected(monkeypatch):
    fit,data,rv=oracle(monkeypatch)
    other=deepcopy(fit);other['rv_parameters']['amplitude_mode']='dark_primary'
    with pytest.raises(ValueError,match='free_signed'):
        profile.profile_period(other,data,rv,None,profile.default_grid(fit))
    fit['objective']=10000.
    with pytest.raises(ValueError,match='saved objective'):
        profile.profile_period(fit,data,rv,None,profile.default_grid(fit))

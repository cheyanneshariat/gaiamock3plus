"""Checks of assumed spectral perturbations and exact AR(1) likelihood algebra."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaiamock3plus.sample_fit.rvs_blend import analytic_template,composite_spectrum
from gaiamock3plus.sample_fit.rvs_robustness import (extraction_throughput,ar1_noise,whiten_ar1,
    time_variable_composite,fit_known_ar1,assess_fit)


def test_extraction_symmetry_and_infinite_window_limit():
    np.testing.assert_allclose(extraction_throughput([-250,0,250]),
        extraction_throughput([250,0,-250]),rtol=1e-14)
    np.testing.assert_allclose(extraction_throughput([0,500],half_width_mas=10000),1)
    assert extraction_throughput(0)>extraction_throughput(500)>0


def test_stationary_ar1_whitening_matches_inverse_covariance_and_simulation():
    rho=.7
    r=np.array([.5,-1.,.2,2.,-.6])
    covariance=rho**np.abs(np.arange(5)[:,None]-np.arange(5)[None,:])
    np.testing.assert_allclose(np.sum(whiten_ar1(r,rho)**2),r@np.linalg.solve(covariance,r),rtol=1e-14)
    noise=ar1_noise((20000,5),1.,rho,np.random.default_rng(44))
    np.testing.assert_allclose(np.cov(noise,rowvar=False),covariance,atol=.025)
    np.testing.assert_allclose(np.cov(whiten_ar1(noise,rho),rowvar=False),np.eye(5),atol=.03)


def test_time_variable_model_recovers_existing_constant_limit():
    wave=np.linspace(846,870,961)
    pair=(analytic_template(),analytic_template('line_rich'))
    eta=np.array([[0,-100],[0,0],[0,100]])
    velocities=np.tile([12,48],(3,1))
    throughput=np.ones((3,2))
    result=time_variable_composite(wave,pair,velocities,eta,.4,throughput)
    np.testing.assert_allclose(result,composite_spectrum(wave,pair,[12,48],eta,.4),rtol=1e-15)


def test_known_ar1_fit_recovers_two_velocities_and_withholds_featureless_pair():
    wave=np.linspace(846,870,481)
    eta=np.array([[0,-130],[0,0],[0,130]])
    pair=(analytic_template(),analytic_template('line_rich'))
    flux=composite_spectrum(wave,pair,[12,48],eta,.4)
    fit=fit_known_ar1(wave,flux,pair,eta,.4,.7)
    assert fit['status']=='ok'
    np.testing.assert_allclose(fit['rv_kms'],[12,48],atol=1e-5)
    assert np.all(np.linalg.eigvalsh(fit['covariance_kms2'])>0)
    featureless=(pair[0],analytic_template('featureless_wd'))
    flux=composite_spectrum(wave,featureless,[12,48],eta,.4)
    fit=fit_known_ar1(wave,flux,featureless,eta,.4,.7)
    assert fit['status']=='unidentifiable'
    assert fit['covariance_kms2'] is None
    assert fit['rv_kms'] is None
    screen=assess_fit(wave,flux,.01,fit,featureless,eta,.4,noise_rho=.7)
    assert not screen['accepted']
    assert screen['conditional_sigma_kms'] is None

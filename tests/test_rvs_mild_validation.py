"""Independent numerical checks for the mild observed-shape RV sensitivity."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from gaiamock3plus.sample_fit.rvs_mild_validation import (morph_template, geometry, joint_residual,
    fit_joint,assess,exact_fraction,PRIOR_SIGMA,TRUTH_EXTERNAL)
from gaiamock3plus.sample_fit.rvs_observed_templates import composite,fit_pair,screen
from tests.test_rvs_observed_templates import fixture_template


def test_morph_preserves_endpoints_and_linear_flux():
    a=fixture_template();b=fixture_template(center=854.48,width=.07)
    for fraction in (0.,.015,1.):
        t=morph_template(a,b,fraction)
        np.testing.assert_allclose(t.flux,(1-fraction)*a.flux+fraction*b.flux,atol=2e-16)
    with pytest.raises(ValueError):morph_template(a,b,-.1)


def test_external_prior_enters_once_and_independent_noise_has_expected_weight():
    pair=(fixture_template(),fixture_template(center=854.46,width=.07))
    wave=np.linspace(850,858,201);psi=np.array([0.,1.,2.])
    parameters=np.r_[12.,48.,TRUTH_EXTERNAL]
    flux=composite(wave,pair,parameters[:2],geometry(psi,TRUTH_EXTERNAL),.4)
    measurement=TRUTH_EXTERNAL+PRIOR_SIGMA*np.array([1.,-2.,.5])
    residual=joint_residual(parameters,wave,flux,pair,psi,measurement,PRIOR_SIGMA)
    assert len(residual)==flux.size+3
    np.testing.assert_allclose(residual[:-3],0,atol=1e-12)
    np.testing.assert_allclose(residual[-3:],[-1.,2.,-.5],atol=1e-12)


def test_joint_noiseless_recovery_and_covariance_schur_complement():
    pair=(fixture_template(),fixture_template(center=854.46,width=.07))
    wave=np.linspace(850,858,401);psi=np.arange(6)*2*np.pi/6
    flux=composite(wave,pair,[12.,48.],geometry(psi,TRUTH_EXTERNAL),.4)
    joint=fit_joint(wave,flux,pair,psi,TRUTH_EXTERNAL)
    assert joint['status']=='ok'
    np.testing.assert_allclose(joint['rv_kms'],[12.,48.],atol=1e-5)
    cov=np.asarray(joint['solutions'][0]['full_covariance'])
    precision=np.linalg.inv(cov)
    a,b,c=precision[:2,:2],precision[:2,2:],precision[2:,2:]
    np.testing.assert_allclose(joint['covariance_kms2'],np.linalg.inv(a-b@np.linalg.solve(c,b.T)),rtol=1e-9)
    fixed=fit_pair(wave,flux,pair,geometry(psi,TRUTH_EXTERNAL))
    assert np.all(np.diag(cov)[:2]>=np.diag(fixed['covariance_kms2'])*(1-1e-5))


def test_baseline_screen_exactly_matches_old_screen_at_original_ratio():
    pair=(fixture_template(),fixture_template(center=854.46,width=.07))
    wave=np.linspace(850,858,401);eta=np.array([[0.,-160.],[0.,0.],[0.,160.]])
    flux=composite(wave,pair,[12.,48.],eta)
    fit=fit_pair(wave,flux,pair,eta)
    assert assess(wave,flux,pair,eta,.4,fit)==screen(wave,flux,pair,eta,fit)
    other_flux=composite(wave,pair,[12.,48.],eta,.41)
    other_fit=fit_pair(wave,other_flux,pair,eta,.41)
    assert assess(wave,other_flux,pair,eta,.41,other_fit)['chi2']<1e-10


def test_descriptive_binomial_intervals_include_zero_and_all_attempts():
    assert exact_fraction(0,6)['interval95'][0]==0
    assert exact_fraction(6,6)['interval95'][1]==1
    assert exact_fraction(0,0)['fraction'] is None


def test_summary_keeps_unavailable_errors_in_all_attempt_denominator():
    from gaiamock3plus.sample_fit.rvs_mild_validation import summarize
    available=dict(pull=[4.,0.],bias_kms=[.2,0.],screen=dict(accepted=True))
    unavailable=dict(pull=None,bias_kms=None,screen=dict(accepted=False))
    records=[dict(scenario='matched',fixed=entry,joint=entry)
             for entry in (available,unavailable)]
    result=summarize(records)['matched']['fixed']
    assert result['attempted']==2 and result['available']==1 and result['unavailable']==1
    assert result['false_accept_all']['k']==1 and result['false_accept_all']['n']==2
    assert result['false_accept_given_discrepant']['n']==1
    assert result['contained_1p96sigma'][0]['n']==1

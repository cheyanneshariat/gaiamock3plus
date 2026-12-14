from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from gaiamock3plus.sample_fit.lsf_domain_validation import independent_profile, make_star, DOMAINS
from gaiamock3plus import gaiamock_samples as gs

@pytest.mark.parametrize('domain',DOMAINS)
def test_independent_truth_is_positive_and_conserves_full_sample_flux(domain):
    x=np.arange(-10000.,10000.1,.5)
    offset=np.broadcast_to(x,(2,2,len(x)))
    p=independent_profile(offset,1.36,np.array([1,2]),np.array([-.5,.8]),np.array([0,7]),np.ones((2,2))*.23,domain)
    assert np.all(np.isfinite(p)) and np.all(p>=0)
    expected = 1. - (.025 * (1. - 2*np.arctan(10000./180.)/np.pi) if domain in ("wing", "combined") else 0.)
    np.testing.assert_allclose(np.trapz(p,x,axis=-1)/gs.PIX,expected,atol=3e-5)

def test_time_ccd_phase_dependencies_cannot_be_one_static_fov_profile():
    x=np.broadcast_to(np.linspace(-150,150,31),(2,2,31))
    for domain in ('time','ccd','phase'):
        p=independent_profile(x,1.48,np.ones(2),np.array([0,.2]),np.array([0,7]),np.array([[0.,.25],[.5,.75]]),domain)
        assert np.max(np.abs(p-p[0,0]))>1e-4

def test_independent_seed_streams_reproduce_without_reusing_noise():
    a,ta=make_star(1.48,321,'a','combined',8)
    b,tb=make_star(1.48,321,'b','combined',8)
    c,tc=make_star(1.48,322,'c','combined',8)
    np.testing.assert_array_equal(a['data']['counts'],b['data']['counts'])
    assert not np.array_equal(a['data']['counts'],c['data']['counts'])
    assert ta==tb

def test_sigma_underestimate_is_explicit_and_does_not_change_counts():
    a,_=make_star(1.48,321,'a','wing',8)
    b,t=make_star(1.48,321,'a','wing',8,variance_scale=.8)
    np.testing.assert_array_equal(a['data']['counts'],b['data']['counts'])
    np.testing.assert_allclose(b['data']['sigma'],.8*a['data']['sigma'])
    assert t['variance_scale']==.8

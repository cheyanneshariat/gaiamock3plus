import numpy as np
import pytest
from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import rv_experiment as experiment
from gaiamock3plus.sample_fit.readiness_validation import thiele_innes


@pytest.mark.parametrize('a0,label,beta',[(1.5,'nominal',0.),(.2,'weak_orbit_g0',0.),(1.5,'luminous_inner',.15)])
def test_rv_injection_obeys_kepler_and_photocenter_relation(a0,label,beta):
    A,B,F,G=thiele_innes(a0,.4,1.1,.7)
    truth=dict(a0=a0,plx=5.,P=400.,phi_p=.8,eccentricity=.3,A=A,B=B,F=F,G=G)
    case=dict(id=label,case_seed=123,geometry=0,n_rv=24,sigma_kms=.7,inner_mass_fraction=.4,inner_light_fraction=beta,trend=0.)
    data=dict(t=np.linspace(-2.4,2.4,30))
    rv,physical=experiment.make_rvs(case,data,truth,gm.read_in_C_functions())
    mass=physical['primary_mass_msun']+physical['secondary_mass_msun']
    assert mass==pytest.approx(1.3)
    assert physical['relative_semimajor_au']**3/(400/365.25)**2==pytest.approx(mass)
    assert physical['relative_semimajor_au']*5*abs(physical['inner_mass_fraction']-physical['inner_light_fraction'])==pytest.approx(a0)
    assert np.isfinite(rv['rv_kms']).all()
    if a0==.2: assert physical['inner_light_fraction']>.3


def test_extended_case_design_keeps_targeted_alias_explicit():
    cases=experiment.design()
    assert len(cases)==18 and len({c['id'] for c in cases})==18
    assert any(c['id']=='photocenter_cancellation_alias' for c in cases)

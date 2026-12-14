import numpy as np
import pytest

from gaiamock3plus.sample_fit.dr4_isolated_window import IsolatedWindowDR4


@pytest.mark.parametrize("wc,n,g", [("wc1",18,14.5),("wc2",12,17.5)])
def test_isolated_window_geometry_and_flux(wc,n,g):
    model=IsolatedWindowDR4(wc)
    x=(np.arange(n)[None,:]-(n-1)/2)*58.933
    info=dict(row=3,ccd=4,fov=1,mu=800,year=2017.3,g_mag=g,nu=1.48,rate=-.5,
              ac_offset=.1,ci=590.,pitch=58.933)
    al=model.register(x,2.3,**info)
    m=model.expected_counts(x,al,15000.,100.,**info)
    h=model.profile.evaluate(x-2.3,row=3,ccd=4,fov=1,mu=800,year=2017.3,g=g,nu=1.48)
    np.testing.assert_allclose(m,100+15000*h,atol=1e-5)
    np.testing.assert_allclose(model.expected_counts(x+1000,al+1000,15000.,100.,**info),m)
    assert model.within_fitted_range(g,1.48,2017.3)
    assert not model.within_fitted_range(22.,1.48,2017.3)
    assert model.visit_halfwidth(g,1.48,.95)>model.visit_halfwidth(g,1.48)>0
    with pytest.raises(ValueError):
        model.register(x[:,:-1],2.3,**info)
    with pytest.raises(ValueError):
        model.expected_counts(x,al,-1,100,**info)
    with pytest.raises(ValueError):
        model.register(x,2.3,**dict(info,row=4,ccd=9))

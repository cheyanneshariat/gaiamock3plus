"""Verify calibrated AC motion in the regular gaiamock3+ window path."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit.dr4_motion_psf import CalibratedBrightWindowPSF
from gaiamock3plus.sample_fit.dr4_psf import BrightWindowPSF
from gaiamock3plus.sample_fit.window_holdout import select_windows


class MeanCounts:
    def poisson(self,value):
        return np.asarray(value).copy()

    def normal(self,size):
        return np.zeros(size)


def test_flux_conservation_and_blur():
    p=CalibratedBrightWindowPSF()
    zz,xx=np.mgrid[-18:19,-16:17]
    x=np.repeat(((xx-.27)*58.933)[None],2,axis=0)
    z=np.repeat(((zz+.39)*176.8)[None],2,axis=0)
    k=dict(row=3,ccd=5,fov=1,mu=947.,year=2017.4,nu=1.44,g_mag=12.1)
    h=p.evaluate(x,z,gate=0,ac_rate=[0.12,0.91],**k)
    np.testing.assert_allclose(h.sum((1,2)),1.,atol=2e-6)
    w=(h*z*z).sum((1,2))
    assert w[1] > w[0]*1.3
    np.testing.assert_allclose(
        p.evaluate(x,z,gate=7,ac_rate=.5,**k),
        BrightWindowPSF().evaluate(x,z,gate=7,**k),
    )


def test_render_and_replay():
    r=CalibratedBrightWindowPSF()
    t=np.array([-.6,.2,.8,1.])
    psi=np.array([.1,.6,1.8,2.2])
    pf,pfa=np.sin(7*t),np.cos(7*t)
    ast=np.array([0.,0.,5.,2.,-3.])
    companion=dict(dra=380.,ddec=-94.,pmra_rel=0.,pmdec_rel=0.,flux_ratio=.45)
    d=dict(row=3,ccd=[3,5],fov=[1,2,2,1],gate=[0,7,11,12],mu=950.,ac_rate=[.2,.8,-.4,.6])
    args=(t,psi,pf,ast,(0*t,0*t),companion,11.8,MeanCounts())
    kw=dict(window="2d",dr4_response=r,colours=(1.44,1.38),pf_ac=pfa,source_electrons=6.e4)
    windows=gs.simulate_windows(*args,detector=d,**kw)
    p=np.zeros(len(gs.NAMES))
    p[:5]=ast
    p[5]=400
    p[[12,13,16]]=[380.,-94.,np.log10(.45)]
    p[17:19]=[np.log10(windows["n_counts"]),float(windows["background"])]
    lib=gm.read_in_C_functions()
    y=gs.model_counts(p,windows,lib)
    np.testing.assert_allclose(y,windows["counts"],rtol=2e-8,atol=2.e-5)
    mask=np.array([True,False,False,True])
    subset=select_windows(windows,mask)
    np.testing.assert_allclose(gs.model_counts(p,subset,lib),y[mask],rtol=2e-8,atol=2.e-5)
    with pytest.raises(ValueError,match="AC rate"):
        gs.simulate_windows(*args,detector={k:v for k,v in d.items() if k!="ac_rate"},**kw)


def test_attach_sheared_measured_stamps():
    response=CalibratedBrightWindowPSF()
    n=2
    z,x=np.mgrid[:12,:18]
    actual_x=(x-8.25)*58.933 + .15*z
    actual_z=(z-5.6)*176.8 - .18*x
    stamps=np.broadcast_to(0.,(n,1,12,18))
    detector=dict(row=[2,3],ccd=[[6],[5]],fov=[1,2],mu=[900.,1010.],gate=[0,12],ac_rate=[.3,-.7])
    native=dict(counts=stamps,sigma=np.ones_like(stamps),window="2d",x=np.broadcast_to(actual_x[0],(n,1,18)),
                z=np.broadcast_to(actual_z[:,0],(n,1,12)),pixel_al_coordinates=np.broadcast_to(actual_x,stamps.shape),
                pixel_ac_coordinates=np.broadcast_to(actual_z,stamps.shape),
                t=np.array([0.,1.]),psi=np.array([.3,1.]),plx_factor=np.array([.5,.4]),plx_factor_ac=np.array([.5,.4]))
    attached=response.attach(native,detector,(1.48,1.45),(11.75,12.15))
    p=np.zeros(len(gs.NAMES))
    p[5]=500.
    p[gs.NAMES.index("log10_f")]=-np.inf
    lib=gm.read_in_C_functions()
    obs=gs.model_counts(p,attached,lib)
    instrument=attached["dr4_instrument"]
    expected=response.evaluate(np.broadcast_to(actual_x,(n,12,18)),np.broadcast_to(actual_z,(n,12,18)),
                **{k:instrument[k][:,0] for k in instrument.dtype.names},nu=1.48,g_mag=11.75)
    np.testing.assert_allclose(obs[:,0],expected,rtol=0,atol=1e-14)
    select=np.array([False,True])
    np.testing.assert_allclose(gs.model_counts(p,select_windows(attached,select),lib),obs[select])
    rectangular=response.attach({k:v for k,v in native.items() if not k.startswith("pixel_")},
                                detector,(1.48,1.45),(11.75,12.15))
    assert abs(gs.model_counts(p,rectangular,lib)-obs).max()>.001
    with pytest.raises(ValueError,match="increasing"):
        response.attach(dict(native,pixel_ac_coordinates=native["pixel_ac_coordinates"][:,:,::-1]),
                        detector,(1.48,1.45),(11.75,12.15))

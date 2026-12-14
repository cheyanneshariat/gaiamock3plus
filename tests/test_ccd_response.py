from dataclasses import replace

import numpy as np
import pytest
from gaiamock3plus import ALData, ResolvedComponent, fit_ccd_response
from gaiamock3plus.gaiamock_orbits import SearchOptions

def example():
    rng = np.random.default_rng(41)
    t = np.sort(rng.uniform(-2.5, 2.5, 93))
    psi = rng.uniform(-np.pi, np.pi, len(t))
    ids = 10**18 + np.arange(len(t))
    sep = 600*np.sin(psi)
    template = np.sin(3*psi)
    measured = np.sin(7*psi)
    noise = rng.normal(size=len(t))*.04
    y = (np.sin(psi)*np.sin(2*np.pi*t*365.25/158)
         +.4*np.cos(psi)*np.cos(2*np.pi*t*365.25/158)+measured+noise)
    d = ALData(t, psi, np.cos(6*t), y, np.full(len(t), .04),
               time_reference=dict(time_scale="TCB",reference_epoch_jd=2457936.875))
    return (ResolvedComponent(10**18,ids,d,dict(zip(ids,template))),
            dict(zip(ids,sep)),dict(zip(ids[::-1],measured[::-1])))


def test_aligned_prediction():
    star,sep,shift=example()
    mask=np.arange(len(sep))%5!=0
    opts=SearchOptions(backend='native',max_grid_size=1200)
    r=fit_ccd_response(star,sep,measured_mas=shift,mask=mask,options=opts)
    f=r['fit']
    assert r['model']==('measured',0)
    assert f.orbits[0].period_days==pytest.approx(158,abs=.5)
    assert f.n_parameters==13
    assert np.array_equal(f.mask,mask)
    assert r['red']==pytest.approx(f.chi2_al/(mask.sum()-13))
    assert r['test_rms']<1.5
    changed=replace(star,data=replace(star.data,ast_obs=star.data.ast_obs+10*(~mask)))
    x=fit_ccd_response(changed,sep,measured_mas=shift,mask=mask,options=opts)
    assert x['fit'].bic==pytest.approx(f.bic)
    assert x['test_rms']>100


def test_keys():
    star,sep,shift=example()
    for bad in [{123:0},{float(star.transit_id[0]):1},{star.transit_id[1]:np.nan}]:
        with pytest.raises(ValueError):
            fit_ccd_response(star,sep,measured_mas=bad)
    with pytest.raises(ValueError):
        fit_ccd_response(star,{})
    with pytest.raises(ValueError):
        fit_ccd_response(star,sep,mask=np.ones(len(sep),int))


def test_duplicate():
    star,sep,shift=example()
    r=fit_ccd_response(star,sep,simulated_mas={},options=SearchOptions(backend='native',max_grid_size=800))
    assert 'simulated' in r['skipped']
    assert 'simulated+catalog' in r['skipped']

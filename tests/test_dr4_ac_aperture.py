"""Tests of the native WC2 two-source aperture likelihood."""

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.dr4_epoch_image import read_epoch_images
from gaiamock3plus.sample_fit.dr4_ac_aperture import AC_PITCH_MAS, attach_ac_response, decode_shape, sample_area
from gaiamock3plus.sample_fit.dr4_line_response import DetectorLineLSF
from gaiamock3plus.sample_fit.window_holdout import select_windows
from test_epoch_image import arguments, native_rows


def test_native_aperture_reader_retains_clipped_electrons_and_sky_area():
    image, astro = native_rows(ccd_row=4, wc2=True)
    image['shape_af'] = np.array([11, 86, -110, -1] + [11] * 8, dtype=np.int8)
    image['transit_acq_flags'] = 0x2020
    image['transit_proc_flags'] = 0x06B4
    samples = np.ma.array(np.r_[image['af19_samples'], np.nan])
    for i in range(7):
        samples[6 + 12*i + 3] = np.ma.masked
    samples[-1] = np.ma.masked
    image['af19_samples'] = samples
    image['ccd_proc_flags'][2] = astro['ccd_proc_flags'][2] = 0x0210
    image['ccd_proc_flags'][2+10] = 0x40
    image['ccd_proc_flags'][4] = 0x0080  # Suspected cosmic: keep the veto.
    astro['mu'] = np.arange(10) + 800.
    astro['ac_rate'] = -.2
    kwargs = arguments(window_class='wc2')
    assert not read_epoch_images([image], [astro], **kwargs)['sources']
    native = read_epoch_images([image], [astro], native_apertures=True, **kwargs)['sources'][image['source_id']]
    assert list(native['ccd_index']) == [2, 3, 5, 6, 7, 8]
    width = [12, 7, 3, 0] + [12] * 8
    lower = [-6, -1, 3, -6] + [-6] * 8
    np.testing.assert_allclose(sample_area(native)[0, 0], np.array(width) / 12)
    np.testing.assert_allclose(native['ac_aperture_lower_mas'][0, 0],
                               native['sample_ac_coordinates'][0, 0] + AC_PITCH_MAS*np.array(lower))
    np.testing.assert_allclose(native['background'][0, 0], np.array(width) * 12.)
    np.testing.assert_allclose(native['dr4_ac_pixel'], np.array(native['ccd_index']) + 800)
    assert native['counts'][0, 0, 3] == 0.
    assert native['sigma'][0, 0, 3] == 1.
    assert native['counts'][0, 0, 2] == samples[8]
    with pytest.raises(ValueError, match='beyond'):
        decode_shape([236])


def test_direct_two_component_prediction_fit_and_holdout():
    response = DetectorLineLSF("wc2", version=2)
    n = 32
    t = np.linspace(-2, 2, n)
    psi = 1.27*np.arange(n)
    sin, cos = np.sin(psi), np.cos(psi)
    pf, pz = np.sin(5.9*t), np.cos(5.9*t)
    p = np.zeros(len(gs.NAMES))
    p[:5] = [2., -3., 7., -4., 10.]
    p[5] = 410.
    p[12:19] = [-430., 260., 5., -7., np.log10(.46), 3.4, 174.]
    p[gs.NAMES.index('dplx')] = 3.7
    e = p[0] + p[3]*t
    north = p[1] + p[4]*t
    al0 = e*sin + north*cos + p[2]*pf
    ac0 = -e*cos + north*sin + p[2]*pz
    e2, n2 = e + p[12] + p[14]*t, north + p[13] + p[15]*t
    al1 = e2*sin + n2*cos + (p[2]+3.7)*pf
    ac1 = -e2*cos + n2*sin + (p[2]+3.7)*pz
    x = al0[:, None, None] + (np.arange(12)-5.4)*gs.PIX
    z = ac0[:, None, None] + np.broadcast_to(np.linspace(-190, 290, n)[:,None,None], x.shape)
    crop = np.array([11, 11, 86, 86, 86, 86, 6, 6, 6, 6, 11, -1], dtype=np.int8)
    lo,hi,valid = decode_shape(crop)
    area = (hi-lo)/(12*AC_PITCH_MAS)
    d = dict(t=t, psi=psi, x=x, counts=np.zeros_like(x), sigma=np.full_like(x,12.),
             background=(p[18]*area)[None,None,:], plx_factor=pf, plx_factor_ac=pz,
             ac_aperture_lower_mas=z+lo, ac_aperture_upper_mas=z+hi, window='1d', n_samples=12,
             transit_id=(1 << 57)+np.arange(n,dtype=np.int64)*(1 << 17))
    info = dict(row=3, ccd=5, fov=1+np.arange(n)%2, mu=900, gate=0)
    colour, mag = (1.48,1.32), (17.3,18.14)
    for missing in (None, (1.4, np.nan), (1.4, -1.5), np.ma.array(colour, mask=[False, True])):
        with pytest.raises(ValueError, match='two positive finite effective wavenumbers'):
            response.attach(d, info, missing, mag)
    raw = d
    d = attach_ac_response(response.attach(raw, info, colour, mag))
    assert d['dr4_ac_colour_clipped'] == (False, False)
    clipped = attach_ac_response(response.attach(raw, info, (colour[0], 0.9), mag))
    assert clipped['dr4_ac_colour_clipped'] == (False, True)
    with pytest.raises(ValueError, match='two positive finite effective wavenumbers'):
        attach_ac_response(dict(d, nu=None))
    kw = dict(row=3, ccd=5, fov=info['fov'], mu=900)
    def component(al, ac, nu, g):
        rel = (x-al[:,None,None])[:,0,:]
        line = response.evaluate(rel, **kw, year=t+2017.5, nu=nu, g=g)
        frac = d['dr4_ac_response'].prepare(**{key:kw[key] for key in ('row','ccd','fov')}, nu=nu)
        acc = frac.fraction(rel, (z-ac[:,None,None]+lo)[:,0], (z-ac[:,None,None]+hi)[:,0])
        return (line*acc)[:,None,:]
    expected = 10**p[17]*(component(al0,ac0,colour[0],mag[0])
                           + .46*component(al1,ac1,colour[1],mag[1])) + p[18]*area
    core = gm.read_in_C_functions()
    wrong_colour = attach_ac_response(response.attach(raw, info, tuple(reversed(colour)), mag))
    assert np.max(np.abs(gs.model_counts(p, wrong_colour, core)-expected)) > 1.0
    np.testing.assert_allclose(gs.model_counts(p,d,core),expected,rtol=2e-7,atol=1e-5)
    np.testing.assert_array_equal(expected[...,~valid],0.)
    # Make the inactive sample obviously different. It must carry no weight in
    # either the linear per-window photometry or the nonlinear likelihood.
    d['counts']=expected.copy()
    d['counts'][...,~valid] = 500000.
    assert gs.sample_residual(p,d,core).size == n*valid.sum()
    profiled = gs._profile_window_photometry(p,d,core)
    np.testing.assert_allclose(profiled['counts'],10**p[17],rtol=1e-7)
    np.testing.assert_allclose(profiled['background'],p[18],rtol=1e-7)
    tr = np.arange(n)%3 != 0
    train,test = [select_windows(d,k) for k in (tr,~tr)]
    start = dict(zip(gs.NAMES,p))
    start.update(ra=1.5, dra=-428., ddec=258., log10_f=np.log10(.44))
    fit = gs.fit_samples(train,start,core,orbit=False,fit_dplx=True,window_photometry=True,max_nfev=200)
    assert fit['success']
    assert fit['n'] == tr.sum()*valid.sum()
    assert fit['n_profiled'] == 2*tr.sum()
    assert fit['chi2'] < 1e-7
    assert abs(fit['p'][gs.NAMES.index("dplx")]-3.7) < .01
    np.testing.assert_allclose(gs.fitted_counts(fit,train,core),expected[tr],rtol=2e-6,atol=1e-4)
    np.testing.assert_allclose(gs.sample_residual(fit['p'],test,core,window_photometry=True),
                               0.,atol=2e-6)
    with pytest.raises(ValueError, match='fit_samples'):
        gs.window_centroids(d)

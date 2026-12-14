"""Numerical shift and likelihood checks; fixture spectra are synthetic."""
from pathlib import Path
import sys
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaiamock3plus.sample_fit.rvs_observed_templates import (ObservedTemplate,shifted_template,
    composite,fit_pair,screen,load_template,C_KMS)


def fixture_template(center=854.444,width=.05):
    wave=846.+np.arange(2401)*.01
    flux=1-.5*np.exp(-.5*((wave-center)/width)**2)
    return ObservedTemplate('synthetic_fixture',wave,flux,np.full(len(wave),.001),{},CubicSpline(wave,flux,extrapolate=False))


def test_no_second_convolution_at_zero_velocity():
    t=fixture_template();np.testing.assert_allclose(shifted_template(t,t.wave_nm,0),t.flux,atol=1e-15)
    with pytest.raises(ValueError,match='support'):
        shifted_template(t,t.wave_nm,100.)


def test_doppler_shift_sign_and_scale_without_extrapolation():
    t=fixture_template();wave=854.444*np.exp(np.linspace(-100,100,4001)/C_KMS)
    flux=shifted_template(t,wave,25.)
    v=C_KMS*np.log(wave/854.444)
    assert abs(v[np.argmin(flux)]-25)<.05


def test_convention_gate_runs_before_reading_any_template(tmp_path):
    with pytest.raises(ValueError,match='vacuum/rest-frame'):
        load_template('unused.xml',wavelength_medium='air',reference_frame='rest')
    with pytest.raises(ValueError,match='vacuum/rest-frame'):
        load_template('unused.xml',wavelength_medium='vacuum',reference_frame='observed')
    from astropy.table import Table
    from astropy.io.votable import from_table
    from astropy.io.votable.tree import Param
    t=fixture_template()
    data=Table(dict(wavelength=t.wave_nm,flux=t.flux,flux_error=t.flux_error))
    data['wavelength'].unit='nm'
    vot=from_table(data)
    header=vot.get_first_table()
    header.params.append(Param(vot,name='source_id',datatype='long',value=123))
    path=tmp_path/'wrong_source.xml'
    vot.to_xml(str(path))
    with pytest.raises(ValueError,match='requested source ID'):
        load_template(path,wavelength_medium='vacuum',reference_frame='rest',expected_source_id='456')


def test_noiseless_fixed_observed_shape_fit_recovers_known_velocities():
    pair=(fixture_template(),fixture_template(center=854.46,width=.07))
    wave=847.+np.arange(1101)*.02
    eta=np.array([[0.,-160.],[0.,0.],[0.,160.]])
    flux=composite(wave,pair,[12.,48.],eta)
    fit=fit_pair(wave,flux,pair,eta)
    assert fit['status']=='ok'
    np.testing.assert_allclose(fit['rv_kms'],[12.,48.],atol=1e-5)
    assert np.all(np.linalg.eigvalsh(fit['covariance_kms2'])>0)
    assert screen(wave,flux,pair,eta,fit)['accepted']

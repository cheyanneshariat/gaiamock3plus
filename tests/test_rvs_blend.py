"""Bounded synthetic-spectrum checks; no Gaia release calibration claim."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaiamock3plus.sample_fit.rvs_blend import (SyntheticTemplate, analytic_template, template_flux,
    composite_spectrum, fit_single_velocity, fit_two_velocities, C_KMS)


def test_doppler_and_geometric_sign_with_equal_true_rvs():
    line = SyntheticTemplate('one', (854.44,), (.5,), (6.,))
    wave = 854.44 * np.exp(np.linspace(-100, 100, 4001) / C_KMS)
    velocity = C_KMS * np.log(wave / 854.44)
    base = template_flux(wave, line, 15.)
    assert abs(velocity @ (1 - base) / np.sum(1 - base) - 15.) < 1e-6
    # Positive real-minus-assumed AL moves a contaminating line blueward.
    mixed = composite_spectrum(wave, (line, line), (15., 15.), [[0., 100.]], 1.)[0]
    centroid = velocity @ (1 - mixed) / np.sum(1 - mixed)
    assert abs(centroid - (15. - 14.6 / 2)) < 1e-5


def test_gaussian_instrument_preserves_line_area_and_broadens():
    wave = 854.44 * np.exp(np.linspace(-150, 150, 6001) / C_KMS)
    line = SyntheticTemplate('one', (854.44,), (.5,), (6.,))
    a = 1 - template_flux(wave, line, resolving_power=11500.)
    b = 1 - template_flux(wave, line, resolving_power=1e8)
    v = C_KMS * np.log(wave / 854.44)
    assert np.isclose(np.sum(a), np.sum(b), rtol=1e-10)
    variance = np.sum(v**2 * a) / np.sum(a)
    expected = 6.**2 + (C_KMS / (11500 * 2 * np.sqrt(2 * np.log(2))))**2
    assert np.isclose(variance, expected, rtol=1e-10)
    assert max(a) < max(b)


def test_throughput_and_rvs_ratio_are_explicit_and_degenerate_in_product():
    wave = np.linspace(849, 869, 801)
    pair = (analytic_template(), analytic_template('line_rich'))
    a = composite_spectrum(wave, pair, (10., 25.), [[0., 80.]], .2, throughput=(1., .5))
    b = composite_spectrum(wave, pair, (10., 25.), [[0., 80.]], .1)
    np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match='throughput'):
        composite_spectrum(wave, pair, (10., 25.), [[0., 80.]], .2, throughput=(0., 0.))


def test_featureless_light_dilution_preserves_single_template_rv():
    wave = np.linspace(846, 870, 961)
    pair = (analytic_template(), analytic_template('featureless_wd'))
    eta = np.array([[0., -120.], [0., 120.]])
    flux = composite_spectrum(wave, pair, (17., -55.), eta, .4)
    out = fit_single_velocity(wave, flux, .01, pair[0], grid_size=41)
    assert all(row['status'] == 'ok' for row in out)
    np.testing.assert_allclose([row['rv_kms'] for row in out], 17., atol=1e-4)
    double = fit_two_velocities(wave, flux, .01, pair, eta, .4, starts=((0., 0.), (30., 50.)))
    assert double['status'] == 'unidentifiable'
    assert double['rv_kms'] is None
    assert double['covariance_kms2'] is None
    assert double['solutions'][0]['rank'] == 1


def test_known_multiscan_geometry_recovers_two_constant_velocities():
    wave = np.linspace(846, 870, 961)
    pair = (analytic_template(), analytic_template('line_rich'))
    eta = np.column_stack((np.zeros(5), [-160., -80., 0., 80., 160.]))
    flux = composite_spectrum(wave, pair, (12., 43.), eta, .35)
    result = fit_two_velocities(wave, flux, .01, pair, eta, .35,
                                starts=((0., 30.), (30., 60.)))
    assert result['status'] == 'ok'
    np.testing.assert_allclose(result['rv_kms'], (12., 43.), atol=1e-4)
    assert np.all(np.linalg.eigvalsh(result['covariance_kms2']) > 0)


def test_invalid_bins_must_be_explicitly_masked_by_caller():
    with pytest.raises(ValueError, match='mask invalid'):
        fit_single_velocity(np.linspace(846, 870, 20), np.full(20, np.nan), .01, analytic_template())
    with pytest.raises(ValueError, match='sigma'):
        fit_single_velocity(np.linspace(846, 870, 20), np.ones(20), 0., analytic_template())

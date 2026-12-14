from types import SimpleNamespace

import numpy as np
import pytest

from gaiamock3plus.gaiamock_blends import _harmonic_record, epochs_from_arrays, orbit_security_failures
from gaiamock3plus.gaiamock_dr4_screen import needs_rv_vetting, v2_epoch_calibration


def test_v2_calibration_preserves_multi_peak_epochs():
    raw_errors = np.array([.08, .12])
    cal = v2_epoch_calibration(17., np.nan, lambda g, c: (1.5, 9))
    d = epochs_from_arrays([0., 1.], [1., 2.], [.1, .2], [0., 1.], raw_errors,
                           transit_id=[123, 456], multipeak=[0, 1], v2_calibration=cal)
    np.testing.assert_allclose(d['ast_err'], [.12, .18])
    np.testing.assert_equal(raw_errors, [.08, .12])
    np.testing.assert_equal(d['transit_id'], [123, 456])
    np.testing.assert_equal(d['multipeak'], [False, True])
    assert d['v2_error_origin'] == 'grid_g_only'
    with pytest.raises(ValueError, match='one known flag'):
        epochs_from_arrays([0.], [1.], [.1], [0.], [.1], multipeak=[np.nan])


def test_unsupported_grid_and_high_mass_function_without_color():
    cal = v2_epoch_calibration(25., np.nan, lambda g, c: (np.nan, 0))
    assert cal.origin == 'unity_unsupported'
    np.testing.assert_equal(cal.apply([.2]), [.2])
    assert needs_rv_vetting('', 1., np.nan, np.nan)
    assert not needs_rv_vetting('', .99, np.nan, np.nan)
    assert not needs_rv_vetting('', np.inf, np.nan, np.nan)
    assert not needs_rv_vetting('', 1., 1.4, np.nan)
    assert needs_rv_vetting('WD_or_dark', .1, 1.4, 20.1)
    assert needs_rv_vetting('NS_candidate', .8, 1.4, np.nan)


def test_secure_rejects_a_significant_but_bad_fit_at_the_period_bound():
    orbit = dict(variant='pull_lin_prior', period_days=1017.58,
                 chi2_nu=1290.3, period_at_bound=True)
    assert orbit_security_failures(orbit, [orbit], detected=True, span_days=1900.) == (
        'poor_fit', 'period_at_search_bound')
    good = dict(orbit, chi2_nu=1.25, period_at_bound=False)
    assert not orbit_security_failures(good, [good], detected=True, span_days=1900.)
    assert orbit_security_failures(good, [good], detected=True, span_days=1900.,
                                   error_origin='unity_unsupported') == ('uncalibrated_epoch_errors',)


def test_secure_requires_a_plain_orbit_to_agree_with_the_harmonic_period():
    orbit = dict(variant='harmonic', period_days=245., chi2_nu=1.2, period_at_bound=False)
    unrelated = dict(variant='plain', period_days=310., ok=True)
    assert orbit_security_failures(orbit, [unrelated], detected=True, span_days=1800.) == (
        'unconfirmed_harmonic',)
    same_period = dict(unrelated, period_days=246.)
    assert not orbit_security_failures(orbit, [same_period], detected=True, span_days=1800.)


def test_harmonic_record_keeps_period_and_eccentricity_boundaries_distinct():
    fit = SimpleNamespace(valid=True, covariance_names=(), n_parameters=16, chi2=80.,
                          orbit_parameters=[dict(period_days=1017.58, eccentricity=.85, a0_mas=1.,
                                                 inclination_deg=90., argument_periastron_radians=.5,
                                                 node_radians=1., tp_days=10.)],
                          boundary_parameters=('orbit0:eccentricity:upper',), parameters={})
    assert not _harmonic_record({'best':fit}, 50)['period_at_bound']
    fit.boundary_parameters += ('orbit0:log_period:upper',)
    assert _harmonic_record({'best':fit}, 50)['period_at_bound']

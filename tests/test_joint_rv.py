"""Small native-RV/equation tests and a joint Gaussian window oracle."""
import numpy as np
import pytest
from scipy.optimize import brentq

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import joint_rv as jr

REFERENCE = dict(time_scale='TCB', reference_epoch_jd=2457936.875)


@pytest.fixture(scope='module')
def cf():
    return gm.read_in_C_functions()


def thiele(a0=1.5, node=.8, w=.6, inc=1.):
    A = a0 * (np.cos(w) * np.cos(node) - np.sin(w) * np.sin(node) * np.cos(inc))
    B = a0 * (np.cos(w) * np.sin(node) + np.sin(w) * np.cos(node) * np.cos(inc))
    F = -a0 * (np.sin(w) * np.cos(node) + np.cos(w) * np.sin(node) * np.cos(inc))
    G = -a0 * (np.sin(w) * np.sin(node) - np.cos(w) * np.cos(node) * np.cos(inc))
    return A, B, F, G


def p_vector(P=400., phi=.7, ecc=.3):
    p = np.zeros(len(gs.NAMES))
    p[2], p[5], p[6], p[7], p[16] = 5., P, phi, ecc, np.log10(.3)
    p[8:12] = thiele()
    return p


def rv_data(n=48):
    return dict(t_day=np.linspace(-500., 700., n), rv_kms=np.zeros(n), sigma_kms=np.full(n, .4),
                instrument=np.where(np.arange(n) % 2, 'B', 'A'), component='primary', source='simulation',
                contamination_status='clean', calibration_status='declared_simulation',
                velocity_frame='barycentric', **REFERENCE)


def rv_params(p, K=23., trend=.8):
    return dict(amplitude_mode='free_signed', K_signed_kms=K, gamma_kms={'A': 8., 'B': -4.},
                trend_kms_yr=trend, w_anchor=jr._campbell(p)[2], node_sign=0, jitter_kms=0., time_reference=REFERENCE)


def test_native_rv_equation_and_periastron_phase_convention(cf):
    p = p_vector(ecc=.7)
    rv = rv_data(n=13)
    params = rv_params(p, trend=0)
    prediction = jr.predict_rv(p, rv, params, cf)
    mean = 2 * np.pi * rv['t_day'] / p[5] - p[6]
    eccentric = np.array([brentq(lambda E: E - p[7] * np.sin(E) - M, M - p[7] - 1e-8, M + p[7] + 1e-8) for M in mean])
    true_anomaly = 2 * np.arctan2(np.sqrt(1 + p[7]) * np.sin(eccentric / 2), np.sqrt(1 - p[7]) * np.cos(eccentric / 2))
    gamma = np.where(rv['instrument'] == 'A', 8., -4.)
    expected = 23 * (np.cos(true_anomaly + .6) + p[7] * np.cos(.6)) + gamma
    assert np.allclose(prediction, expected, atol=1e-7)


def test_node_and_photocenter_signed_amplitude_ambiguity_is_explicit(cf):
    p, rv = p_vector(), rv_data()
    params = rv_params(p, trend=0)
    first = jr.predict_rv(p, rv, params, cf)
    equivalent = dict(params, w_anchor=params['w_anchor'] + np.pi, K_signed_kms=-params['K_signed_kms'])
    assert np.allclose(jr.predict_rv(p, rv, equivalent, cf), first, atol=1e-8)
    reverse = jr.predict_rv(p, rv, dict(params, K_signed_kms=-params['K_signed_kms']), cf)
    gamma = np.where(rv['instrument'] == 'A', 8., -4.)
    assert np.allclose(first + reverse, 2 * gamma, atol=1e-8)


def test_common_time_zero_and_reference_conversion(cf):
    p, rv = p_vector(), rv_data()
    params = rv_params(p, trend=0)
    original = jr.predict_rv(p, rv, params, cf)
    shifted_p = p.copy()
    shifted_p[6] -= 2 * np.pi * 100 / p[5]
    shifted = dict(rv, t_day=rv['t_day'] - 100, reference_epoch_jd=REFERENCE['reference_epoch_jd'] + 100)
    shifted_params = dict(params, time_reference=dict(REFERENCE, reference_epoch_jd=REFERENCE['reference_epoch_jd'] + 100))
    assert np.allclose(jr.predict_rv(shifted_p, shifted, shifted_params, cf), original, atol=1e-8)
    assert gm.rescale_times_astrometry(np.array([REFERENCE['reference_epoch_jd']]), 'dr4')[0] == 0
    with pytest.raises(ValueError, match='reference epoch'):
        jr.validate_rvs(shifted, REFERENCE)


@pytest.mark.parametrize('change', [dict(contamination_status='blended'), dict(source='gaia_rvs', calibration_status='unknown'),
                                   dict(velocity_frame='unknown'), dict(time_scale='UTC')])
def test_unknown_or_contaminated_velocities_are_rejected(change):
    with pytest.raises(ValueError):
        jr.validate_rvs(dict(rv_data(), **change), REFERENCE)


def test_fixed_jitter_and_physical_primary_units(cf):
    rv = rv_data()
    data = jr.validate_rvs(rv, REFERENCE, {'A': .3, 'B': .5})
    assert np.allclose(data['sigma_effective_kms'][rv['instrument'] == 'A'], .5)
    p = p_vector(P=365.25, ecc=0)
    p[8:12] = thiele(a0=5., inc=np.pi / 2)
    assert np.isclose(jr.physical_primary_amplitude(p), 2 * np.pi * jr.AU_KM / (365.25 * jr.DAY_S), rtol=1e-12)
    with pytest.raises(ValueError):
        jr.validate_rvs(rv, dict(REFERENCE, reference_epoch_jd=np.nan))


def test_sb2_weights_and_shared_mass_ratio_covariance(cf, monkeypatch):
    from gaiamock3plus import fit_orbits, sb2_barycenter

    p = p_vector()
    rv = rv_data(n=20)
    outer = jr.predict_rv(p, rv, rv_params(p, trend=0), cf)
    inner = 30. * np.sin(rv['t_day'] * .33)
    q, sigma_q = .83, .016
    blocks = np.broadcast_to([[.11, -.03], [-.03, .20]], (len(inner), 2, 2))
    primary = outer + q * inner
    secondary = outer - inner
    compressed = sb2_barycenter(primary, secondary, blocks,
                                mass_ratio=q, mass_ratio_error=sigma_q)
    np.testing.assert_allclose(compressed['rv_kms'], outer, atol=1e-14)
    w = np.array([1, q]) / (1 + q)
    np.testing.assert_allclose(compressed['sigma_kms']**2, w @ blocks @ w)
    np.testing.assert_allclose(compressed['shared_error_kms'], -sigma_q * inner / (1 + q))
    with pytest.raises(ValueError, match='semidefinite'):
        sb2_barycenter(primary, secondary, blocks - np.eye(2), mass_ratio=q)

    noise = np.random.default_rng(16).normal(0, .2, len(inner))
    rv.update(compressed)
    rv['rv_kms'] = outer + noise
    jitter = .08
    covariance = np.diag(rv['sigma_kms']**2 + jitter**2) + np.outer(
        rv['shared_error_kms'], rv['shared_error_kms'])
    expected = noise @ np.linalg.solve(covariance, noise)
    monkeypatch.setattr(gs, 'sample_residual', lambda *args, **kw: np.zeros(1))
    residual = jr.joint_residual(p, dict(rv_params(p, trend=0), jitter_kms=jitter), {}, rv, cf)
    np.testing.assert_allclose(residual @ residual, expected, rtol=1e-12)
    rv['jitter_kms'] = jitter
    fit = fit_orbits(rv=rv, period_bounds=(150., 620.), search_options={'tail_checks': 2})['fit']
    rv_residual = rv['rv_kms'] - fit.predicted_rv_kms
    np.testing.assert_allclose(fit.chi2_rv, rv_residual @ np.linalg.solve(covariance, rv_residual))
    assert abs(fit.orbits[0].period_days - p[5]) < 2.


def window_oracle(monkeypatch):
    p = p_vector(P=400., phi=.7, ecc=.3)
    free = np.array([0, 5, 6, 7])
    fit = dict(p=p, free_indices=free, errors=np.full(len(p), np.nan), success=True,
               prior={'ra': (0., 2.)}, window_photometry=False, orbit=True, n_profiled=0)
    fit['errors'][5] = 50.
    d = dict(counts=np.zeros((1, 1, 4)), t=np.array([-2., 2.]))

    def residual(p, d, cf, prior=None, window_photometry=False):
        data = [p[0], (p[5] - 400) / 50., (p[6] - .7) / .2, (p[7] - .3) / .1]
        return np.r_[data, [(p[gs.NAMES.index(k)] - mean) / sigma for k, (mean, sigma) in (prior or {}).items()]]

    monkeypatch.setattr(gs, 'sample_residual', residual)
    monkeypatch.setattr(gs, 'fitted_counts', lambda *args: d['counts'].copy())
    return fit, d


def test_no_rv_residual_is_exact_window_objective_and_prior_once(monkeypatch, cf):
    fit, d = window_oracle(monkeypatch)
    p = fit['p'].copy()
    p[0] = 1.
    expected = gs.sample_residual(p, d, cf, prior=fit['prior'])
    assert np.array_equal(jr.joint_residual(p, None, d, None, cf, prior=fit['prior']), expected)
    best, info = jr.fit_joint(fit, d, None, cf, max_nfev=20)
    assert best['success'] and best['n_rv'] == 0
    assert np.isclose(best['objective'], 0., atol=1e-8)  # optimum ra=0
    assert best['rv_parameters'] is None and np.isnan(best['sigma_a0_mas'])


def test_joint_shared_orbit_recovery_alias_attempts_and_conditional_covariance(monkeypatch, cf):
    fit, d = window_oracle(monkeypatch)
    truth = p_vector(P=410.)
    rv = rv_data()
    rv['rv_kms'] = jr.predict_rv(truth, rv, rv_params(truth), cf)
    alias = fit['p'].copy()
    alias[5] = 820.
    invalid = fit['p'].copy()
    invalid[8:12] = 0.
    best, info = jr.fit_joint(fit, d, rv, cf, time_reference=REFERENCE, starts=[alias, invalid],
                              outer_trend=True, max_nfev=100, jitter_kms=.2)
    assert best['success'], info
    assert abs(best['p'][5] - 410.) < .05
    assert best['errors'][5] > 0 and best['errors'][5] < fit['errors'][5]
    assert abs(best['rv_parameters']['K_signed_kms'] - 23.) < .02
    assert abs(best['rv_parameters']['trend_kms_yr'] - .8) < .02
    assert np.max(np.abs(best['rv_prediction_kms'] - rv['rv_kms'])) < .01
    assert len(info['candidates']) == 3 and not info['candidates'][-1]['success']
    assert 'photocenter orientation' in info['candidates'][-1]['message']
    assert not best['calibration_uncertainty_included'] and not best['ascending_node_resolved']
    assert best['joint_covariance'].shape[0] == len(best['joint_parameter_names'])
    r = jr.joint_residual(best['p'], best['rv_parameters'], d, rv, cf, prior=fit['prior'])
    assert np.isclose(r @ r, best['objective'])
    assert np.isclose(best['objective'], best['chi2'] + best['chi2_prior'] + best['chi2_rv'])


def test_dark_primary_mode_requires_explicit_light_and_component_identification(monkeypatch, cf):
    fit, d = window_oracle(monkeypatch)
    with pytest.raises(ValueError, match='zero inner light'):
        jr.fit_joint(fit, d, rv_data(), cf, time_reference=REFERENCE, amplitude_mode='dark_primary')


def test_rv_only_helper_uses_native_common_orbit_and_preserves_offsets(cf):
    truth = p_vector()
    rv = rv_data(n=60)
    rv['rv_kms'] = jr.predict_rv(truth, rv, rv_params(truth), cf)
    starts = [dict(P=390., phi_p=.5, ecc=.2, w=.8), dict(P=650., phi_p=1.1, ecc=.4, w=.4)]
    best, info = jr.fit_rv_only(rv, cf, time_reference=REFERENCE, starts=starts, outer_trend=True, max_nfev=150)
    assert best['success'], info
    assert abs(best['parameters'][0] - 400) < .01
    assert np.max(np.abs(jr.predict_rv_only(best, rv, cf) - rv['rv_kms'])) < 1e-5
    assert best['errors'][0] > 0 and len(info['candidates']) == 2


def test_exact_circular_rv_phase_uncertainties_are_marked_undefined(cf):
    truth = p_vector(ecc=0.)
    rv = rv_data(n=40)
    rv['rv_kms'] = jr.predict_rv(truth, rv, rv_params(truth, trend=0), cf)
    fitted, info = jr.fit_rv_only(rv, cf, time_reference=REFERENCE,
                                 starts=[dict(P=400., phi_p=.7, ecc=0., w=.6)], max_nfev=30)
    assert fitted is not None, info
    assert 'circular_periastron_phase_degeneracy' in fitted['flags']
    assert np.isnan(fitted['errors'][1]) and np.isnan(fitted['errors'][3])


def test_clean_joint_calibration_transfer_uses_target_marginal_block_once():
    # Independent linear Gaussian oracle: RV nuisance gamma has no direct
    # derivative with respect to the window calibration coefficient.
    window = np.array([[1., 2.], [0., 1.]])
    rv = np.array([[3., 0., 1.], [0., 2., 1.], [2., 1., 1.]])
    full = np.vstack([np.c_[window, np.zeros(2)], rv])
    calibration = np.array([.5, -.7])
    covariance = np.linalg.inv(full.T @ full)
    transfer_from_target_block = -covariance[:2, :2] @ window.T @ calibration
    direct_joint_refit = np.linalg.lstsq(full, -np.r_[calibration, np.zeros(3)], rcond=None)[0]
    assert np.allclose(transfer_from_target_block, direct_joint_refit[:2], atol=1e-12)


def test_explicit_dark_primary_coupling_tries_both_node_signs(monkeypatch, cf):
    fit, d = window_oracle(monkeypatch)
    rv = rv_data()
    amplitude = jr.physical_primary_amplitude(fit['p'])
    rv['rv_kms'] = jr.predict_rv(fit['p'], rv, rv_params(fit['p'], K=amplitude), cf)
    best, info = jr.fit_joint(fit, d, rv, cf, time_reference=REFERENCE,
                              amplitude_mode='dark_primary', inner_light_fraction=0.,
                              photocenter_tracks_component=True, outer_trend=True, max_nfev=80)
    assert best is not None, info
    assert {row['node_sign'] for row in info['candidates']} == {-1, 1}
    assert best['rv_parameters']['node_sign'] == 1
    assert np.isclose(best['rv_parameters']['K_signed_kms'], amplitude, rtol=1e-6)
    assert np.max(np.abs(best['rv_prediction_kms'] - rv['rv_kms'])) < 1e-6
    assert best['n_optimized'] == len(best['joint_parameter_names'])
    assert best['clean_rv_lsf_calibration_independence_assumed']

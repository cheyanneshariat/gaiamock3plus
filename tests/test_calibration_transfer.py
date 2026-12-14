"""Fit-free checks of independent calibration transfer and support boundaries."""

from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus import gaiamock_samples as gs


def linear_transfer_case(monkeypatch, jp, jc, calibration_covariance, free):
    """Replace only profile evaluation with an exactly linear residual problem."""
    free = np.asarray(free, dtype=int)
    p = np.zeros(len(gs.NAMES))
    p[2] = 3.0
    p[5] = 400.0
    p[8:12] = [1.4, 0.3, -0.2, 0.7]
    p[16] = -0.5
    nu = np.array([1.48])
    q = np.linspace(-0.03, 0.03, jc.shape[1])
    model = dict(q=q.copy(), calibration_id='linear-calibration')
    cov = np.linalg.inv(jp.T @ jp)
    all_cov = np.full((len(p), len(p)), np.nan)
    all_cov[np.ix_(free, free)] = cov
    fit = dict(
        success=True, active_bounds={}, covariance_diagnostics=dict(rank=len(free)),
        n_optimized=len(free), p=p, free_indices=free, covariance=all_cov,
        prior={'plx': (p[2], 2.0)}, window_photometry=True,
        flux_ratio=10**p[16], calibration_id='linear-calibration',
        chi2=0.0, chi2_prior=0.0, orbit=bool(np.any(np.isin(free, [8, 9, 10, 11]))),
        flags=[], uncertainty_status='local_gaussian',
    )
    calibration = dict(
        metadata=dict(success=True, data_rank=len(q), data_parameters=len(q),
                      data_sha256='linear-calibration', source_labels=['calibrator']),
        parameters=q, covariance=calibration_covariance, nu_grid=nu, model=model)
    data = dict(lsf_model=model, source_id=np.int64(999), source_label='target')
    calls = []

    def residual(parameters, d, c_funcs, prior, window_photometry):
        assert window_photometry
        assert prior == fit['prior']
        calls.append(d['lsf_model']['q'].copy())
        return jp @ (parameters[free] - p[free]) + jc @ (d['lsf_model']['q'] - q)

    def table(grid, coefficients, shifts):
        assert np.array_equal(grid, nu)
        return dict(q=np.r_[coefficients.ravel(), shifts], calibration_id='linear-calibration')

    monkeypatch.setattr(gs, 'sample_residual', residual)
    monkeypatch.setattr(el, '_table_from_parameters', table)
    return fit, data, calibration, cov, calls


def test_full_covariance_transfer_includes_correlations_and_target_prior(monkeypatch):
    rng = np.random.default_rng(7821)
    free = [2, 8, 9, 10, 11, 16]
    jp = rng.normal(size=(20, len(free)))
    jc = rng.normal(size=(20, 14))
    # A prior row has no calibration derivative. Include it in the target Hessian.
    jp[-1] = [0.5, 0, 0, 0, 0, 0]
    jc[-1] = 0
    chol = rng.normal(size=(14, 14)) * 0.02
    cc = chol @ chol.T + np.eye(14) * 0.0001
    fit, data, calibration, cp, calls = linear_transfer_case(monkeypatch, jp, jc, cc, free)
    out = el.propagate_calibration(fit, data, None, calibration)
    transfer = -np.linalg.solve(jp.T @ jp, jp.T @ jc)
    added = transfer @ cc @ transfer.T
    np.testing.assert_allclose(out['covariance_calibration'], added, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(out['covariance_total'], cp + added, rtol=1e-8, atol=1e-11)
    np.testing.assert_allclose(out['covariance_total'], out['covariance_total'].T, atol=1e-12)
    assert np.linalg.eigvalsh(out['covariance_calibration']).min() >= -1e-12
    assert np.any(np.abs(added - np.diag(np.diag(added))) > 1e-8)
    assert len(calls) > 2 * (len(free) + len(calibration['parameters'])) - 1
    assert out['mode_conditional']
    assert np.isclose(out['sigma_flux_ratio_total'],
                      fit['flux_ratio'] * np.log(10) * np.sqrt((cp + added)[-1, -1]))
    assert np.isclose(out['sigma_a0_total']**2,
                      out['sigma_a0_statistical']**2 + out['sigma_a0_calibration']**2)


def test_one_shared_calibration_does_not_average_away_with_more_windows(monkeypatch):
    base_jp = np.array([1.0, 0.2, -0.7, 0.8, 1.4])[:, None]
    cc = np.eye(14) * 0.04
    results = []
    for copies in (1, 7):
        jp = np.tile(base_jp, (copies, 1))
        jc = np.zeros((len(jp), 14))
        jc[:, 0] = 2.5 * jp[:, 0]
        fit, data, calibration, _, _ = linear_transfer_case(monkeypatch, jp, jc, cc, [2])
        results.append(el.propagate_calibration(fit, data, None, calibration))
    assert np.isclose(results[0]['covariance_calibration'][0, 0], 2.5**2 * cc[0, 0])
    assert np.isclose(results[0]['covariance_calibration'][0, 0],
                      results[1]['covariance_calibration'][0, 0])
    statistical = [r['covariance_total'][0, 0] - r['covariance_calibration'][0, 0] for r in results]
    assert np.isclose(statistical[0] / statistical[1], 7.0)


def test_unvalidated_calibration_does_not_transfer_uncertainty():
    cal = dict(metadata=dict(success=True, data_rank=12, data_parameters=14))
    assert el.propagate_calibration({}, {}, None, cal) == dict(status='calibration_requires_review')
    cal['metadata'].update(data_rank=14, active_bounds=[0])
    assert el.propagate_calibration({}, {}, None, cal) == dict(status='calibration_requires_review')


def test_changed_calibration_or_target_objective_is_rejected(monkeypatch):
    jp = np.arange(1, 7, dtype=float)[:, None]
    jc = np.zeros((6, 14))
    fit, data, calibration, _, _ = linear_transfer_case(monkeypatch, jp, jc, np.eye(14), [2])
    wrong = dict(data, lsf_model=dict(data['lsf_model'], calibration_id='another-calibration'))
    with pytest.raises(ValueError, match='same calibration'):
        el.propagate_calibration(fit, wrong, None, calibration)
    fit['chi2'] = 5.0
    with pytest.raises(ValueError, match='objective differs'):
        el.propagate_calibration(fit, data, None, calibration)


@pytest.mark.parametrize('elements', [[0.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
def test_nondifferentiable_semimajor_axis_has_no_gaussian_error(monkeypatch, elements):
    jp = np.vstack([np.eye(4), np.eye(4)])
    jc = np.zeros((8, 14))
    fit, data, calibration, _, _ = linear_transfer_case(monkeypatch, jp, jc, np.eye(14), [8, 9, 10, 11])
    fit['p'][8:12] = elements
    out = el.propagate_calibration(fit, data, None, calibration)
    assert out['a0_uncertainty_status'] == 'requires_profile'
    assert out['sigma_a0_statistical'] is None
    assert out['sigma_a0_calibration'] is None
    assert out['sigma_a0_total'] is None


def prepared_star(label, nu, field):
    t = np.linspace(-2.0, 2.0, 12)
    d = dict(
        counts=np.full((12, 1, 18), 100.0), sigma=np.full((12, 1, 18), 10.0),
        x=np.broadcast_to(np.arange(18) * gs.PIX, (12, 1, 18)).copy(),
        t=t, psi=np.linspace(0.1, 7.0, 12), plx_factor=np.sin(3.1 * t),
        fov=np.full(12, field, dtype=int), window='1d')
    return dict(label=label, nu_eff=nu, data=d, start=np.zeros(5))


def test_pooled_colors_cannot_hide_missing_field_specific_support():
    stars = [prepared_star('blue', 1.24, 1), prepared_star('mid', 1.48, 2),
             prepared_star('red', 1.72, 2)]
    with pytest.raises(ValueError, match='field of view 1'):
        el._prepare(stars, el.DEFAULT_NU, training=True)


def test_single_held_out_star_is_allowed_but_training_identity_is_rejected(monkeypatch):
    star = prepared_star('same-star', 1.48, 1)
    assert len(el._prepare([star], el.DEFAULT_NU, training=False)) == 1
    result = dict(nu_grid=el.DEFAULT_NU, metadata=dict(source_labels=['same-star']))

    def no_fit(*args, **kwargs):
        pytest.fail('identity overlap must be detected before optimization')

    monkeypatch.setattr(el, 'least_squares', no_fit)
    with pytest.raises(ValueError, match='overlap'):
        el.evaluate_isolated([star], result)


def test_astrometric_rank_deficiency_is_rejected_before_calibration():
    star = prepared_star('fixed-angle', 1.48, 1)
    star['data']['psi'][:] = 0.0
    with pytest.raises(ValueError, match='full-rank astrometric'):
        el._prepare([star], el.DEFAULT_NU, training=False)


@pytest.mark.parametrize('flag',['period_at_bound','partial_orbit'])
def test_incomplete_or_boundary_orbit_does_not_get_gaussian_total(monkeypatch,flag):
    rng=np.random.default_rng(82)
    fit,data,cal,cov,calls=linear_transfer_case(monkeypatch,rng.normal(size=(8,1)),rng.normal(size=(8,14)),np.eye(14),[2])
    fit[flag]=True
    out=el.propagate_calibration(fit,data,None,cal)
    assert out['status']=='target_requires_profile_or_joint_posterior'
    assert 'covariance_total' not in out and not calls

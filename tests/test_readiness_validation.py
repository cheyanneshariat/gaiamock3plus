"""Fast design/bookkeeping checks; no scan loading, fitting or notebook execution."""
import importlib.util
import json
from pathlib import Path
import sys
import types

import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / 'src/gaiamock3plus/sample_fit' / 'readiness_validation.py'
SPEC = importlib.util.spec_from_file_location('readiness_validation', PATH)
rv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(rv)


def test_fixed_design_and_sensitivity_do_not_change_core_denominator():
    core = rv.design()
    full = rv.design(True)
    assert len(core) == 48
    assert len(full) == 68
    assert full[:48] == core
    assert len({r['realization_id'] for r in full}) == len(full)
    for name in {r['scenario'] for r in core}:
        assert len([r for r in core if r['scenario'] == name]) == 6
    assert {r['neighbour_type'] for r in core if r['scene'] == 'bound_triple'} == {'main_sequence', 'white_dwarf'}


def test_canonical_thiele_innes_has_correct_face_on_orientation_and_scale():
    A, B, F, G = rv.thiele_innes(2.0, 0.0, 0.0, 0.0)
    assert (A, B, F, G) == (2.0, 0.0, -0.0, 2.0)
    # x=B X+G Y, y=A X+F Y. A circular face-on orbit has constant radius.
    phase = np.linspace(0, 2 * np.pi, 101)
    x = B * np.cos(phase) + G * np.sin(phase)
    y = A * np.cos(phase) + F * np.sin(phase)
    assert np.allclose(x ** 2 + y ** 2, 4.0)


def test_resume_refuses_code_change_and_duplicate_attempt(tmp_path):
    path = tmp_path / 'results.jsonl'
    manifest = rv.make_manifest(rv.design(), ['empirical_control'], {}, {'file': 'hash-a'})
    assert rv.prepare_output(path, manifest) == set()
    case_id = manifest['design'][0]['realization_id']
    row = dict(realization_id=case_id, fitter='empirical_control', fingerprint=manifest['fingerprint'])
    path.write_text(json.dumps(row) + '\n')
    assert rv.prepare_output(path, manifest) == {(case_id, 'empirical_control')}
    changed = rv.make_manifest(rv.design(), ['empirical_control'], {}, {'file': 'hash-b'})
    with pytest.raises(ValueError, match='Stale'):
        rv.prepare_output(path, changed)
    with path.open('a') as handle:
        handle.write(json.dumps(row) + '\n')
    with pytest.raises(ValueError, match='Duplicate'):
        rv.prepare_output(path, manifest)


def test_summary_keeps_failed_and_unattempted_in_overall_denominator():
    rows = [dict(fitter='control', status='error'),
            dict(fitter='control', status='success', correct_period=False, z={'a0': 10.0}),
            dict(fitter='control', status='success', correct_period=True,
                 z={'P': 0.2, 'a0': 0.5, 'plx': -1.5, 'dplx': None, 'f': 0.0})]
    summary = rv.summarize(rows, planned_attempts=48)
    assert summary['recorded_attempts'] == 3
    assert summary['remaining_attempts'] == 45
    assert summary['status_counts']['error'] == 1
    assert summary['by_fitter']['control']['successful'] == 2
    conditional = summary['by_fitter']['control']['conditional_z']['a0']
    assert conditional == dict(n=1, mean=0.5, rms=0.5, within_1sigma=1, within_3sigma=1)


def test_nonfinite_numbers_have_json_null_not_nonstandard_nan():
    cleaned = rv.finite_json({'bad': np.inf, 'missing': np.nan, 'flag': np.bool_(False)})
    assert cleaned == {'bad': None, 'missing': None, 'flag': False}
    assert 'NaN' not in rv.canonical_json(cleaned)


def test_outer_reflex_preserves_total_barycentre():
    rx = np.array([-30.0, 0.0, 18.0])
    ry = np.array([11.0, -4.0, 3.0])
    inner_mass, tertiary_mass = 1.3, 0.6
    bx, by = rv.outer_reflex(rx, ry, inner_mass, tertiary_mass)
    assert np.allclose(inner_mass * bx + tertiary_mass * (bx + rx), 0.0)
    assert np.allclose(inner_mass * by + tertiary_mass * (by + ry), 0.0)
    assert np.all(bx * rx <= 0)


def test_no_converged_candidate_retains_numerical_failure(monkeypatch):
    def search(data, cf, prior, n_candidates, n_rounds, period_range, fit_lsf_shape,
               fit_dplx, window_photometry, max_nfev):
        return None, dict(status='no_orbit_fit_failed', candidates=[],
                          no_orbit=dict(success=False, optimizer_status=0, message='evaluation bound', nfev=max_nfev))
    monkeypatch.setattr('gaiamock3plus.gaiamock_samples', types.SimpleNamespace(search_samples=search))
    monkeypatch.setattr(rv, 'configure_fitter', lambda data, name, calibration: (data, False))
    settings = dict(n_candidates=2, n_rounds=2, period_range=[10, 10000], window_photometry=False, max_nfev=17)
    row, best, data = rv.fit_scene({}, {'dplx': 0.0}, {'prior': {}}, 'control', None, settings)
    assert best is None
    assert row['status'] == 'numerical_failure'
    assert row['search_status'] == 'no_orbit_fit_failed'
    assert row['null_nfev'] == 17
    assert row['null_message'] == 'evaluation bound'


def test_prior_free_null_retains_matched_constant_photometry_scope():
    null = rv.photometry_settings(None, True)
    assert null['requested_window_photometry'] is True
    assert null['window_photometry'] is False
    assert null['photometry_scope'] == 'constant_window_flux_background'
    assert null['prior_free_variable_photometry_supported'] is False
    assert rv.photometry_settings({'dra': (100, 5)}, True)['window_photometry'] is True


def test_quadratic_model_uses_external_mass_prior_and_keeps_tight_arc_limit():
    truth = dict(scene='bound_triple', p_outer_days=300 * 365.25)
    auxiliary = dict(outer_mass_fraction_prior=(0.29, 0.05))
    quadratic = rv.motion_settings('calibrated_quadratic', truth, auxiliary, 5.5)
    assert quadratic['neighbor_motion'] == 'quadratic'
    assert quadratic['outer_mass_fraction'] == (0.29, 0.05)
    assert quadratic['bound_model_mismatch'] is False
    assert 'unvalidated' in quadratic['bound_model_assumption']
    assert rv.motion_settings('calibrated', truth, auxiliary, 5.5)['bound_model_mismatch'] is True
    truth['p_outer_days'] = 23 * 365.25
    assert rv.motion_settings('calibrated_quadratic', truth, auxiliary, 5.5)['bound_model_mismatch'] is True


def test_calibration_transfer_retains_scalars_and_null_boundary_status(monkeypatch):
    def propagate(fit, data, cf, calibration):
        return dict(status='local_linear_independent_calibration', covariance_total=np.eye(3),
                    covariance_calibration=np.eye(3), free_indices=np.arange(3),
                    sigma_a0_statistical=0.03, sigma_a0_calibration=0.04, sigma_a0_total=0.05,
                    sigma_plx_total=0.02, mode_conditional=True)
    module = types.SimpleNamespace(load_calibration=lambda path: {'loaded': True}, propagate_calibration=propagate)
    monkeypatch.setitem(sys.modules, 'gaiamock3plus.sample_fit.empirical_lsf', module)
    fit = dict(sigma_a0_mas=0.031, a0_mas=1.5)
    result = rv.calibration_uncertainty(fit, {}, None, 'calibration.npz', True)
    assert result['sigma_a0_statistical_original'] == 0.031
    assert result['sigma_a0_total'] == 0.05
    assert result['mode_conditional'] is True
    assert 'covariance_total' not in result
    assert 'free_indices' not in result
    null = rv.calibration_uncertainty(fit, {}, None, 'calibration.npz', True, null_orbit=True)
    assert null['status'] == 'null_orbit_boundary_uncertainty_unavailable'
    assert null['sigma_a0_total'] is None


def test_coverage_prefers_total_calibration_uncertainty_and_retains_statistical(monkeypatch):
    best = dict(names=['P', 'plx', 'dplx'], p=np.array([400.0, 5.0, -4.0]), errors=np.array([1.0, 0.1, 0.2]),
                a0_mas=1.54, sigma_a0_mas=0.03, flux_ratio=0.3, sigma_flux_ratio=0.01,
                success=True, chi2=100.0, chi2_prior=0.0, n=100)
    def search(data, cf, prior, n_candidates, n_rounds, period_range, fit_lsf_shape,
               fit_dplx, window_photometry, max_nfev):
        return best, dict(no_orbit=dict(chi2=150.0, success=True), candidates=[(410.0, best)], delta_bic=20.0, delta_chi2=50.0)
    monkeypatch.setattr('gaiamock3plus.gaiamock_samples', types.SimpleNamespace(search_samples=search))
    monkeypatch.setattr(rv, 'configure_fitter', lambda data, name, calibration: (data, False))
    monkeypatch.setattr(rv, 'calibration_uncertainty', lambda *args, **kwargs: dict(
        status='local_linear_independent_calibration', sigma_a0_statistical_original=0.03,
        sigma_a0_statistical=0.03, sigma_a0_calibration=0.04, sigma_a0_total=0.05, mode_conditional=True))
    settings = dict(n_candidates=2, n_rounds=2, period_range=[10, 10000], window_photometry=False, max_nfev=17)
    truth = dict(P=400.0, a0=1.5, plx=5.0, dplx=-4.0, f=0.3,
                 scene='synthetic_light_contamination', lsf_truth='digitized_EDR3')
    row, _, _ = rv.fit_scene({'t': np.array([0.0, 5.0])}, truth, {'prior': {}}, 'calibrated', None, settings)
    assert row['uncertainty_statistical']['a0'] == 0.03
    assert row['uncertainty']['a0'] == 0.05
    assert np.isclose(row['z']['a0'], 0.8)
    assert np.isclose(row['z_statistical']['a0'], 4 / 3)
    assert row['a0_uncertainty_basis'] == 'statistical_plus_independent_calibration_local'

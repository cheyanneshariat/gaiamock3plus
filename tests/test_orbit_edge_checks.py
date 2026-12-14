"""Design and bookkeeping tests; no actual orbit fit or scan lookup is run."""
import json
from pathlib import Path
import warnings

import numpy as np

from gaiamock3plus.sample_fit import orbit_edge_checks as edge


def test_eight_trial_design_has_required_orbits_and_two_histories():
    rows = edge.design()
    assert len(rows) == 8 and len({row['realization_id'] for row in rows}) == 8
    for scenario in {row['scenario'] for row in rows}:
        group = [row for row in rows if row['scenario'] == scenario]
        assert {row['geometry'] for row in group} == {0, 1}
        assert all(row['g_mag'] == 15 and row['a0'] == 1.5 for row in group)
    assert {row['ecc'] for row in rows} == {0., .3, .8}
    annual = [row for row in rows if row['scenario'] == 'annual_background']
    assert all(row['period'] == 365.25 and row['dplx'] == -4 for row in annual)
    partial = [row for row in rows if row['scenario'] == 'partial_4000_days']
    assert all(row['period'] == 4000 for row in partial)


def test_manifest_has_eight_attempts_and_fingerprints_own_runner(tmp_path, monkeypatch):
    calibration = tmp_path / 'calibration.npz'
    calibration.write_bytes(b'calibration-placeholder-not-loaded')
    monkeypatch.setattr(edge.validation, 'source_fingerprint', lambda: {'core.py': 'example'})
    result = edge.manifest(calibration)
    assert result['planned_attempts'] == result['planned_realizations'] == 8
    assert result['fitters'] == ['calibrated']
    assert result['settings']['propagate_calibration']
    assert result['settings']['window_photometry']
    assert 'sample_fit/orbit_edge_checks.py' in result['source_hashes']


def test_resumable_runner_keeps_warnings_failed_rows_and_eight_trial_denominator(tmp_path, monkeypatch):
    calibration = tmp_path / 'calibration.npz'
    calibration.write_bytes(b'calibration-placeholder-not-loaded')
    output = tmp_path / 'results.jsonl'
    monkeypatch.setattr(edge.validation, 'source_fingerprint', lambda: {'core.py': 'example'})
    monkeypatch.setattr(edge.gm, 'read_in_C_functions', lambda: None)

    def fake_scene(case, funcs):
        if case['scenario'] == 'high_eccentricity':
            raise RuntimeError('retained example failure')
        warnings.warn('retained numerical warning', RuntimeWarning)
        d = dict(t=np.array([-2., 0., 2.]), counts=np.zeros((3, 1, 18)))
        truth = dict(P=case['period'], a0=1.5, ecc=case['ecc'])
        aux = dict(prior={'log10_f': (-.5, .1)}, n_transits=3, scan_sha256='example')
        return d, truth, aux

    def fake_fit(data, truth, auxiliary, fitter, funcs, settings, calibration_path):
        assert settings['propagate_calibration'] and settings['window_photometry']
        p = np.zeros(len(edge.gs.NAMES))
        p[5], p[7] = truth['P'], truth['ecc']
        best = dict(p=p, errors=np.ones_like(p))
        row = dict(status='success', correct_period=True, fit_flags=['example_flag'])
        return row, best, data

    monkeypatch.setattr(edge.validation, 'make_scene', fake_scene)
    monkeypatch.setattr(edge.validation, 'fit_scene', fake_fit)
    first = edge.run(output, calibration, limit=2)
    assert first['recorded_attempts'] == 2 and first['remaining_attempts'] == 6
    assert Path(str(output) + '.design.json').is_file()
    second = edge.run(output, calibration, limit=2)
    assert second['recorded_attempts'] == 4 and second['remaining_attempts'] == 4
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len({row['realization_id'] for row in rows}) == 4
    assert rows[0]['phase_uncertainty_status'].startswith('circular_truth')
    assert rows[0]['warnings'][0]['message'] == 'retained numerical warning'
    assert rows[0]['warnings'][0]['count'] == 1
    assert rows[2]['status'] == 'exception' and rows[3]['status'] == 'exception'
    assert 'retained example failure' in rows[2]['message']
    assert second['planned_attempts'] == 8


def test_partial_orbit_summary_does_not_equate_period_accuracy_with_completion():
    rows = [dict(realization_id='partial', status='success', partial_orbit_truth=True,
                 correct_period=False, true_period_over_baseline=2., fitted_period_over_baseline=1.6)]
    summary = edge.summarize(rows)
    assert summary['partial_orbit_numerical_success'] == 1
    assert summary['short_orbit_period_within_five_percent'] == 0
    assert summary['partial_orbit_period_ratios'][0]['injected'] == 2.
    assert summary['remaining_attempts'] == 7

"""Fast fixed-design/resume bookkeeping; no simulations, fits, or scan loading."""
import importlib.util
from pathlib import Path

import pytest

PATH = Path(__file__).resolve().parents[1] / 'src/gaiamock3plus/sample_fit' / 'sensitivity_grid.py'
SPEC = importlib.util.spec_from_file_location('sensitivity_grid', PATH)
grid = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(grid)


def test_full_grid_has_86_unique_realizations_and_requested_group_sizes():
    rows = grid.design()
    assert len(rows) == 86
    assert len({row['realization_id'] for row in rows}) == 86
    assert {group: sum(row['grid_group'] == group for row in rows) for group in grid.GROUPS} == {
        'separation_flux': 40, 'amplitude': 16, 'magnitude_amplitude': 30}
    for row in rows:
        assert row['period'] == 400.0
        assert row['scene'] == 'synthetic_linear_light_contamination'
        assert row['g_mag'] >= 13.5
        assert row['geometry'] in (0, 1)


def test_each_physical_cell_has_two_histories_and_requested_axes():
    rows = grid.design()
    keys = {(row['grid_group'], row['rho'], row['f'], row['a0'], row['g_mag']) for row in rows}
    for key in keys:
        cell = [row for row in rows if (row['grid_group'], row['rho'], row['f'], row['a0'], row['g_mag']) == key]
        assert len(cell) == 2
        assert {row['geometry'] for row in cell} == {0, 1}
    separation = [row for row in rows if row['grid_group'] == 'separation_flux']
    assert {row['rho'] for row in separation} == set(grid.SEPARATIONS_MAS)
    assert {row['f'] for row in separation} == set(grid.FLUX_RATIOS)
    amplitude = [row for row in rows if row['grid_group'] == 'amplitude']
    assert {row['a0'] for row in amplitude} == set(grid.AMPLITUDES_MAS)
    assert sum(row['a0'] == 0 for row in amplitude) == 2


def test_overlapping_physical_settings_have_distinct_group_seeds():
    rows = grid.design()
    seeds = {group: {row['seed'] for row in rows if row['grid_group'] == group} for group in grid.GROUPS}
    assert seeds['separation_flux'].isdisjoint(seeds['amplitude'])
    assert seeds['amplitude'].isdisjoint(seeds['magnitude_amplitude'])
    assert seeds['separation_flux'].isdisjoint(seeds['magnitude_amplitude'])


def test_partial_grid_keeps_unattempted_denominators_and_resume_refuses_drift(tmp_path):
    rows = grid.design()
    manifest = grid.make_manifest(rows, {'calibration_sha256': 'first'}, {'source': 'first'})
    assert manifest['planned_realizations'] == 86
    assert manifest['planned_attempts'] == 86
    assert manifest['per_cell_denominator'] == 2
    output = tmp_path / 'grid.jsonl'
    assert grid.rv.prepare_output(output, manifest) == set()
    result = grid.summarize([dict(realization_id=rows[0]['realization_id'], fitter='calibrated', status='error')], manifest)
    assert result['remaining_attempts'] == 85
    assert result['conditional_grid_groups']['separation_flux']['planned'] == 40
    assert result['conditional_grid_groups']['separation_flux']['attempted'] == 1
    assert result['conditional_grid_groups']['magnitude_amplitude']['planned'] == 30
    changed = grid.make_manifest(rows, {'calibration_sha256': 'second'}, {'source': 'first'})
    with pytest.raises(ValueError, match='Stale'):
        grid.rv.prepare_output(output, changed)

"""Checks of input units, flags, source IDs and saved-example safeguards."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.table import Table

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaiamock3plus import notebook_helpers as nh


def epoch_rows():
    n, ccds = 3, 9
    rows = Table()
    rows['source_id'] = np.full(n, 3937211745905473024, dtype=np.int64)
    rows['transit_id'] = np.arange(n, dtype=np.int64)
    rows['centroid_pos_al'] = np.repeat(np.array([5., 6., 7.])[:, None], ccds, axis=1)
    rows['centroid_pos_error_al'] = np.full((n, ccds), .3)
    rows['scan_pos_angle'] = np.full((n, ccds), 90.)
    rows['used_by_agis_al'] = np.ones((n, ccds), dtype=bool)
    rows['ccd_proc_flags'] = np.zeros((n, ccds), dtype=int)
    ns = (nh.REFERENCE_JD - 2455197.5) * 86400e9
    rows['obs_time_tcb'] = np.full((n, ccds), ns)
    rows['obs_time_bary_corr'] = np.zeros(n)
    rows['parallax_factor_al'] = np.ones(n)
    rows['ra0'] = np.full(n, 210.)
    rows['dec0'] = np.full(n, -35.)
    rows['g_mag'] = np.full(n, 17.)
    rows['multipeak'] = [False, True, False]
    rows['blended'] = [True, False, False]
    for key, unit in [('centroid_pos_al', 'mas'), ('centroid_pos_error_al', 'mas'),
                      ('scan_pos_angle', 'deg'), ('obs_time_tcb', 'ns'), ('obs_time_bary_corr', 'ns')]:
        rows[key].unit = unit
    return rows


def test_reader_preserves_large_ids_flags_and_units():
    data = nh.table_to_data(epoch_rows(), '3937211745905473024')
    assert data['source_id'] == 3937211745905473024
    assert np.allclose(data['ast_obs'], [5, 6, 7])
    assert np.allclose(data['ast_err'], .1)
    assert np.allclose(data['psi'], np.pi / 2)
    assert np.allclose(data['t_ast_yr'], 0., atol=1e-9)
    assert data['multipeak'].tolist() == [False, True, False]
    assert data['blended'].tolist() == [True, False, False]


def test_reader_rejects_wrong_units_and_missing_source():
    rows = epoch_rows()
    rows['centroid_pos_al'].unit = 'arcsec'
    with pytest.raises(ValueError, match='Convert explicitly'):
        nh.table_to_data(rows, 3937211745905473024)
    with pytest.raises(ValueError, match='absent'):
        nh.table_to_data(rows, 42)


def test_floating_id_rejected_before_network(monkeypatch):
    def unexpected_fetch(*args, **kwargs):
        raise AssertionError('No request should be made for a floating source ID.')
    monkeypatch.setattr(nh.gt, 'fetch_epoch_astrometry_datalink', unexpected_fetch)
    with pytest.raises(ValueError, match='integer or string'):
        nh.load_data('dr4', float(3937211745905473024))


def test_real_inputs_need_explicit_neighbour_priors():
    with pytest.raises(ValueError, match='do not inherit'):
        nh.checked_prior(None)
    with pytest.raises(ValueError, match='fainter neighbor'):
        nh.checked_prior(dict(dra=(20., 1.), ddec=(30., 1.), flux_ratio=(2., .1)))


def test_bad_array_lengths_and_uncertainties_are_not_silently_cut():
    data = nh.table_to_data(epoch_rows(), 3937211745905473024)
    bad = dict(data, ast_err=np.array([.1, 0., .1]))
    with pytest.raises(ValueError, match='positive'):
        nh.checked_data(bad)
    bad = dict(data, ast_obs=np.array([1., 2.]))
    with pytest.raises(ValueError, match='same nonzero length'):
        nh.checked_data(bad)


def test_explicit_blended_filter_and_window_class():
    data = nh.table_to_data(epoch_rows(), 3937211745905473024)
    kept = nh.filter_blended(data, True)
    assert len(kept['ast_obs']) == 2
    assert kept['multipeak'].tolist() == [True, False]
    assert nh.window_samples(kept) == 12
    assert nh.window_samples(kept, 18) == 18


def test_changed_data_cannot_reuse_saved_posterior(tmp_path):
    data = nh.table_to_data(epoch_rows(), 3937211745905473024)
    prior = dict(dra=(20., 1.), ddec=(30., 1.), flux_ratio=(.2, .03))
    stamp = nh.fingerprint(data, prior, {'model': 'linear/False'})
    post = dict(period=np.array([400., 401.]), ecc=np.array([.2, .3]),
                a0=np.array([1., 1.1]), samples=np.ones((2, 3)), motion='linear', n_per_tau=60.)
    path = tmp_path / 'draws.npz'
    nh.save_posterior(path, post, stamp)
    assert nh.load_posterior(path, stamp)['motion'] == 'linear'
    changed = dict(data, ast_obs=data['ast_obs'] + .01)
    assert nh.load_posterior(path, nh.fingerprint(changed, prior, {'model': 'linear/False'})) is None
    assert nh.load_posterior(path, nh.fingerprint(dict(data, binned=False), prior, {'model': 'linear/False'})) is None
    assert nh.load_posterior(path, nh.fingerprint(data, prior, {'model': 'quadratic/True'})) is None
    assert nh.load_posterior(path, nh.fingerprint(data, prior, {'model': 'linear/False', 'upper_period': 500.})) is None


def test_fit_export_keeps_existing_file(tmp_path):
    data = nh.table_to_data(epoch_rows(), 3937211745905473024)
    fit = dict(theta=np.array([0, 0, 1, 0, 0, 400, .3]), a0_mas=1., sigma_a0_mas=.1, F2=0.)
    path = tmp_path / 'fit.json'
    nh.write_fit(path, data, fit, 'linear/False', {}, {})
    saved = path.read_bytes()
    record = json.loads(saved)
    assert record['source_id'] == 3937211745905473024
    assert record['reference_jd_tcb'] == nh.REFERENCE_JD
    with pytest.raises(FileExistsError):
        nh.write_fit(path, data, fit, 'linear/False', {}, {})
    assert path.read_bytes() == saved

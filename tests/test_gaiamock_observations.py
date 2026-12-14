"""Tests of the public Gaia DR4 prerelease centroid adapter."""

import os

from astropy import units as u
from astropy.table import MaskedColumn, Table, vstack
import numpy as np
import pytest

from gaiamock3plus.gaiamock_observations import read_epoch_astrometry


SOURCE_ID = 1457486023639239296
TRANSIT_ID = 120050941279340045
NS_PER_YEAR = 31_557_600 * 10**9
REFERENCE_NS = 236_682_000 * 10**9


def native_table():
    table = Table()
    table['source_id'] = [SOURCE_ID, SOURCE_ID, SOURCE_ID + 1]
    table['transit_id'] = [TRANSIT_ID, TRANSIT_ID + 1, TRANSIT_ID]
    table['ra0'] = [30.0] * 3 * u.deg
    table['dec0'] = [-25.0] * 3 * u.deg
    table['obs_time_tcb'] = np.tile(REFERENCE_NS + np.arange(10, dtype=np.int64), (3, 1))
    table['obs_time_tcb'].unit = u.ns
    table['obs_time_bary_corr'] = [4, -7, 6] * u.ns
    angles = np.array([0, 359., 1., 0., 0., 90., -90., 180., 270., 0.])
    table['scan_pos_angle'] = np.tile(angles, (3, 1)) * u.deg
    table['parallax_factor_al'] = [0.3, -0.4, 0.4]
    obs = 2 * np.sin(np.deg2rad(angles)) + np.cos(np.deg2rad(angles))
    table['centroid_pos_al'] = np.tile(obs, (3, 1)) * u.mas
    table['centroid_pos_al'][0, 4] = 1000
    table['centroid_pos_error_al'] = np.tile([1., 2., 3., 4., 1., 5., 5., 5., 5., 5.], (3, 1)) * u.mas
    table['agis_source_excess_noise'] = [2., 1., 0.] * u.mas
    table['used_by_agis_al'] = np.r_[
        [[False, True, True, True, True] + [False] * 5],
        [[False] + [True] * 9],
        [[False] + [True] * 9],
    ]
    table['ccd_proc_flags'] = np.zeros((3, 10), dtype=np.int16)
    table['ccd_proc_flags'][0, 1] = 8192
    return table


def test_local_file_retains_exact_keys_projection_and_barycentric_time(tmp_path):
    table = native_table()
    path = tmp_path / 'centroids.ecsv'
    table.write(path)
    data = read_epoch_astrometry(path, str(SOURCE_ID), binned=False)

    np.testing.assert_array_equal(data['transit_id'][:4], [TRANSIT_ID] * 3 + [TRANSIT_ID + 1])
    assert data['transit_id'].dtype == np.int64
    assert data['source_id'] == SOURCE_ID
    assert data['outcomes'][0]['ccd_accepted'] == (1, 2, 3)
    assert data['outcomes'][0]['ccd_considered'] == (1, 2, 3, 4)
    assert data['ccd_proc_flags'][0] == 8192
    np.testing.assert_array_equal(data['obs_time_tcb_ns'][:4] - REFERENCE_NS, [1, 2, 3, 1])
    np.testing.assert_allclose(data['t_ast_yr'][:4] * NS_PER_YEAR, [5, 6, 7, -6], atol=1e-15, rtol=0)
    second = data['transit_id'] == TRANSIT_ID + 1
    np.testing.assert_allclose(data['ast_obs'][second & (data['ccd_index'] == 5)], 2)
    np.testing.assert_allclose(data['ast_obs'][second & (data['ccd_index'] == 6)], -2)
    np.testing.assert_allclose(data['ast_obs'][second & (data['ccd_index'] == 7)], -1)
    assert data['metadata']['reference_epoch_jd_tcb'] == 2457936.875
    assert data['metadata']['coordinate_kind'] == 'measured_local_plane_al_mas'


def test_visit_binning_formal_weight_and_angle_wrap():
    table = native_table()
    data = read_epoch_astrometry(table, SOURCE_ID)
    idx = [1, 2, 3]
    precision = np.array([1/4, 1/9, 1/16])
    weights = precision / sum(precision)
    np.testing.assert_allclose(data['ast_obs'][0], weights @ table['centroid_pos_al'][0, idx])
    np.testing.assert_allclose(data['ast_err'][0], np.sqrt(1 / sum(precision)))
    np.testing.assert_allclose(data['t_ast_yr'][0] * NS_PER_YEAR, weights @ [5, 6, 7])
    assert abs(np.angle(np.exp(1j * data['psi'][0]))) < np.deg2rad(1)
    assert len(data['ccd_data']['transit_id']) == 12
    assert data['metadata']['error_model'] == 'independent CCD formal errors'

    with_excess = read_epoch_astrometry(table, SOURCE_ID, add_agis_excess_noise=True)
    expected_err = np.sqrt(1 / sum(1 / (table['centroid_pos_error_al'][0, idx]**2 + 4)))
    np.testing.assert_allclose(with_excess['ast_err'][0], expected_err)
    assert with_excess['metadata']['includes_agis_source_excess_noise']


def test_shared_error_adds_once_per_visit():
    table = native_table()
    formal = read_epoch_astrometry(table, SOURCE_ID)
    inflated = read_epoch_astrometry(table, SOURCE_ID, shared_visit_error_mas=.4)
    np.testing.assert_allclose(inflated['ast_err'], np.hypot(formal['ast_err'], .4))
    np.testing.assert_array_equal(inflated['ast_obs'], formal['ast_obs'])
    np.testing.assert_array_equal(inflated['ccd_data']['ast_err'], formal['ccd_data']['ast_err'])
    assert inflated['metadata']['shared_visit_error_mas'] == .4
    with pytest.raises(ValueError, match='requires binned'):
        read_epoch_astrometry(table, SOURCE_ID, binned=False, shared_visit_error_mas=.4)
    with pytest.raises(ValueError, match='nonnegative'):
        read_epoch_astrometry(table, SOURCE_ID, shared_visit_error_mas=-.4)


def test_missing_geometry_and_quality_are_counted():
    table = native_table()
    table.replace_column('parallax_factor_al', MaskedColumn([0.3, 0.4, 0.5], mask=[False, True, False]))
    table['ccd_proc_flags'][0, :9] = 8192
    data = read_epoch_astrometry(table, SOURCE_ID)
    assert data['transit_id'].size == 0
    assert data['transit_id'].dtype == np.int64
    assert [entry['reason'] for entry in data['outcomes']] == [
        'too_few_unflagged_ccds', 'missing_transit_geometry',
    ]


def test_unsupported_coordinate_and_ambiguous_identifiers_raise():
    table = native_table()
    with pytest.raises(ValueError, match='exact positive int64'):
        read_epoch_astrometry(table, float(SOURCE_ID))
    with pytest.raises(ValueError, match='exact positive int64'):
        read_epoch_astrometry(table, np.uint64(2**63))
    with pytest.raises(KeyError, match='absent'):
        read_epoch_astrometry(table, SOURCE_ID - 1)
    with pytest.raises(ValueError, match='duplicate transit_id'):
        read_epoch_astrometry(vstack([table, table[:1]]), SOURCE_ID)
    table['ra0'][0] += 1
    with pytest.raises(ValueError, match='changing tangent point'):
        read_epoch_astrometry(table, SOURCE_ID)
    table['ra0'][0] -= 1
    table['centroid_pos_al'].unit = u.arcsec
    with pytest.raises(ValueError, match='native unit'):
        read_epoch_astrometry(table, SOURCE_ID)
    table.rename_column('centroid_pos_al', 'along_scan_residual')
    with pytest.raises(ValueError, match='fields missing'):
        read_epoch_astrometry(table, SOURCE_ID)
    table.rename_column('along_scan_residual', 'centroid_pos_al')
    table['centroid_pos_al'].unit = u.mas
    table.replace_column('source_id', table['source_id'].astype(float))
    with pytest.raises(ValueError, match='positive 64-bit integers'):
        read_epoch_astrometry(table, SOURCE_ID)


@pytest.mark.skipif(not os.environ.get('GAIA_DR4_PRERELEASE'), reason='set the official prerelease XML path')
def test_public_gaia4_matches_native_centroid_aggregation():
    from gaiamock3plus.gaiamock_tertiary import epoch_astrometry_from_dr4

    table = Table.read(os.environ['GAIA_DR4_PRERELEASE'])
    rows = table[table['source_id'] == SOURCE_ID]
    new = read_epoch_astrometry(rows, SOURCE_ID)
    legacy = epoch_astrometry_from_dr4(rows)
    assert len(rows) == 115
    assert len(new['transit_id']) == 85
    assert len(new['ccd_data']['ccd_index']) == 753
    np.testing.assert_array_equal(new['transit_id'], legacy['transit_id'])
    for key in ('ast_obs', 'ast_err', 'plx_factor'):
        np.testing.assert_allclose(new[key], legacy[key], rtol=1e-13, atol=1e-13)

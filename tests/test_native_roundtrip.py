"""Fit-free native draft-schema roundtrip and declared-unit checks."""

from pathlib import Path
import sys

import numpy as np
import pytest
from astropy import units as u

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaiamock3plus.sample_fit.native_example import to_native_mock, read_native_mock, EXPOSURE_S
from gaiamock3plus import dr4_epoch_image as native


def simulated_arrays(n_samples=18):
    n = 4
    center = np.arange(n * 8, dtype=float).reshape(n, 8) * 0.3
    counts = np.arange(n * 8 * n_samples, dtype=float).reshape(n, 8, n_samples) + 100
    return dict(
        counts=counts, sigma=np.sqrt(counts + 20),
        x=center[..., None] + (np.arange(n_samples) - (n_samples - 1) / 2) * 58.933,
        t=np.array([-2.12345, -0.2, 0.4567, 2.12345]),
        psi=np.array([0.1, 1.2, 4.5, 6.2]),
        plx_factor=np.array([0.4, -0.5, 0.2, 0.1]),
        plx_factor_ac=np.array([0.1, 0.2, -0.1, -0.2]),
        background=np.arange(n * 8).reshape(n, 8, 1) * 0.2 + 10,
        fov=np.array([1, 2, 2, 1], dtype=np.int8), nu=(1.48, 1.36),
        ra0=150.0, dec0=20.0, window='1d')


def test_native_fixture_roundtrip_preserves_samples_errors_and_geometry():
    data = simulated_arrays()
    fixture = to_native_mock(data, source_id=4181040337841125633)
    d = read_native_mock(fixture)
    expected = (len(data['t']) * 8, 1, 18)
    assert d['counts'].shape == expected
    np.testing.assert_array_equal(d['counts'], data['counts'].reshape(expected))
    np.testing.assert_allclose(d['sigma'], data['sigma'].reshape(expected), rtol=1e-15)
    np.testing.assert_allclose(d['x'], data['x'].reshape(expected), rtol=0, atol=1e-12)
    np.testing.assert_allclose(d['background'], data['background'].reshape(-1, 1, 1), rtol=1e-15)
    np.testing.assert_allclose(d['t'], np.repeat(data['t'], 8), rtol=0, atol=1e-15)
    np.testing.assert_allclose(d['psi'], np.repeat(data['psi'], 8), rtol=0, atol=1e-15)
    np.testing.assert_array_equal(d['fov'], np.repeat(data['fov'], 8))
    np.testing.assert_array_equal(d['plx_factor'], np.repeat(data['plx_factor'], 8))
    np.testing.assert_array_equal(d['plx_factor_ac'], np.repeat(data['plx_factor_ac'], 8))
    assert d['nu'] == data['nu']
    assert (d['ra0'], d['dec0']) == (150.0, 20.0)
    assert len(d['adapter_outcomes']) == 32
    assert all(o['status'] == 'accepted' for o in d['adapter_outcomes'])
    assert not d['metadata']['fixture_provenance']['released_gaia_data']


def test_wc2_fixture_roundtrip_preserves_samples_errors_and_geometry():
    data = simulated_arrays(12)
    fixture = to_native_mock(data, source_id=4181040337841125633)
    assert fixture['window_class'] == 'wc2'
    image = fixture['image_rows']
    np.testing.assert_array_equal(image['g_class'], 3)
    np.testing.assert_array_equal(image['af19_samples'][:, :6], 0)
    assert image['af19_samples'].shape == (4, 102)
    d = read_native_mock(fixture)
    expected = (32, 1, 12)
    np.testing.assert_array_equal(d['counts'], data['counts'].reshape(expected))
    np.testing.assert_allclose(d['sigma'], data['sigma'].reshape(expected), rtol=1e-15)
    np.testing.assert_allclose(d['x'], data['x'].reshape(expected), rtol=0, atol=1e-12)
    np.testing.assert_allclose(d['t'], np.repeat(data['t'], 8), rtol=0, atol=1e-15)
    assert all(o['reason'] == 'clean_ungated_wc2' for o in d['adapter_outcomes'])


def test_fixture_uses_exact_int64_ids_native_fov_bits_and_external_variance():
    fixture = to_native_mock(simulated_arrays(), np.int64(4181040337841125633))
    image, astrometry = fixture['image_rows'], fixture['astrometry_rows']
    assert image['source_id'].dtype == np.int64
    assert image['transit_id'].dtype == np.int64
    assert astrometry['obs_time_tcb'].dtype == np.int64
    np.testing.assert_array_equal(1 + ((image['transit_id'] >> 15) & 3), [1, 2, 2, 1])
    assert np.all(((image['transit_id'] >> 12) & 7) == 3)
    assert np.all(image['af19_samples'][:, :12] == 0)
    assert image['af19_samples'].shape == (4, 156)
    assert image['af19_samples'].unit == u.electron
    assert image['background'].unit == u.electron / u.pix / u.s
    assert image['sample_pos_al'].unit == u.mas
    assert astrometry['obs_time_tcb'].unit == u.ns
    assert not {'sigma', 'sample_variance', 'sample_error'} & set(image.colnames)
    assert fixture['exposure_s'] == EXPOSURE_S == 4.42
    assert 'SIMULATION' in image.meta['interpretation']
    assert image.meta['released_gaia_data'] is False


@pytest.mark.parametrize('product,field,wrong_unit', [
    ('image_rows', 'sample_pos_al', u.arcsec),
    ('image_rows', 'sample_size_al', u.deg),
    ('image_rows', 'scan_pos_angle', u.rad),
    ('image_rows', 'af19_samples', u.adu),
    ('image_rows', 'background', u.electron),
    ('astrometry_rows', 'obs_time_tcb', u.s),
    ('astrometry_rows', 'obs_time_bary_corr', u.day),
])
def test_adapter_rejects_incorrect_declared_native_units(product, field, wrong_unit):
    fixture = to_native_mock(simulated_arrays(), 4181040337841125633)
    fixture[product][field].unit = wrong_unit
    with pytest.raises(ValueError, match='native unit'):
        read_native_mock(fixture)


def test_unitless_native_serialization_remains_supported():
    fixture = to_native_mock(simulated_arrays(), 4181040337841125633)
    for key in ('image_rows', 'astrometry_rows'):
        for column in fixture[key].itercols():
            column.unit = None
    assert read_native_mock(fixture)['counts'].shape == (32, 1, 18)


def test_variance_provider_rejects_another_fixture_and_returns_copies():
    fixture = to_native_mock(simulated_arrays(), 4181040337841125633)
    context = dict(source_id=fixture['source_id'],
                   transit_id=fixture['image_rows']['transit_id'][0], ccd_index=2)
    a = fixture['variance_provider'](context)
    a[:] = 0
    assert np.all(fixture['variance_provider'](context) > 0)
    with pytest.raises(ValueError, match='outside'):
        fixture['variance_provider'](dict(context, source_id=np.int64(42)))


def test_fixture_requires_explicit_fov_and_nonlossy_source_id():
    data = simulated_arrays()
    data['fov'] = None
    with pytest.raises(ValueError, match='FoV labels'):
        to_native_mock(data, 4181040337841125633)
    with pytest.raises(ValueError, match='never a float'):
        to_native_mock(simulated_arrays(), float(4181040337841125633))


def test_fixture_refuses_shapes_it_cannot_represent():
    data = simulated_arrays()
    data['x'][0, 0, 7] += 0.1
    with pytest.raises(ValueError, match='affine'):
        to_native_mock(data, 4181040337841125633)
    data = simulated_arrays()
    data['background'] = np.broadcast_to(data['background'], data['counts'].shape).copy()
    data['background'][0, 0, 7] += 1
    with pytest.raises(ValueError, match='constant background'):
        to_native_mock(data, 4181040337841125633)

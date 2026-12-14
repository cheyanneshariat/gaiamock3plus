"""Synthetic native-schema checks; these do not validate released Gaia images."""

import copy
import os
import sys

import numpy as np
import pytest
from astropy import units as u
from astropy.table import MaskedColumn, Table

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import dr4_epoch_image as reader


def native_rows(source_id=4181040337841125632, fov=1, ccd_row=3, serial=0, wc2=False):
    """Build one draft 1D row with distinct CCD samples and scan angles."""
    tid = np.int64((2**57 + serial * 2**17) | ((fov - 1) << 15) | (ccd_row << 12))
    prefix, width = (6, 12) if wc2 else (12, 18)
    image = dict(
        source_id=np.int64(source_id), transit_id=tid, ccd_row=ccd_row,
        ra0=150.0, dec0=20.0, g_class=3 if wc2 else 2,
        n_samp_al=np.array([0, prefix] + [width] * 8, dtype=np.int8),
        n_samp_ac=np.ones(10, dtype=np.int8),
        sample_pos_al=np.arange(10, dtype=float) * 1000 - 400,
        sample_pos_ac=np.arange(10, dtype=float) * 20,
        sample_size_al=np.full(10, 58.933),
        sample_size_ac=np.full(10, 176.8),
        shear_term_al=np.linspace(0, 0.02, 10),
        shear_term_ac=np.linspace(0, 0.03, 10),
        scan_pos_angle=np.arange(10, dtype=float) * 0.001 + 30,
        parallax_factor_al=0.7, parallax_factor_ac=-0.2,
        shape_af=np.full(width, 11, dtype=np.int8),
        aocs_update=np.zeros(10, dtype=np.int8),
        ccd_acq_flags=np.full(10, 0x40, dtype=np.uint8),
        ccd_proc_flags=np.zeros(20, dtype=np.int16),
        gates=np.zeros(10, dtype=np.int8),
        background=np.arange(10, dtype=float) + 1,
        background_err=np.full(10, 0.1),
        transit_acq_flags=0x2030, transit_proc_flags=0x24,
    )
    length = prefix + (7 if ccd_row == 4 else 8) * width
    image['af19_samples'] = np.arange(length, dtype=float) + 100
    astrometry = dict(
        source_id=np.int64(source_id), transit_id=tid, ra0=150.0, dec0=20.0,
        ccd_proc_flags=np.zeros(10, dtype=np.int16),
        obs_time_tcb=np.array([reader._REF_FROM_J2010_NS + i * 4_000_000_000
                               for i in range(10)], dtype=np.int64),
        obs_time_bary_corr=120_000_000_000.0,
        centroid_pos_al=np.zeros(10),
    )
    return image, astrometry


def arguments(**overrides):
    kw = dict(time_mode=reader.TIME_MODE, noise_model=reader.NOISE_MODEL,
              read_noise_e=4.5, exposure_s=4.0)
    kw.update(overrides)
    return kw


def test_native_sample_order_geometry_time_and_electrons():
    image, ast = native_rows()
    d = reader.epoch_image_from_dr4([image], [ast], **arguments())
    assert d['counts'].shape == (8, 1, 18)
    assert d['transit_id'].dtype == np.int64
    assert d['source_id'] == image['source_id']
    assert np.array_equal(d['ccd_index'], np.arange(2, 10))
    assert np.array_equal(d['counts'][0, 0], image['af19_samples'][12:30])
    assert np.array_equal(d['counts'][-1, 0], image['af19_samples'][-18:])
    assert d['x'][0, 0, 0] == image['sample_pos_al'][2]
    assert np.allclose(np.diff(d['x'][0, 0]), 58.933)
    assert d['sample_pos_ac'][0] == image['sample_pos_ac'][2]
    assert np.allclose(d['sample_ac_coordinates'][0, 0],
                       image['sample_pos_ac'][2] + np.arange(18) * image['shear_term_ac'][2])
    assert d['native_geometry'][0]['shear_term_al'] == image['shear_term_al'][2]
    assert d['native_geometry'][0]['image_ccd_proc_flags'] == 0
    assert d['native_geometry'][0]['image_transit_proc_flags'] == 0x24
    assert d['obs_time_tcb_ns'].dtype == np.int64
    assert np.array_equal(d['obs_time_tcb_ns'], ast['obs_time_tcb'][2:])
    assert np.array_equal(d['psi'], np.deg2rad(image['scan_pos_angle'][2:]))
    assert np.isclose(d['t'][0], 128 / (365.25 * 86400))
    assert np.allclose(np.diff(d['t']), 4 / (365.25 * 86400))
    assert np.all(d['plx_factor'] == 0.7)
    assert d['background'][0, 0, 0] == 3 * 4 * 12
    assert np.allclose(d['sigma'][0, 0] ** 2,
                       np.maximum(d['counts'][0, 0] - 144, 0) + 144 + 4.5**2)
    assert d['metadata']['time_mode'] == reader.TIME_MODE
    assert not d['metadata']['background_subtracted']
    assert not d['metadata']['final_dr4_validated']


def test_peak_centroid_check_matches_native_ccds_and_preserves_science_masks():
    im, ast = native_rows(serial=1)
    im2, ast2 = native_rows(serial=2)
    peak = im['sample_pos_al'] + 17*im['sample_size_al']
    ast['centroid_pos_al'] = np.ma.array(peak-np.arange(10)*31., mask=np.zeros(10,bool))
    ast['centroid_pos_al'].mask[4] = True
    ast['ccd_proc_flags'][5] = 1
    # Equal largest samples on AF7 have an ambiguous peak.
    im['af19_samples'][12+(7-2)*18+16] = im['af19_samples'][12+(7-2)*18+17]
    del ast2['centroid_pos_al']
    sources = [im, im2]
    astrometry = [ast2, ast]
    plain = reader.epoch_image_from_dr4(sources, astrometry, **arguments())
    result = reader.epoch_image_from_dr4(sources, astrometry, **arguments(check_peak_centroid=True))
    assert 'peak_centroid_check' not in plain
    np.testing.assert_array_equal(plain['counts'],result['counts'])
    assert plain['adapter_outcomes'] == result['adapter_outcomes']
    first, second = sorted(result['peak_centroid_check'],key=lambda visit: visit['transit_id'])
    assert first['transit_id'] == int(im['transit_id'])
    assert first['ccd_indices'] == [2,3,4,6,7,8,9]
    assert first['peak_minus_centroid_mas'] == pytest.approx([62.,93.,None,186.,None,248.,279.])
    assert first['span_mas'] == pytest.approx(217.)
    assert first['n_compared'] == 5
    assert second['transit_id'] == int(im2['transit_id'])
    assert second['n_compared'] == 0 and second['span_mas'] is None
    assert second['peak_minus_centroid_mas'] == [None]*8
    with pytest.raises(ValueError,match='must be a boolean'):
        reader.epoch_image_from_dr4(sources, astrometry, **arguments(check_peak_centroid='false'))


def test_astropy_rows_and_exact_composite_join():
    a, ast_a = native_rows(source_id=4181040337841125632)
    b, ast_b = native_rows(source_id=4181040337841125633)
    b['af19_samples'] = b['af19_samples'] + 10000
    # Identical transit IDs occur for distinct matched peaks. Preserve both.
    out = reader.read_epoch_images(Table(rows=[a, b]), Table(rows=[ast_b, ast_a]), **arguments())
    assert set(out['sources']) == {a['source_id'], b['source_id']}
    assert np.array_equal(out['sources'][b['source_id']]['counts'][0, 0], b['af19_samples'][12:30])
    d = reader.epoch_image_from_dr4([a, b], [ast_b, ast_a], source_id=b['source_id'], **arguments())
    assert d['source_id'] == b['source_id']
    with pytest.raises(reader.EpochImageSupportError):
        reader.epoch_image_from_dr4([a, b], [ast_b, ast_a], **arguments())


def test_join_never_substitutes_another_transit_of_same_source():
    image, _ = native_rows(serial=0)
    _, ast = native_rows(serial=1)
    out = reader.read_epoch_images([image], [ast], **arguments())
    assert not out['sources']
    assert {r['reason'] for r in out['outcomes']} == {'missing_epoch_astrometry', 'missing_epoch_image'}


def test_absent_requested_source_has_a_missing_outcome():
    image, ast = native_rows()
    out = reader.read_epoch_images([image], [ast], source_id=np.int64(42), **arguments())
    assert not out['sources']
    assert out['outcomes'] == [dict(source_id=np.int64(42), transit_id=None,
                                    ccd_index=None, status='missing',
                                    reason='requested_source_absent')]


@pytest.mark.parametrize('fov', [1, 2])
def test_actual_native_fov_bit_values(fov):
    image, ast = native_rows(fov=fov)
    assert ((int(image['transit_id']) >> 15) & 3) == fov - 1
    assert reader.fov_from_transit_id(image['transit_id']) == fov
    d = reader.epoch_image_from_dr4([image], [ast], **arguments())
    assert np.all(d['fov'] == fov)


@pytest.mark.parametrize('value', [float(4181040337841125632), True, -1, 2**63])
def test_lossy_or_invalid_identifiers_fail(value):
    image, ast = native_rows()
    image['source_id'] = value
    with pytest.raises(ValueError):
        reader.read_epoch_images([image], [ast], **arguments())


def test_duplicate_keys_fail_and_reserved_fov_is_rejected():
    image, ast = native_rows()
    with pytest.raises(ValueError, match='duplicate'):
        reader.read_epoch_images([image, image], [ast], **arguments())
    image['transit_id'] = np.int64(int(image['transit_id']) | (2 << 15))
    ast['transit_id'] = image['transit_id']
    out = reader.read_epoch_images([image], [ast], **arguments())
    assert out['outcomes'][0]['status'] == 'rejected'
    assert 'reserved FoV' in out['outcomes'][0]['detail']


def test_missing_gated_and_bad_ccds_stay_distinct():
    image, ast = native_rows()
    image['ccd_acq_flags'][2] = 0x80
    image['sample_pos_al'][2] = np.nan
    image['gates'][3] = 4
    image['ccd_proc_flags'][4] = 0x100
    ast['ccd_proc_flags'][5] = 0x4000
    d = reader.epoch_image_from_dr4([image], [ast], **arguments())
    assert np.array_equal(d['ccd_index'], [6, 7, 8, 9])
    reasons = {o['ccd_index']: (o['status'], o['reason']) for o in d['adapter_outcomes']}
    assert reasons[2] == ('missing', 'missing_ccd_window')
    assert reasons[3] == ('unsupported', 'gated_window')
    assert reasons[4] == ('rejected', 'ccd_processing_flags')
    assert reasons[5] == ('rejected', 'ccd_processing_flags')


def test_row_four_does_not_invent_af9_or_shift_sample_order():
    image, ast = native_rows(ccd_row=4)
    d = reader.epoch_image_from_dr4([image], [ast], **arguments())
    assert d['counts'].shape == (7, 1, 18)
    assert np.array_equal(d['ccd_index'], np.arange(2, 9))
    assert np.array_equal(d['counts'][-1, 0], image['af19_samples'][-18:])
    assert d['adapter_outcomes'][-1]['reason'] == 'ccd_not_installed'


@pytest.mark.parametrize('row_number,total', [(3, 102), (4, 90)])
def test_wc2_uses_six_sample_af1_prefix_and_twelve_sample_windows(row_number, total):
    image, ast = native_rows(ccd_row=row_number, wc2=True)
    count = 7 if row_number == 4 else 8
    assert image['af19_samples'].shape == (total,)
    seen = []

    def variance(context):
        seen.append(context)
        return np.arange(12) + 1.0

    d = reader.epoch_image_from_dr4([image], [ast], window_class='wc2',
                                    time_mode=reader.TIME_MODE, exposure_s=4.,
                                    variance_provider=variance)
    assert d['counts'].shape == (count, 1, 12)
    assert d['n_samples'] == 12 and d['metadata']['g_class'] == 3
    assert d['metadata']['window_class'] == 'wc2'
    np.testing.assert_array_equal(d['counts'][:, 0], np.arange(106, 100 + total).reshape(count, 12))
    np.testing.assert_array_equal(d['ccd_index'], np.arange(2, 2 + count))
    np.testing.assert_allclose(d['sigma'][0, 0] ** 2, np.arange(12) + 1.)
    assert seen[0]['n_samples'] == 12 and seen[0]['g_class'] == 3
    assert seen[0]['background_e'] == 3 * 4 * 12
    np.testing.assert_allclose(d['x'][0, 0], image['sample_pos_al'][2] + np.arange(12) * 58.933)
    np.testing.assert_allclose(d['sample_ac_coordinates'][0, 0],
                               image['sample_pos_ac'][2] + np.arange(12) * image['shear_term_ac'][2])
    assert np.isclose(d['t'][0], 128 / (365.25 * 86400))
    if row_number == 4:
        assert d['adapter_outcomes'][-1]['reason'] == 'ccd_not_installed'


def test_wc2_keeps_missing_and_wrong_variance_windows_out_of_the_fit():
    image, ast = native_rows(wc2=True)
    image['ccd_acq_flags'][2] = 0x80
    image['ccd_acq_flags'][3] |= 0x20
    image['ccd_acq_flags'][7] = 0
    image['af19_samples'] = np.ma.array(image['af19_samples'], mask=False)
    image['af19_samples'].mask[6 + 2 * 12] = True
    ast['obs_time_tcb'] = np.ma.array(ast['obs_time_tcb'], mask=False)
    ast['obs_time_tcb'].mask[6] = True
    out = reader.read_epoch_images([image], [ast], window_class='wc2',
                                   time_mode=reader.TIME_MODE, exposure_s=4.,
                                   variance_provider=lambda c: np.ones(18 if c['ccd_index'] == 5 else 12))
    data = out['sources'][image['source_id']]
    np.testing.assert_array_equal(data['ccd_index'], [8, 9])
    outcome = {row['ccd_index']: row for row in out['outcomes']}
    assert outcome[2]['reason'] == 'missing_ccd_window'
    assert outcome[3]['reason'] == 'non_nominal_ccd_acquisition'
    assert 'masked samples' in outcome[4]['detail']
    assert '12 variances' in outcome[5]['detail']
    assert outcome[6]['reason'] == 'missing_ccd_metadata'
    assert outcome[7]['reason'] == 'narrow_window_acquisition'


def test_selects_one_explicit_class_and_retains_other_class_in_ledger():
    a, ast_a = native_rows(serial=0)
    b, ast_b = native_rows(serial=1, wc2=True)
    unmatched, _ = native_rows(serial=2, wc2=True)
    for name, selected, omitted, samples in [('wc1', a, b, 18), ('wc2', b, a, 12)]:
        d = reader.epoch_image_from_dr4([a, b, unmatched], [ast_b, ast_a], **arguments(window_class=name))
        assert d['counts'].shape == (8, 1, samples)
        assert np.all(d['transit_id'] == selected['transit_id'])
        skipped = [row for row in d['adapter_outcomes'] if row['reason'] == 'unselected_window_class']
        assert len(skipped) == 1 and skipped[0]['transit_id'] == omitted['transit_id']
        missing = [row for row in d['adapter_outcomes'] if row['reason'] == 'missing_epoch_astrometry']
        assert len(missing) == 1 and missing[0]['transit_id'] == unmatched['transit_id']
    with pytest.raises(ValueError, match='window_class'):
        reader.read_epoch_images([a, b], [ast_a, ast_b], **arguments(window_class='all'))


def test_masked_time_or_flags_discard_only_affected_ccd():
    image, ast = native_rows()
    image['ccd_proc_flags'] = np.ma.array(image['ccd_proc_flags'], mask=False)
    image['ccd_proc_flags'].mask[9] = True
    ast['obs_time_tcb'] = np.ma.array(ast['obs_time_tcb'], mask=False)
    ast['obs_time_tcb'].mask[2] = True
    d = reader.epoch_image_from_dr4([image], [ast], **arguments())
    assert np.array_equal(d['ccd_index'], np.arange(3, 9))
    missing = [o for o in d['adapter_outcomes'] if o['status'] == 'missing']
    assert {o['ccd_index'] for o in missing} == {2, 9}
    assert all(o['reason'] == 'missing_ccd_metadata' for o in missing)


@pytest.mark.parametrize('field,value,reason', [
    ('g_class', 0, 'unsupported_window_class'),
    ('shape_af', np.full(18, -1, dtype=np.int8), 'truncated_or_trimmed_window'),
    ('af19_samples', np.arange(12), 'invalid_native_data'),
    ('transit_proc_flags', 0x800, 'transit_processing_flags'),
    ('ccd_row', 2, 'invalid_native_data'),
])
def test_unsupported_and_invalid_rows_have_explicit_outcomes(field, value, reason):
    image, ast = native_rows()
    image[field] = value
    out = reader.read_epoch_images([image], [ast], **arguments())
    assert not out['sources']
    assert out['outcomes'][0]['reason'] == reason


def test_missing_native_field_and_empty_support_exception_keep_ledger():
    image, ast = native_rows()
    del image['shape_af']
    with pytest.raises(reader.EpochImageSupportError) as exc:
        reader.epoch_image_from_dr4([image], [ast], **arguments())
    assert exc.value.outcomes[0]['status'] == 'missing'
    assert exc.value.outcomes[0]['reason'] == 'missing_native_field'


@pytest.mark.parametrize('overrides', [
    dict(time_mode=None), dict(exposure_s=None), dict(noise_model=None),
    dict(read_noise_e=None), dict(time_mode='exact'),
])
def test_time_exposure_and_noise_assumptions_must_be_explicit(overrides):
    image, ast = native_rows()
    with pytest.raises(ValueError):
        reader.read_epoch_images([image], [ast], **arguments(**overrides))


def test_external_variance_provider_has_native_context_and_no_hidden_noise():
    image, ast = native_rows()
    calls = []

    def variance(context):
        calls.append(context)
        return np.full(18, 25.0)

    d = reader.epoch_image_from_dr4(
        [image], [ast], time_mode=reader.TIME_MODE,
        exposure_s=lambda c: c['ccd_index'] + 0.5, variance_provider=variance)
    assert np.all(d['sigma'] == 5)
    assert len(calls) == 8
    assert calls[0]['source_id'] == image['source_id']
    assert calls[0]['background_e'] == 3 * 2.5 * 12
    assert calls[0]['image_row'] is image
    assert d['metadata']['noise_model'] == 'external_variance_provider'
    with pytest.raises(ValueError, match='used alone'):
        reader.read_epoch_images([image], [ast], variance_provider=variance, **arguments())


@pytest.mark.parametrize('variance', [np.zeros(18), np.ones(17), np.full(18, np.nan),
                                    np.ma.array(np.ones(18), mask=[True] + [False] * 17)])
def test_invalid_external_variance_does_not_produce_sigma(variance):
    image, ast = native_rows()
    out = reader.read_epoch_images(
        [image], [ast], time_mode=reader.TIME_MODE, exposure_s=4,
        variance_provider=lambda c: variance)
    assert not out['sources']
    assert len(out['outcomes']) == 8
    assert all(o['reason'] == 'invalid_window_or_noise' for o in out['outcomes'])


def test_missing_masked_and_nonfinite_samples_are_not_zero_filled():
    image, ast = native_rows()
    image['af19_samples'] = np.ma.array(image['af19_samples'], mask=False)
    image['af19_samples'].mask[12] = True
    image['af19_samples'][30] = np.nan
    d = reader.epoch_image_from_dr4([image], [ast], **arguments())
    assert np.array_equal(d['ccd_index'], np.arange(4, 10))
    assert sum(o['status'] == 'rejected' for o in d['adapter_outcomes']) == 2


def test_time_units_and_reference_mismatch_reject_data():
    image, ast = native_rows()
    wrong_units = copy.deepcopy(ast)
    wrong_units['obs_time_tcb'] //= 10**9
    out = reader.read_epoch_images([image], [wrong_units], **arguments())
    assert not out['sources']
    assert all('check ns units' in o['detail'] for o in out['outcomes'])
    ast['ra0'] += 0.001
    out = reader.read_epoch_images([image], [ast], **arguments())
    assert out['outcomes'][0]['reason'] == 'invalid_native_data'


def test_input_arrays_are_preserved():
    image, ast = native_rows()
    before_image = copy.deepcopy(image)
    before_ast = copy.deepcopy(ast)
    reader.read_epoch_images([image], [ast], **arguments())
    for actual, before in ((image, before_image), (ast, before_ast)):
        for key in actual:
            assert np.array_equal(actual[key], before[key])


class MockDataLink:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def load_data(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses[kwargs['retrieval_type']]


def test_datalink_fetch_unwraps_every_table_with_explicit_native_request():
    from astropy.io.votable import from_table
    def votable(table):
        table = table.copy()
        # VOTable has unsignedByte, but no signed-byte primitive.
        for column in table.itercols():
            if column.dtype == np.dtype('int8'):
                table[column.name] = np.asarray(column, dtype=np.int16)
        return from_table(table)

    image0, ast0 = native_rows(serial=0)
    image1, ast1 = native_rows(serial=1)
    # Exercise tables, complete VOTable files, and VOTable TableElements.
    image_table = Table(rows=[image1])
    client = MockDataLink(dict(
        EPOCH_IMAGE={'part_a': [Table(rows=[image0])],
                    'part_b': (votable(image_table),)},
        EPOCH_ASTROMETRY={'part_a': [votable(Table(rows=[ast0])).get_first_table()],
                         'part_b': Table(rows=[ast1])}))
    out = reader.fetch_epoch_products(image0['source_id'], client=client)
    assert len(client.calls) == 2
    for call, kind in zip(client.calls, ('EPOCH_IMAGE', 'EPOCH_ASTROMETRY')):
        assert call == dict(ids=[int(image0['source_id'])], data_release='Gaia DR4',
                            data_structure='DATAMODEL_GAIA', retrieval_type=kind,
                            format='votable', verbose=False)
    for name in ('image_rows', 'astrometry_rows'):
        assert len(out[name]) == 2
        assert out[name]['source_id'].dtype == np.int64
        assert out[name]['transit_id'].dtype == np.int64
        np.testing.assert_array_equal(out[name]['transit_id'], [image0['transit_id'], image1['transit_id']])
    # Native per-CCD and flattened sample columns retain their array dimensions.
    assert out['image_rows']['ccd_proc_flags'].shape == (2, 20)
    assert out['image_rows']['af19_samples'].shape == (2, 156)
    np.testing.assert_array_equal(out['image_rows']['af19_samples'][1], image1['af19_samples'])


@pytest.mark.parametrize('response', [{}, [], None, {'empty': [Table()]}])
def test_empty_datalink_products_raise(response):
    client = MockDataLink(dict(EPOCH_IMAGE=response))
    with pytest.raises(ValueError, match='empty EPOCH_IMAGE'):
        reader.fetch_epoch_product(4181040337841125633, 'EPOCH_IMAGE', client=client)


def test_datalink_rejects_unit_error_before_stacking():
    image0, _ = native_rows(serial=0)
    image1, _ = native_rows(serial=1)
    wrong = Table(rows=[image0])
    correct = Table(rows=[image1])
    wrong['sample_pos_al'].unit = u.arcsec
    correct['sample_pos_al'].unit = u.mas
    client = MockDataLink(dict(EPOCH_IMAGE={'parts': [wrong, correct]}))

    with pytest.raises(ValueError, match=r'EPOCH_IMAGE.sample_pos_al must use native unit mas'):
        reader.fetch_epoch_product(image0['source_id'], 'EPOCH_IMAGE', client=client)


def test_datalink_float_id_fails_before_client_call():
    client = MockDataLink({})
    with pytest.raises(ValueError, match='never a float'):
        reader.fetch_epoch_products(float(4181040337841125633), client=client)
    assert client.calls == []
    with pytest.raises(ValueError, match='retrieval_type'):
        reader.fetch_epoch_product(4181040337841125633, 'ALL', client=client)
    assert client.calls == []


@pytest.mark.parametrize('problem', ['missing_id', 'float_id', 'nested_id', 'wrong_source', 'different_columns'])
def test_datalink_malformed_identity_or_columns_are_not_guessed(problem):
    image, _ = native_rows()
    table = Table(rows=[image])
    if problem == 'missing_id':
        table.remove_column('transit_id')
    elif problem == 'float_id':
        table['source_id'] = np.asarray(table['source_id'], float)
    elif problem == 'nested_id':
        table['transit_id'] = np.array([[image['transit_id'], image['transit_id'] + 1]])
    elif problem == 'wrong_source':
        table['source_id'] = np.array([42], dtype=np.int64)
    if problem == 'different_columns':
        other = table.copy()
        other.remove_column('g_class')
        response = {'a': [table], 'b': [other]}
    else:
        response = {'a': [table]}
    client = MockDataLink(dict(EPOCH_IMAGE=response))
    with pytest.raises(ValueError):
        reader.fetch_epoch_product(image['source_id'], 'EPOCH_IMAGE', client=client)


@pytest.mark.parametrize('kind,missing', [
    ('EPOCH_IMAGE', 'af19_samples'),
    ('EPOCH_ASTROMETRY', 'centroid_pos_al'),
])
def test_datalink_rejects_mislabeled_product_with_valid_ids(kind, missing):
    image, ast = native_rows()
    returned = ast if kind == 'EPOCH_IMAGE' else image
    client = MockDataLink({kind: [Table(rows=[returned])]})
    with pytest.raises(ValueError, match=rf'{kind}.*{missing}'):
        reader.fetch_epoch_product(image['source_id'], kind, client=client)


@pytest.mark.parametrize('reverse', [False, True])
def test_datalink_validates_units_before_shards_can_relabel_values(reverse):
    image0, _ = native_rows(serial=0)
    image1, _ = native_rows(serial=1)
    bad = Table(rows=[image0])
    bad['sample_size_al'].unit = u.arcsec
    good = Table(rows=[image1])
    good['sample_size_al'].unit = u.mas
    shards = [bad, good]
    if reverse:
        shards.reverse()
    client = MockDataLink({'EPOCH_IMAGE': shards})
    with pytest.raises(ValueError, match=r'EPOCH_IMAGE.*sample_size_al.*mas.*arcsec'):
        reader.fetch_epoch_product(image0['source_id'], 'EPOCH_IMAGE', client=client)


def test_datalink_does_not_merge_conflicting_units_in_other_columns():
    image0, _ = native_rows(serial=0)
    image1, _ = native_rows(serial=1)
    a, b = Table(rows=[image0]), Table(rows=[image1])
    a['uninterpreted_column'] = [1.] * u.deg
    b['uninterpreted_column'] = [1.] * u.arcsec
    client = MockDataLink({'EPOCH_IMAGE': [a, b]})
    with pytest.raises(ValueError, match=r'EPOCH_IMAGE.*uninterpreted_column.*conflicting units'):
        reader.fetch_epoch_product(image0['source_id'], 'EPOCH_IMAGE', client=client)


def test_datalink_stacks_mixed_width_windows_without_padding_or_losing_masks():
    wc1, ast1 = native_rows(serial=0)
    wc2, ast2 = native_rows(serial=1, ccd_row=4, wc2=True)
    sh1, sh2 = Table(rows=[wc1]), Table(rows=[wc2])
    sh1['af19_samples'].unit = u.electron
    mask = np.zeros((1, 90), dtype=bool)
    mask[0, 6] = True
    sh2.replace_column('af19_samples', MaskedColumn([wc2['af19_samples']], mask=mask))
    # Exercise actual VOTable parsing on the masked shard. Use an ordinary
    # Table for the other, as Astropy cannot write electron in CDS units.
    from astropy.io.votable import from_table, parse, writeto
    from io import BytesIO

    serialized = sh2.copy()
    for column in serialized.itercols():
        if column.dtype == np.dtype('int8'):
            serialized[column.name] = np.asarray(column, dtype=np.int16)
    xml = BytesIO()
    writeto(from_table(serialized), xml, tabledata_format='binary2')
    xml.seek(0)
    client = MockDataLink(dict(EPOCH_IMAGE={'part_a': [sh1], 'part_b': [parse(xml)]},
                               EPOCH_ASTROMETRY=Table(rows=[ast2, ast1])))
    out = reader.fetch_epoch_products(str(wc1['source_id']), client=client)
    images = out['image_rows']
    assert images['af19_samples'].unit == u.electron
    assert [len(row['shape_af']) for row in images] == [18, 12]
    assert [len(row['af19_samples']) for row in images] == [156, 90]
    np.testing.assert_array_equal(images[0]['af19_samples'], wc1['af19_samples'])
    np.testing.assert_array_equal(images[1]['af19_samples'].mask, mask[0])
    # The raw merged fetch result records what was requested, not validation.
    provenance = images.meta['gaiamock3plus_datalink']
    assert provenance['source_id'] == int(wc1['source_id'])
    assert provenance['retrieval_type'] == 'EPOCH_IMAGE'
    assert provenance['shard_rows'] == [1, 1]
    assert provenance['checked_against'] == reader.SCHEMA
    assert not provenance['final_dr4_validated']
    assert 'gaiamock3plus_datalink' not in sh1.meta
    assert sh1['af19_samples'].shape == (1, 156)
    assert sh2['af19_samples'].shape == (1, 90)
    d1 = reader.epoch_image_from_dr4(**out, **arguments())
    d2 = reader.epoch_image_from_dr4(**out, **arguments(window_class='wc2'))
    np.testing.assert_array_equal(d1['counts'][0, 0], wc1['af19_samples'][12:30])
    np.testing.assert_array_equal(d2['counts'][0, 0], wc2['af19_samples'][18:30])
    assert d2['ccd_index'].tolist() == [3, 4, 5, 6, 7, 8]
    assert any('masked samples' in item.get('detail', '') for item in d2['adapter_outcomes'])


@pytest.mark.skipif(not os.environ.get('GAIA_DR4_PRERELEASE'), reason='set the official prerelease XML path')
def test_datalink_prerelease_astrometry_shards_preserve_actual_times_and_ids():
    from gaiamock3plus.gaiamock_observations import read_epoch_astrometry

    source = 1457486023639239296
    table = Table.read(os.environ['GAIA_DR4_PRERELEASE'])
    original = table[table['source_id'] == source]
    client = MockDataLink({'EPOCH_ASTROMETRY': [original[:1], original[1:]]})
    rows = reader.fetch_epoch_product(str(source), 'EPOCH_ASTROMETRY', client=client)
    expected = read_epoch_astrometry(original, source)
    measured = read_epoch_astrometry(rows, source)
    assert len(rows) == 115
    assert len(measured['transit_id']) == 85
    np.testing.assert_array_equal(measured['transit_id'], expected['transit_id'])
    np.testing.assert_array_equal(measured['ccd_data']['obs_time_tcb_ns'],
                                  expected['ccd_data']['obs_time_tcb_ns'])
    np.testing.assert_array_equal(measured['ast_obs'], expected['ast_obs'])

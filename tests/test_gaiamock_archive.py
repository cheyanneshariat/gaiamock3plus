"""Local and mocked checks of the raw one-source archive transport."""

import base64
from http.client import IncompleteRead
from io import BytesIO
import re
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs
from zipfile import ZIP_DEFLATED, ZipFile

from astropy import units as u
from astropy.io.votable import from_table
from astropy.io.votable.tree import Info
from astropy.table import MaskedColumn, Table
import numpy as np
import pytest

from gaiamock3plus import gaiamock_archive as archive


SOURCE = 1457486023639239297
VISIT = 2**57 + 3


def native_rows(product, *, source=SOURCE, visit=VISIT, width=3):
    table = Table({'source_id': np.array([source], 'int64'), 'transit_id': np.array([visit], 'int64')})
    if product == 'epoch_astrometry':
        table['centroid_pos_al'] = [[1.1, 0.0, 3.2]] * u.mas
        table['obs_time_tcb'] = np.array([[2**55 + 3, 2**55 + 9, 2**55 + 12]], 'int64')
        table['obs_time_tcb'].unit = u.ns
        table['obs_time_bary_corr'] = np.array([16], 'int64')
        table['obs_time_bary_corr'].unit = u.ns
    elif product == 'epoch_image':
        table['af19_samples'] = MaskedColumn([np.arange(width, dtype=float)],
                                            mask=[[True] + [False] * (width - 1)])
        table['n_samp_al'] = [[18, 18, 18]]
        table['sample_pos_al'] = [[10.8, 17.5, 22.0]] * u.mas
    elif product == 'rvs_single':
        table['radial_velocity'] = [-12.5] * u.km / u.s
        table['obs_time_rv'] = [7.3]
    elif product == 'rvs_double':
        table['radial_velocity_primary'] = [-12.5] * u.km / u.s
        table['radial_velocity_secondary'] = [17.5] * u.km / u.s
        table['covariance_v1_v2'] = MaskedColumn([0.0], mask=[True], unit=(u.km / u.s)**2)
        table['obs_time_rv'] = [7.3]
    elif product == 'rvs_transit_description':
        table['is_ccd_valid'] = [[True, False, True]]
        table['ccd_status'] = np.array([[2**54 + 3, 2**54 + 7, 2**54 + 11]], 'int64')
        table['ccd_obs_times'] = np.array([[2**55 + 3, 2**55 + 9, 2**55 + 12]], 'int64')
    elif product == 'rvs_epoch_spectrum':
        table['flux'] = MaskedColumn([np.ones(961)], mask=[[True] + [False] * 960])
        table['flux_error'] = [np.full(961, .1)]
        table['obs_time_rv'] = [2179.5] * u.day
        table['combined_ccds'] = [3]
    return table


def votable_bytes(table, *, tap=False, binary=False, late_status=None):
    document = from_table(table)
    if tap:
        document.resources[0].infos.append(Info(name='QUERY_STATUS', value='OK'))
    buffer = BytesIO()
    document.to_xml(buffer, tabledata_format='binary2' if binary else 'tabledata')
    # Astropy can read the native unit, but its CDS formatter cannot write it.
    payload = buffer.getvalue().replace(b'name="af19_samples"', b'name="af19_samples" unit="electron"')
    if late_status is not None:
        tail = f'<INFO name="QUERY_STATUS" value="{late_status}"/>'.encode()
        payload = payload.replace(b'</TABLE>', b'</TABLE>' + tail)
    return payload


def zip_bytes(*members):
    buffer = BytesIO()
    with ZipFile(buffer, 'w', compression=ZIP_DEFLATED) as bundle:
        for name, data in members:
            bundle.writestr(name, data)
    return buffer.getvalue()


def test_release_electron_units_keep_values_and_reject_wrong_field(tmp_path):
    table = native_rows('epoch_image')
    table['background'] = [[1.25, 1.75]]
    payload = votable_bytes(table, binary=True).replace(b'unit="electron"', b'unit="&apos;&apos;electron&apos;&apos;"')
    payload = payload.replace(b'name="background"', b'name="background" unit="&apos;electron&apos;.s**-1.pixel**-1"')
    path = tmp_path / 'image.xml'
    path.write_bytes(payload)
    result = archive.read_product(path, str(SOURCE), 'epoch_image')
    assert result['af19_samples'].unit == u.electron
    assert result['background'].unit == u.electron / u.pix / u.s
    np.testing.assert_array_equal(result['af19_samples'].mask, table['af19_samples'].mask)
    np.testing.assert_array_equal(result['background'], table['background'])
    assert path.read_bytes() == payload
    path.write_bytes(payload.replace(b'unit="mas"', b'unit="&apos;&apos;electron&apos;&apos;"'))
    with pytest.raises(ValueError, match='unit'):
        archive.read_product(path, str(SOURCE), 'epoch_image')


class Response(BytesIO):
    def __init__(self, payload, *, status=200, headers=None):
        super().__init__(payload)
        self.status = status
        self.headers = {'Content-Type': 'application/octet-stream'}
        self.headers.update(headers or {})


@pytest.mark.parametrize(('product', 'endpoint', 'query_part'), [
    ('epoch_astrometry', archive._ESA_DATALINK, 'EPOCH_ASTROMETRY'),
    ('epoch_image', archive._ESA_DATALINK, 'EPOCH_IMAGE'),
    ('rvs_single', archive._AIP_TAP, 'rvs_epoch_parameters_single'),
    ('rvs_double', archive._AIP_TAP, 'rvs_epoch_parameters_double'),
    ('rvs_transit_description', archive._ESA_TAP, 'rvs_transit_description'),
    ('rvs_epoch_spectrum', archive._ESA_DATALINK, 'EPOCH_SPECTRUM_RVS'),
])
def test_archive_request_and_unchanged_bytes(tmp_path, monkeypatch, product, endpoint, query_part):
    tap = endpoint != archive._ESA_DATALINK
    payload = votable_bytes(native_rows(product), tap=tap, binary=True)
    wire = payload if tap else zip_bytes(('native.xml', payload))

    def open_response(request, *, timeout):
        assert request.full_url == endpoint
        assert request.get_method() == 'POST'
        assert request.get_header('Accept-encoding') == 'identity'
        assert timeout > 0
        parameters = parse_qs(request.data.decode('ascii'))
        if tap:
            assert parameters['QUERY'] == [f'SELECT * FROM gaiadr4.{query_part} WHERE source_id = {SOURCE}']
            assert parameters['MAXREC'] == [str(archive._MAX_TAP_ROWS)]
        else:
            assert parameters['ID'] == [str(SOURCE)]
            assert parameters['RETRIEVAL_TYPE'] == [query_part]
            assert parameters['RELEASE'] == ['Gaia DR4']
            assert parameters['DATA_STRUCTURE'] == ['DATAMODEL_GAIA']
        return Response(wire, headers={'Content-Length': str(len(wire))})

    monkeypatch.setattr(archive, '_open_archive', open_response)
    path = tmp_path / 'original.wire'
    metadata = archive.download_product(str(SOURCE), product, path, max_bytes=len(wire))
    assert path.read_bytes() == wire
    assert metadata['endpoint'] == endpoint
    assert metadata['format'] == ('votable' if tap else 'zip')
    assert metadata['bytes'] == len(wire)
    table = archive.read_product(path, str(SOURCE), product)
    assert len(table) == 1
    assert table['source_id'][0] == SOURCE and table['transit_id'][0] == VISIT
    assert not table.meta['gaiamock3plus_archive']['final_dr4_validated']
    assert table.meta['gaiamock3plus_archive']['declared_release'] is None
    if product == 'rvs_double':
        assert np.ma.is_masked(table['covariance_v1_v2'][0])
        assert table['covariance_v1_v2'].unit == (u.km / u.s)**2
    if product == 'rvs_transit_description':
        assert table['ccd_status'][0][0] == 2**54 + 3
    if product == 'rvs_epoch_spectrum':
        assert np.ma.is_masked(table['flux'][0][0])
        assert table['flux'][0][1] == 1.


@pytest.mark.parametrize(('name', 'replacement', 'match'), [
    ('flux_error', [[.1, .1]], 'native 961-bin'),
    ('obs_time_rv', [2179.5] * u.s, 'scalar days'),
])
def test_reject_incompatible_rvs_spectrum(tmp_path, name, replacement, match):
    table = native_rows('rvs_epoch_spectrum')
    table.replace_column(name, replacement)
    path = tmp_path / 'native.xml'
    path.write_bytes(votable_bytes(table, binary=True))
    with pytest.raises(ValueError, match=match):
        archive.read_product(path, str(SOURCE), 'rvs_epoch_spectrum')


def test_multiple_datalink_shards_preserve_masks_and_reject_contradictions(tmp_path):
    path = tmp_path / 'original.zip'
    table = native_rows('epoch_image')
    first = votable_bytes(table, binary=True)
    second = votable_bytes(native_rows('epoch_image', visit=VISIT + 1, width=5), binary=True)
    path.write_bytes(zip_bytes(('x/first.xml', first), ('x/second.xml', second), ('README.txt', b'Description')))
    image = archive.read_product(path, str(SOURCE), 'epoch_image')
    assert image['transit_id'].tolist() == [VISIT, VISIT + 1]
    assert image['af19_samples'].unit == u.electron
    assert image['af19_samples'][0].tolist() == [None, 1.0, 2.0]
    assert image['af19_samples'][1].tolist() == [None, 1.0, 2.0, 3.0, 4.0]

    path.write_bytes(zip_bytes(('first.xml', first), ('dup.xml', first)))
    with pytest.raises(ValueError, match='duplicate transit_id'):
        archive.read_product(path, str(SOURCE), 'epoch_image')

    missing = votable_bytes(table[:0])
    path.write_bytes(zip_bytes(('first.xml', first), ('second.xml', missing)))
    with pytest.raises(ValueError, match='both empty and populated'):
        archive.read_product(path, str(SOURCE), 'epoch_image')


def test_parse_relevant_empty_table_but_refuse_other_empty_schema(tmp_path):
    path = tmp_path / 'download.xml'
    table = native_rows('rvs_single')[:0]
    path.write_bytes(votable_bytes(table, tap=True))
    empty = archive.read_product(path, str(SOURCE), 'rvs_single')
    assert len(empty) == 0
    assert empty['source_id'].dtype == np.dtype('int64')
    with pytest.raises(ValueError, match='lacks native fields'):
        archive.read_product(path, str(SOURCE), 'rvs_double')


def test_accept_aips_descriptive_source_id_ucd(tmp_path):
    path = tmp_path / 'download.xml'
    raw = votable_bytes(native_rows('rvs_single'), tap=True)
    path.write_bytes(raw.replace(b'name="source_id"', b'name="source_id" ucd="meta.id;meta.main;meta.ref"'))
    table = archive.read_product(path, str(SOURCE), 'rvs_single')
    assert table['source_id'][0] == SOURCE


@pytest.mark.parametrize('tag', ['INFO', 'PARAM'])
@pytest.mark.parametrize('release', ['Gaia DR3', 'Gaia DR4 prerelease', 'DR4-wrong', 'Gaia DR4_RC3'])
def test_explicit_other_release_is_invalid(tmp_path, tag, release):
    path = tmp_path / 'download.xml'
    raw = votable_bytes(native_rows('epoch_astrometry'))
    extra = ' datatype="char" arraysize="*"' if tag == 'PARAM' else ''
    marker = f'<{tag} name="data_release" value="{release}"{extra}/>'.encode()
    path.write_bytes(raw.replace(b'<TABLE>', marker + b'<TABLE>', 1))
    with pytest.raises(ValueError, match='release other than Gaia DR4'):
        archive.read_product(path, str(SOURCE), 'epoch_astrometry')


def test_release_declaration_is_separate_from_request_provenance(tmp_path):
    path = tmp_path / 'download.zip'
    raw = votable_bytes(native_rows('epoch_image'))
    marker = b'<PARAM name="release" datatype="char" arraysize="*" value=" Gaia  DR4 "/>'
    first = raw.replace(b'<TABLE>', marker + b'<TABLE>', 1)
    second = votable_bytes(native_rows('epoch_image', visit=VISIT + 1))
    path.write_bytes(zip_bytes(('first.xml', first), ('second.xml', second)))
    table = archive.read_product(path, str(SOURCE), 'epoch_image')
    assert table.meta['gaiamock3plus_archive']['declared_release'] is None
    assert table.meta['gaiamock3plus_archive']['release_declarations'] == [' Gaia  DR4 ']

    second = second.replace(b'<TABLE>', b'<INFO name="RELEASE" value="gaiadr4"/><TABLE>', 1)
    path.write_bytes(zip_bytes(('first.xml', first), ('second.xml', second)))
    table = archive.read_product(path, str(SOURCE), 'epoch_image')
    assert table.meta['gaiamock3plus_archive']['declared_release'] == 'Gaia DR4'
    assert table.meta['gaiamock3plus_archive']['release_declarations'] == [' Gaia  DR4 ', 'gaiadr4']


@pytest.mark.parametrize('late_status', ['OVERFLOW', 'ERROR'])
def test_tap_post_table_status_takes_precedence(tmp_path, late_status):
    path = tmp_path / 'download.xml'
    path.write_bytes(votable_bytes(native_rows('rvs_double'), tap=True, late_status=late_status))
    with pytest.raises(ValueError, match=late_status):
        archive.read_product(path, str(SOURCE), 'rvs_double')


def test_wrong_source_float_identity_and_missing_tap_status(tmp_path):
    path = tmp_path / 'download.xml'
    table = native_rows('rvs_single', source=SOURCE - 1)
    path.write_bytes(votable_bytes(table, tap=True))
    with pytest.raises(ValueError, match='unexpected source_id'):
        archive.read_product(path, str(SOURCE), 'rvs_single')

    table['source_id'] = table['source_id'].astype('float64')
    path.write_bytes(votable_bytes(table, tap=True))
    with pytest.raises(ValueError, match='unmasked positive 64-bit integers'):
        archive.read_product(path, str(SOURCE), 'rvs_single')

    path.write_bytes(votable_bytes(native_rows('rvs_single')))
    with pytest.raises(ValueError, match='lacks QUERY_STATUS OK'):
        archive.read_product(path, str(SOURCE), 'rvs_single')


def test_unterminated_xml_incomplete_binary_row_and_external_stream(tmp_path):
    path = tmp_path / 'download.xml'
    raw = votable_bytes(native_rows('epoch_astrometry'), binary=True)
    path.write_bytes(raw[:-10])
    with pytest.raises(ValueError, match='malformed VOTable XML'):
        archive.read_product(path, str(SOURCE), 'epoch_astrometry')

    stream = re.search(rb'<STREAM encoding="base64">(.*?)</STREAM>', raw, re.S)
    decoded = base64.b64decode(stream[1])
    path.write_bytes(raw[:stream.start(1)] + base64.b64encode(decoded + decoded[:-1]) + raw[stream.end(1):])
    with pytest.raises(ValueError, match='incomplete or trailing VOTable binary row'):
        archive.read_product(path, str(SOURCE), 'epoch_astrometry')

    path.write_bytes(raw.replace(b'<STREAM encoding="base64">',
                                 b'<STREAM encoding="base64" href="https://example.org/file">'))
    with pytest.raises(ValueError, match='only inline VOTable data'):
        archive.read_product(path, str(SOURCE), 'epoch_astrometry')


def test_validated_explicit_missing_can_never_hide_a_populated_shard(tmp_path):
    path = tmp_path / 'download'
    missing = (b'<VOTABLE><RESOURCE type="results"><INFO name="QUERY_STATUS" value="ERROR">'
               b'NotFoundFault: no product for source</INFO></RESOURCE></VOTABLE>')
    path.write_bytes(missing)
    with pytest.raises(archive.ProductMissing) as missing_error:
        archive.read_product(path, str(SOURCE), 'epoch_image')
    assert missing_error.value.declared_release is None

    release_declared = missing.replace(b'<RESOURCE type="results">',
                                      b'<RESOURCE type="results"><INFO name="release" value="Gaia DR4"/>')
    path.write_bytes(release_declared)
    with pytest.raises(archive.ProductMissing) as missing_error:
        archive.read_product(path, str(SOURCE), 'epoch_image')
    assert missing_error.value.declared_release == 'Gaia DR4'

    path.write_bytes(release_declared.replace(b'Gaia DR4', b'Gaia DR3'))
    with pytest.raises(ValueError, match='release other than Gaia DR4') as invalid:
        archive.read_product(path, str(SOURCE), 'epoch_image')
    assert not isinstance(invalid.value, archive.ProductMissing)

    raw = votable_bytes(native_rows('epoch_image'))
    path.write_bytes(zip_bytes(('missing.xml', missing), ('native.xml', raw)))
    with pytest.raises(ValueError, match='absence reported inside a multi-shard'):
        archive.read_product(path, str(SOURCE), 'epoch_image')

    path.write_bytes(zip_bytes(('README.txt', b'No product provided')))
    with pytest.raises(ValueError, match='no product files'):
        archive.read_product(path, str(SOURCE), 'epoch_image')


@pytest.mark.parametrize('headers', [{}, {'Content-Length': '10'}])
def test_byte_limits_and_staging_cleanup(tmp_path, monkeypatch, headers):
    path = tmp_path / 'download'
    monkeypatch.setattr(archive, '_open_archive', lambda *_args, **_kw: Response(b'0123456789', headers=headers))
    with pytest.raises(archive.ProductTooLarge, match='limit|exceeds'):
        archive.download_product(str(SOURCE), 'epoch_image', path, max_bytes=9)
    assert not path.exists()

    path.write_bytes(b'keep me')
    with pytest.raises(FileExistsError):
        archive.download_product(str(SOURCE), 'epoch_image', path, max_bytes=999)
    assert path.read_bytes() == b'keep me'


def test_expanded_zip_limit(tmp_path, monkeypatch):
    path = tmp_path / 'download'
    path.write_bytes(zip_bytes(('native.xml', b'X' * 2000)))
    monkeypatch.setattr(archive, '_EXPANDED_LIMIT', 1024)
    with pytest.raises(archive.ProductTooLarge, match='expanded-byte limit'):
        archive.read_product(path, str(SOURCE), 'epoch_image')


@pytest.mark.parametrize(('payload', 'status', 'headers', 'message'), [
    (b'first bytes', 206, {'Content-Range': 'bytes 0-5/50'}, 'unexpected HTTP'),
    (b'first bytes', 200, {'Content-Length': '100'}, 'incomplete payload'),
    (b'short', 200, {'Content-Encoding': 'gzip'}, 'unsupported Content-Encoding'),
    (b'', 200, {}, 'empty or incomplete payload'),
])
def test_invalid_http_response_does_not_leave_a_file(tmp_path, monkeypatch, payload, status, headers, message):
    path = tmp_path / 'download'
    monkeypatch.setattr(archive, '_open_archive', lambda *_args, **_kw: Response(payload, status=status, headers=headers))
    with pytest.raises(archive.ArchiveRequestError, match=message):
        archive.download_product(str(SOURCE), 'epoch_image', path, max_bytes=999)
    assert not path.exists()


@pytest.mark.parametrize('error', [HTTPError('https://example.org', 404, '', {}, None),
                                   URLError('connection failed'), IncompleteRead(b'', 1)])
def test_transport_failures_are_not_missing_products(tmp_path, monkeypatch, error):
    path = tmp_path / 'download'

    def open_response(*args, **kwargs):
        raise error

    monkeypatch.setattr(archive, '_open_archive', open_response)
    with pytest.raises(archive.ArchiveRequestError):
        archive.download_product(str(SOURCE), 'epoch_astrometry', path, max_bytes=10)
    assert not path.exists()

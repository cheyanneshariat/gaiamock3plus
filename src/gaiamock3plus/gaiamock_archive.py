"""Download and inspect one source's raw Gaia DR4 epoch products.

The ESA DataLink request follows Astroquery's native DATAMODEL_GAIA request.
AIP offers the two epoch-RV parameter tables through TAP, and ESA lists the
RVS transit descriptions as TAP. Epoch RVS spectra use ESA DataLink. These routes and the table signatures are
documented or draft-based. They require confirmation against the public DR4
responses. Raw RVS columns alone do not establish a fit-ready velocity series.

https://www.cosmos.esa.int/web/gaia/dr4
https://docs.astropy.org/projects/astroquery/en/latest/gaia/gaia.html
https://gaia.aip.de/cms/data/gdr4/
"""

import base64
import binascii
from http.client import HTTPException
from io import BytesIO
from math import prod
from numbers import Integral
from os import fstat
from pathlib import Path
from ssl import SSLError
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import HTTPRedirectHandler, Request, build_opener
from warnings import catch_warnings, filterwarnings, simplefilter
from xml.etree import ElementTree as ET
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

import numpy as np
from astropy import units as u
from astropy.io.votable import parse as parse_votable
from astropy.io.votable.exceptions import VOWarning, W06, W50
from astropy.table import Table, vstack

from gaiamock3plus.dr4_epoch_image import (
    SCHEMA, _DATALINK_SIGNATURES, _VARIABLE_IMAGE_COLUMNS,
    _as_variable_vectors, _released_image_table, _validate_declared_units,
)
from gaiamock3plus.gaiamock_observations import _identifier_column, _source_identifier


class ProductMissing(ValueError):
    """The service explicitly reported that the requested data were absent."""

    def __init__(self, message='', *, declared_release=None):
        super().__init__(message)
        self.declared_release = declared_release


class ProductTooLarge(ValueError):
    """The response exceeded a download or parsing size limit."""


class ArchiveRequestError(RuntimeError):
    """The archive did not deliver a complete successful HTTP response."""


_RELEASE = 'Gaia DR4'
_RELEASE_NAMES = {'gaia dr4', 'gaiadr4', 'dr4', 'gaia data release 4'}
_ESA_DATALINK = 'https://gea.esac.esa.int/data-server/data'
_ESA_TAP = 'https://gea.esac.esa.int/tap-server/tap/sync'
_AIP_TAP = 'https://gaia.aip.de/tap/sync'
_SPECTRUM_TYPE = 'EPOCH_SPECTRUM_RVS'
# Public June DR4 data model, section 17.3. Keep the astrometric adapters separate.
_EPOCH_SIGNATURES = _DATALINK_SIGNATURES | {
    _SPECTRUM_TYPE: {'flux', 'flux_error', 'obs_time_rv', 'combined_ccds'},
}
_DATALINK_PRODUCTS = {product.lower(): product for product in _DATALINK_SIGNATURES} | {
    'rvs_epoch_spectrum': _SPECTRUM_TYPE,
}
_TAP_PRODUCTS = {
    'rvs_single': (_AIP_TAP, 'rvs_epoch_parameters_single', {'radial_velocity', 'obs_time_rv'}),
    'rvs_double': (_AIP_TAP, 'rvs_epoch_parameters_double',
                   {'radial_velocity_primary', 'radial_velocity_secondary', 'obs_time_rv'}),
    'rvs_transit_description': (_ESA_TAP, 'rvs_transit_description',
                                {'is_ccd_valid', 'ccd_status', 'ccd_obs_times'}),
}
_MAX_TAP_ROWS = 10_000
_WIRE_LIMIT = 64 * 1024**2
_EXPANDED_LIMIT = 128 * 1024**2
_MAX_MEMBERS = 128
_MAX_FIELD_ELEMENTS = 65_536
_HTTP_TIMEOUT_S = 30
_ZIP_HEADERS = (b'PK\x03\x04', b'PK\x05\x06')


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_open_archive = build_opener(_NoRedirect()).open


def _request_product(source_id, product):
    if product in _DATALINK_PRODUCTS:
        return _ESA_DATALINK, 'ESA DataLink', {
            'ID': str(source_id), 'RELEASE': _RELEASE, 'DATA_STRUCTURE': 'DATAMODEL_GAIA',
            'FORMAT': 'votable', 'RETRIEVAL_TYPE': _DATALINK_PRODUCTS[product],
            'VALID_DATA': 'false', 'USE_ZIP_ALWAYS': 'true',
        }
    if product in _TAP_PRODUCTS:
        endpoint, table, _ = _TAP_PRODUCTS[product]
        archive = 'ESA TAP' if endpoint == _ESA_TAP else 'Gaia@AIP TAP'
        return endpoint, archive, {
            'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'votable', 'MAXREC': _MAX_TAP_ROWS,
            'QUERY': f'SELECT * FROM gaiadr4.{table} WHERE source_id = {source_id}',
        }
    raise ValueError(f'unknown Gaia DR4 archive product {product!r}')


def download_product(source_id: str, product: str, output: Path, *, max_bytes: int) -> dict:
    """Stream original payload bytes to an unused staging path.

    Validate the saved payload with read_product before using or caching it.
    Failed transfers remove their partial file. HTTP errors remain request
    errors until the archive provides a verified product-specific absence.
    """
    source_id = _source_identifier(source_id)
    endpoint, archive, parameters = _request_product(source_id, product)
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, Integral) or max_bytes <= 0:
        raise ValueError('max_bytes must be a positive integer')
    limit = min(int(max_bytes), _WIRE_LIMIT)
    request = Request(endpoint, data=urlencode(parameters).encode('ascii'), method='POST',
                      headers={'Content-Type': 'application/x-www-form-urlencoded',
                               'Accept-Encoding': 'identity'})
    output = Path(output)
    written = 0
    created = False
    complete = False
    try:
        with output.open('xb') as destination:
            created = True
            try:
                with _open_archive(request, timeout=_HTTP_TIMEOUT_S) as response:
                    if response.status != 200 or response.headers.get('Content-Range') is not None:
                        raise ArchiveRequestError(f'{archive} returned unexpected HTTP {response.status}')
                    encoding = response.headers.get('Content-Encoding', 'identity').strip().lower()
                    if encoding != 'identity':
                        raise ArchiveRequestError(f'{archive} returned unsupported Content-Encoding {encoding!r}')
                    content_type = response.headers.get('Content-Type')
                    length = response.headers.get('Content-Length')
                    if length is not None:
                        if not length.isascii() or not length.isdecimal():
                            raise ArchiveRequestError(f'{archive} returned an invalid Content-Length')
                        length = int(length)
                        if length > limit:
                            raise ProductTooLarge(f'{product} declares {length} bytes, limit {limit}')
                    prefix = b''
                    while True:
                        chunk = response.read(min(64 * 1024, limit - written + 1))
                        if not chunk:
                            break
                        if len(prefix) < 4:
                            prefix = (prefix + chunk)[:4]
                        written += len(chunk)
                        if written > limit:
                            raise ProductTooLarge(f'{product} exceeds {limit} bytes')
                        destination.write(chunk)
                    if not written or (length is not None and written != length):
                        raise ArchiveRequestError(f'{archive} returned an empty or incomplete payload')
            except HTTPError as exc:
                exc.close()
                raise ArchiveRequestError(f'{archive} {product} returned HTTP {exc.code}') from exc
            except (URLError, HTTPException, TimeoutError, ConnectionError, SSLError) as exc:
                raise ArchiveRequestError(f'{archive} {product} request failed: {exc}') from exc
        complete = True
    finally:
        if created and not complete:
            output.unlink(missing_ok=True)
    return dict(endpoint=endpoint, method='POST', parameters=parameters, archive=archive,
                release=_RELEASE, format='zip' if prefix in _ZIP_HEADERS else 'votable',
                content_type=content_type, bytes=written)


class _VOTableTree(ET.TreeBuilder):
    def doctype(self, name, pubid, system):
        raise ValueError('VOTable DTDs are unsupported')


def _tag(element):
    return element.tag.rsplit('}', 1)[-1]


def _release_declarations(root):
    declarations = []
    for element in root.iter():
        if _tag(element) not in {'PARAM', 'INFO'}:
            continue
        name = ' '.join(element.get('name', '').lower().replace('_', ' ').split())
        if name not in {'release', 'data release'}:
            continue
        value = element.get('value', '')
        if ' '.join(value.lower().split()) not in _RELEASE_NAMES:
            raise ValueError(f'VOTable declares a release other than Gaia DR4: {value!r}')
        declarations.append(value)
    return list(dict.fromkeys(declarations))


def _votable_elements(payload, *, tap):
    try:
        root = ET.fromstring(payload, parser=ET.XMLParser(target=_VOTableTree()))
    except ET.ParseError as exc:
        raise ValueError(f'malformed VOTable XML: {exc}') from exc
    if _tag(root) != 'VOTABLE':
        raise ValueError('archive payload is not a VOTable')

    releases = _release_declarations(root)
    statuses = [element for element in root.iter()
                if _tag(element) == 'INFO' and element.get('name', '').upper() == 'QUERY_STATUS']
    tables = [element for element in root.iter() if _tag(element) == 'TABLE']
    if not tap and not tables and len(statuses) == 1 and statuses[0].get('value', '').upper() == 'ERROR':
        if (statuses[0].text or '').strip().startswith('NotFoundFault:'):
            raise ProductMissing((statuses[0].text or '').strip(), declared_release=_RELEASE if releases else None)
    for info in statuses:
        status = info.get('value', '').upper()
        if status != 'OK':
            raise ValueError(f'archive QUERY_STATUS is {status!r}: {(info.text or "").strip()}')
    if tap:
        results = [element for element in root
                   if _tag(element) == 'RESOURCE' and element.get('type') == 'results']
        if len(results) != 1 or len(tables) != 1 or tables[0] not in list(results[0]):
            raise ValueError('TAP payload needs one results resource and one result table')
        children = list(results[0])
        if not any(info in children[:children.index(tables[0])] for info in statuses):
            raise ValueError('TAP payload lacks QUERY_STATUS OK before the result table')
    if not tables:
        raise ValueError('VOTable contains no product table')

    for element in root.iter():
        tag = _tag(element)
        if tag in {'FITS', 'PARQUET'} or (tag == 'STREAM' and (
                any(name.rsplit('}', 1)[-1] == 'href' for name in element.attrib)
                or element.get('encoding') != 'base64')):
            raise ValueError('only inline VOTable data are supported')
        if tag == 'TABLE' and 'nrows' in element.attrib:
            if not 0 <= int(element.attrib['nrows']) <= _MAX_TAP_ROWS:
                raise ValueError('VOTable declares an unexpected number of rows')
        if tag in {'FIELD', 'PARAM'} and 'arraysize' in element.attrib:
            shape = element.attrib['arraysize'].removesuffix('*').removesuffix('x')
            if shape and not 0 < prod(int(size) for size in shape.split('x')) <= _MAX_FIELD_ELEMENTS:
                raise ProductTooLarge('VOTable declares an excessive array shape')
    # Permit the released quote spelling only on the native electron samples.
    # Astropy emits W50 before returning the column for normal unit checks.
    quoted = [e for e in root.iter() if e.get('unit') == "''electron''"]
    image_electrons = not tap and bool(quoted) and all(
        _tag(e) == 'FIELD' and e.get('name') in ('af19_samples', 'sm_samples') for e in quoted)
    return tables, releases, image_electrons


def _check_binary_rows(element, table):
    # Astropy's reader may interpret premature EOF inside a row as the normal
    # end of a BINARY/BINARY2 table. Check that every row consumes whole fields.
    sections = [item for section in element if _tag(section) == 'DATA' for item in section]
    if not sections:
        return
    if len(sections) != 1:
        raise ValueError('VOTable must have one table serialization')
    data = sections[0]
    mode = _tag(data)
    if mode == 'TABLEDATA':
        return
    streams = [item for item in data if _tag(item) == 'STREAM']
    if mode not in {'BINARY', 'BINARY2'} or len(streams) != 1:
        raise ValueError('VOTable binary data need one inline stream')
    try:
        payload = base64.b64decode(''.join((streams[0].text or '').split()), validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError('invalid VOTable base64 data') from exc
    data_stream = BytesIO(payload)

    def read(size):
        value = data_stream.read(size)
        if len(value) != size:
            raise EOFError
        return value

    try:
        for _ in range(len(table.array)):
            if mode == 'BINARY2':
                read((len(table.fields) + 7) // 8)
            for column in table.fields:
                column.converter.binparse(read)
    except EOFError as exc:
        raise ValueError('truncated VOTable binary row') from exc
    if data_stream.tell() != len(payload):
        raise ValueError('incomplete or trailing VOTable binary row')


def _tables_from_votable(payload, *, tap, aip_units=False):
    elements, releases, image_electrons = _votable_elements(payload, tap=tap)
    try:
        with catch_warnings():
            simplefilter('error', VOWarning)
            # Cached AIP VOTables use nonstandard descriptive UCDs on source IDs.
            if tap:
                simplefilter('ignore', W06)
            if image_electrons:
                filterwarnings('ignore', message=".*W50: Invalid unit string '''electron'''$", category=W50)
            if aip_units:
                # AIP writes generic Astropy units, including scaled seconds.
                # Check every unit before allowing the VOUnit spelling warning.
                from astropy import units as u
                for element in elements:
                    for field in element:
                        if _tag(field) == 'FIELD' and field.get('unit'):
                            u.Unit(field.get('unit'), format='generic', parse_strict='raise')
                simplefilter('ignore', W50)
            # ESA's native image unit `electron` is absent from the CDS unit list.
            document = parse_votable(BytesIO(payload), verify='warn', invalid='exception',
                                     unit_format=None if tap else 'generic')
        native = list(document.iter_tables())
        if len(native) != len(elements):
            raise ValueError('inconsistent VOTable table count')
        tables = []
        for element, table in zip(elements, native):
            names = [field.name or field.ID for field in table.fields]
            if len(set(names)) != len(names):
                raise ValueError('duplicate VOTable column names')
            if 'nrows' in element.attrib and len(table.array) != int(element.attrib['nrows']):
                raise ValueError('VOTable row count differs from its declaration')
            _check_binary_rows(element, table)
            converted = table.to_table(use_names_over_ids=True)
            converted.meta['gaiamock3plus_archive'] = dict(release_declarations=releases)
            tables.append(converted)
        return tables
    except (OSError, EOFError, TypeError, IndexError, ValueError, OverflowError, VOWarning) as exc:
        raise ValueError(f'invalid native VOTable: {exc}') from exc


def _read_zip(stream):
    try:
        with ZipFile(stream) as bundle:
            members = [member for member in bundle.infolist() if not member.is_dir()]
            if len(members) > _MAX_MEMBERS or sum(member.file_size for member in members) > _EXPANDED_LIMIT:
                raise ProductTooLarge('Gaia DataLink ZIP exceeds its member or expanded-byte limit')
            if len({member.filename for member in members}) != len(members):
                raise ValueError('Gaia DataLink ZIP has duplicate member names')
            shards = [member for member in members if Path(member.filename).name.lower()
                      not in {'readme', 'readme.txt', 'readme.md'}]
            if not shards:
                raise ValueError('Gaia DataLink ZIP contains no product files')
            tables = []
            for member in shards:
                try:
                    tables.extend(_tables_from_votable(bundle.read(member), tap=False))
                except ProductMissing as exc:
                    if len(shards) == 1:
                        raise
                    raise ValueError('absence reported inside a multi-shard DataLink response') from exc
            return tables
    except (BadZipFile, CompressionError, NotImplementedError, RuntimeError) as exc:
        raise ValueError(f'invalid Gaia DataLink ZIP: {exc}') from exc


def _validate_rvs_spectrum(table):
    for name in ('flux', 'flux_error'):
        column = table[name]
        if column.shape != (len(table), 961) or column.dtype.kind != 'f':
            raise ValueError(f'rvs_epoch_spectrum.{name} must contain the native 961-bin float spectra')
        if column.unit is not None and column.unit != u.dimensionless_unscaled:
            raise ValueError(f'rvs_epoch_spectrum.{name} must be normalized and dimensionless')
    time = table['obs_time_rv']
    if time.shape != (len(table),) or time.dtype.kind != 'f' or time.unit not in (None, u.day):
        raise ValueError('rvs_epoch_spectrum.obs_time_rv must be scalar days at the native reference epoch')
    count = table['combined_ccds']
    if count.shape != (len(table),) or count.dtype.kind not in 'iu':
        raise ValueError('rvs_epoch_spectrum.combined_ccds must be an integer count per transit')


def _merge_product_tables(tables, source_id, product):
    if product == 'epoch_image':
        tables = [_released_image_table(table) for table in tables]
    is_datalink = product in _DATALINK_PRODUCTS
    label = _DATALINK_PRODUCTS[product] if is_datalink else product
    signature = _EPOCH_SIGNATURES[label] if is_datalink else _TAP_PRODUCTS[product][2]
    names = set(tables[0].colnames)
    missing = {'source_id', 'transit_id'} | signature
    missing -= names
    if missing:
        raise ValueError(f'{product} lacks native fields: {", ".join(sorted(missing))}')
    if any(set(table.colnames) != names for table in tables):
        raise ValueError(f'{product} shards have different columns')
    if len(tables) > 1 and any(len(table) == 0 for table in tables) and any(map(len, tables)):
        raise ValueError(f'{product} response has both empty and populated shards')

    variable = ()
    if product == 'epoch_image':
        variable = sorted(name for name in _VARIABLE_IMAGE_COLUMNS & names
                          if len({table[name].shape[1:] for table in tables}) > 1)
    seen_units = {}
    seen_transits = set()
    for table in tables:
        if label == _SPECTRUM_TYPE:
            _validate_rvs_spectrum(table)
        elif is_datalink:
            _validate_declared_units(table, label)
        if np.any(_identifier_column(table, 'source_id') != source_id):
            raise ValueError(f'{product} contains an unexpected source_id')
        transits = _identifier_column(table, 'transit_id').tolist()
        if len(set(transits)) != len(transits) or seen_transits.intersection(transits):
            raise ValueError(f'{product} contains a duplicate transit_id')
        seen_transits.update(transits)
        for name in table.colnames:
            unit = table[name].unit
            if unit is not None and unit != seen_units.setdefault(name, unit):
                raise ValueError(f'{product}.{name} has conflicting units across shards')
        for name in variable:
            table.replace_column(name, _as_variable_vectors(table[name], label))

    if not is_datalink and len(tables[0]) >= _MAX_TAP_ROWS:
        raise ValueError(f'{product} reaches the TAP row limit; completeness is unverified')
    releases = [table.meta['gaiamock3plus_archive']['release_declarations'] for table in tables]
    result = tables[0] if len(tables) == 1 else vstack(tables, join_type='exact', metadata_conflicts='silent')
    result.meta['gaiamock3plus_archive'] = dict(source_id=str(source_id), product=product,
                                               checked_against=SCHEMA, final_dr4_validated=False,
                                               declared_release=_RELEASE if all(releases) else None,
                                               release_declarations=list(dict.fromkeys(
                                                   value for shard in releases for value in shard)),
                                               shard_rows=[len(table) for table in tables])
    return result


def read_product(path: Path, source_id: str, product: str) -> Table:
    """Validate one source's native VOTable or ESA ZIP without extracting files.

    A schema-matching empty table stays empty. Missing, malformed, partial and
    wrong-source payloads raise. The original file is unchanged.
    """
    source_id = _source_identifier(source_id)
    _request_product(source_id, product)
    tap = product in _TAP_PRODUCTS
    path = Path(path)
    with path.open('rb') as stream:
        if fstat(stream.fileno()).st_size > _WIRE_LIMIT:
            raise ProductTooLarge(f'{product} exceeds the {_WIRE_LIMIT}-byte parsing limit')
        prefix = stream.read(4)
        if prefix in _ZIP_HEADERS:
            if tap:
                raise ValueError('expected a plain TAP VOTable, received a ZIP')
            tables = _read_zip(stream)
        else:
            stream.seek(0)
            payload = stream.read(_WIRE_LIMIT + 1)
            if len(payload) > _WIRE_LIMIT:
                raise ProductTooLarge(f'{product} exceeds the {_WIRE_LIMIT}-byte parsing limit')
            tables = _tables_from_votable(payload, tap=tap)
    return _merge_product_tables(tables, source_id, product)

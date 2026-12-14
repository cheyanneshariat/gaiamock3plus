"""Read one exact DR4 source from a native Gaia@AIP epoch delivery on disk."""
import gzip
from pathlib import Path
from xml.etree import ElementTree as ET
from xml.parsers import expat

from gaiamock3plus.gaiamock_archive import ProductTooLarge, _EXPANDED_LIMIT, _merge_product_tables, _tables_from_votable
from gaiamock3plus.gaiamock_observations import _source_identifier


def _remove_absent_af9(cells, fields, samples):
    """Some AIP row-4 arrays append a null for the uninstalled AF9 CCD."""
    if (cells[fields['ccd_row'][0]].text or '').strip() != '4':
        return False
    window_class = (cells[fields['g_class'][0]].text or '').strip()
    sizes_al = (cells[fields['n_samp_al'][0]].text or '').split()
    if window_class == '2':
        if sizes_al != ['20', '12', *(['18'] * 7), '0']:
            return False
        expected = 12 + 7*18
    elif window_class in ('0', '1') and 'n_samp_ac' in fields:
        sizes_ac = (cells[fields['n_samp_ac'][0]].text or '').split()
        full_al = ['40', *(['18'] * 8), '0']
        full_ac = ['6', '6', *(['12'] * 7), '0']
        if sizes_al != full_al or sizes_ac != full_ac:
            return False
        expected = 18*6 + 7*18*12
    else:
        return False
    values = (samples.text or '').split()
    if len(values) != expected + 1 or values[-1] != 'None':
        return False
    if window_class == '2' and 'None' in values[:-1]:
        return False
    samples.text = ' '.join(values[:-1])
    return True


def _normalize_row(cells, fields, product, counts):
    if product == 'epoch_image':
        samples = cells[fields['af19_samples'][0]]
        if _remove_absent_af9(cells, fields, samples):
            counts['absent_af9_placeholders'] += 1
    for name, (index, dtype) in fields.items():
        cell = cells[index]
        if not cell.text or 'None' not in cell.text:
            continue
        tokens = cell.text.split()
        n = tokens.count('None')
        if not n:
            continue
        if (product, name, dtype) == ('epoch_image', 'af19_samples', 'float'):
            missing = 'NaN'
        elif (product, name, dtype) == ('epoch_astrometry', 'used_by_agis_ac', 'boolean'):
            missing = '?'
        else:
            raise ValueError(f'unsupported AIP None token in {name} ({dtype})')
        cell.text = ' '.join(missing if v == 'None' else v for v in tokens)
        counts['missing_elements'][name] = counts['missing_elements'].get(name, 0) + n


def read_aip_epoch_product(path, source_id, product):
    """Select an exact source from a plain or gzipped AIP TABLEDATA VOTable.

    Read the full stream for late archive errors. Retain only the selected
    rows and their metadata. This entry point is for targeted fits. For a
    missing source it returns a typed empty table, as for a native ESA file.
    """
    if product not in ('epoch_image', 'epoch_astrometry'):
        raise ValueError('AIP delivery requires epoch_image or epoch_astrometry')
    sid = str(_source_identifier(source_id))
    path = Path(path)
    counts = dict(absent_af9_placeholders=0, missing_elements={})
    builder = ET.TreeBuilder()
    stack, fields = [], {}
    table = None
    table_rows = retained = retained_chars = row_chars = 0
    in_row = False
    required = {'ccd_row', 'g_class', 'n_samp_al', 'af19_samples'} if product == 'epoch_image' else {'used_by_agis_ac'}

    def start(name, attrs):
        nonlocal table, in_row, row_chars
        tag = name.split(':')[-1]
        el = builder.start(name, attrs)
        if tag == 'TABLE':
            if table is not None:
                raise ValueError('AIP delivery must contain one table')
            table = el
        elif tag == 'FIELD':
            column = attrs.get('name')
            if not column or column in fields:
                raise ValueError('AIP fields need unique names')
            fields[column] = len(fields), attrs.get('datatype')
        elif tag in ('BINARY', 'BINARY2', 'FITS', 'PARQUET', 'STREAM'):
            raise ValueError('AIP reader requires inline TABLEDATA')
        elif tag == 'TR':
            if not stack or stack[-1].tag.split(':')[-1] != 'TABLEDATA' or in_row:
                raise ValueError('unexpected AIP table row')
            in_row, row_chars = True, 0
        stack.append(el)

    def characters(data):
        nonlocal row_chars
        if in_row:
            row_chars += len(data)
            if row_chars > _EXPANDED_LIMIT:
                raise ProductTooLarge('AIP source row exceeds native parser limit')
        builder.data(data)

    def end(name):
        nonlocal table_rows, retained, retained_chars, in_row
        el = builder.end(name)
        stack.pop()
        if name.split(':')[-1] != 'TR':
            return
        table_rows += 1
        in_row = False
        if len(el) != len(fields) or fields.get('source_id', (None, None))[1] != 'long':
            raise ValueError('invalid AIP row width or source ID declaration')
        raw_id = (el[fields['source_id'][0]].text or '').strip()
        if str(_source_identifier(raw_id)) != sid:
            stack[-1].remove(el)
            el.clear()
            return
        retained_chars += row_chars
        if retained_chars > _EXPANDED_LIMIT:
            raise ProductTooLarge('selected AIP source exceeds native parser limit')
        if not required <= fields.keys():
            raise ValueError(f'AIP delivery lacks {product} fields')
        _normalize_row(el, fields, product, counts)
        retained += 1

    def reject_doctype(*_):
        raise ValueError('VOTable DTDs are unsupported')

    parser = expat.ParserCreate()
    parser.StartElementHandler, parser.EndElementHandler = start, end
    parser.CharacterDataHandler = characters
    parser.StartDoctypeDeclHandler = reject_doctype
    with path.open('rb') as raw:
        compressed = raw.read(2) == b'\x1f\x8b'
        raw.seek(0)
        stream = gzip.GzipFile(fileobj=raw) if compressed else raw
        with stream:
            for block in iter(lambda: stream.read(256 * 1024), b''):
                parser.Parse(block, False)
            parser.Parse(b'', True)
    root = builder.close()
    if table is None or ('nrows' in table.attrib and int(table.get('nrows')) != table_rows):
        raise ValueError('missing AIP table or incomplete delivery')
    if not required <= fields.keys() or fields.get('source_id', (None, None))[1] != 'long':
        raise ValueError(f'AIP delivery lacks {product} fields or an exact source ID declaration')
    if 'nrows' in table.attrib:
        table.set('nrows', str(retained))
    selected = _tables_from_votable(ET.tostring(root,encoding='utf-8'), tap=False, aip_units=True)
    result = _merge_product_tables(selected, int(sid), product)
    result.meta['gaiamock3plus_aip'] = dict(path=str(path), source_id=sid, product=product,
                                            delivery_rows=table_rows, selected_rows=retained, **counts)
    return result

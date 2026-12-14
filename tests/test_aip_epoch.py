"""Preserve native AIP pixel and flag missingness on exact-ID selection."""
import gzip
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from gaiamock3plus.gaiamock_aip import read_aip_epoch_product
from gaiamock3plus.gaiamock_source import load_gaia_source


SID = 4810697730431635072


def delivery(path, product, rows, *, tail_status='OK', nrows=None):
    root = ET.Element('VOTABLE', version='1.3', xmlns='http://www.ivoa.net/xml/VOTable/v1.3')
    resource = ET.SubElement(root, 'RESOURCE', type='results')
    table = ET.SubElement(resource, 'TABLE', nrows=str(len(rows) if nrows is None else nrows))
    fields = [('source_id','long','',''), ('transit_id','long','','')]
    if product == 'epoch_image':
        fields += [('ccd_row','short','',''), ('g_class','short','',''),
                   ('n_samp_al','int','*',''), ('n_samp_ac','int','*',''),
                   ('sample_pos_al','double','*','mas'), ('af19_samples','float','*','electron')]
    else:
        fields += [('obs_time_tcb','long','*','ns'), ('obs_time_bary_corr','long','','ns'),
                   ('centroid_pos_al','double','*','mas'), ('used_by_agis_ac','boolean','*','')]
    for name,dtype,size,unit in fields:
        f = ET.SubElement(table, 'FIELD', name=name, datatype=dtype)
        if size:
            f.set('arraysize', size)
        if unit:
            f.set('unit', unit)
    data = ET.SubElement(ET.SubElement(table, 'DATA'), 'TABLEDATA')
    for values in rows:
        row = ET.SubElement(data, 'TR')
        for value in values:
            ET.SubElement(row,'TD').text = str(value)
    ET.SubElement(resource, 'INFO', name='QUERY_STATUS', value=tail_status)
    path.write_bytes(gzip.compress(ET.tostring(root)))


def test_aip_exact_source_gzip_and_missing_boolean(tmp_path):
    path = tmp_path/'delivery.gz'
    clock = '72057594037927937 72057594037927938 72057594037927939'
    test_row = [SID, 9007199254740995, clock, 13, '1.5 1.7 1.9', 'True None False']
    delivery(path, 'epoch_astrometry', [[SID+1,5,clock,6,'2 3 4','False True True'],test_row])
    original = path.read_bytes()
    table = read_aip_epoch_product(path,SID,'epoch_astrometry')
    assert len(table)==1 and table['source_id'][0]==SID and table['transit_id'][0]==test_row[1]
    np.testing.assert_array_equal(table['obs_time_tcb'][0], [int(v) for v in clock.split()])
    flag = np.ma.asarray(table['used_by_agis_ac'][0])
    np.testing.assert_array_equal(flag.mask,[False,True,False])
    np.testing.assert_array_equal(flag.compressed(),[True,False])
    assert table.meta['gaiamock3plus_aip']['missing_elements']=={'used_by_agis_ac':1}
    assert path.read_bytes()==original
    source = load_gaia_source(SID+2, epoch_astrometry=path, local_format='aip_delivery')
    assert source['products']['epoch_astrometry']['reason']=='no_rows_for_source'
    assert source['products']['epoch_astrometry']['aip_delivery']['delivery_rows']==2


def test_remove_only_proved_absent_af9_placeholder(tmp_path):
    path = tmp_path/'pixels.gz'
    sizes = '20 12 18 18 18 18 18 18 18 0'
    full = [str(i) for i in range(138)]
    missing = full.copy()
    missing[20] = 'None'
    ac_sizes = '3 1 1 1 1 1 1 1 1 0'
    rows = [[SID,1,4,2,sizes,ac_sizes,'0',' '.join(full+['None'])],
            [SID,2,4,2,sizes,ac_sizes,'0',' '.join(missing)],
            [SID,3,3,2,sizes,ac_sizes,'0',' '.join(full+['None'])]]
    delivery(path, 'epoch_image', rows)
    table = read_aip_epoch_product(path,SID,'epoch_image')
    samples = table['af19_samples']
    np.testing.assert_array_equal(samples[0],np.arange(138))
    assert len(samples[1])==138 and np.isnan(np.ma.filled(samples[1],np.nan)[20])
    assert len(samples[2])==139 and np.isnan(np.ma.filled(samples[2],np.nan)[-1])
    assert table.meta['gaiamock3plus_aip']['absent_af9_placeholders']==1


@pytest.mark.parametrize('window_class', [0, 1])
def test_aip_bright_row_four_preserves_live_samples(tmp_path, window_class):
    path = tmp_path/'pixels.gz'
    al = '40 18 18 18 18 18 18 18 18 0'
    ac = '6 6 12 12 12 12 12 12 12 0'
    bright = [str(i) for i in range(1620)]
    bright[410] = 'None'
    complete = ' '.join(bright)
    extra_null = complete + ' None'
    rows = [[SID,1,4,window_class,al,ac,'0',extra_null],
            [SID,2,4,window_class,al,ac,'0',complete],
            [SID,3,3,window_class,al,ac,'0',extra_null],
            [SID,4,4,window_class,al,ac[:-1]+'12','0',extra_null],
            [SID,5,4,window_class,al,ac,'0',complete+' 5']]
    delivery(path,'epoch_image',rows)
    table = read_aip_epoch_product(path,SID,'epoch_image')
    samples = [np.ma.asarray(row) for row in table['af19_samples']]
    assert [len(v) for v in samples]==[1620,1620,1621,1621,1621]
    np.testing.assert_array_equal(samples[0].compressed(),np.delete(np.arange(1620),410))
    assert np.ma.is_masked(samples[0][410]) and np.ma.is_masked(samples[1][410])
    assert np.ma.is_masked(samples[2][-1]) and np.ma.is_masked(samples[3][-1])
    assert samples[4][-1]==5
    assert table.meta['gaiamock3plus_aip']['absent_af9_placeholders']==1


@pytest.mark.parametrize('problem,pattern', [('overflow','OVERFLOW'),('partial','incomplete'),
                                             ('duplicate','duplicate'),('invalid-null','unsupported AIP None')])
def test_reject_incomplete_or_ambiguous_aip_inputs(tmp_path,problem,pattern):
    path = tmp_path/'data'
    row = [SID,53,'None' if problem=='invalid-null' else '40000',0,'0','True']
    delivery(path,'epoch_astrometry',[row,row] if problem=='duplicate' else [row],
             tail_status='OVERFLOW' if problem=='overflow' else 'OK',nrows=7 if problem=='partial' else None)
    with pytest.raises(ValueError,match=pattern):
        read_aip_epoch_product(path,SID,'epoch_astrometry')

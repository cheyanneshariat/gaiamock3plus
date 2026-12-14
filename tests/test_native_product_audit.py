from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from gaiamock3plus.sample_fit.native_product_audit import check_contract, contract_fixture, inspect_votable
from gaiamock3plus import dr4_epoch_image as native
import numpy as np
import pytest

def test_independent_draft_contract_checks_all_pass():
    result=check_contract()
    assert result['passed']==result['total']==11
    assert result['real_image_gate']=='unavailable'

def test_actual_astrometry_can_never_be_classified_as_windows(tmp_path):
    from astropy.table import Table
    from astropy.io.votable import from_table,writeto
    table=Table(dict(source_id=np.array([2**60+1],dtype=np.int64),centroid_pos_al=[1.]))
    path=tmp_path/'astrometry.xml';writeto(from_table(table),str(path))
    audit=inspect_votable(path)
    assert audit['tables'][0]['product_class']=='epoch_astrometry'
    assert audit['tables'][0]['sample_columns']==[]

def test_native_fixture_requires_matching_transit_identity():
    image,ast=contract_fixture();ast['transit_id']+=1
    with pytest.raises(native.EpochImageSupportError) as err:
        native.epoch_image_from_dr4([image],[ast],time_mode=native.TIME_MODE,exposure_s=4.,variance_provider=lambda c:np.ones(18))
    assert {o['reason'] for o in err.value.outcomes}=={'missing_epoch_astrometry','missing_epoch_image'}

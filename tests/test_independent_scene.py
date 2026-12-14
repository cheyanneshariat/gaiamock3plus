import numpy as np
from astropy.table import Table
from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import readiness_validation as rv
from gaiamock3plus.sample_fit import independent_recovery as study


def test_independent_scenes_reproducible_and_geometry_streams_distinct(monkeypatch):
    table=Table({'scanAngle[rad]':np.linspace(0,6.,32),
                 'parallaxFactorAlongScan':np.sin(np.linspace(0,20.,32)),
                 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]':2457936.875+np.linspace(-900,900,32)})
    monkeypatch.setattr(gm,'get_gost_one_position',lambda *args:table.copy())
    cf=gm.read_in_C_functions()
    case=dict(seed=81000,geometry=0,sky_position=(150.,20.),scenario='nominal',scene='synthetic_linear_light_contamination',independent_streams=True)
    a,ta,pa=rv.make_scene(case,cf)
    b,tb,pb=rv.make_scene(case,cf)
    assert np.array_equal(a['counts'],b['counts'])
    assert ta['phi_p']==tb['phi_p']
    c,tc,pc=rv.make_scene(dict(case,geometry=1),cf)
    assert ta['phi_p']!=tc['phi_p']
    assert pa['prior']!=pc['prior']
    # Missing opt-in remains exactly the established legacy behavior.
    default=dict(case)
    default.pop('independent_streams')
    d,td,pd=rv.make_scene(default,cf)
    e,te,pe=rv.make_scene(dict(default,independent_streams=False),cf)
    assert np.array_equal(d['counts'],e['counts'])
    assert td==te and pd['prior']==pe['prior']


def test_saved_fit_missing_uncertainties_roundtrip(tmp_path):
    fit=dict(p=np.array([1.,2.]),errors=np.array([np.nan,1.]),covariance=np.array([[np.nan,np.nan],[np.nan,1.]]),free_indices=np.array([1]),flags=['unidentified'])
    path=tmp_path/'fit.json.gz'
    study.save_fit(path,fit)
    result=study.load_fit(path)
    assert np.isnan(result['errors'][0]) and result['errors'][1]==1.
    assert result['free_indices'][0]==1


def test_planned_independent_study_has_unique_rng_keys_and_all_outcomes():
    cases=study.design()
    assert len(cases)==80
    assert len({(c['seed'],c['geometry']) for c in cases})==80
    assert len({c['realization_id'] for c in cases})==80
    assert {c['geometry'] for c in cases}=={0,1,2,3}
    assert sum(c['a0']==0 for c in cases)==8
    assert sum(c['f']==0 for c in cases)==8

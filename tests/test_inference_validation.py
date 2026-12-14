import gzip
import json
import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus.sample_fit import inference_validation as iv
from gaiamock3plus.sample_fit import coverage_validation as previous


def test_fresh_design_is_disjoint_and_retains_each_scenario():
    cases = iv.design()
    assert len(cases) == 24
    assert len({c['realization_id'] for c in cases}) == 24
    assert len({c['seed'] for c in cases}) == 24
    assert not {c['seed'] for c in cases}.intersection(c['seed'] for c in previous.design())
    assert {c['geometry'] for c in cases} == {0, 1, 2, 3}


def test_reduced_ccd_scene_keeps_exact_sampling_and_noise_provenance(bundled_dr4_scans):
    center = el.load_calibration('src/gaiamock3plus/examples/isolated_star_calibration_simulation_v1.npz')
    case = iv.design()[0]
    cf = gm.read_in_C_functions()
    data, truth, aux, measured = iv.make_scene(case, center, cf)
    full, exact, _ = previous.generate(case, center, cf)
    np.testing.assert_array_equal(data['counts'], full['counts'][:, [0, 7]])
    np.testing.assert_array_equal(data['sigma'], full['sigma'][:, [0, 7]])
    assert truth['n_sample_values'] == data['counts'].size
    assert truth['n_ccd_per_transit'] == 2
    assert truth['P'] == exact['P']
    assert measured['model']['calibration_id'] == data['lsf_model']['calibration_id']


def test_failed_candidate_survives_saved_state_roundtrip(tmp_path):
    p = np.zeros(42).tolist()
    state = {'fit': {'p': p}, 'search_info': {'candidates': [[None, {'p': p, 'success': False}]]}}
    path = tmp_path/'state.json.gz'
    with gzip.open(path, 'wt') as stream:
        json.dump(state, stream)
    read = iv.read_state(path)
    assert np.isnan(read['search_info']['candidates'][0][0])
    assert not read['search_info']['candidates'][0][1]['success']

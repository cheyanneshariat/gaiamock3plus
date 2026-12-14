"""Scientific bookkeeping and independent calibration-noise contract."""
import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus.sample_fit import coverage_validation as cv
from gaiamock3plus.sample_fit import empirical_lsf as el


def test_plan_has_unique_independent_case_identities():
    cases = cv.design()
    assert len(cases) == 128
    assert len({c['realization_id'] for c in cases}) == 128
    assert len({c['seed'] for c in cases}) == 128
    for name,count,_ in cv.GROUPS:
        group = [c for c in cases if c['scenario'] == name]
        assert len(group) == count
        assert len({tuple(c['sky_position']) for c in group}) == 4


def test_failed_and_wrong_modes_remain_in_coverage_denominator():
    rows = [dict(success=True,correct_period=True,z_a0=.2),dict(success=True,correct_period=False,z_a0=.1),
            dict(success=True,correct_period=True,z_a0=None),dict(success=False,correct_period=True,z_a0=.1)]
    result = cv.coverage(rows,'a0',1)
    assert result['conditional_on_correct_period_and_available']['denominator'] == 1
    assert result['all_attempts']['denominator'] == 4
    assert result['all_attempts']['numerator'] == 1
    assert result['unavailable_or_wrong'] == 3


def test_zero_events_does_not_establish_zero_false_positive_probability():
    result = cv.proportions(0,24)
    assert result['ci95'][0] == 0
    assert .1 < result['ci95'][1] < .2


def test_measurement_draw_does_not_change_target_data(bundled_dr4_scans):
    center = el.load_calibration('src/gaiamock3plus/examples/isolated_star_calibration_simulation_v1.npz')
    first = cv.draw_calibration(center,1)
    second = cv.draw_calibration(center,2)
    assert not np.array_equal(first['parameters'],second['parameters'])
    assert first['model']['calibration_id'] == first['metadata']['data_sha256']
    case = cv.design()[0]
    d1,truth1,_ = cv.generate(case,center,gm.read_in_C_functions())
    d2,truth2,_ = cv.generate(case,center,gm.read_in_C_functions())
    np.testing.assert_array_equal(d1['counts'],d2['counts'])
    assert truth1 == truth2
    np.testing.assert_array_equal(cv.draw_calibration(center,1)['parameters'],first['parameters'])

import pytest
import numpy as np
from gaiamock3plus.sample_fit.empirical_lsf import propagate_calibration


@pytest.mark.parametrize('marker', [{'calibration_uncertainty_complete': False},
                                  {'calibration_uncertainty_complete': np.bool_(False)},
                                  {'lsf_transfer_id': 'independent-origin-transfer'}])
def test_static_covariance_never_certifies_unpropagated_transfer(marker):
    # Even a mismatched/missing cached covariance cannot bypass this gate.
    result = propagate_calibration({}, marker, None, {})
    assert result['status'] == 'extended_origin_covariance_not_propagated'
    assert 'sigma_a0_total' not in result
    assert 'covariance_total' not in result

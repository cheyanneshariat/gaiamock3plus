"""Frozen field- and colour-dependent image shapes measured on DR4 WC1 stars."""
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from gaiamock3plus.gaiamock_samples import lsf_model


_FILE = Path(__file__).resolve().parents[1] / 'data' / 'wc1_shape_dr4_20261202.npz'
_DIGEST = '9ff8d865b245fbc0c74ccd98009e82e328e854ce44e35aac2e18c7841b79ada6'


@lru_cache(maxsize=1)
def _frozen_model():
    payload = _FILE.read_bytes()
    if sha256(payload).hexdigest() != _DIGEST:
        raise ValueError('frozen DR4 WC1 response checksum mismatch')
    with np.load(BytesIO(payload), allow_pickle=False) as archive:
        field = archive['nominal_fov']
        model = lsf_model('table', basis=dict(
            nominal_fov=field, nominal=field.mean(axis=0), nu=archive['nu'],
            modes=np.empty((0, field.shape[-1])), strict_colour_support=True))
    model.update(required_window_class='wc1', calibration_id=_DIGEST,
                 calibration_provenance='Gaia DR4 2026-12-02, ungated WC1, 11 isolated training stars, fixed profile shape')
    for value in model.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    return model


def load_wc1_colour_lsf():
    """Fixed pixel-integrated response with shared read-only arrays and no calibrated covariance."""
    return dict(_frozen_model())

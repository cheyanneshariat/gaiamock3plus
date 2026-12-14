"""Small algebraic and provenance checks for empirical isolated-star calibration."""
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus import gaiamock_samples as gs


def test_window_photometry_profiles_exact_flux_and_background():
    profile = np.tile(np.linspace(0.01, 0.2, 18), (3, 2, 1))
    source = np.arange(6).reshape(3, 2, 1) * 100 + 1000
    background = np.arange(6).reshape(3, 2, 1) + 20
    counts = source * profile + background
    residual, n, b = el._linear_photometry(profile, counts, np.ones_like(counts))
    assert np.max(np.abs(residual)) < 1e-10
    np.testing.assert_allclose(n.reshape(3, 2), source[..., 0])
    np.testing.assert_allclose(b.reshape(3, 2), background[..., 0])


def test_positive_empirical_tables_and_color_support():
    c = np.zeros((2, 3, 6))
    c[0, :, 1] = 0.12
    model = el._table_from_parameters(el.DEFAULT_NU, c, np.zeros(2))
    assert np.all(model["nominal_fov"] >= 0)
    area = model["nominal_fov"].sum(axis=-1) * 0.1 / gs.PIX
    np.testing.assert_allclose(area, 1, atol=1e-10)
    with pytest.raises(ValueError, match="outside"):
        el._colour_weights(0.8, el.DEFAULT_NU)


def test_training_profile_matches_export_at_between_knot_color():
    coefficients = np.arange(36).reshape(2, 3, 6) * 0.003
    shifts = np.array([0.4, -0.3])
    model = el._table_from_parameters(el.DEFAULT_NU, coefficients, shifts)
    offset = np.linspace(-450.0, 450.0, 51)[None, None, :]
    for field in (1, 2):
        trained = el._profile(offset, 1.36, np.array([field]), coefficients, shifts, el.DEFAULT_NU)
        grid = 0.5 * (model["nominal_fov"][field - 1, 0] + model["nominal_fov"][field - 1, 1])
        exported = np.interp(offset, gs._GRID01, grid)
        np.testing.assert_allclose(trained, exported, rtol=1e-13, atol=1e-15)


def test_shape_modes_remove_flux_and_shift_tangents():
    base = gs.gaia_lsf_density(1.48, 1)
    derivative = np.gradient(base, 0.1)
    modes = base[:, None] * el._shape_basis(1.48, 1)
    assert np.max(np.abs(derivative @ modes)) < 1e-12
    assert np.max(np.abs(modes.sum(axis=0))) < 1e-6


def test_calibration_roundtrip_preserves_profiles_and_refuses_overwrite(tmp_path):
    coefficients = np.zeros((2, 3, 6))
    m = el._table_from_parameters(el.DEFAULT_NU, coefficients, np.zeros(2))
    result = dict(model=m, parameters=np.zeros(38), covariance=np.eye(38),
                  metadata=dict(data_sha256="test", status="converged"))
    path = tmp_path / "calibration.npz"
    el.save_calibration(path, result)
    restored = el.load_calibration(path)
    np.testing.assert_array_equal(restored["model"]["nominal_fov"], m["nominal_fov"])
    assert restored["model"]["calibration_id"] == "test"
    with pytest.raises(FileExistsError):
        el.save_calibration(path, result)

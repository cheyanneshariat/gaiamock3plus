"""Epoch-RV adapter: times, flags, blends, scan angles and the NSS-SB1 cleaning option."""
import numpy as np
import pytest

from gaiamock3plus import gaiamock_rvs as grv
from gaiamock3plus.sample_fit.joint_rv import validate_rvs

SID = 4242


def _single(n=20, seed=0, bad=None, assumed=False):
    rng = np.random.default_rng(seed)
    t_gaia = np.sort(rng.uniform(-1000, 900, n))
    return dict(source_id=np.full(n, SID), transit_id=np.arange(100, 100 + n),
                obs_time_rv=t_gaia - grv.RV_TO_GAIAMOCK_DAYS, radial_velocity=20 + rng.normal(0, 1, n),
                radial_velocity_error=np.full(n, 1.0), raw_radial_velocity_error=np.full(n, .8),
                rv_invalid_reason=np.zeros(n, np.int64) if bad is None else bad,
                rv_assumed_sb2=np.full(n, assumed)), t_gaia


def test_times_use_the_gaia_reference_epoch():
    rows, t_gaia = _single()
    epochs = grv.read_epoch_rvs(SID, rows)
    np.testing.assert_allclose(epochs.t_day, t_gaia, atol=1e-9)
    assert grv.RV_TO_GAIAMOCK_DAYS == pytest.approx(2455197.5 - 2457936.875)
    other = dict(rows, source_id=np.full(20, 7))
    assert grv.read_epoch_rvs(SID, other).n_used == 0


def test_invalid_bits_are_reported_and_can_be_kept():
    bad = np.zeros(20, np.int64)
    bad[:3] = 1 << 10
    bad[3] = (1 << 9) | (1 << 8)
    rows, _ = _single(bad=bad)
    strict = grv.read_epoch_rvs(SID, rows)
    assert strict.n_used == 16
    assert strict.reasons["bit 10: significant scan-angle signal"] == 3
    assert strict.reasons["bit 8: contamination by a bright neighbour"] == 1
    assert any("scan-angle" in w for w in strict.warnings)
    relaxed = grv.read_epoch_rvs(SID, rows, keep_bits=(10,))
    assert relaxed.n_used == 19
    assert grv.decode_invalid_reason((1 << 9) | (1 << 8)) == ["contamination by a bright neighbour",
                                                               "outlier probability"]


def test_scan_angles_join_by_transit_id():
    rows, _ = _single()
    astrometry = dict(transit_id=np.arange(105, 140), psi=np.linspace(0, 1, 35))
    epochs = grv.read_epoch_rvs(SID, rows, astrometry=astrometry)
    assert np.isnan(epochs.psi[:5]).all()
    np.testing.assert_allclose(epochs.psi[5:], np.linspace(0, 1, 35)[:15])
    assert any("no matching AL transit_id" in w for w in epochs.warnings)


def test_blends_are_refused_unless_explained():
    rows, _ = _single(assumed=True)
    double = dict(source_id=np.full(3, SID), transit_id=np.arange(3), obs_time_rv=np.zeros(3),
                  radial_velocity_primary=np.ones(3), radial_velocity_secondary=-np.ones(3),
                  rv_validity_flag_primary=np.ones(3, bool), rv_validity_flag_secondary=np.ones(3, bool),
                  is_reordered=[None, None, None])
    epochs = grv.read_epoch_rvs(SID, rows, double)
    assert epochs.assumed_sb2 and epochs.double["component_identity"].startswith("not consistent")
    statuses = dict(component="primary", calibration_status="verified", geometry_correction_status="verified")
    with pytest.raises(ValueError, match="blends"):
        grv.as_clean_rv(epochs, **statuses)
    rv = grv.as_clean_rv(epochs, blend_override_reason="K2/K1 < 0.1 from the double-lined epochs", **statuses)
    validate_rvs(rv, {"time_scale": "TCB", "reference_epoch_jd": 2457936.875})


def test_clean_rv_passes_the_existing_validator_only_with_stated_status():
    rows, _ = _single()
    epochs = grv.read_epoch_rvs(SID, rows)
    reference = {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}
    good = grv.as_clean_rv(epochs, component="A", calibration_status="verified",
                           geometry_correction_status="verified")
    validate_rvs(good, reference)
    unverified = grv.as_clean_rv(epochs, component="A", calibration_status="unverified",
                                 geometry_correction_status="verified")
    with pytest.raises(ValueError):
        validate_rvs(unverified, reference)


def test_nss_sb1_gap_filter_and_epoch_minimum():
    rows, _ = _single(n=30)
    rv = np.asarray(rows["radial_velocity"]).copy()
    rv[:4] += 900.                                  # a small separated group, as for some Miras
    rows["radial_velocity"] = rv
    epochs = grv.read_epoch_rvs(SID, rows, nss_sb1_cleaning=True)
    assert epochs.n_used == 26 and not epochs.use[:4].any()
    assert epochs.reasons["nss_sb1: gap filter (n_edge_observations)"] == 4
    few, _ = _single(n=8)
    assert "nss_sb1: fewer than 12 epochs, source not processed" in grv.read_epoch_rvs(
        SID, few, nss_sb1_cleaning=True).reasons

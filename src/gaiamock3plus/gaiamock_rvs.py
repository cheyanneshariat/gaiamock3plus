"""Turn Gaia DR4 epoch RV rows into gaiamock3+ velocity series, keeping every flag.

Schema: ESA public draft data model of 26 June 2026, Sects. 17.1 (rvs_epoch_parameters_double)
and 17.2 (rvs_epoch_parameters_single). Check against the released documentation.

* Times: obs_time_rv is BJD(TCB) - 2455197.5 d. gaiamock3+ uses days from J2017.5
  (JD 2457936.875, TCB), so t_day = obs_time_rv - 2739.375.
* Errors: radial_velocity_error already contains the DR4 magnitude-dependent correction
  (Blomme et al. 2026, App. B.3, draft); raw_radial_velocity_error is kept beside it. The
  NSS-SB1 pipeline additionally inflated errors by the astrometric excess noise (Damerdji et
  al. 2026, Sect. 2.1, draft); that is NOT done here, as it penalises astrometric binaries.
* Validity: rv_invalid_reason bits are kept per epoch (INVALID_REASON_BITS). By default an
  epoch is used if radial_velocity is finite and rv_invalid_reason = 0. keep_bits lets chosen
  reasons through, e.g. bit 10 (significant scan-angle signal), which flags every epoch of a
  partially resolved pair; such data need a scan-angle term in the RV model.
* Blending: rv_assumed_sb2 sources, double-lined epochs and radial_velocity_single values
  (single-star model fitted to a double-lined spectrum) are reported. They are not a clean
  single component. as_clean_rv refuses them unless the caller overrides with a reason.
* Scan angles: an RV epoch takes the AL scan angle of the epoch-astrometry transit with the
  same transit_id (assumed shared; verify on release).
"""

from dataclasses import dataclass, field

import numpy as np

from gaiamock3plus.gaiamock_observations import REFERENCE_EPOCH_JD_TCB

RV_TIME_ZERO_JD = 2455197.5
RV_TO_GAIAMOCK_DAYS = RV_TIME_ZERO_JD - REFERENCE_EPOCH_JD_TCB      # -2739.375 d

INVALID_REASON_BITS = {
    1: "hot star", 3: "emission lines", 6: "too large uncertainty", 8: "contamination by a bright neighbour",
    9: "outlier probability", 10: "significant scan-angle signal", 11: "no pipeline RV (faint)",
    12: "excessive epoch RV dispersion", 13: "template mismatch", 14: "two RV methods disagree",
    15: "duplicated transit", 16: "only one valid transit", 17: "no atmospheric parameters",
    62: "other (assumed-SB2 single-lined transit)",
}


def _column(rows, name, default=np.nan, dtype=float):
    try:
        values = rows[name]
    except (KeyError, ValueError, IndexError, TypeError):
        return None if default is None else np.full(_length(rows), default, dtype=dtype)
    values = np.ma.filled(np.ma.asarray(values), default if default is not None else 0)
    return np.asarray(values).astype(dtype)


def _length(rows):
    for key in ("transit_id", "obs_time_rv", "source_id"):
        try:
            return len(rows[key])
        except (KeyError, ValueError, IndexError, TypeError):
            continue
    raise ValueError("RV rows need transit_id or obs_time_rv")


def _select_source(rows, source_id):
    ids = _column(rows, "source_id", default=-1, dtype=np.int64)
    keep = ids == np.int64(source_id)
    if not np.any(keep):
        return None
    return {name: np.asarray(rows[name])[keep] for name in _names(rows)}


def _names(rows):
    names = getattr(rows, "colnames", None)
    if names is None:
        names = list(rows.keys())
    return names


def decode_invalid_reason(value):
    """Names of the set bits of one rv_invalid_reason value."""
    value = int(value)
    return [INVALID_REASON_BITS.get(bit, f"bit {bit}") for bit in range(64) if value >> bit & 1]


@dataclass(frozen=True)
class EpochRVs:
    """All single- and double-lined epochs of one source, with the selection kept explicit."""

    source_id: int
    t_day: np.ndarray
    rv_kms: np.ndarray
    sigma_kms: np.ndarray
    raw_sigma_kms: np.ndarray
    invalid_reason: np.ndarray
    transit_id: np.ndarray
    use: np.ndarray                     # epochs selected for a single-component series
    psi: np.ndarray = None              # AL scan angle of the same transit, if joined
    assumed_sb2: bool = False
    double: dict = None                 # double-lined epochs, if any
    reasons: dict = field(default_factory=dict)    # rejected epoch counts by reason
    warnings: tuple = ()

    @property
    def n_used(self):
        return int(np.count_nonzero(self.use))


def read_epoch_rvs(source_id, single=None, double=None, *, astrometry=None, keep_bits=(), nss_sb1_cleaning=False):
    """Read one source's epoch RVs.

    single, double: rows of rvs_epoch_parameters_single / _double (astropy Table or dict of
    columns); rows of other sources are ignored. astrometry: GaiaMock epoch-astrometry dict
    (read_epoch_astrometry) for scan angles. keep_bits: rv_invalid_reason bits to accept.
    nss_sb1_cleaning: also apply the NSS-SB1 input cleaning (Damerdji et al. 2026, Sect. 2.2,
    draft): |RV| <= 1000 km/s, error >= 0.001 km/s, the 30-bin gap filter, and >= 12 epochs.
    """
    sid = np.int64(source_id)
    warnings = []
    reasons = {}
    s = _select_source(single, sid) if single is not None else None
    if s is None:
        empty = np.empty(0)
        t = rv = sig = raw = empty
        bad = np.empty(0, np.int64)
        tid = np.empty(0, np.int64)
        assumed = False
    else:
        t = _column(s, "obs_time_rv") + RV_TO_GAIAMOCK_DAYS
        rv = _column(s, "radial_velocity")
        sig = _column(s, "radial_velocity_error")
        raw = _column(s, "raw_radial_velocity_error")
        bad = _column(s, "rv_invalid_reason", default=0, dtype=np.int64)
        tid = _column(s, "transit_id", default=-1, dtype=np.int64)
        assumed = bool(np.any(_column(s, "rv_assumed_sb2", default=False, dtype=bool)))
    allowed = 0
    for bit in keep_bits:
        allowed |= 1 << int(bit)
    finite = np.isfinite(t) & np.isfinite(rv) & np.isfinite(sig) & (sig > 0)
    use = finite & ((bad & ~np.int64(allowed)) == 0)
    reasons["not_finite"] = int(np.count_nonzero(~finite))
    for bit, label in INVALID_REASON_BITS.items():
        n = int(np.count_nonzero(finite & (bad >> bit & 1).astype(bool)))
        if n:
            reasons[f"bit {bit}: {label}" + (" (kept)" if allowed >> bit & 1 else "")] = n
    if np.any(bad >> 10 & 1):
        warnings.append("bit 10 (scan-angle RV signal) set: likely a partially resolved pair; "
                        "use keep_bits=(10,) with an RV scan-angle term, or leave these epochs out")
    if assumed:
        warnings.append("rv_assumed_sb2: single-lined epochs of an assumed SB2 are blends or one component "
                        "of unknown identity")
    if nss_sb1_cleaning:
        use, cleaning = _nss_sb1_cleaning(t, rv, sig, use)
        reasons.update(cleaning)
    psi = None
    if astrometry is not None and tid.size:
        psi = _join_scan_angles(tid, astrometry)
        if np.any(np.isnan(psi[use])):
            warnings.append("some RV transits have no matching AL transit_id; their scan angle is NaN")
    pairs = None
    d = _select_source(double, sid) if double is not None else None
    if d is not None:
        pairs = dict(
            t_day=_column(d, "obs_time_rv") + RV_TO_GAIAMOCK_DAYS,
            transit_id=_column(d, "transit_id", default=-1, dtype=np.int64),
            v1_kms=_column(d, "radial_velocity_primary"), sigma1_kms=_column(d, "radial_velocity_primary_error"),
            valid1=_column(d, "rv_validity_flag_primary", default=False, dtype=bool),
            v2_kms=_column(d, "radial_velocity_secondary"), sigma2_kms=_column(d, "radial_velocity_secondary_error"),
            valid2=_column(d, "rv_validity_flag_secondary", default=False, dtype=bool),
            covariance_kms2=_column(d, "covariance_v1_v2"),
            is_reordered=_column(d, "is_reordered", default=np.nan, dtype=float),
            single_model_kms=_column(d, "radial_velocity_single"),
            single_model_sigma_kms=_column(d, "radial_velocity_single_error"),
            single_model_valid=_column(d, "rv_single_validity_flag", default=False, dtype=bool))
        ordered = np.isfinite(pairs["is_reordered"])
        pairs["component_identity"] = ("consistent (NSS-confirmed SB2)" if np.all(ordered) and ordered.size
                                       else "not consistent across epochs (no NSS SB2 solution)")
        warnings.append(f"{len(pairs['t_day'])} double-lined epochs: the source is not a clean single component")
    return EpochRVs(int(sid), t, rv, sig, raw, bad, tid, use, psi, assumed, pairs, reasons, tuple(warnings))


def _join_scan_angles(transit_id, astrometry):
    al_tid = np.asarray(astrometry["transit_id"], np.int64)
    al_psi = np.asarray(astrometry["psi"], float)
    lookup = dict(zip(al_tid.tolist(), al_psi.tolist()))
    return np.array([lookup.get(int(t), np.nan) for t in transit_id])


def _nss_sb1_cleaning(t, rv, sig, use):
    reasons = {}
    keep = use.copy()
    out_of_range = keep & ((np.abs(rv) > 1000) | (sig < 0.001))
    keep &= ~out_of_range
    reasons["nss_sb1: |RV| > 1000 km/s or error < 0.001 km/s"] = int(np.count_nonzero(out_of_range))
    if np.count_nonzero(keep) >= 2:
        # 30 bins of equal width in RV; a run of more than 20 empty bins splits the series and
        # the side with fewer measurements is dropped (Damerdji et al. 2026, Sect. 2.2, draft).
        values = rv[keep]
        edges = np.linspace(values.min(), values.max(), 31)
        counts, _ = np.histogram(values, edges)
        empty = counts == 0
        run, best_run, best_end = 0, 0, -1
        for index, flag in enumerate(empty):
            run = run + 1 if flag else 0
            if run > best_run:
                best_run, best_end = run, index
        if best_run > 20:
            split = edges[best_end + 1 - best_run]
            low = keep & (rv <= split)
            high = keep & (rv > split)
            drop = low if np.count_nonzero(low) < np.count_nonzero(high) else high
            keep &= ~drop
            reasons["nss_sb1: gap filter (n_edge_observations)"] = int(np.count_nonzero(drop))
    if np.count_nonzero(keep) < 12:
        reasons["nss_sb1: fewer than 12 epochs, source not processed"] = int(np.count_nonzero(keep))
    return keep, reasons


def as_clean_rv(epochs, *, component, calibration_status, geometry_correction_status, jitter_kms=0.0,
                blend_override_reason=None):
    """Clean single-component RV dict for fit_orbits / validate_rvs (source='gaia_rvs').

    The caller states the calibration and RVS geometry-correction status; nothing is verified
    automatically. Assumed-SB2 sources and sources with double-lined epochs are refused unless
    blend_override_reason explains why the velocities trace one component.
    """
    if (epochs.assumed_sb2 or epochs.double is not None) and not blend_override_reason:
        raise ValueError("these RVs may be blends (assumed SB2 or double-lined epochs); give "
                         "blend_override_reason to use them as one component")
    if epochs.n_used == 0:
        raise ValueError("no usable epoch RVs")
    use = epochs.use
    rv = dict(t_day=epochs.t_day[use], rv_kms=epochs.rv_kms[use], sigma_kms=epochs.sigma_kms[use],
              instrument=np.full(epochs.n_used, "gaia_rvs"), component=component, source="gaia_rvs",
              contamination_status="clean", calibration_status=calibration_status,
              geometry_correction_status=geometry_correction_status, velocity_frame="barycentric",
              time_scale="TCB", reference_epoch_jd=REFERENCE_EPOCH_JD_TCB, jitter_kms=jitter_kms,
              source_id=epochs.source_id, transit_id=epochs.transit_id[use])
    if epochs.psi is not None:
        rv["psi"] = epochs.psi[use]
    if blend_override_reason:
        rv["blend_override_reason"] = blend_override_reason
    return rv

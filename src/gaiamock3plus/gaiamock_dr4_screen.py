"""Error calibration and RV routing for DR4 research searches."""

from dataclasses import dataclass

import numpy as np


SECURE_MAX_CHI2_NU = 3.0
SCAN_LAW_PERIODS_DAYS = ((30.5, 32.5), (45.8, 47.8), (91.0, 96.0), (180.0, 186.0))


@dataclass(frozen=True)
class V2EpochCalibration:
    """One multiplier from the calibration for Kareem's v2 0x50 epoch errors."""

    multiplier: float
    origin: str

    def __post_init__(self):
        if not np.isfinite(self.multiplier) or self.multiplier <= 0:
            raise ValueError("the v2 epoch error multiplier must be finite and positive")
        if self.origin not in ("grid_color", "grid_g_only", "unity_unsupported"):
            raise ValueError("unrecognized v2 epoch error calibration")
        if self.origin == "unity_unsupported" and self.multiplier != 1.:
            raise ValueError("the unsupported-grid fallback has multiplier one")

    def apply(self, formal_mas):
        """Scale unmodified v2 formal errors. Apply once before any blend jitter."""
        error = np.asarray(formal_mas, float)
        if not np.all(np.isfinite(error) & (error > 0)):
            raise ValueError("formal epoch errors must be finite and positive")
        return self.multiplier * error


def v2_epoch_calibration(g, bp_rp, lookup):
    """Use the supplied epoch_k_grid.epoch_error_scale_with_origin lookup."""
    k, origin = lookup(g, bp_rp)
    if int(origin) == 0:
        return V2EpochCalibration(1., "unity_unsupported")
    names = {8: "grid_color", 9: "grid_g_only"}
    if int(origin) not in names:
        raise ValueError("expected an origin from the measured v2 epoch grid")
    return V2EpochCalibration(float(k), names[int(origin)])


def orbit_security_failures(orbit, records, *, detected, span_days, error_origin=None):
    """Classify the fitted orbit independently of the exploratory detection."""
    if orbit is None:
        return ('no_fit',)
    failures = []
    if not detected:
        failures.append('low_significance')
    reduced_chi2 = orbit.get('chi2_nu', np.nan)
    if not np.isfinite(reduced_chi2) or not 0. <= reduced_chi2 <= SECURE_MAX_CHI2_NU:
        failures.append('poor_fit')
    if error_origin == 'unity_unsupported':
        failures.append('uncalibrated_epoch_errors')
    period = orbit['period_days']
    if not np.isfinite(period) or period <= 0.:
        return (*failures, 'invalid_period')
    if orbit.get('period_at_bound'):
        failures.append('period_at_search_bound')
    if np.isfinite(span_days) and period > 1.5 * span_days:
        failures.append('partial_arc')
    if any(lo <= period <= hi for lo, hi in SCAN_LAW_PERIODS_DAYS):
        failures.append('scan_period')
    if orbit['variant'] == 'harmonic':
        plain_agrees = any(r['variant'] == 'plain' and r.get('ok')
                           and not r.get('period_at_bound')
                           and abs(r.get('period_days', np.nan) / period - 1.) <= .05
                           for r in records)
        if not plain_agrees:
            failures.append('unconfirmed_harmonic')
    return tuple(failures)


def needs_rv_vetting(category, mass_function_msun, bp_rp, significance):
    """Route existing candidates and high-f_M fits that lack a usable color."""
    high_fm_without_color = (not np.isfinite(bp_rp)
                             and np.isfinite(mass_function_msun)
                             and mass_function_msun >= 1.)
    return bool(high_fm_without_color
                or category in ("BH_candidate", "NS_candidate", "planet_or_BD")
                or (category == "WD_or_dark" and significance > 20.))

"""Diagnostics comparable with the DR4 archive's orbit-validation statistics.

orbit_validation_statistics reproduces, on our own fits, the quantities that the DR4 exoplanet
pipeline publishes in nss_orbital_alternative_validation_criteria_* (Segransan et al. 2026,
App. A, Table A.1, draft):
  dbic_k0      BIC(best model without a Keplerian, with acceleration/jerk and scan-angle
               harmonics 3, 5) - BIC(adopted); > 0 favours the orbit.
  dbic_k1_hp   BIC(best one-Keplerian model with scan-angle harmonics) - BIC(adopted);
               < 0 means the signal is better described as a scan-angle artefact.
  dfreq_h3     1/P - 1/P_H3, the frequency shift when a third scan-angle harmonic is added;
  semi_major_axis_h3, scanangle_ampl_h3: a0 and the harmonic amplitude in that fit.
Our BIC is chi^2 + k ln N on the same transits and errors, so differences are comparable in
sign and size; DPAC also fits a jitter, which we do not here.

rv_jackknife: leave-one-out refits of the RV-only orbit; the fraction keeping the same period
(within a quarter of the frequency resolution) is our analogue of DR4's bootstrap_probability
(Damerdji et al. 2026, Sect. 3.2.4, draft).

photometric_period_check: is the orbital period also present in the epoch photometry? DR4 flag
28 uses the string length (Stetson 1996); here a two-harmonic Fourier fit and an F-test against
a constant, which also flags eclipsing, ellipsoidal and spotted stars.
"""

import numpy as np
from scipy.stats import f as f_distribution

from gaiamock3plus.gaiamock_orbits import fit_fixed, search_orbits


def _bic(fit):
    return fit.bic if fit is not None and fit.valid else np.inf


def orbit_validation_statistics(data, adopted, *, period_bounds=None, window=0.2, c_funcs=None, options=None):
    """DPAC-style statistics for an adopted AL fit with one Keplerian (gaiamock3+ OrbitFit)."""
    if len(adopted.orbits) != 1:
        raise ValueError("these statistics are defined for one-Keplerian fits")
    period = adopted.orbits[0].period_days
    bounds = period_bounds or (period * (1 - window), period * (1 + window))
    k0 = {}
    for order in (1, 2, 3):
        for harmonics in ((), (3,), (3, 5)):
            k0[(order, harmonics)] = fit_fixed(data, motion_order=order, scan_harmonics=harmonics,
                                               mask=adopted.mask, c_funcs=c_funcs)
    best_k0 = min(k0, key=lambda key: _bic(k0[key]))
    k1_h = {}
    for harmonics in ((3,), (3, 5)):
        k1_h[harmonics] = search_orbits(data, bounds, n_orbits=1, scan_harmonics=harmonics, mask=adopted.mask,
                                        c_funcs=c_funcs, options=options)["best"]
    best_hp = min(k1_h, key=lambda key: _bic(k1_h[key]))
    h3 = k1_h[(3,)]
    out = dict(dbic_k0=float(_bic(k0[best_k0]) - adopted.bic),
               best_k0_model=dict(motion_order=best_k0[0], scan_harmonics=best_k0[1]),
               dbic_k1_hp=float(_bic(k1_h[best_hp]) - adopted.bic), best_k1_hp_harmonics=best_hp,
               period_search_window_days=tuple(bounds))
    if h3 is not None and h3.valid:
        out.update(period_h3_days=float(h3.orbits[0].period_days),
                   dfreq_h3=float(1 / period - 1 / h3.orbits[0].period_days),
                   semi_major_axis=float(adopted.orbit_parameters[0]["a0_mas"]),
                   semi_major_axis_h3=float(h3.orbit_parameters[0]["a0_mas"]),
                   scanangle_ampl_h3=float(np.hypot(h3.parameters["scan_sin_3_mas"], h3.parameters["scan_cos_3_mas"])))
    out["artefact_warning"] = bool(out["dbic_k1_hp"] < 0 or out["dbic_k0"] < 0)
    return out


def rv_jackknife(rv, period_bounds, *, time_reference, n_orbits=1, c_funcs=None, options=None):
    """Leave-one-out RV-only refits; fraction keeping the full-data period (per orbit)."""
    full = search_orbits(None, period_bounds, n_orbits=n_orbits, rv=rv, time_reference=time_reference,
                         c_funcs=c_funcs, options=options)["best"]
    if full is None:
        raise ValueError("the full RV fit failed")
    t = np.asarray(rv["t_day"], float)
    span = np.ptp(t)
    periods = np.array([o.period_days for o in full.orbits])
    kept = np.zeros(n_orbits)
    n = 0
    arrays = {k: v for k, v in rv.items() if isinstance(v, np.ndarray) and v.shape == t.shape}
    for i in range(t.size):
        keep = np.arange(t.size) != i
        reduced = dict(rv, **{k: v[keep] for k, v in arrays.items()})
        try:
            fit = search_orbits(None, period_bounds, n_orbits=n_orbits, rv=reduced, time_reference=time_reference,
                                c_funcs=c_funcs, options=options)["best"]
        except ValueError:
            continue
        if fit is None:
            continue
        n += 1
        found = np.array([o.period_days for o in fit.orbits])
        for j, p in enumerate(periods):
            if np.min(np.abs(1 / found - 1 / p)) * span < 0.25:
                kept[j] += 1
    return dict(periods_days=periods.tolist(), n_refits=n,
                fraction_same_period=(kept / n).tolist() if n else [np.nan] * n_orbits)


def photometric_period_check(t_day, flux, flux_error, period_days, n_harmonics=2):
    """F-test of an n-harmonic Fourier series at the orbital period against a constant flux."""
    t, y, s = (np.asarray(x, float) for x in (t_day, flux, flux_error))
    good = np.isfinite(t) & np.isfinite(y) & np.isfinite(s) & (s > 0)
    t, y, s = t[good], y[good], s[good]
    phase = 2 * np.pi * t / period_days
    columns = [np.ones_like(t)]
    for k in range(1, n_harmonics + 1):
        columns += [np.cos(k * phase), np.sin(k * phase)]
    design = np.column_stack(columns) / s[:, None]
    coeff, *_ = np.linalg.lstsq(design, y / s, rcond=None)
    chi2 = float(np.sum((y / s - design @ coeff) ** 2))
    mean = np.sum(y / s ** 2) / np.sum(1 / s ** 2)
    chi2_0 = float(np.sum(((y - mean) / s) ** 2))
    p_extra, dof = 2 * n_harmonics, t.size - 1 - 2 * n_harmonics
    if dof <= 0:
        raise ValueError("too few photometric epochs")
    f_stat = ((chi2_0 - chi2) / p_extra) / (chi2 / dof)
    amplitude = float(np.hypot(coeff[1], coeff[2]))
    return dict(f_statistic=float(f_stat), p_value=float(f_distribution.sf(f_stat, p_extra, dof)),
                first_harmonic_amplitude=amplitude, n_epochs=int(t.size),
                period_in_photometry=bool(f_distribution.sf(f_stat, p_extra, dof) < 1e-3))

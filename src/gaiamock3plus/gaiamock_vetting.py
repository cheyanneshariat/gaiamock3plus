"""Quality tests for the inner orbit of a two-signal gaiamock3+ fit, after El-Badry et al. (DR4 orbit catalogue).

A two-signal fit has an inner Keplerian plus a second signal: an outer Keplerian or a polynomial trend
(acceleration, jerk). vet_inner_orbit() asks whether the inner orbit is real. Each test keeps the second
signal in every comparison model. A held outer orbit keeps its period, eccentricity and periastron time, and its
Thiele-Innes terms are refit; it counts three nonlinear parameters in each BIC.

Tests (El-Badry et al., draft of 11 Dec 2026, Sects. 2.5 and 3.1-3.6, adapted to one orbit of two):
  basic        inner a0 / sigma(a0) > 5, parallax / sigma > 5, chi2_nu below a limit, P inside
               (1.0001 P_min, 9999 d) and e < 0.9899 for both orbits. sigma(a0) is the delta-method error of the
               largest singular value of the Thiele-Innes matrix at fixed nonlinear elements, times sqrt(max(1, chi2_nu)).
  alternate    the best inner orbit with a period more than 5% away; dchi2_alt = chi2(alternate) - chi2(best),
               both searched with the second signal held.
repair_two_orbit_fit() re-searches each orbit with the other held; run it before the tests.
  scan angle   odd scan-angle harmonics (3; 3,5; 3,5,7; 3,5,7,9) in place of the inner orbit; an outer orbit
               stays in that model with its elements free within 0.8-1.25 of its period;
               dbic_scan = min BIC(harmonics) - BIC(orbit) (> 0 favours the orbit); dbic_scan3 for harmonic 3 alone.
  jackknife    n_folds refits, each without every n_folds-th visit group; a fold recovers the orbit if its period
               lies within 0.05 dex and a0 / sigma(a0) > 5. Kareem leaves out one visibility period at a time and
               asks for >= 70% recovered; five folds with >= 4 recovered is the analogue used here.
  flags        scanning-law period windows (31.2-31.8, 90.0-92.7, 95.4-96.8, 181.2-184.6 d) for either period, and
               parallax significance parallax / sigma <= max(5, 500 (P_in / d)^(-2/3)).
kareem_alt_scan applies Kareem's adopted rule to the inner orbit: for P <= 1000 d, dbic_scan >= 10,
dbic_scan + dchi2_alt >= 90 and dchi2_alt >= 5; for P > 1000 d, dbic_scan3 >= 10 and dchi2_alt >= 5 if P_alt < P / 2.

Validation (200 pc DR4 sample, 11 Dec 2026): see work/gm3p_vet_20261211/README.md in the project folder.
"""
from dataclasses import replace

import numpy as np

from gaiamock3plus.gaiamock_orbits import ALData, SearchOptions, fit_fixed, search_orbits

SCAN_WINDOWS_DAYS = ((31.2, 31.8), (90.0, 92.7), (95.4, 96.8), (181.2, 184.6))
HARMONIC_SETS = ((3,), (3, 5), (3, 5, 7), (3, 5, 7, 9))


def in_scan_window(period_days):
    return bool(np.isfinite(period_days) and any(lo <= period_days <= hi for lo, hi in SCAN_WINDOWS_DAYS))


def sigma_a0(fit, index):
    """Delta-method error of a0 for orbit `index` at fixed P, e and periastron time (formal covariance)."""
    names = list(fit.covariance_names)
    try:
        columns = [names.index(f"orbit{index}:{term}") for term in ("A", "B", "F", "G")]
    except ValueError:
        return np.nan
    A, B, F, G = (fit.parameters[f"orbit{index}:{term}"] for term in ("A", "B", "F", "G"))
    u, _, vt = np.linalg.svd(np.array([[A, F], [B, G]]))
    gradient = np.array([u[0, 0] * vt[0, 0], u[1, 0] * vt[0, 0], u[0, 0] * vt[0, 1], u[1, 0] * vt[0, 1]])
    covariance = np.asarray(fit.covariance)[np.ix_(columns, columns)]
    return float(np.sqrt(max(gradient @ covariance @ gradient, 0.0)))


def reduced_chi2(fit):
    return float(fit.chi2_al) / max(int(np.count_nonzero(fit.mask)) - fit.n_parameters, 1)


def visit_groups(data, gap_days=4.0):
    """Integer label per transit, in the data's own order: a new group starts after a gap longer than gap_days."""
    t = np.asarray(data.t_ast_yr)
    order = np.argsort(t, kind="stable")
    labels = np.empty(t.size, int)
    labels[order] = np.cumsum(np.r_[0, np.diff(t[order]) * 365.25 > gap_days])
    return labels


def _subset(data, keep):
    columns = (np.asarray(getattr(data, key))[keep] for key in ("t_ast_yr", "psi", "plx_factor", "ast_obs", "ast_err"))
    extra = {k: np.asarray(v)[keep] for k, v in data.extra_columns.items()} if data.extra_columns else None
    return ALData(*columns, time_reference=data.time_reference, extra_columns=extra)


def _inner_search(data, bounds, held, motion_order, c_funcs, options, return_modes=False):
    """Best inner orbit in `bounds` with the second signal held (an anchored outer orbit, or the trend terms).
    With return_modes, the distinct refined solutions (best first) instead of the best one."""
    if bounds[1] <= bounds[0] * 1.001:
        return [] if return_modes else None
    try:
        if held is not None:
            result = search_orbits(data, [bounds], n_orbits=2, anchors=(held,), motion_order=motion_order,
                                   options=options, c_funcs=c_funcs)
        else:
            result = search_orbits(data, bounds, n_orbits=1, motion_order=motion_order, options=options, c_funcs=c_funcs)
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return [] if return_modes else None
    good = [m for m in result["modes"] if m is not None and m.valid and m.optimizer_success]
    if return_modes:
        return good
    return good[0] if good else None


def _inner_index(fit, held):
    if held is None:
        return 0
    periods = np.array([o.period_days for o in fit.orbits])
    return int(np.argmin(np.abs(np.log(periods / held.period_days))) == 0)


def _polish(data, a, b, motion_order, p_max, c_funcs, options):
    """Joint two-orbit refinement in narrow windows around orbits a and b."""
    short, long_ = sorted((a, b), key=lambda o: o.period_days)
    windows = [(0.97 * short.period_days, 1.03 * short.period_days),
               (max(0.8 * long_.period_days, 1.2 * short.period_days), min(1.25 * long_.period_days, p_max))]
    if windows[1][1] <= windows[1][0]:
        return None
    try:
        joint = search_orbits(data, windows, n_orbits=2, motion_order=motion_order, options=options, c_funcs=c_funcs)["best"]
    except (ValueError, np.linalg.LinAlgError, FloatingPointError):
        return None
    return joint if joint is not None and joint.valid else None


def refine_from_orbits(data, fit, orbits, *, motion_order=1, p_max=1.0e4, c_funcs=None, options=None):
    """Joint two-orbit refinement of `fit` started from another model's orbit pair (for example the plain two-orbit
    model's orbits for the two-orbit + acceleration model, which nests it). The result replaces the input only if its
    chi^2 is lower with the same parameter count. Returns (fit, improved)."""
    if len(fit.orbits) != 2 or len(orbits) != 2:
        return fit, False
    joint = _polish(data, orbits[0], orbits[1], motion_order, p_max, c_funcs, options)
    if joint is not None and joint.n_parameters == fit.n_parameters and joint.chi2_al < fit.chi2_al - 1e-6:
        return joint, True
    return fit, False


def repair_two_orbit_fit(data, fit, *, motion_order=1, p_min=1.0, p_max=1.0e4, seeds=(), n_polish=6, c_funcs=None,
                         options=None):
    """Re-search each orbit of a two-orbit fit with the other held, then refine both together.

    A joint two-orbit search can lock onto an alias of the inner period or miss it, and then distort the outer
    orbit; this is common for stars with few transits. Two routes, each ending in a joint refinement of both orbits
    in narrow windows:
      (a) from the fit itself: best inner orbit over (p_min, 0.95 P_out) with the outer held, then best outer orbit
          over (1.5 P_in, p_max) with that inner held;
      (b) prewhitening from each seed orbit (for example the orbit of the best one-orbit fit): second orbit over
          (p_min, p_max) with the seed held.
    With few transits many inner periods fit almost equally well while the other orbit is held at slightly wrong
    elements, so the n_polish best distinct solutions of each held search (at least 12 period starts) are refined
    jointly, not only the best one. The best result replaces the input only if its chi^2 is lower (same parameter
    count). Returns (fit, info)."""
    if len(fit.orbits) != 2:
        return fit, dict(repaired=False, reason="not_two_orbits")
    i_in = int(np.argmin([o.period_days for o in fit.orbits]))
    inner, outer = fit.orbits[i_in], fit.orbits[1 - i_in]
    base = options if options is not None else SearchOptions()
    wide = replace(base, n_period_starts=max(base.n_period_starts, 12))
    candidates = []
    modes = _inner_search(data, (p_min, min(p_max, 0.95 * outer.period_days)), outer, motion_order, c_funcs, wide, True)
    for k, mode in enumerate(modes[:n_polish] or [None]):
        new_inner = mode.orbits[_inner_index(mode, outer)] if mode is not None else inner
        new_outer = outer
        if k == 0:
            lo = max(1.5 * new_inner.period_days, p_min)
            step2 = _inner_search(data, (lo, p_max), new_inner, motion_order, c_funcs, options) if lo < p_max else None
            new_outer = step2.orbits[_inner_index(step2, new_inner)] if step2 is not None else outer
        candidates.append(("fit", _polish(data, new_inner, new_outer, motion_order, p_max, c_funcs, options)))
    for seed in seeds:
        for mode in _inner_search(data, (p_min, p_max), seed, motion_order, c_funcs, wide, True)[:n_polish]:
            second = mode.orbits[_inner_index(mode, seed)]
            if abs(np.log(second.period_days / seed.period_days)) > 0.05:
                candidates.append(("seed", _polish(data, seed, second, motion_order, p_max, c_funcs, options)))
    info = dict(chi2_input=float(fit.chi2_al), P_input=sorted(float(o.period_days) for o in fit.orbits))
    good = [(route, f) for route, f in candidates if f is not None and f.n_parameters == fit.n_parameters]
    out = fit
    if good:
        route, best = min(good, key=lambda rf: rf[1].chi2_al)
        if best.chi2_al < fit.chi2_al - 1e-6:
            info.update(repaired=True, route=route, chi2_repaired=float(best.chi2_al),
                        P_repaired=sorted(float(o.period_days) for o in best.orbits))
            out = best
    if not info.get("repaired"):
        info.update(repaired=False, reason="no_improvement" if good else "joint_refit_failed")
    info.update(alternate_pair(out, [fit] + [f for _, f in good]))
    return out, info


def alternate_pair(fit, others, tolerance=0.05):
    """Best competing two-orbit solution whose period pair differs from fit's (either period by more than
    `tolerance` in ln P). This is the alternate-solution test applied to both orbits at once: a small
    dchi2_alt_pair means the data allow a different pair of periods (common with few transits).
    Returns chi2_alt_pair, P_alt_pair (None if every solution found has the same pair)."""
    ref = sorted(o.period_days for o in fit.orbits)
    alt = [f for f in others if f is not None and len(f.orbits) == 2 and f.n_parameters == fit.n_parameters
           and np.max(np.abs(np.log(np.array(sorted(o.period_days for o in f.orbits)) / ref))) > tolerance]
    if not alt:
        return dict(chi2_alt_pair=None, P_alt_pair=None)
    a = min(alt, key=lambda f: f.chi2_al)
    return dict(chi2_alt_pair=float(a.chi2_al), P_alt_pair=sorted(float(o.period_days) for o in a.orbits))


def vet_inner_orbit(data, fit, *, motion_order=1, p_min=1.0, p_max=1.0e4, chi2nu_max=3.0, n_folds=5,
                    min_folds=4, c_funcs=None, options=None, jackknife=True, fold_transform=None):
    """Tests for the inner (shorter-period) orbit of `fit`, a two-signal OrbitFit on `data`.

    fit has two orbits (the longer one is held as the second signal) or one orbit plus trend terms set by
    motion_order. Pass the same data, motion_order, c_funcs and search options that produced the fit.
    Returns a dict of statistics, the booleans basic, kareem_alt_scan, jackknife_pass and the two flags."""
    orbits = list(fit.orbits)
    if len(orbits) not in (1, 2):
        raise ValueError("vet_inner_orbit needs a fit with one or two orbits")
    if len(orbits) == 1 and motion_order < 2:
        raise ValueError("a one-orbit fit is two-signal only with a trend (motion_order >= 2)")
    periods = np.array([o.period_days for o in orbits])
    i_in = int(np.argmin(periods))
    inner = orbits[i_in]
    held = orbits[1 - i_in] if len(orbits) == 2 else None
    P_in = float(inner.period_days)
    n = int(np.count_nonzero(fit.mask))
    chi2nu = reduced_chi2(fit)
    scale = np.sqrt(max(1.0, chi2nu))
    names = list(fit.covariance_names)
    j = names.index("parallax_mas")
    plx = float(fit.parameters["parallax_mas"])
    s_plx = float(np.sqrt(np.asarray(fit.covariance)[j, j])) * scale
    a0 = float(fit.orbit_parameters[i_in]["a0_mas"])
    s_a0 = sigma_a0(fit, i_in) * scale
    out = dict(P_in=P_in, e_in=float(inner.eccentricity), a0_in=a0, sigma_a0_in=s_a0,
               a0_snr_in=a0 / s_a0 if s_a0 > 0 else np.nan, plx_fit=plx, sigma_plx_fit=s_plx,
               plx_snr=plx / s_plx if s_plx > 0 else np.nan, chi2nu=chi2nu, n_epochs=n,
               P_other=float(held.period_days) if held is not None else np.nan,
               e_other=float(held.eccentricity) if held is not None else np.nan)
    hi = min(p_max, 0.95 * held.period_days) if held is not None else p_max
    out["edge_ok"] = bool(1.0001 * p_min < P_in < 9999.0 and inner.eccentricity < 0.9899
                          and (held is None or (held.period_days < 9999.0 and held.eccentricity < 0.9899)))
    reference = _inner_search(data, (p_min, hi), held, motion_order, c_funcs, options)
    if reference is None:
        out["vet_status"] = "reference_search_failed"
        return out
    out["P_in_ref"] = float(reference.orbits[_inner_index(reference, held)].period_days)
    out["ref_consistent"] = bool(abs(np.log10(out["P_in_ref"] / P_in)) < 0.01)
    chi2_best = float(reference.chi2_al)  # alternates are searched with the same held signal
    alternates = [_inner_search(data, b, held, motion_order, c_funcs, options) for b in ((p_min, 0.95 * P_in), (1.05 * P_in, hi))]
    alternates = [a for a in alternates if a is not None]
    if alternates:
        alt = min(alternates, key=lambda f: f.chi2_al)
        out["P_alt"] = float(alt.orbits[_inner_index(alt, held)].period_days)
        out["dchi2_alt"] = float(alt.chi2_al) - chi2_best
    else:
        out["P_alt"], out["dchi2_alt"] = np.nan, np.inf
    bic = {}
    for harmonics in HARMONIC_SETS:
        try:
            if held is not None:
                # the outer orbit stays in the model; its elements re-adjust within a window around the fitted period
                window = (0.8 * held.period_days, min(1.25 * held.period_days, p_max))
                scan = search_orbits(data, window, n_orbits=1, motion_order=motion_order, scan_harmonics=harmonics,
                                     options=options, c_funcs=c_funcs)["best"]
            else:
                scan = fit_fixed(data, (), motion_order=motion_order, scan_harmonics=harmonics, c_funcs=c_funcs)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            continue
        if scan is not None and scan.valid:
            bic[harmonics[-1]] = float(scan.chi2_al) + scan.n_parameters * np.log(n)
    bic_orbit = float(fit.chi2_al) + fit.n_parameters * np.log(n)
    out["dbic_scan"] = min(bic.values()) - bic_orbit if bic else np.nan
    out["dbic_scan3"] = bic[3] - bic_orbit if 3 in bic else np.nan
    if P_in <= 1000:
        out["kareem_alt_scan"] = bool(out["dbic_scan"] >= 10 and out["dbic_scan"] + out["dchi2_alt"] >= 90
                                      and out["dchi2_alt"] >= 5)
    else:
        distinct = np.isfinite(out["P_alt"]) and out["P_alt"] < P_in / 2
        out["kareem_alt_scan"] = bool(out["dbic_scan3"] >= 10 and (not distinct or out["dchi2_alt"] >= 5))
    out["basic"] = bool(out["a0_snr_in"] > 5 and out["plx_snr"] > 5 and chi2nu < chi2nu_max and out["edge_ok"])
    out["flag_scan_window"] = bool(in_scan_window(P_in) or (held is not None and in_scan_window(held.period_days)))
    out["flag_plx_sig"] = bool(out["plx_snr"] <= max(5.0, 500.0 * P_in ** (-2.0 / 3.0)))
    if jackknife:
        groups = visit_groups(data)
        recovered = 0
        for fold in range(n_folds):
            mask = groups % n_folds != fold
            subset = _subset(data, mask)
            if fold_transform is not None:
                subset = fold_transform(subset, mask)
            part = _inner_search(subset, (p_min, hi), held, motion_order, c_funcs, options)
            if part is None:
                continue
            i = _inner_index(part, held)
            s = sigma_a0(part, i) * np.sqrt(max(1.0, reduced_chi2(part)))
            if (abs(np.log10(part.orbits[i].period_days / P_in)) < 0.05 and s > 0
                    and part.orbit_parameters[i]["a0_mas"] / s > 5):
                recovered += 1
        out["jackknife_recovered"] = recovered
        out["jackknife_pass"] = bool(recovered >= min_folds)
    out["vet_status"] = "ok"
    return out


def gold(result, dchi2_alt_min=25.0, dbic_scan_min=10.0):
    """The strict inner-orbit selection validated on the 200 pc sample: basic, jackknife, no flag,
    dchi2_alt >= 25 and dbic_scan >= 10. Below 3 d, also require independent confirmation (RVs, ESA SB1/eclipses)."""
    return bool(result.get("vet_status") == "ok" and result["basic"] and result.get("jackknife_pass", False)
                and not result["flag_scan_window"] and not result["flag_plx_sig"]
                and result["dchi2_alt"] >= dchi2_alt_min and result["dbic_scan"] >= dbic_scan_min)

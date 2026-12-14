"""Blind search for a Keplerian barycenter in double-lined velocities."""
from dataclasses import replace
from itertools import product

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_orbits import (DAYS_PER_YEAR, Orbit, SearchOptions, _Geometry, _check_reference,
                             _frequency_distance, _linear_fit, _native_basis, _period_grid,
                             _period_ranges, _photocenter_summary, _vector, residual_quality)
from gaiamock3plus.sample_fit.paired_al import PairedAstrometry
from gaiamock3plus.sample_fit.paired_rv import (InsufficientPairedOrbitData, PairedRVProfile, _PairedDesignRankError,
                                  _paired_float_array, _require_unmasked)


def _velocity_columns(t, orbit, c_funcs):
    x, y, eccentric_anomaly = _native_basis(t, orbit, c_funcs)
    e = orbit.eccentricity
    denominator = 1. - e * np.cos(eccentric_anomaly)
    return np.column_stack((x / denominator + e, -y / denominator))


class _PairedOrbitSearch:
    def __init__(self, pairs, bounds, options, mass_fraction, c_funcs, al=None):
        self.pairs = pairs
        self.bounds = bounds
        self.options = options
        self.mass_fraction = mass_fraction
        self.c_funcs = c_funcs
        self.t = pairs.time_days
        self.center = np.median(self.t)
        self.al = al
        self.span = float(np.ptp(self.t if al is None else np.r_[self.t, al.used_time]))
        self.n_obs = len(self.t) + (0 if al is None else len(al.y))
        self.free_mass = mass_fraction is None
        self.n_base = len(pairs.labels) + int(self.free_mass)

    def absolute_orbit(self, orbit):
        return replace(orbit, tp_days=float(self.center + orbit.tp_days))

    def columns(self, orbit, geometry, trend=False):
        if orbit is None:
            return ((self.t-self.center)/DAYS_PER_YEAR)[:, None] if trend else None
        columns = _velocity_columns(self.t - self.center, orbit, self.c_funcs)
        if geometry is not None:
            direction = np.array([np.cos(geometry.argument), np.sin(geometry.argument)])
            columns = (columns @ direction)[:, None]
        return columns

    def al_solve(self, orbit, geometry, trend=False, covariance=False):
        native = None if orbit is None else self.absolute_orbit(orbit)
        return self.al.solve(native, geometry, trend, covariance=covariance)

    def profile(self, orbit=None, geometry=None, *, trend=False, report=False, mass_override=None):
        mass = self.mass_fraction if mass_override is None else mass_override
        try:
            fit = self.pairs.fit(self.columns(orbit, geometry, trend), mass_fraction=mass)
            fit["chi2_rv"] = fit["chi2"]
            if self.al is not None:
                solved, design = self.al_solve(orbit, geometry, trend, covariance=report)
                coeff, residual, rank, _ = solved
                if rank < design.shape[1]:
                    return None
                fit["chi2_al"] = float(residual @ residual)
                fit["chi2"] += fit["chi2_al"]
                fit["rank_al"] = int(rank)
                fit["al_coefficients"] = coeff
                if report:
                    fit["astrometry"] = self.al.diagnostics(solved, design, orbit, geometry, trend)
            return fit
        except (np.linalg.LinAlgError, _PairedDesignRankError):
            return None

    def geometry_starts(self, relaxed):
        if self.al is None:
            return (None,)
        sky = _photocenter_summary(relaxed["al_coefficients"][-4:], None)
        ci = np.cos(np.radians(sky["inclination_deg"]))
        ci = float(ci) if np.isfinite(ci) else 0.
        rv_arg = float(np.arctan2(relaxed["coefficients"][-1], relaxed["coefficients"][-2]))
        al_arg = sky["argument_periastron_radians"]
        starts = [_Geometry(ci, rv_arg)]
        if np.isfinite(al_arg) and abs(np.sin(al_arg-rv_arg)) > 1e-3:
            starts.append(_Geometry(ci, al_arg))
        return starts

    def score_fit(self, fit, nonlinear=0):
        fitted_mass = self.free_mass and fit["mass_fraction_status"] != "unidentified"
        fit["n_parameters"] = fit["rank"] + fit.get("rank_al", 0) + int(fitted_mass) + nonlinear
        fit["degrees_of_freedom"] = self.n_obs - fit["n_parameters"]
        fit["bic"] = fit["chi2"] + fit["n_parameters"] * np.log(self.n_obs)
        fit["time_reference"] = self.pairs.time_reference

    def seeds(self, period, circular):
        candidates = [(Orbit(period), circular)]
        for e, phase in product((.25, .64), (0., .25, .50, .75)):
            if e < self.options.eccentricity_max:
                orbit = Orbit(period, e, phase * period)
                candidates.append((orbit, self.profile(orbit)))
        return sorted((item for item in candidates if item[1] is not None),
                      key=lambda item: item[1]["chi2"])

    def circular_minimum(self, grid, scores, index, score_key="chi2"):
        """Refine circular aliases between grid nodes before ranking starts."""
        left = grid[max(0, index-1)]
        right = grid[min(len(grid)-1, index+1)]
        origin = 1. / grid[index]
        frequency_limits = self.span * (1. / np.array([right, left]) - origin)

        def chi_square(frequency_offset):
            period = 1. / (origin + frequency_offset/self.span)
            fit = self.profile(Orbit(period))
            return np.inf if fit is None else fit[score_key]

        period, score = grid[index], scores[index]
        if frequency_limits[1] > frequency_limits[0]:
            refined = minimize_scalar(chi_square, bounds=frequency_limits, method="bounded",
                                      options={"xatol": 1e-9, "maxiter": 40})
            if np.isfinite(refined.fun) and refined.fun < score:
                period = np.clip(1. / (origin + refined.x/self.span), *self.bounds)
                score = refined.fun
        point = dict(period_days=float(period), grid_period_days=float(grid[index]),
                     ranking_chi2=float(score), ranked_by=score_key)
        if score_key == "chi2":
            point["chi2"] = float(score)
        else:
            result = self.profile(Orbit(period))
            point["chi2"] = float(result["chi2"]) if result is not None else None
        return point

    def refine(self, start, initial, fixed_period=False, geometry_start=None):
        ecc_limit = self.options.eccentricity_max
        phase = start.tp_days / start.period_days
        e_start = max(start.eccentricity, min(.03, .3 * ecc_limit))
        values = [phase, e_start]
        low, high = [phase - .65, 0.], [phase + .65, ecc_limit]
        if not fixed_period:
            values.insert(0, np.log(start.period_days))
            log_lo, log_hi = np.log(self.bounds)
            low.insert(0, log_lo)
            high.insert(0, log_hi)
        if geometry_start is not None:
            w = geometry_start.argument
            values.extend([geometry_start.cos_inclination, w])
            low.extend([-1., w-np.pi])
            high.extend([1., w+np.pi])
        if self.free_mass:
            values.append(initial["mass_fraction"])
            low.append(0.)
            high.append(1.)

        def unpack(params):
            beta = params[-1] if self.free_mass else self.mass_fraction
            orbital = params[:-1] if self.free_mass else params
            geometry = None
            if geometry_start is not None:
                geometry = _Geometry(*orbital[-2:])
                orbital = orbital[:-2]
            period = start.period_days if fixed_period else np.exp(orbital[0])
            return Orbit(period, orbital[-1], orbital[-2] * period), beta, geometry

        def evaluate(params):
            orbit, beta, geometry = unpack(params)
            design = self.pairs.design(self.columns(orbit, geometry))
            y, sigma = self.pairs.project(beta)
            _, residual, _, _ = _linear_fit(design, y, sigma)
            if self.al is not None:
                solved, _ = self.al_solve(orbit, geometry)
                residual = np.r_[residual, solved[1]]
            return residual

        record = dict(stage="fixed_period" if fixed_period else "search",
                      start_period_days=start.period_days, start_eccentricity=start.eccentricity,
                      start_phase_cycles=phase, start_mass_fraction=initial["mass_fraction"])
        evaluations = 0
        try:
            for _ in range(2):
                result = least_squares(evaluate, np.clip(values, low, high), bounds=(low, high),
                                       x_scale="jac", max_nfev=self.options.max_nfev,
                                       ftol=1e-9, xtol=1e-9, gtol=1e-9)
                evaluations += result.nfev
                orbit, continuous_beta, geometry = unpack(result.x)
                fit = self.profile(orbit, geometry, report=True)
                if fit is None:
                    return dict(record, status="rank_failure", n_evaluations=evaluations), None
                chi2_continuous = float(result.fun @ result.fun)
                difference = chi2_continuous - fit["chi2"]
                tolerance = 1e-7 * max(1., min(chi2_continuous, fit["chi2"]))
                profile_matches = abs(difference) <= tolerance
                if profile_matches:
                    break
                if difference < 0. or not self.free_mass:
                    fit = self.profile(orbit, geometry, report=True, mass_override=continuous_beta)
                    if fit is None:
                        return dict(record, status="rank_failure", n_evaluations=evaluations), None
                    fit["mass_fraction_status"] = "profile_unresolved"
                    break
                values = result.x.copy()
                values[-1] = fit["mass_fraction"]
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            return dict(record, status="numerical_failure", error=str(error),
                        n_evaluations=evaluations), None
        fit["optimizer_success"] = bool(result.success and profile_matches)
        fit["orbit"] = self.absolute_orbit(orbit)
        if geometry is None:
            rv_coefficients = fit["coefficients"][-2:].copy()
        else:
            argument = geometry.argument
            k = float(fit["coefficients"][-1])
            rv_coefficients = k * np.array([np.cos(argument), np.sin(argument)])
            fit["signed_k_kms"] = k
            fit["projection"] = dict(cos_inclination=float(geometry.cos_inclination),
                                     argument_radians=float(argument),
                                     near_face_on_limit=bool(abs(geometry.cos_inclination) >= 1.-1e-4))
        fit["semiamplitude_kms"] = float(np.hypot(*rv_coefficients))
        rv_argument = np.arctan2(rv_coefficients[1], rv_coefficients[0])
        fit["argument_periastron_radians"] = float(rv_argument % (2*np.pi)) if orbit.eccentricity > 1e-5 else None
        fit["rv_orbit_coefficients_kms"] = rv_coefficients
        self.score_fit(fit, 3 + 2*int(geometry is not None) - int(fixed_period))
        status = "fit" if fit["optimizer_success"] else "optimizer_failure"
        return dict(record, status=status, period_days=orbit.period_days, chi2=fit["chi2"],
                    eccentricity=orbit.eccentricity, mass_fraction=fit["mass_fraction"],
                    chi2_rv=fit["chi2_rv"], chi2_al=fit.get("chi2_al"),
                    mass_fraction_profile_matches=profile_matches, n_evaluations=evaluations), fit

    def probe(self, period, best, trials, alternate=None):
        circular = self.profile(Orbit(period))
        results = []
        feasible_scores = [circular["chi2"]] if circular is not None and self.al is None else []
        starts = [(seed, geometry) for seed, profile in self.seeds(period, circular)[:2]
                  for geometry in self.geometry_starts(profile)]
        known_feasible = []
        for previous in (best, alternate):
            if previous is not None:
                orbit = previous["orbit"]
                phase = (orbit.tp_days-self.center)/orbit.period_days
                seed = Orbit(period, orbit.eccentricity, phase*period)
                geometry = None
                if self.al is not None:
                    projection = previous["projection"]
                    geometry = _Geometry(projection["cos_inclination"], projection["argument_radians"])
                starts.insert(0, (seed, geometry))
                if orbit.period_days == period:
                    known_feasible.append(previous["chi2"])
        feasible_scores.extend(known_feasible)
        for seed, geometry in starts:
            feasible = self.profile(seed, geometry)
            if feasible is None:
                continue
            feasible_scores.append(feasible["chi2"])
            trial, fitted = self.refine(seed, feasible, fixed_period=True, geometry_start=geometry)
            trials.append(dict(trial, feasible_seed_chi2=feasible["chi2"]))
            if fitted is not None:
                results.append(fitted)
                feasible_scores.append(fitted["chi2"])
        feasible = min(feasible_scores, default=None)
        converged = min((fit for fit in results if fit["optimizer_success"]),
                        key=lambda fit: fit["chi2"], default=None)
        chi2 = None if converged is None else converged["chi2"]
        reference = None if best is None else best["chi2"]
        valid = chi2 is not None and chi2-feasible <= .01
        return dict(period_days=float(period), valid=valid, chi2=chi2,
                    evaluated_chi2_upper_bound=feasible,
                    prior_trial_chi2=min(known_feasible, default=None),
                    delta_chi2=None if chi2 is None or reference is None else chi2-reference,
                    evaluated_delta_chi2_upper_bound=(
                        None if feasible is None or reference is None else feasible-reference),
                    mass_ratio=None if converged is None else converged["mass_ratio"],
                    mass_fraction=None if converged is None else converged["mass_fraction"],
                    chi2_al=None if converged is None else converged.get("chi2_al"),
                    chi2_rv=None if converged is None else converged["chi2_rv"])


def _sample_period_profile(search, best, modes, periods, trials):
    reference_period = None if best is None else best["orbit"].period_days
    start = len(trials)
    reference = None if best is None else search.probe(reference_period, best, trials)
    points = []
    alternates = modes[1:]
    for period in periods:
        nearest = min(alternates, key=lambda m: _frequency_distance(
            period, m["orbit"].period_days, search.span), default=None)
        if (nearest is not None and _frequency_distance(
                period, nearest["orbit"].period_days, search.span) > .50):
            nearest = None
        point = reference if period == reference_period else search.probe(period, best, trials, nearest)
        points.append(point)
    for trial in trials[start:]:
        trial["stage"] = "requested_period_profile"
    evaluated = points if reference is None else [*points, reference]
    minimum_delta = min((p["evaluated_delta_chi2_upper_bound"] for p in evaluated
                         if p["evaluated_delta_chi2_upper_bound"] is not None), default=None)
    return dict(reference_period_days=reference_period,
                reference_chi2=None if best is None else best["chi2"],
                reference_check=reference, points=points, lowest_evaluated_delta_chi2=minimum_delta,
                reference_beaten=bool(minimum_delta is not None and minimum_delta < -.01))


def _assessment(search, best, fits, baselines, circular_minima, step, trials, requested_profile):
    options = search.options
    period = best["orbit"].period_days
    times = {"rv": search.t}
    if search.al is not None:
        times["al"] = search.al.used_time
    coverage = {}
    channels = {}
    for name, time in times.items():
        phase = np.sort(np.remainder((time - best["orbit"].tp_days) / period, 1.))
        coverage[name] = dict(cycles=float(np.ptp(time)/period),
                              max_phase_gap=float(np.max(np.diff(np.r_[phase, phase[0] + 1.]))))
        if search.al is not None:
            key = f"chi2_{name}"
            delta = baselines["constant"][key] - best[key]
            n_terms = 2 if name == "al" else 1
            score = delta - n_terms*np.log(len(time))
            channels[name] = dict(delta_chi2_conditional=float(delta),
                                  status="candidate" if score >= options.detection_delta_bic else "weak_signal")
    if search.al is not None:
        baseline_var = baselines["constant"]["astrometry"]["covariance_conditional"][4, 4]
        full_var = best["astrometry"]["covariance_conditional"][4, 4]
        overlap = float(np.sqrt(np.clip(1. - baseline_var/full_var, 0., 1.)))
        channels["al"]["parallax_overlap_conditional"] = overlap
        if overlap >= .95 and _frequency_distance(period, DAYS_PER_YEAR, search.span) < 1.:
            channels["al"]["status"] = "parallax_overlap"
    cycles = max(c["cycles"] for c in coverage.values())
    gap = min(c["max_phase_gap"] for c in coverage.values())
    comparisons = {name: fit["bic"] - best["bic"] for name, fit in baselines.items()
                   if fit is not None}
    support = min(comparisons.values())
    reasons = []
    if support < options.detection_delta_bic:
        reasons.append("weak_signal")
    if baselines["trend"] is None:
        reasons.append("trend_baseline_unresolved")
    alternatives = []
    feasible = [(f["orbit"].period_days, f["chi2"]) for f in fits]
    if search.al is None:
        feasible.extend((point["period_days"], point["chi2"]) for point in circular_minima)
    for other, score in feasible:
        if (score - best["chi2"] <= options.alias_delta_chi2
                and _frequency_distance(period, other, search.span) > .50
                and all(_frequency_distance(other, previous, search.span) > .50 for previous in alternatives)):
            alternatives.append(float(other))
    if alternatives:
        reasons.append("competing_period")
    if search.al is not None and any(
            point["chi2"] is not None and point["chi2"] - best["chi2"] <= options.alias_delta_chi2
            and _frequency_distance(point["period_days"], period, search.span) > .50
            and not any(f["optimizer_success"] and
                        _frequency_distance(point["period_days"], f["orbit"].period_days, search.span) <= .50
                        for f in fits)
            for point in circular_minima):
        reasons.append("unresolved_competitive_circular_trial")
    if not any(c["cycles"] >= 1.15 and c["max_phase_gap"] <= .55
               and (not channels or channels[name]["status"] == "candidate")
               for name, c in coverage.items()):
        reasons.append("partial_phase_coverage")
    if step > .45:
        reasons.append("coarse_frequency_grid")
    if options.n_period_starts == 1 and len(circular_minima) > 1:
        reasons.append("single_period_start")
    if best["orbit"].eccentricity >= options.eccentricity_max - 1e-4:
        reasons.append("eccentricity_bound")
    if best["mass_fraction_status"] in ("boundary", "unidentified"):
        reasons.append("mass_fraction_" + best["mass_fraction_status"])
    if any(not f["optimizer_success"] and f["chi2"] < best["chi2"] - .01 for f in fits):
        reasons.append("better_unconverged_trial")
    if requested_profile is not None:
        if requested_profile["reference_beaten"]:
            reasons.append("better_requested_period_trial")
        if any(point["evaluated_delta_chi2_upper_bound"] is not None
               and point["evaluated_delta_chi2_upper_bound"] <= options.alias_delta_chi2
               and _frequency_distance(point["period_days"], period, search.span) > .50
               for point in requested_profile["points"]):
            reasons.append("profile_support_far_from_best")

    points = []
    if "weak_signal" not in reasons:
        lo, hi = search.bounds
        start_tail = max(search.span, 1.5 * period)
        tail = np.geomspace(start_tail, hi, options.tail_checks) if start_tail <= hi else []
        for value in np.unique(np.r_[lo, tail, hi]):
            probe = search.probe(value, best, trials)
            probe["kind"] = "boundary" if value in (lo, hi) else "long_period"
            points.append(probe)
            delta = probe["evaluated_delta_chi2_upper_bound"]
            if delta is not None and delta <= options.alias_delta_chi2:
                reasons.append("period_bound_open" if value in (lo, hi) else "long_period_tail_open")
            if delta is not None and delta < -.01:
                reasons.append("better_fixed_period_trial")
            if not probe["valid"]:
                reasons.append("fixed_period_search_unresolved")
    quality = residual_quality(best["chi2"], search.n_obs, best["n_parameters"])
    per_channel_quality = {}
    if search.al is not None:
        per_channel_quality = dict(al=residual_quality(best["chi2_al"], len(search.al.y), best["rank_al"]),
                                   rv=residual_quality(best["chi2_rv"], len(search.t), best["rank"]))
    if quality["excess_residuals"] or any(q["excess_residuals"] for q in per_channel_quality.values()):
        status = "fit_requires_review"
        reasons.append("excess_residuals")
    elif "better_requested_period_trial" in reasons:
        status = "search_limited"
    elif "weak_signal" in reasons:
        status = "weak_signal"
    elif "competing_period" in reasons:
        status = "ambiguous_period"
    elif any(reason in reasons for reason in ("partial_phase_coverage", "long_period_tail_open")):
        status = "partial_orbit"
    else:
        status = "search_limited" if reasons else "candidate_localized"
    if search.al is not None:
        publish_sky = status == "candidate_localized" and channels["al"]["status"] == "candidate"
        best["outer_photocenter"] = (best["astrometry"]["conditional_outer_photocenter"]
                                     if publish_sky else None)
    return dict(status=status, period_days=period,
                reported_period_days=period if status == "candidate_localized" else None,
                alternatives_days=tuple(sorted(alternatives)), cycles=cycles, max_phase_gap=gap,
                delta_bic=support, delta_bic_by_baseline=comparisons,
                reasons=tuple(dict.fromkeys(reasons)), fixed_period_checks=points, residual_quality=quality,
                coverage_by_observable=coverage, support_by_observable=channels,
                conditional_residual_quality_by_observable=per_channel_quality)


def _grid_minima(grid, scores, span, limit):
    minima = np.flatnonzero(np.isfinite(scores) & (scores <= np.r_[np.inf, scores[:-1]])
                           & (scores <= np.r_[scores[1:], np.inf]))
    selected = []
    for j in minima[np.argsort(scores[minima])]:
        if all(_frequency_distance(grid[j], grid[k], span) > .50 for k in selected):
            selected.append(j)
        if len(selected) >= limit:
            break
    return selected


def search_paired_rv(rv, period_bounds, *, mass_fraction=None, options=None, c_funcs=None,
                     astrometry=None, inner_al=None, exposure_days=0., profile_periods=None):
    """Search one common-motion period in clean simultaneous velocity pairs.

    All fits use the original pair likelihood with a free inner velocity
    separation at each epoch. Supply an independently known exact mass
    fraction to hold it fixed. Otherwise each model estimates it.
    Optional ALData adds positions on the same clock. One specified inner
    sky orbit may enter all AL models. Its mean ephemeris is fixed.
    A supplied grid of periods in days adds conditional fixed-period refits.
    """
    if astrometry is None and inner_al is not None:
        raise ValueError("the specified inner sky orbit requires AL astrometry")
    reference = None if astrometry is None else astrometry.time_reference
    if astrometry is not None and reference is None:
        raise ValueError("AL and paired RV measurements need the same declared time reference")
    pairs = PairedRVProfile(rv, time_reference=reference)
    bounds, = _period_ranges(period_bounds, 1)
    if profile_periods is not None:
        profile_periods = _vector(_paired_float_array(profile_periods, "profile_periods", "d"))
        if not len(profile_periods) or np.any((profile_periods < bounds[0]) | (profile_periods > bounds[1])):
            raise ValueError("give nonempty profile_periods within the search bounds")
        profile_periods = np.unique(profile_periods)
    options = SearchOptions(**options) if isinstance(options, dict) else options
    if options is None:
        options = SearchOptions()
    if mass_fraction is not None:
        mass_fraction = float(mass_fraction)
        if not 0. < mass_fraction < 1.:
            raise ValueError("fixed mass_fraction must be strictly between zero and one")
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    al = None if astrometry is None else PairedAstrometry(astrometry, inner_al, exposure_days, c_funcs)
    search = _PairedOrbitSearch(pairs, bounds, options, mass_fraction, c_funcs, al=al)
    minimum_rv_columns = 5 if al is None else 2
    if np.ptp(search.t) <= 0. or len(search.t) <= search.n_base + minimum_rv_columns:
        raise InsufficientPairedOrbitData(
            "a blind paired RV orbit needs distinct dates and positive residual degrees of freedom")
    baselines = dict(constant=search.profile(report=True), trend=search.profile(trend=True, report=True))
    for fit in baselines.values():
        if fit is not None:
            search.score_fit(fit)
    if baselines["trend"] is not None:
        baselines["trend"].update(trend_kms_per_yr=baselines["trend"]["coefficients"][-1],
                                  trend_reference_day=search.center)

    grid, step = _period_grid(bounds, search.span, options)
    keys = ("chi2",) if al is None else ("chi2", "chi2_al", "chi2_rv")
    scores = {key: np.full(len(grid), np.inf) for key in keys}
    mass_fractions = np.full(len(grid), np.nan)
    for j, period in enumerate(grid):
        if baselines["constant"] is None:
            break
        profile = search.profile(Orbit(period))
        if profile is not None:
            mass_fractions[j] = profile["mass_fraction"]
            for key in keys:
                scores[key][j] = profile[key]
    circular_minima = []
    chosen_periods = []
    for key in keys:
        limit = max(12, 3*options.n_period_starts) if key == "chi2" else min(3, options.n_period_starts-1)
        if not limit:
            continue
        minima = _grid_minima(grid, scores[key], search.span, limit)
        ordered = sorted((search.circular_minimum(grid, scores[key], j, key) for j in minima),
                         key=lambda point: point["ranking_chi2"])
        circular_minima.extend(ordered)
        allowance = options.n_period_starts if key == "chi2" else 2
        for period in (point["period_days"] for point in ordered):
            if all(_frequency_distance(period, previous, search.span) > .50 for previous in chosen_periods):
                chosen_periods.append(period)
                allowance -= 1
                if not allowance:
                    break
    trials = []
    fits = []
    for period in chosen_periods:
        circular = search.profile(Orbit(period))
        seeds = search.seeds(period, circular)
        for start, initial in seeds[:3]:
            for geometry in search.geometry_starts(initial):
                trial, fit = search.refine(start, initial, geometry_start=geometry)
                trials.append(trial)
                if fit is not None:
                    fits.append(fit)
    modes = []
    for fit in sorted(fits, key=lambda f: f["chi2"]):
        p = fit["orbit"].period_days
        if fit["optimizer_success"] and all(
                _frequency_distance(p, other["orbit"].period_days, search.span) > .50 for other in modes):
            modes.append(fit)
    best = modes[0] if modes else None
    requested_profile = (None if profile_periods is None else
                         _sample_period_profile(search, best, modes, profile_periods, trials))
    assessment = [] if best is None else [_assessment(search, best, fits, baselines, circular_minima,
                                                      step, trials, requested_profile)]
    return dict(best=best, modes=modes, trials=trials, baseline=baselines["constant"],
                baselines=baselines, period_assessment=assessment, period_bounds=bounds,
                status="numerical_failure" if best is None else assessment[0]["status"],
                coarse_profiles=dict(period_days=grid, mass_fraction=mass_fractions, **scores),
                circular_minima=circular_minima,
                requested_period_profile=requested_profile,
                frequency_step_cycles=step, time_reference=pairs.time_reference,
                components=pairs.components, rv_source=pairs.source, score_provenance=(
                    "Profile of fixed pair covariance with independent epochs and optional independent "
                    "AL measurements. BIC counts the pairs and used AL positions. Joint circular starts "
                    "relax the shared projection. The finite search and score thresholds are exploratory."),
                al_mask=None if al is None else al.mask.copy(),
                inner_al_timing_fixed=inner_al is not None,
                eclipse_timing_covariance_use=(
                    "mask_only" if al is not None and getattr(al.inner, "covariance", None) is not None else None))


def predict_paired_common_rv(fit, t_day, instrument, *, time_reference, c_funcs=None):
    """Predict the fitted common velocity on the same clock and instruments.

    The prediction includes fitted instrument offsets. The free inner
    velocity separation has no model for new epochs.
    """
    if not fit.get("success", True):
        raise ValueError("common velocity prediction requires a successful fit")
    _check_reference(fit["time_reference"], time_reference)
    t_day = _vector(_paired_float_array(t_day, "t_day", "d"))
    instrument = np.asarray(_require_unmasked(instrument, "instrument"))
    offsets = fit["effective_offsets_kms"]
    if instrument.shape != t_day.shape or any(
            not isinstance(label, str) or label.strip() not in offsets for label in instrument):
        raise ValueError("supply a fitted instrument label for each prediction date")
    prediction = np.array([offsets[label.strip()] for label in instrument])
    orbit = fit.get("orbit")
    if orbit is not None:
        if c_funcs is None and orbit.eccentricity:
            c_funcs = gm.read_in_C_functions()
        prediction += _velocity_columns(t_day, orbit, c_funcs) @ fit["rv_orbit_coefficients_kms"]
    if "trend_kms_per_yr" in fit:
        prediction += fit["trend_kms_per_yr"] * (t_day-fit["trend_reference_day"]) / DAYS_PER_YEAR
    return prediction

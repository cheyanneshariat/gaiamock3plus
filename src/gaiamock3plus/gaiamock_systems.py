"""Compare motion and orbit counts before interpreting a Gaia source."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_orbits import (
    DAYS_PER_YEAR, Orbit, SearchOptions, _fit_quality, _frequency_distance,
    _phase_is_sampled, _phase_sampling, fit_fixed, search_orbits,
)


def screen_astrometry(astrometry, *, period_bounds=(10., 10000.),
                      eccentricity_max=.85, mask=None, c_funcs=None):
    """Return an upstream one-orbit screen on the same epochs as a 5p fit.

    Its fit is a proposal for further comparison. It does not assess aliases,
    long periods, acceleration alternatives, or assign an orbital host.
    """
    from gaiamock3plus import as_al_data

    data = as_al_data(astrometry)
    if data is None:
        raise ValueError("the astrometry screen requires along-scan positions")
    bounds = np.asarray(period_bounds, float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
        raise ValueError("give one increasing period range in days")
    if not np.isfinite(eccentricity_max) or not 0 < eccentricity_max <= .99:
        raise ValueError("the v2 screen requires 0 < eccentricity_max <= 0.99")
    keep = np.ones(data.t_ast_yr.size, bool) if mask is None else np.asarray(mask)
    if keep.shape != data.t_ast_yr.shape or keep.dtype != bool:
        raise ValueError("mask must be a boolean vector matching the AL arrays")
    result = dict(status="insufficient_or_rank_deficient_data", baseline=None, candidate=None)
    if keep.sum() <= 12 or np.ptp(data.t_ast_yr[keep]) == 0:
        return result
    baseline = fit_fixed(data, mask=keep, c_funcs=c_funcs)
    result["baseline"] = baseline
    if not baseline.valid:
        return result
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    proposed = gm.fit_orbital_solution_nonlinear(
        *(column[keep] for column in (data.t_ast_yr, data.psi, data.plx_factor, data.ast_obs, data.ast_err)),
        c_funcs, L=np.array([bounds[0], 0., 0.]), U=np.array([bounds[1], 2*np.pi, eccentricity_max]),
        optimizer="periodogram_multistart_v2",
    )
    period, phase, e = proposed
    result["status"] = "screening_fit_unresolved"
    if np.isfinite(proposed).all() and bounds[0] <= period <= bounds[1] and 0 <= e < 1:
        fit = fit_fixed(data, (Orbit(period, e, phase*period/(2*np.pi)),), mask=keep, c_funcs=c_funcs)
        if fit.valid:
            fit = replace(fit, n_parameters=fit.n_parameters + 3, bic=fit.bic + 3*np.log(keep.sum()))
            result.update(status="screening_candidate", candidate=fit,
                          delta_bic=baseline.bic - fit.bic)
    return result


def _target_id(source_id, *tables):
    values = [source_id]
    values.extend(table.get("source_id") for table in tables if isinstance(table, Mapping))
    ids = [str(value) for value in values if value is not None]
    if any(not name.strip() or name != ids[0] for name in ids):
        raise ValueError("the input data and source_id must refer to the same source")
    return ids[0] if ids else None


def _usable(fit):
    return fit is not None and fit.valid and fit.optimizer_success and np.isfinite(fit.bic)


def _adequate(fit):
    return _usable(fit) and not _fit_quality(fit)["excess_residuals"]


def _score(model):
    return model["fit"].bic if _usable(model["fit"]) else np.inf


def _periods(model):
    return tuple(a["reported_period_days"] for a in model["assessment"])



def _localized(model, count):
    assessment = model["assessment"]
    return (len(assessment) == count and _adequate(model["fit"])
            and all(a["reported_period_days"] is not None and
                    ("candidate" in (a["al_support"], a["rv_support"])) for a in assessment))


def _model_record(fit, *, search=None):
    # Keep the native period modes, coverage and failed trials.
    return dict(fit=fit, assessment=() if search is None else tuple(search["period_assessment"]),
                search=search)


def _motion_models(data, rv, period_bounds, options, max_orbits, check_scan_angle, c_funcs):
    def enough_rows(order, harmonics):
        if data is not None and len(data.t_ast_yr) <= 5 + 2*(order-1) + 2*len(harmonics):
            return False
        if rv is not None and len(rv["t_day"]) <= n_instruments + order-1:
            return False
        return True

    if rv is not None:
        n_instruments = len(np.unique(rv["instrument"]))
    reference = {k: rv[k] for k in ("time_scale", "reference_epoch_jd")} if data is None else None
    common = dict(rv=rv, c_funcs=c_funcs, time_reference=reference)
    scan = (3, 5) if check_scan_angle and data is not None else ()
    nonorbital = {"baseline": (1, ()), "acceleration": (2, ()), "jerk": (3, ())}
    # An outer body adds acceleration and, over a long arc, jerk to an inner orbit.
    orbital = {"one_orbit": (1, (), 1), "one_orbit_and_acceleration": (2, (), 1),
               "one_orbit_and_jerk": (3, (), 1)}
    if scan:
        nonorbital.update(scan_angle=(1, scan), acceleration_and_scan_angle=(2, scan))
        orbital["one_orbit_and_scan_angle"] = (1, scan, 1)
    if max_orbits == 2:
        orbital["two_orbits"] = (1, (), 2)
        orbital["two_orbits_and_acceleration"] = (2, (), 2)
    models = {}
    for name, (order, harmonics) in nonorbital.items():
        fit = None
        if enough_rows(order, harmonics):
            fit = fit_fixed(data, motion_order=order, scan_harmonics=harmonics,
                            rv_trend_order=order-1 if rv is not None else 0, **common)
        models[name] = _model_record(fit)
    if not _usable(models["baseline"]["fit"]):
        return models, tuple(nonorbital), tuple(orbital)
    # The plain model and the two-orbit search share the same source and
    # upstream one-orbit proposal. Keep the cache local to this comparison.
    upstream_proposals = {}
    for name, (order, harmonics, count) in orbital.items():
        search = None
        if enough_rows(order, harmonics):
            proposals = ()
            if options.motion_pair_starts and name == "two_orbits" and rv is None:
                alternatives = ("one_orbit_and_acceleration", "one_orbit_and_jerk", "one_orbit_and_scan_angle")
                proposals = tuple(
                    models[alternative]["fit"].orbits[0] for alternative in alternatives
                    if alternative in models and _usable(models[alternative]["fit"])
                )
            search = search_orbits(data, period_bounds, n_orbits=count, motion_order=order,
                                   scan_harmonics=harmonics, options=options,
                                   rv_trend_order=order-1 if rv is not None else 0,
                                   _upstream_proposals=upstream_proposals,
                                   _motion_proposals=proposals, **common)
        models[name] = _model_record(None if search is None else search["best"], search=search)
    return models, tuple(nonorbital), tuple(orbital)


def _choose_models(models, nonorbital, orbital, span, gap, max_orbits):
    baseline = models["baseline"]["fit"]
    if not _usable(baseline):
        return None, "insufficient_or_rank_deficient_data", "not_assessed", "not_assessed"
    score = {name: _score(model) for name, model in models.items()}
    best_trend = min(nonorbital, key=score.get)
    two_models = tuple(name for name in orbital if name.startswith("two_orbits"))
    one_models = tuple(name for name in orbital if name not in two_models)
    best_one_score = min(score[name] for name in one_models)
    first = [name for name in one_models if _localized(models[name], 1)
             and score[best_trend] - score[name] >= gap]
    second = "not_requested" if max_orbits == 1 else "not_supported"
    if two_models:
        best_two = min(two_models, key=score.get)
        gain = min(best_one_score, score[best_trend]) - score[best_two]
        if gain >= gap:
            if _localized(models[best_two], 2):
                return best_two, "motion_supported", "two_orbits_supported", "supported"
            second = "unresolved"
        elif not np.isfinite(score[best_two]):
            second = "search_unresolved"
    if first:
        best = min(first, key=score.get)
        p = _periods(models[best])[0]
        # A different treatment of the same data can retain a competing period.
        for name in one_models:
            model = models[name]
            if name == best or not _adequate(model["fit"]) or score[name] - score[best] > gap:
                continue
            alternative = model["fit"].orbits[0].period_days
            if _frequency_distance(p, alternative, span) > .50:
                return best, "motion_supported", "ambiguous_across_models", second
        return best, "motion_supported", "one_orbit_supported", second

    # Keep the best diagnostic model without reporting an unresolved period.
    best = min(score, key=score.get)
    quiet_names = ["baseline"]
    if "scan_angle" in score:
        quiet_names.append("scan_angle")
    quiet = min(quiet_names, key=score.get)
    trend_names = [name for name in nonorbital if name not in quiet_names]
    trend = min(trend_names, key=score.get)
    if _adequate(models[trend]["fit"]) and score[quiet] - score[trend] >= gap:
        return trend, "motion_supported", "trend_without_localized_orbit", second
    if (best in orbital and _adequate(models[best]["fit"])
            and score[best_trend] - score[best] >= gap):
        checks = {item["status"] for item in models[best]["assessment"]}
        if "ambiguous_period" in checks:
            return best, "motion_supported", "ambiguous_period", second
        if "partial_orbit" in checks:
            return best, "motion_supported", "partial_orbit", second
    if (quiet == "scan_angle" and _adequate(models[quiet]["fit"])
            and score["baseline"] - score[quiet] >= gap):
        return quiet, "scan_angle_alternative", "no_localized_orbit", second
    if (best in orbital and score[quiet] - score[best] >= gap
            or not _adequate(models[quiet]["fit"])):
        return best, "motion_unresolved", "orbit_unresolved", second
    orbit_status = "no_localized_orbit" if np.isfinite(best_one_score) else "orbit_search_unresolved"
    return quiet, "no_motion_supported", orbit_status, second


def _window_system(astrometry, windows, source_id, period_bounds, max_orbits, window_options, c_funcs):
    from gaiamock3plus import fit_orbits

    native = fit_orbits(astrometry, windows=windows, period_bounds=period_bounds,
                        window_options=window_options, c_funcs=c_funcs)
    details = native["details"]
    period = details.get("period_days")
    status = native["status"]
    coverage = None
    if period is not None:
        times = np.asarray(windows["t"])
        prediction = details.get("predictive_validation")
        if prediction is not None:
            training = np.asarray(prediction["training_transit_ids"], dtype=np.int64)
            times = times[np.isin(windows["transit_id"], training)]
        coverage = _phase_sampling(times*DAYS_PER_YEAR, Orbit(period, 0., 0.))
        if details["period_origin"] == "fixed_external":
            status = "externally_anchored_window_candidate"
        elif not _phase_is_sampled(coverage):
            status = "partial_window_orbit"
    return dict(route=native["route"], source_id=source_id, fit=native["fit"], models={},
                motion_status="conditional_window_candidate" if period is not None else "window_motion_unresolved",
                orbit_status=status, supported_periods_days=(), period_assessments=(),
                second_status="not_supported_by_window_scene" if max_orbits == 2 else "not_requested",
                selected_model=None, source_status="window_scene_conditional",
                reference_component=details.get("host"),
                diagnostics=dict(native=native, candidate_period_days=period, phase_coverage=coverage,
                                 reason="The window scene compares hosts, responses and orbit versus no orbit. "
                                        "It does not compare a second orbit or an accelerated scene."))


def fit_system(astrometry=None, *, windows=None, rv=None, source_id=None,
               period_bounds=(10., 10000.), max_orbits=1, check_scan_angle=True,
               blend_suspected=False, search_options=None, window_options=None, c_funcs=None):
    """Compare motion and orbit count with the native GaiaMock likelihoods.

    Give Gaia AL positions, clean identified barycentric RVs, or both. Times
    use the same declared barycentric reference. One shared range in days
    applies to each searched orbit. Set max_orbits=2 to test a second signal.
    For astrometry-only fits, search_options.motion_pair_starts can add
    two-orbit starts informed by the one-orbit curvature and scan-angle fits.
    The optional AL scan diagnostic adds third and fifth angular harmonics.
    See SearchOptions.backend for the compiled and Python search modes.

    When windows are supplied, the native one-orbit scene model uses those
    samples and no centroid likelihood. It retains a conditional candidate.
    For clean component velocities with windows, independent relative
    offsets, or known ephemerides, use the explicit fit_orbits routes.

    The returned fit and models are diagnostic. Only supported_periods_days
    lists periods that pass this finite comparison. Use assess_companion
    with source-associated mass and light evidence to test stellar models.
    """
    from gaiamock3plus import as_al_data

    if (not isinstance(max_orbits, (int, np.integer)) or isinstance(max_orbits, bool)
            or max_orbits not in (1, 2)):
        raise ValueError("max_orbits must be 1 or 2")
    bounds = np.asarray(period_bounds, float)
    if bounds.shape != (2,) or not np.isfinite(bounds).all() or not 0 < bounds[0] < bounds[1]:
        raise ValueError("give one increasing period range in days")
    bounds = tuple(bounds)
    target = _target_id(source_id, astrometry, windows)
    if windows is not None:
        if rv is not None or search_options is not None:
            raise ValueError("use fit_orbits for windows with RVs and window_options for a CCD search")
        return _window_system(astrometry, windows, target, bounds, max_orbits, window_options, c_funcs)
    if window_options is not None:
        raise ValueError("window_options require original CCD samples")
    data = as_al_data(astrometry)
    if data is None and rv is None:
        raise ValueError("supply along-scan positions, windows or clean RVs")
    if rv is not None:
        required = {"t_day", "instrument", "component", "time_scale", "reference_epoch_jd"}
        if not required <= rv.keys():
            raise ValueError("RV comparison needs epochs, instruments, a component and a barycentric clock")
        if rv.get("orbit_indices") is not None:
            raise ValueError("use fit_orbits for different AL and RV orbit assignments")
        target = _target_id(source_id, astrometry, rv)
    options = search_options
    if options is None or isinstance(options, Mapping):
        options = SearchOptions(**(options or {}))
    if not isinstance(options, SearchOptions):
        raise TypeError("search_options must be SearchOptions or a mapping")
    models, nonorbital, orbital = _motion_models(data, rv, bounds, options, max_orbits,
                                                 check_scan_angle, c_funcs)
    span_al = np.ptp(data.t_ast_yr)*DAYS_PER_YEAR if data is not None else 0.
    span_rv = np.ptp(rv["t_day"]) if rv is not None and len(rv["t_day"]) else 0.
    chosen, motion, status, second = _choose_models(
        models, nonorbital, orbital, max(span_al, span_rv), options.detection_delta_bic, max_orbits)
    review = None
    if (options.backend == "native" and chosen.startswith("two_orbits") and status == "orbit_unresolved"
            and not _adequate(models[chosen]["fit"])):
        trial = models[chosen]
        if trial["search"]["backend"]["native_refinements"] > 0:
            # An excess-residual fit may reflect a missed basin. Rerun just
            # this model with the original starts, refinement, and assessment.
            reference = {k: rv[k] for k in ("time_scale", "reference_epoch_jd")} if data is None else None
            order = 2 if chosen == "two_orbits_and_acceleration" else 1
            retry = search_orbits(data, bounds, n_orbits=2, rv=rv, c_funcs=c_funcs, motion_order=order,
                                  rv_trend_order=order-1 if rv is not None else 0,
                                  time_reference=reference, options=replace(options, backend="python"))
            review = dict(status="checked_again_with_reference_search", initial_chi2=trial["fit"].chi2,
                          initial_assessment=tuple((a["status"], a["period_days"]) for a in trial["assessment"]),
                          reference_chi2=None if retry["best"] is None else retry["best"].chi2)
            if _adequate(retry["best"]) and retry["best"].chi2 < trial["fit"].chi2:
                models[chosen] = _model_record(retry["best"], search=retry)
                chosen, motion, status, second = _choose_models(
                    models, nonorbital, orbital, max(span_al, span_rv),
                    options.detection_delta_bic, max_orbits)
                review["status"] = "used_reference_search"
    model = models.get(chosen)
    fit = None if model is None else model["fit"]
    supported = _periods(model) if status in ("one_orbit_supported", "two_orbits_supported") else ()
    route = "rv" if data is None else "along_scan_rv" if rv is not None else "along_scan"
    source_status = "blend_unchecked" if blend_suspected and data is not None else "association_requires_evidence"
    return dict(route=route, source_id=target, fit=fit, models=models, motion_status=motion,
                orbit_status=status, supported_periods_days=supported, second_status=second,
                period_assessments=() if model is None else model["assessment"],
                selected_model=chosen, source_status=source_status,
                reference_component=None if rv is None else str(rv["component"]),
                diagnostics=dict(period_bounds_days=bounds, astrometry_span_days=float(span_al),
                                 score_by_model={name: _score(model) if _usable(model["fit"]) else None
                                                 for name, model in models.items()},
                                 rv_span_days=float(span_rv), min_bic_gain=options.detection_delta_bic,
                                 native_review=review,
                                 scan_angle_check=bool(check_scan_angle and data is not None),
                                 score_basis="Exploratory BIC and native period checks on the same measurements."))

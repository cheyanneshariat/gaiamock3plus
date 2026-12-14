"""Centroid model comparison for a source with external inner timing."""

from collections.abc import Mapping
from dataclasses import replace

import numpy as np

from gaiamock3plus.gaiamock_orbits import (
    DAYS_PER_YEAR, EclipseEphemeris, SearchOptions, _frequency_distance,
    _phase_is_sampled, _phase_sampling, eclipse_mask, fit_fixed, search_orbits,
)
from gaiamock3plus.gaiamock_systems import _adequate, _model_record, _usable


def _comparison_models(data, inner, bounds, keep, options, scan_harmonics, c_funcs):
    motion = {"baseline": (1, ()), "acceleration": (2, ()), "jerk": (3, ())}
    if scan_harmonics:
        motion.update(scan_angle=(1, scan_harmonics),
                      acceleration_and_scan_angle=(2, scan_harmonics))
    models = {}
    upstream_proposals = {}
    for name, (order, scan) in motion.items():
        for anchors in ((), (inner,)):
            label = "inner_only" if name == "baseline" else f"inner_and_{name}"
            common = dict(motion_order=order, scan_harmonics=scan, mask=keep, c_funcs=c_funcs)
            enough_rows = keep.sum() > 5 + 2*(order-1) + 2*len(scan)
            fixed = fit_fixed(data, anchors, **common) if enough_rows else None
            models[label if anchors else name] = dict(_model_record(fixed), anchored=bool(anchors))
            if name in ("baseline", "scan_angle"):
                outer = "outer_and_inner" if anchors else "outer_only"
                if scan:
                    outer += "_and_scan_angle"
                search = None
                if _usable(fixed):
                    search = search_orbits(data, bounds, n_orbits=1 + len(anchors),
                                           anchors=anchors, options=options, **common,
                                           _upstream_proposals=upstream_proposals)
                fit = None if search is None else search["best"]
                models[outer] = dict(_model_record(fit, search=search), anchored=bool(anchors))
    return models


def fit_anchored_centroids(astrometry, inner, *, period_bounds=None, check_scan_angle=True,
                           search_options=None, mask=None, exposure_days=None, c_funcs=None,
                           blend_suspected=False):
    """Compare one free outer period against motions with and without the inner clock."""
    from gaiamock3plus import _al_exposure_days, as_al_data

    data = as_al_data(astrometry)
    options = search_options
    if options is None or isinstance(options, Mapping):
        options = SearchOptions(**(options or {}))
    if not isinstance(options, SearchOptions):
        raise TypeError("search_options must be SearchOptions or a mapping")
    bounds = np.asarray((inner.period_days, 10000.) if period_bounds is None else period_bounds, float)
    if (bounds.shape != (2,) or not np.isfinite(bounds).all()
            or not inner.period_days <= bounds[0] < bounds[1]):
        raise ValueError("give one increasing outer period range starting at or above the inner period")
    keep = np.ones(data.t_ast_yr.size, bool) if mask is None else np.asarray(mask)
    if keep.shape != data.t_ast_yr.shape or keep.dtype != bool:
        raise ValueError("mask must be a boolean vector matching the AL arrays")
    has_eclipses = isinstance(inner, EclipseEphemeris)
    if has_eclipses:
        exposure_days = _al_exposure_days(astrometry) if exposure_days is None else exposure_days
        keep = keep & eclipse_mask(data, inner, exposure_days=exposure_days)
    elif exposure_days is not None:
        raise ValueError("exposure_days needs an EclipseEphemeris")
    days = data.t_ast_yr[keep] * DAYS_PER_YEAR
    span = float(np.ptp(days)) if days.size else 0.
    scan_harmonics = (3, 5) if check_scan_angle else ()
    models = _comparison_models(data, inner, tuple(bounds), keep, options, scan_harmonics, c_funcs)
    # The native BIC uses only the positional chi-squared. Include the timing
    # penalty when comparing against models without an external timing term.
    scores = {}
    for name, model in models.items():
        fit = model["fit"]
        scores[name] = fit.bic + fit.timing_penalty if _usable(fit) else np.inf
    unresolved_models = tuple(name for name, score in scores.items() if not np.isfinite(score))
    quiet_models = ("baseline", "inner_only")
    if scan_harmonics:
        quiet_models += ("scan_angle", "inner_and_scan_angle")
    trend_models = tuple(name for name in models if "acceleration" in name or "jerk" in name)
    outer_models = tuple(name for name in models if name.startswith("outer"))
    quiet = min(quiet_models, key=scores.get)
    trend = min(trend_models, key=scores.get)
    outer = min(outer_models, key=scores.get)
    gap = options.detection_delta_bic
    outer_record = models[outer]
    assessment = outer_record["assessment"][-1:]
    gain = None if not np.isfinite(scores[outer]) else min(scores[quiet], scores[trend]) - scores[outer]
    has_trend = _adequate(models[trend]["fit"]) and scores[quiet] - scores[trend] >= gap
    chosen = trend if has_trend else quiet
    stage = "acceleration" if has_trend else "inconclusive"
    status = "trend_without_localized_orbit" if has_trend else "no_additional_localized_orbit"
    reasons = []
    if not _usable(models["baseline"]["fit"]) or span == 0.:
        chosen, stage, status = None, "inconclusive", "insufficient_or_rank_deficient_data"
    elif unresolved_models:
        stage, status = "inconclusive", "model_comparison_unresolved"
    elif gain >= gap:
        chosen = outer
        status = assessment[0]["status"]
        period = assessment[0]["reported_period_days"]
        if period is None and has_trend:
            chosen, status = trend, "trend_without_localized_orbit"
        elif period is not None:
            if _frequency_distance(period, inner.period_days, span) < .50:
                reasons.append("period_not_separated_from_inner_clock")
            for name in outer_models:
                rival = models[name]["fit"]
                if name != outer and scores[name] - scores[outer] <= gap and _adequate(rival):
                    if _frequency_distance(period, rival.orbits[-1].period_days, span) > .50:
                        reasons.append("competing_period_across_models")
                        break
    elif not _adequate(models[chosen]["fit"]):
        status = "fit_requires_review"

    model = models.get(chosen)
    fit = model["fit"] if model is not None and _usable(model["fit"]) else None
    fitted_inner = fit.orbits[0] if fit is not None and model["anchored"] else None
    inner_gain, inner_coverage = None, None
    if fitted_inner is not None:
        inner_gain = min(scores[name] for name, rival in models.items() if not rival["anchored"]) - scores[chosen]
        inner_coverage = _phase_sampling(days, fitted_inner)
        if any(parameter.startswith("orbit0:timing") for parameter in fit.boundary_parameters):
            reasons.append("inner_timing_at_bound")
        if has_eclipses:
            if fitted_inner.period_days <= inner.primary_width_days + inner.secondary_width_days:
                reasons.append("invalid_fitted_eclipse_widths")
            else:
                fitted_eclipse = replace(inner, period_days=fitted_inner.period_days,
                                         primary_epoch_days=fitted_inner.tp_days + fitted_inner.period_days/4)
                fitted_keep = eclipse_mask(data, fitted_eclipse, exposure_days=exposure_days, timing_sigma=0.)
                if np.any(keep & ~fitted_keep):
                    reasons.append("fitted_eclipse_overlaps_retained_visit")
    if blend_suspected:
        reasons.append("centroid_blend_unchecked")
    supported = ()
    if reasons:
        stage, status = "inconclusive", "orbit_requires_review"
    elif status == "candidate_localized":
        stage, status = "outer_orbit_candidate", "outer_orbit_supported"
        supported = (assessment[0]["reported_period_days"],)
    inner_supported = (fitted_inner is not None and np.isfinite(inner_gain) and inner_gain >= gap
                       and _adequate(fit) and _phase_is_sampled(inner_coverage)
                       and not reasons and not unresolved_models)
    timing = dict(supplied=inner, fitted=fitted_inner, period_origin="external",
                  al_photocentre_status="candidate" if inner_supported else "unresolved",
                  delta_score=inner_gain, phase_coverage=inner_coverage)
    return dict(route="along_scan", fit=fit, models=models, selected_model=chosen, inner_timing=timing,
                cascade_stage=stage, orbit_status=status, supported_periods_days=supported,
                period_assessments=assessment, second_status="conditional_on_inner_timing",
                source_status="blend_unchecked" if blend_suspected else "association_requires_evidence",
                reference_component=None,
                diagnostics=dict(period_bounds_days=tuple(bounds), retained_visit_mask=keep,
                                 retained_visits=int(keep.sum()), astrometry_span_days=span,
                                 scan_angle_check=bool(scan_harmonics), min_bic_gain=gap,
                                 outer_delta_score=gain, withholding_reasons=tuple(reasons),
                                 unresolved_models=unresolved_models,
                                 score_by_model={name: score if np.isfinite(score) else None
                                                 for name, score in scores.items()},
                                 score_basis="Exploratory AL BIC plus external timing penalty on identical visits."))

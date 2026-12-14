"""Route one catalog target and retain the separate sources of orbital evidence."""

from collections import Counter
from dataclasses import asdict
import hashlib
from time import perf_counter

import numpy as np

from gaiamock3plus import as_al_data, assess_companion, CompanionEvidence, fit_gaia_source, load_gaia_source
from gaiamock3plus.gaiamock_catalog_inputs import read_anchor, source_id, validate_counterpart
from gaiamock3plus.gaiamock_orbits import SearchOptions, _phase_is_sampled, fit_fixed
from gaiamock3plus.gaiamock_systems import _adequate, screen_astrometry


def _audit_member(sid, seed, fraction):
    digest = hashlib.sha256(f"{seed}/{sid}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64 < fraction


def _screen(source, spec, settings, fit_options, c_funcs):
    threshold = settings["screen_min_gain"]
    if threshold is None:
        return dict(status="disabled", selected=True, audit=False)
    al = source["astrometry"]
    if (al is None or not al["binned"] or spec.get("method", "auto") not in ("auto", "astrometry")
            or source["windows"] is not None
            or any(spec.get(key) for key in ("blend_suspected", "rv", "paired_rv", "priority",
                                             "inner_orbit", "companion_evidence"))):
        return dict(status="bypassed", selected=True, audit=False)
    options = SearchOptions(**(fit_options.get("search_options") or {}))
    if options.eccentricity_max > .99 or not hasattr(c_funcs, "run_astfit_periodogram_multistart_v2"):
        return dict(status="unavailable", selected=True, audit=False)
    screen = screen_astrometry(al, period_bounds=fit_options["period_bounds"],
                               eccentricity_max=options.eccentricity_max, c_funcs=c_funcs)
    baseline = screen["baseline"]
    if screen["status"] != "screening_candidate" or not _adequate(baseline):
        return dict(status=screen["status"], selected=True, audit=False)
    data = as_al_data(al)
    trends = [fit_fixed(data, motion_order=order, c_funcs=c_funcs) for order in (2, 3)]
    if any(not fit.valid for fit in trends):
        return dict(status="trend_comparison_unresolved", selected=True, audit=False)
    trend_gain = baseline.bic - min(fit.bic for fit in trends)
    selected = max(trend_gain, screen["delta_bic"]) >= threshold
    audit = not selected and _audit_member(spec["source_id"], settings["audit_seed"], settings["audit_fraction"])
    return dict(status="scored", selected=bool(selected), audit=audit, baseline_chi2=baseline.chi2,
                one_orbit_gain=screen["delta_bic"], trend_gain=trend_gain,
                proposal_days=screen["candidate"].orbits[0].period_days)


def _products(result):
    products = {}
    for name, record in result["products"].items():
        products[name] = {key: value for key, value in record.items() if key != "outcomes"}
        if record.get("solution_id") is not None:
            products[name]["solution_id"] = str(record["solution_id"])
        if "outcomes" in record:
            products[name]["outcome_counts"] = dict(Counter(row["reason"] for row in record["outcomes"]))
    return products


def _periods(result):
    assessed = []
    supported = () if result.get("source_status") == "blend_unchecked" else result["supported_periods_days"]
    for entry in result.get("period_assessments", ()):
        support = entry.get("support_by_observable")
        if support is None:
            support = {name: {"status": entry[f"{name}_support"]} for name in ("al", "rv")
                       if f"{name}_support" in entry}
        period = entry.get("reported_period_days")
        if result.get("route") == "paired_rv" and period is not None and not support:
            support = {"rv": {"status": "candidate"}}
        assessed.append(dict(period_days=entry.get("period_days"),
                             reported_period_days=period if period in supported else None,
                             status=entry.get("status"), reasons=entry.get("reasons", ()),
                             alternatives_days=entry.get("alternatives_days", ()),
                             coverage_by_observable=entry.get("phase_coverage_by_observable",
                                                              entry.get("coverage_by_observable")),
                             support_by_observable=support))
    supported_by_band = {name: [entry["reported_period_days"] for entry in assessed
                               if entry["reported_period_days"] is not None
                               and entry["support_by_observable"].get(name, {}).get("status") == "candidate"
                               and name in (entry["coverage_by_observable"] or {})
                               and _phase_is_sampled(entry["coverage_by_observable"][name])]
                         for name in ("al", "rv")}
    return assessed, supported_by_band


def _ccd_scene_mode(native, orbit_status):
    """Use the accepted orbit or a unique adequate static scene in every response."""
    from gaiamock3plus.sample_fit.scene_orbits import BLOCKING_FLAGS

    members = native["response_members"]
    prediction = native.get("predictive_validation")
    orbital_fit = native["fit"]
    if orbital_fit is not None:
        if orbit_status == "partial_window_orbit":
            return None, "partial_window_orbit"
        if prediction is not None and prediction["status"] != "passed":
            return None, "heldout_prediction_not_passed"
        # The native route reports the first response's fit when all modes agree.
        member = members[0]
        mode = member["retained_modes"][0]
        if mode["fit"] is orbital_fit:
            return (member["label"], mode), None
        return None, "accepted_scene_response_unavailable"
    if native["status"] != "orbit_not_preferred_by_diagnostic_score":
        return None, native["status"]
    if not members or any(len(member["retained_modes"]) != 1 for member in members):
        return None, "static_scene_ambiguous"
    modes = [member["retained_modes"][0] for member in members]
    best = modes[0]
    if any(mode["host"] is not None or mode["scene_label"] != best["scene_label"]
           or mode["source_ids"] != best["source_ids"] for mode in modes):
        return None, "static_scene_ambiguous"
    blocked = BLOCKING_FLAGS
    if native.get("simulation_provenance") is not None:
        blocked = blocked - {"shared_transit_covariance_unmodelled"}
    if any(not mode["fit"]["success"] or blocked.intersection(mode["fit"]["flags"]) for mode in modes):
        return None, "static_scene_requires_review"
    return (members[0]["label"], best), None


def _ccd_scene_parameters(fit):
    """Select the astrometric and contrast submatrix of the full fit covariance."""
    quantities = ("east_offset", "north_offset", "pm_east", "pm_north", "parallax", "delta_g")
    units = ("mas", "mas", "mas/yr", "mas/yr", "mas", "mag")
    names = ("ra", "dec", "pmra", "pmdec", "plx")
    from gaiamock3plus.sample_fit.multi_source import RELATIVE_NAMES

    observed_names = {name: idx for idx, name in enumerate(fit["names"])}
    reference, *neighbors = fit["source_ids"]
    components = [(reference, names)] + [(neighbor, tuple(f"{neighbor}.{key}" for key in RELATIVE_NAMES))
                                          for neighbor in neighbors]
    full_covariance = fit["covariance"]
    parameters, covariance_indices, selected, scales = [], [], [], []
    for component, component_names in components:
        for name, quantity, unit in zip(component_names, quantities, units):
            index = observed_names.get(name)
            parameter = dict(component=component, quantity=quantity, unit=unit,
                             relative_to=reference if component != reference else None,
                             status="withheld", value=None, sigma=None)
            if (index is not None and name not in fit["active_bounds"]
                    and np.isfinite(fit["p"][index]) and np.isfinite(fit["errors"][index])
                    and np.isfinite(full_covariance[index, index]) and full_covariance[index, index] > 0):
                scale = -2.5 if quantity == "delta_g" else 1.
                parameter.update(status="estimated", value=float(scale*fit["p"][index]),
                                 sigma=float(abs(scale)*np.sqrt(full_covariance[index, index])))
                covariance_indices.append(len(parameters))
                selected.append(index)
                scales.append(scale)
            parameters.append(parameter)
    covariance = full_covariance[np.ix_(selected, selected)]*np.outer(scales, scales)
    if not selected or not np.all(np.isfinite(covariance)) or not np.allclose(covariance, covariance.T):
        return None
    return parameters, dict(parameter_indices=covariance_indices, matrix=covariance)


def _ccd_deblending(result, native, windows, window_request):
    source_reason = result.get("window_routing_reason") or result.get("reason")
    if not native and source_reason is not None:
        return dict(status="withheld", reason=source_reason)
    if window_request != "scene":
        return dict(status="withheld", reason="deblending_unavailable_for_window_model")
    if not native:
        return dict(status="withheld", reason="window_scene_result_unavailable")
    selection, reason = _ccd_scene_mode(native, result.get("orbit_status"))
    if selection is None:
        return dict(status="withheld", reason=reason)
    response_label, mode = selection
    frame_time = native.get("window_time_reference")
    if (not frame_time or windows is None
            or not all(key in windows and np.isfinite(windows[key]) for key in ("ra0", "dec0"))):
        return dict(status="withheld", reason="window_reference_frame_unavailable")
    fit = mode["fit"]
    estimates = _ccd_scene_parameters(fit)
    if estimates is None:
        return dict(status="withheld", reason="scene_covariance_unavailable")
    parameters, covariance = estimates
    scene = next(scene for scene in native["proposals"] if scene["label"] == mode["scene_label"])
    measurement = scene["measurement"]
    has_prediction = "predictive_validation" in native
    return dict(
        status="conditional_scene_fit" if len(covariance["parameter_indices"]) == len(parameters)
        else "partially_withheld",
        scene_model="static" if mode["host"] is None else "one_photocentre_orbit",
        reference_source=fit["source_ids"][0], scene_label=mode["scene_label"],
        response_label=response_label,
        independent_measurement_id=None if measurement is None else measurement["measurement_id"],
        sample_scope="training_transits" if has_prediction else "all_usable_transits",
        frame=dict(tangent_point_ra_deg=windows["ra0"], tangent_point_dec_deg=windows["dec0"],
                   time_reference=frame_time, axes="east (RA*), north (Dec)",
                   proper_motion_year_days=365.25,
                   position_definition="linear baseline offset at the reference epoch"),
        contrast_definition="delta_g = -2.5 log10(component flux / reference flux) for the fixed CCD response",
        uncertainty_basis="local marginal Gaussian covariance conditional on scene, orbit model, fixed colors and response",
        parameters=parameters, covariance=covariance,
    )


def _summarize(result, *, windows=None, window_request=None):
    summary = {key: result[key] for key in ("route", "cascade_stage", "reason", "orbit_status",
                "selected_model", "source_status", "second_status", "reference_component", "used_products",
                "window_routing_reason", "window_evidence", "supported_periods_days") if key in result}
    summary["products"] = _products(result)
    if summary.get("source_status") == "blend_unchecked":
        summary["supported_periods_days"] = ()
    summary["period_assessments"], summary["supported_periods_by_observable"] = _periods(result)
    timing = result.get("inner_timing")
    if timing is not None:
        summary["inner_timing"] = {key: asdict(value) if key in ("supplied", "fitted") and value is not None else value
                                   for key, value in timing.items()}
    fit = result["fit"]
    if fit is not None and hasattr(fit, "orbits"):
        summary["orbit_estimates"] = [asdict(orbit) | fit.orbit_parameters[i] for i, orbit in enumerate(fit.orbits)]
        summary["fit_statistics"] = dict(chi2=fit.chi2, n_parameters=fit.n_parameters, bic=fit.bic)
    diagnostics = result.get("diagnostics", {})
    summary["scores"] = diagnostics.get("score_by_model")
    for name in ("withholding_reasons", "unresolved_models", "native_review", "astrometry_span_days", "rv_span_days"):
        if name in diagnostics:
            summary[name] = diagnostics[name]
    native = diagnostics.get("native", {}).get("details", {})
    if native:
        summary["ccd_candidate"] = dict(period_days=diagnostics.get("candidate_period_days"),
                                        period_origin=native.get("period_origin"), host=native.get("host"),
                                        status=native.get("status"))
        if "predictive_validation" in native:
            validation = native["predictive_validation"]
            scores = [{key: value for key, value in score.items() if key != "comparisons"}
                      for score in validation["responses"]]
            summary["ccd_prediction"] = dict(validation, responses=scores)
    if window_request is not None:
        summary["ccd_deblending"] = _ccd_deblending(result, native, windows, window_request)
    return summary


def fit_catalog_target(spec, files, settings, c_funcs):
    """Fit an exact source manifest record without promoting a physical association."""
    started = perf_counter()
    sid = spec["source_id"]
    if "identity_review" in spec:
        validate_counterpart(files.read_json(spec["identity_review"]), sid, spec.get("dr3_source_id"))

    method = spec.get("method", "auto")
    blend = spec.get("blend_suspected", False)
    anchor = read_anchor(spec.get("inner_orbit"))
    window_model = spec.get("window_model", "scene")
    uses_image = method == "windows" or window_model != "scene" or method == "auto" and blend
    fit_method = "windows" if method == "auto" and uses_image else method
    inputs = {"astrometry_options": spec.get("astrometry_options")}
    origins, withheld = {}, {}
    archive_products = {}
    for product, receipt in spec.get("archive_products", {}).items():
        use_rows = ((product == "epoch_astrometry" and fit_method != "rv")
                    or (product == "epoch_image" and uses_image))
        rows, record = files.archive_product(receipt, sid, product, spec["evidence"], load_rows=use_rows)
        archive_products[product] = record
        if rows is not None:
            inputs[product], origins[product] = rows, record["origin"]
        elif product in ("epoch_astrometry", "epoch_image"):
            status = record["status"]
            withheld[product] = dict(status={"ready": "deferred", "invalid": "unusable"}.get(status, status),
                                     origin=record.get("origin", receipt),
                                     reason=record.get("reason", "route_uses_other_observations"))
    for product in ("epoch_astrometry", "epoch_image"):
        filename = spec.get(product)
        if filename is None:
            continue
        if (product == "epoch_image" and not uses_image
                or product == "epoch_astrometry" and fit_method == "rv"):
            withheld[product] = dict(status="deferred", origin=filename, reason="route_uses_other_observations")
            continue
        try:
            inputs[product], origins[product] = files.rows(filename, sid)
        except FileNotFoundError:
            withheld[product] = dict(status="missing", origin=filename, reason="local_product_file_missing")
    if "epoch_image" in inputs and len(inputs["epoch_image"]) and "epoch_astrometry" in inputs:
        try:
            inputs["image_options"] = files.image_options(spec.get("image_options"), sid)
        except FileNotFoundError:
            withheld["epoch_image"] = dict(status="blocked", origin=origins["epoch_image"], reason="variance_file_missing")
            inputs.pop("epoch_image")
    for name in ("rv", "paired_rv"):
        if spec.get(name) is None:
            continue
        try:
            series = files.read_json(spec[name])
        except FileNotFoundError:
            withheld[name] = dict(status="missing", reason="local_velocity_file_missing")
            continue
        if source_id(series.get("source_id")) != sid:
            raise ValueError(f"{name} belongs to another Gaia source")
        imaging = fit_method in ("auto", "windows") and bool(len(inputs.get("epoch_astrometry", ())))
        if (series.get("source") == "gaia_rvs" and imaging
                and not str(spec.get("independent_rv_registration") or "").strip()):
            withheld[name] = dict(status="blocked", reason="shared_gaia_wavelength_registration_unverified")
        elif fit_method == "auto" and anchor is not None and name == "rv":
            withheld[name] = dict(status="deferred", reason="scalar_rv_unavailable_with_inner_anchor")
        else:
            inputs[name] = series
    source = load_gaia_source(sid, **inputs)
    for product, origin in origins.items():
        source["products"][product]["origin"] = origin
    source["products"].update(withheld)

    options = dict(spec.get("fit_options") or {})
    options.setdefault("period_bounds", settings["period_bounds"])
    max_orbits = spec.get("max_orbits", 2)
    if not uses_image:
        options["search_options"] = {"backend": settings["backend"]} | (options.get("search_options") or {})
    window_options = files.window_options(spec.get("window_options")) if uses_image and source["windows"] is not None else None
    if (window_options is not None and "simulation_provenance" in window_options
            and spec["evidence"] != "simulation"):
        raise ValueError("independent simulated CCD noise is only allowed on simulation rows")
    if window_options is not None and window_options.get("transit_noise") is not None:
        noise = window_options.pop("transit_noise")
        if "simulation_provenance" in window_options:
            raise ValueError("choose either simulated independent CCD errors or shared transit covariance")
        source["windows"]["transit_noise"] = files.transit_noise(noise, sid, source["windows"])
    load_s = perf_counter() - started
    screen = _screen(source, spec, settings, options, c_funcs)
    screen_s = perf_counter() - started - load_s
    fit_started = perf_counter()
    if not screen["selected"] and not screen["audit"]:
        result = dict(products=source["products"], route=None, fit=None, used_products=(),
                      cascade_stage="not_fitted", supported_periods_days=(), reason="deferred_by_screen")
    else:
        fit_anchor = anchor if fit_method in ("auto", "astrometry") else None
        result = fit_gaia_source(source, method=fit_method, blend_suspected=blend, max_orbits=max_orbits,
                                 window_model=window_model, inner_orbit=fit_anchor,
                                 window_options=window_options, c_funcs=c_funcs, **options)
    if anchor is not None and "inner_timing" not in result:
        result["inner_timing"] = dict(supplied=anchor, fitted=None, period_origin="external",
                                      al_photocentre_status="not_assessed")
    summary = _summarize(result, windows=source["windows"], window_request=window_model if uses_image else None)
    if archive_products:
        summary["archive_products"] = archive_products
    if spec.get("companion_evidence") is not None:
        companion = dict(spec["companion_evidence"])
        allowance = companion.pop("dwarf_dimming_mag", None)
        evidence = CompanionEvidence(**companion)
        if result.get("source_status") is None:
            summary["companion"] = dict(status="withheld", reasons=("orbit_evidence_unavailable",))
        else:
            check = assess_companion(result, evidence, dwarf_dimming_mag=allowance)
            summary["companion"] = {key: value for key, value in check.items() if key != "evidence"}
    return dict(summary, screen=screen, load_s=load_s, screen_s=screen_s, fit_s=perf_counter()-fit_started,
                independent_rv_registration=spec.get("independent_rv_registration"))

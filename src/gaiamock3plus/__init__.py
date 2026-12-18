"""Fit Gaia orbits using native along-scan positions or native CCD samples."""

from collections.abc import Mapping
from types import SimpleNamespace

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_resolved import ResolvedComponent, fit_resolved_pair, resolved_pull
from gaiamock3plus.gaiamock_short import fit_short_period
from gaiamock3plus.gaiamock_ccd_response import fit_ccd_response
from gaiamock3plus.gaiamock_companions import (CompanionEvidence, assess_companion, outer_mass_light_solutions,
                                primary_rv_companion_mass)
from gaiamock3plus.gaiamock_source import fit_gaia_source, load_gaia_source
from gaiamock3plus.gaiamock_systems import fit_system, screen_astrometry
from gaiamock3plus.gaiamock_observations import _source_identifier, _window_time_reference, read_epoch_astrometry
from gaiamock3plus.gaiamock_orbits import (ALData, EclipseEphemeris, Orbit, _fit_quality, eclipse_mask, estimate_al_jitter,
                             fit_fixed, fit_known_eclipse, with_al_jitter)
from gaiamock3plus.sample_fit.joint_rv import sb2_barycenter
from gaiamock3plus.sample_fit.paired_al import predict_al as _predict_paired_al
from gaiamock3plus.sample_fit.paired_orbits import predict_paired_common_rv, search_paired_rv


def as_al_data(astrometry):
    """Accept ALData or a native measured-position table converted to arrays."""
    if astrometry is None or isinstance(astrometry, ALData):
        return astrometry
    metadata = astrometry.get("metadata", {})
    if metadata.get("coordinate_kind") not in (None, "measured_local_plane_al_mas"):
        raise ValueError("AL fits need measured local-plane positions in mas")
    reference = astrometry.get("time_reference")
    if reference is None and "reference_epoch_jd_tcb" in metadata:
        reference = dict(time_scale="TCB", reference_epoch_jd=metadata["reference_epoch_jd_tcb"])
    keys = ("t_ast_yr", "psi", "plx_factor", "ast_obs", "ast_err")
    return ALData(*(astrometry[name] for name in keys), time_reference=reference)


def predict_paired_al(fit, astrometry, *, c_funcs=None):
    """Predict out-of-eclipse AL positions from a joint paired-velocity fit."""
    if "astrometry" not in fit or astrometry is None:
        raise ValueError("AL prediction requires a fitted AL model and prediction dates")
    return _predict_paired_al(fit, as_al_data(astrometry), c_funcs)


def _out_of_eclipse(windows, ephemeris):
    from gaiamock3plus.sample_fit.window_holdout import select_windows

    epoch = SimpleNamespace(t_ast_yr=np.asarray(windows["t"]),
                            time_reference=_window_time_reference(windows))
    keep = eclipse_mask(epoch, ephemeris, exposure_days=np.asarray(windows.get("exposure_s", 4.42))/86400)
    if not np.any(keep):
        raise ValueError("eclipse and timing margins exclude all image epochs")
    return select_windows(windows, keep), keep


def _al_exposure_days(astrometry):
    if not isinstance(astrometry, Mapping) or "ccd_data" not in astrometry:
        return 0.
    if not astrometry.get("binned", False):
        return 4.42/86400
    ccd = astrometry["ccd_data"]
    return np.asarray([
        4.42/86400 + 2*365.25*max(abs(ccd["t_ast_yr"][ccd["transit_id"] == tid]-time))
        for tid, time in zip(astrometry["transit_id"], astrometry["t_ast_yr"])
    ])


def propose_window_neighbors(windows, primary_id, primary_color, *, margins=(15., 15.),
                             c_funcs=None, **proposal_options):
    """Propose Gaia 2D scene starts using the target's own windows and scanlib."""
    from gaiamock3plus.sample_fit.multi_source import fit_scene
    from gaiamock3plus.sample_fit.scanlib_adapter import propose_scanlib_scenes

    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    scene = dict(source_ids=[primary_id], nu=[primary_color], mean=[], constraint_mode="proposal_only")
    reference = fit_scene(windows, c_funcs, scene, host=None)
    if not reference.get("success", False):
        raise RuntimeError("the single-star CCD reference failed to converge")
    return propose_scanlib_scenes(windows, primary_id, primary_color,
                                 primary_al_mas=reference["positions"][0], margins=margins, **proposal_options)


def fit_orbits(astrometry=None, *, windows=None, rv=None, relative_astrometry=None, method="auto", n_orbits=1,
               period_bounds=(10., 10000.), eclipse=None, anchors=(),
               window_model="scene", window_options=None, search_options=None,
               motion_order=1, al_orbit_indices=None, exposure_days=None,
               relative_options=None, c_funcs=None, paired_rv=None, paired_mass_fraction=None,
               paired_profile_periods=None, rv_trend_order=None, al_jitter_mas=None,
               eclipse_times=None, etv_options=None):
    """Fit up to two signals. Times follow the GaiaMock convention.

    Pass ALData or the arrays returned by read_epoch_astrometry as astrometry.
    Pass a homogeneous native image dictionary as windows. The automatic scene
    route uses the CCD samples when supplied. Positions derived from those
    samples can initialize the fit. The input AL centroids add no likelihood.

    window_options supplies scene_proposals and further scene fitting inputs.
    With no proposals, the scene search can begin with a single isolated source.
    For an exact seeded outer orbit use window_model='bound' and give the
    measured masses and inner and outer starts to fit_keplerian_windows.
    For a clean RV of a known host with one independently measured neighbor
    use window_model='joint_rv' and pass neighbor_prior and joint options.

    For a known circular eclipsing binary give an EclipseEphemeris. With two
    AL orbits the additional orbit is searched. For other known timing supply
    Orbit anchors. RVs need an identified clean component and common clock.
    A RelativeAstrometry input uses independent relative offsets and their
    covariance to constrain one orbit. Supply other_period_bounds in
    relative_options when also fitting a second orbit in the AL data.
    With RVs, rv_trend_order=None gives the systemic velocity a trend of
    order motion_order - 1, since a further body accelerates both. Give 0,
    1 to 4 to override (Taylor terms d^n v/dt^n). RV scan-angle terms (DR4
    ScanAngleK1/K12) are requested in the RV input: rv["scan_harmonics"] = (1,)
    or (1, 2) with the scan angle of every RV in rv["psi"]. al_jitter_mas adds a per-transit AL jitter in
    quadrature: a number in mas, or 'fit' to set the AL chi-square to its
    degrees of freedom at the first best fit and repeat the search.
    For an eclipsing binary that orbits a third body, give eclipse_times
    (gaiamock_etv.EclipseTimes) to fit the outer orbit jointly to AL, the
    eclipse light-travel delays and optional systemic RVs; see
    gaiamock_etv.fit_eclipse_timing_orbit for the options.
    With AL data alone, n_orbits='auto' compares motion, acceleration, jerk,
    one Keplerian alone or with acceleration or jerk, and two Keplerians
    alone or with acceleration, on the same observations.
    With paired_rv, search one common-motion period in simultaneous clean
    double-lined velocities, optionally with independent AL positions.
    Use n_orbits=2 and one specified inner sky orbit or eclipse ephemeris
    to keep an inner photocenter motion in all AL models. The mean inner
    ephemeris stays fixed. The fit estimates the mass fraction
    unless an independently known exact paired_mass_fraction is supplied.
    For original 12- or 18-sample CCD windows and the two clean velocities of
    their unresolved inner binary, set window_model='paired_rv' and n_orbits=2.
    This jointly fits a seeded bound tertiary. period_bounds applies to the
    outer period. Give the inner and outer starts and external mass constraints
    in window_options. The inner RV mass fraction is distinct from the
    tertiary mass fraction. Set period_start="paired_rv" in window_options to
    initialize the outer period and phase from a search in the original pairs.
    See sample_fit.paired_window.fit_paired_windows.
    Paired fits can refit the nuisance terms at fixed paired_profile_periods
    in days. The resulting grid describes conditional period sensitivity.
    Uncertainties and detection statuses are conditional on each fit's model
    and finite search. Inspect details for nulls, alternatives and failures.
    """
    if rv_trend_order not in (None, 0, 1, 2, 3, 4):
        raise ValueError("rv_trend_order must be None or 0 to 4")
    explicit_trend = bool(rv_trend_order)
    if not (al_jitter_mas is None or (isinstance(al_jitter_mas, str) and al_jitter_mas == "fit")
            or (isinstance(al_jitter_mas, (int, float, np.integer, np.floating))
                and np.isfinite(al_jitter_mas) and al_jitter_mas >= 0)):
        raise ValueError("al_jitter_mas must be None, 'fit' or a nonnegative number of mas")
    if method not in ("auto", "astrometry", "windows"):
        raise ValueError("method must be auto, astrometry or windows")
    if eclipse_times is not None:
        return _fit_eclipse_timing(astrometry, eclipse_times, rv, n_orbits, period_bounds, motion_order,
                                   al_jitter_mas, c_funcs, etv_options,
                                   unsupported=(windows, relative_astrometry, paired_rv, eclipse, tuple(anchors),
                                                al_orbit_indices, search_options, exposure_days, rv_trend_order,
                                                window_options, relative_options, paired_mass_fraction,
                                                paired_profile_periods))
    if etv_options is not None:
        raise ValueError("etv_options require eclipse_times")
    if n_orbits not in (1, 2, "auto"):
        raise ValueError("n_orbits must be one, two or auto")
    if eclipse is not None and not isinstance(eclipse, EclipseEphemeris):
        raise TypeError("eclipse must be an EclipseEphemeris")
    if method == "windows" and windows is None:
        raise ValueError("method='windows' needs the original CCD samples")
    if relative_astrometry is None and relative_options is not None:
        raise ValueError("relative_options need measured relative astrometry")
    if windows is not None and paired_rv is not None:
        if window_model != "paired_rv" or n_orbits != 2:
            raise ValueError("paired_rv with CCD windows requires window_model='paired_rv' and n_orbits=2")
        if windows.get("transit_noise") is not None:
            raise ValueError("the paired CCD fit does not support shared transit covariance")
        options = dict(window_options or {})
        period_start = options.pop("period_start", "supplied")
        if period_start not in ("supplied", "paired_rv"):
            raise ValueError("choose period_start='supplied' or 'paired_rv'")
        if (astrometry is not None or method == "astrometry" or rv is not None
                or relative_astrometry is not None or eclipse is not None or tuple(anchors)
                or motion_order != 1 or explicit_trend or al_orbit_indices is not None or exposure_days is not None
                or (search_options is not None and period_start != "paired_rv") or paired_profile_periods is not None):
            raise ValueError("the bound CCD and paired RV fit accepts only the original windows and velocity pairs")
        if period_start == "paired_rv":
            from gaiamock3plus.sample_fit.paired_window_start import fit_from_velocity_search
            return fit_from_velocity_search(windows, paired_rv, period_bounds, options,
                                            paired_mass_fraction, c_funcs, search_options)
        from gaiamock3plus.sample_fit.paired_window import fit_paired_windows
        return fit_paired_windows(windows, paired_rv, period_bounds=period_bounds,
                                  paired_mass_fraction=paired_mass_fraction, c_funcs=c_funcs,
                                  **options)
    if paired_rv is not None:
        if (windows is not None or rv is not None or relative_astrometry is not None
                or window_model != "scene" or window_options or motion_order != 1 or explicit_trend
                or al_orbit_indices is not None):
            raise ValueError("paired_rv fits velocity pairs alone or with independent AL positions")
        if isinstance(astrometry, Mapping):
            al_id, pair_id = astrometry.get("source_id"), paired_rv.get("source_id")
            if (al_id is not None and pair_id is not None
                    and _source_identifier(al_id) != _source_identifier(pair_id)):
                raise ValueError("astrometry and paired RVs refer to different source IDs")
        data = as_al_data(astrometry)
        anchors = tuple(anchors)
        if data is None and (eclipse is not None or anchors or n_orbits != 1 or method != "auto"
                             or exposure_days is not None):
            raise ValueError("paired_rv fits one common-motion orbit in velocity pairs alone")
        if len(anchors) > 1 or (eclipse is not None and anchors):
            raise ValueError("paired_rv accepts at most one specified inner AL orbit")
        inner = eclipse if eclipse is not None else anchors[0] if anchors else None
        if n_orbits != (2 if inner is not None else 1):
            raise ValueError("use n_orbits=2 with one specified inner AL orbit, or one without it")
        if exposure_days is None:
            exposure_days = _al_exposure_days(astrometry) if isinstance(inner, EclipseEphemeris) else 0.
        result = search_paired_rv(paired_rv, period_bounds, mass_fraction=paired_mass_fraction,
                                  options=search_options, c_funcs=c_funcs, astrometry=data,
                                  inner_al=inner, exposure_days=exposure_days,
                                  profile_periods=paired_profile_periods)
        status = "provisional_orbits" if result["status"] == "candidate_localized" else result["status"]
        route = "paired_rv" if data is None else "along_scan_paired_rv"
        return dict(route=route, status=status, fit=result["best"], details=result)
    if paired_mass_fraction is not None:
        raise ValueError("paired_mass_fraction requires paired_rv")
    if paired_profile_periods is not None:
        raise ValueError("paired_profile_periods requires paired_rv")
    if isinstance(astrometry, Mapping) and windows is not None:
        astrometric_id, image_id = astrometry.get("source_id"), windows.get("source_id")
        if astrometric_id is not None and image_id is not None and astrometric_id != image_id:
            raise ValueError("astrometry and images refer to different source IDs")
    if windows is not None and method != "astrometry":
        if al_jitter_mas is not None:
            raise ValueError("AL jitter applies to AL positions; configure CCD fits with window_options")
        if relative_astrometry is not None:
            raise ValueError("use independent scene measurements or the bound window fit for relative constraints")
        if (motion_order != 1 or explicit_trend or al_orbit_indices is not None or search_options is not None
                or exposure_days is not None):
            raise ValueError("use window_options to configure a CCD fit")
        count = 1 if n_orbits == "auto" and window_model == "scene" else n_orbits
        return _fit_windows(windows, rv, count, period_bounds, eclipse, anchors,
                            window_model, dict(window_options or {}), c_funcs)
    if window_options or window_model != "scene":
        raise ValueError("window options require an image fit")
    data = as_al_data(astrometry)
    if al_jitter_mas is not None and data is None:
        raise ValueError("AL jitter needs AL positions")
    if al_jitter_mas is not None and al_jitter_mas != "fit":
        data = with_al_jitter(data, al_jitter_mas)
    elif al_jitter_mas == "fit" and (n_orbits == "auto" or relative_astrometry is not None
                                     or (eclipse is not None and not anchors and n_orbits == 1 and rv is None)):
        raise ValueError("a fitted AL jitter needs an explicit orbit count and the general AL search")
    if n_orbits == "auto":
        if data is None or rv is not None or relative_astrometry is not None or eclipse is not None or anchors:
            raise ValueError("choose the orbit count explicitly for externally constrained fits")
        if motion_order != 1 or explicit_trend or al_orbit_indices is not None or exposure_days is not None:
            raise ValueError("auto compares all supported AL motion orders")
        return _automatic_al_fit(data, period_bounds, search_options, c_funcs)
    if relative_astrometry is not None:
        if (data is None or rv is not None or eclipse is not None or anchors or motion_order != 1 or explicit_trend
                or al_orbit_indices is not None or search_options is not None or exposure_days is not None):
            raise ValueError("the relative orbit route fits independent sky offsets jointly with AL astrometry")
        from gaiamock3plus.gaiamock_relative import fit_relative_astrometry
        options = dict(relative_options or {})
        if n_orbits == 2:
            options.setdefault("other_period_bounds", period_bounds)
        result = fit_relative_astrometry(data, relative_astrometry, period_bounds, c_funcs=c_funcs, **options)
        assessment = result["period_assessment"]
        status = ("fit_requires_review" if assessment and assessment["residual_quality"]["excess_residuals"]
                  else result["status"])
        return dict(route="along_scan_relative", status=status, fit=result["best"], details=result)
    if data is None and rv is None:
        raise ValueError("supply AL astrometry, CCD windows or clean RVs")
    if exposure_days is None and eclipse is not None:
        exposure_days = _al_exposure_days(astrometry)
    if eclipse is not None and not anchors and n_orbits == 1 and rv is None:
        result = fit_known_eclipse(data, eclipse, motion_order=motion_order, exposure_days=exposure_days,
                                   c_funcs=c_funcs)
        return dict(route="along_scan", status=result["status"], fit=result["preferred"], details=result)
    from gaiamock3plus.gaiamock_orbits import search_orbits
    mask = None
    if eclipse is not None:
        anchors = (eclipse, *anchors)
        if data is not None:
            mask = eclipse_mask(data, eclipse, exposure_days=exposure_days)
    ref = None if data is not None else {key: rv[key] for key in ("time_scale", "reference_epoch_jd")}
    if rv_trend_order is None:
        # An outer body that accelerates the photocenter also changes the
        # systemic velocity: follow the AL motion order unless told otherwise.
        rv_trend_order = motion_order - 1 if rv is not None else 0
    search = dict(n_orbits=n_orbits, anchors=anchors, mask=mask, rv=rv, time_reference=ref,
                  options=search_options, c_funcs=c_funcs, motion_order=motion_order,
                  al_orbit_indices=al_orbit_indices, rv_trend_order=rv_trend_order)
    result = search_orbits(data, period_bounds, **search)
    if al_jitter_mas == "fit":
        jitter = estimate_al_jitter(data, result["best"]) if result["best"] is not None else None
        if jitter:
            # Refit with the inflated errors: the period search can change.
            result = search_orbits(with_al_jitter(data, jitter), period_bounds, **search)
        result["al_jitter"] = dict(jitter_mas=jitter, refit=bool(jitter),
                                   method="AL chi-square set to its degrees of freedom at the first best fit")
    route = "rv" if data is None else "along_scan_rv" if rv is not None else "along_scan"
    statuses = tuple(a["status"] for a in result["period_assessment"])
    if not statuses:
        status = result["status"]
    elif all(s in ("candidate_localized", "externally_anchored") for s in statuses):
        status = "provisional_orbits"
    else:
        status = statuses[0] if len(statuses) == 1 else "one_or_more_orbits_unresolved"
    return dict(route=route, status=status,
                fit=result["best"], details=result)


def _fit_eclipse_timing(astrometry, eclipse_times, rv, n_orbits, period_bounds, motion_order, al_jitter_mas,
                        c_funcs, etv_options, unsupported):
    """Route: one outer orbit shared by AL, eclipse light-travel delays and systemic RVs."""
    from gaiamock3plus.gaiamock_etv import fit_eclipse_timing_orbit
    from gaiamock3plus.gaiamock_orbits import residual_quality

    if any(item not in (None, (), {}) for item in unsupported):
        raise ValueError("the eclipse-timing route takes AL positions, eclipse times, systemic RVs, "
                         "period_bounds, motion_order, al_jitter_mas and etv_options")
    if n_orbits not in (1, "auto"):
        raise ValueError("the eclipse-timing route fits one outer orbit")
    if al_jitter_mas == "fit":
        raise ValueError("give a fixed AL jitter for the eclipse-timing route")
    data = as_al_data(astrometry)
    if al_jitter_mas is not None:
        data = with_al_jitter(data, al_jitter_mas)
    result = fit_eclipse_timing_orbit(data, eclipse_times, rv, period_bounds=period_bounds,
                                      motion_order=motion_order, c_funcs=c_funcs, **dict(etv_options or {}))
    best = result["best"]
    quality = residual_quality(best["chi2"], best["n_obs"], best["n_parameters"])
    competing = result["modes"][1]["delta_chi2"] if len(result["modes"]) > 1 else np.inf
    if quality["excess_residuals"]:
        status = "fit_requires_review"
    elif competing < 9.:
        status = "ambiguous_period"
    else:
        status = "provisional_orbits"
    result["residual_quality"] = quality
    route = "eclipse_timing" if data is None else "along_scan_eclipse_timing"
    return dict(route=route + ("_rv" if rv is not None else ""), status=status, fit=best, details=result)


def _automatic_al_fit(data, period_bounds, search_options, c_funcs):
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    astrometric = {name: fit_fixed(data, motion_order=order, c_funcs=c_funcs)
                   for name, order in (("five_parameters", 1), ("acceleration", 2), ("jerk", 3))}
    base = astrometric["five_parameters"]
    if not base.valid:
        return dict(route="along_scan", status="numerical_failure", fit=None,
                    details=dict(astrometric=astrometric))
    options = {"period_bounds": period_bounds, "search_options": search_options, "c_funcs": c_funcs}
    orbital = {
        "one_orbit": fit_orbits(data, n_orbits=1, **options),
        "one_orbit_and_acceleration": fit_orbits(data, n_orbits=1, motion_order=2, **options),
        "one_orbit_and_jerk": fit_orbits(data, n_orbits=1, motion_order=3, **options),
        "two_orbits": fit_orbits(data, n_orbits=2, **options),
        "two_orbits_and_acceleration": fit_orbits(data, n_orbits=2, motion_order=2, **options),
    }
    tests = list(astrometric.items()) + [(name, model["fit"]) for name, model in orbital.items()]
    viable = [(name, candidate) for name, candidate in tests if candidate is not None and candidate.valid
              and (name not in orbital or orbital[name]["status"] == "provisional_orbits")]
    chosen, fitted = min(viable, key=lambda item: item[1].bic)
    for name, candidate in viable:
        if candidate.n_parameters < fitted.n_parameters and candidate.bic - fitted.bic < 6.:
            chosen, fitted = name, candidate
    quality = _fit_quality(fitted)
    if quality["excess_residuals"]:
        status = "fit_requires_review"
    else:
        status = "provisional_orbits" if chosen in orbital else chosen
    return dict(route="along_scan", status=status, fit=fitted,
                details=dict(selected_model=chosen, astrometric=astrometric, orbital=orbital,
                             baseline=base, mask=fitted.mask, residual_quality=quality,
                             score_basis="exploratory score difference of six"))


def _fit_windows(windows, rv, n_orbits, period_bounds, eclipse, anchors, model, options, c_funcs):
    if model not in ("scene", "bound", "joint_rv"):
        raise ValueError("window_model must be scene, bound or joint_rv")
    if model != "scene" and windows.get("transit_noise") is not None:
        raise ValueError("shared transit covariance currently requires the CCD scene model")
    from gaiamock3plus.gaiamock_samples import _validate_windows
    _validate_windows(windows)
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    keep = None
    if eclipse is not None:
        windows, keep = _out_of_eclipse(windows, eclipse)
    if model == "scene":
        if rv is not None or n_orbits != 1:
            raise ValueError("use the bound or joint_rv image fit for an outer orbit or identified RV")
        return _fit_scene(windows, period_bounds, eclipse, anchors, options, c_funcs, keep)
    if anchors or eclipse is not None:
        raise ValueError("use the scene image fit for fixed inner timing")
    if windows.get("lsf_model") is None:
        raise ValueError("supply an instrument response for the original CCD samples")
    if model == "bound":
        if rv is not None:
            raise ValueError("the exact outer-window fit needs window and independent geometry inputs")
        from gaiamock3plus.sample_fit.keplerian_window import fit_keplerian_windows
        inner, outer = options.pop("inner_start"), options.pop("outer_start")
        fit = fit_keplerian_windows(windows, inner, c_funcs, outer, period_bounds=period_bounds, **options)
        return dict(route="window_bound", status="conditional_outer_fit" if fit["success"] else "numerical_failure",
                    fit=fit, details=dict(windows=windows))
    if rv is None or n_orbits != 1:
        raise ValueError("joint_rv needs an identified RV component and one shared window orbit")
    return _fit_sample_rv(windows, rv, period_bounds, options, c_funcs)


def _fit_scene(windows, period_bounds, eclipse, anchors, options, c_funcs, keep):
    from gaiamock3plus.sample_fit.scene_orbits import fit_window_scene_orbits

    settings = {"period_bounds": period_bounds} | dict(options.pop("search_options", {}))
    fixed = list(anchors)
    if eclipse is not None:
        fixed.insert(0, eclipse.native_orbit())
    if fixed:
        if len(fixed) != 1 or not isinstance(fixed[0], Orbit):
            raise ValueError("scene fitting accepts one known Orbit time basis")
        elements = fixed[0]
        low, high = settings["period_bounds"]
        settings["period_bounds"] = (min(low, .99*elements.period_days), max(high, 1.01*elements.period_days))
        settings["fixed_orbit"] = (elements.period_days, 2*np.pi*elements.tp_days/elements.period_days,
                                   elements.eccentricity)
    proposals = options.pop("scene_proposals", None)
    if proposals is None:
        if windows.get("nu") is None:
            raise ValueError("enter the source color or pass scene proposals with component colors")
        proposals = [dict(label="one source", source_ids=["target"], nu=[windows["nu"][0]], mean=[])]
    details = fit_window_scene_orbits(windows, c_funcs, proposals, search_options=settings, **options)
    details.update(eclipse_mask=keep, window_time_reference=_window_time_reference(windows))
    if eclipse is not None:
        details["eclipse_timing_model"] = "timing covariance in mask, fitted orbit at mean timing with free projected geometry"
    return dict(route="window_scene", status=details["status"], fit=details["fit"], details=details)


def _fit_sample_rv(windows, rv, period_bounds, options, c_funcs):
    from gaiamock3plus import gaiamock_samples as gs
    from gaiamock3plus.sample_fit.joint_rv import fit_joint

    prior = options.pop("neighbor_prior", None)
    if prior is None:
        raise ValueError("identify the RV host and give an independent neighbor measurement")
    if options.pop("rv_host", None) != rv.get("component"):
        raise ValueError("rv_host must identify the same source as rv['component']")
    best, window_search = gs.search_samples(
        windows, c_funcs, prior=prior, period_range=period_bounds, **options.pop("sample_search", {}))
    if best is None:
        return dict(route="window_rv", status="window_search_failed", fit=None, details=window_search)
    starts = [fit for _, fit in window_search["candidates"] if fit.get("success") and fit is not best]
    fit, details = fit_joint(best, windows, rv, c_funcs, time_reference=_window_time_reference(windows),
                             period_bounds=period_bounds, starts=starts, **options)
    details.update(window_search=window_search, window_only=best)
    return dict(route="window_rv", status="conditional_joint_fit" if fit else "numerical_failure",
                fit=fit, details=details)

from gaiamock3plus.gaiamock_cascade import run_cascade
from gaiamock3plus.unresolved import screen_unresolved, template_score
from gaiamock3plus.two_orbit_posterior import sample_two_orbits
from gaiamock3plus.eclipsing_sb1 import fit_eclipsing_sb1
from gaiamock3plus.eclipse_plot import plot_eclipsing_sb1

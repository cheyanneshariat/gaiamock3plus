"""Conditional bound-triple fit to original CCD counts and paired velocities.

The two measured velocities belong to the inner binary. The windows see its
unresolved photocenter and a bound tertiary at the same parallax. The relative
outer orbit points from the inner barycenter to the tertiary. Positive
line-of-sight velocity means recession. The photocenter's affine sky reference
does not remove any part of the physical orbital velocity.

The Gaussian likelihood assumes independent CCD samples with the supplied
errors and independent RV epochs with the supplied original 2-by-2 covariance
blocks. One arbitrary velocity separation per epoch absorbs inner motion.
The RV likelihood only identifies an effective common offset per instrument.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.gaiamock_observations import REFERENCE_EPOCH_JD_TCB, _source_identifier, _window_time_reference
from gaiamock3plus.gaiamock_orbits import Orbit, _check_reference, _linear_fit, residual_quality
from gaiamock3plus.sample_fit import keplerian_window as kw
from gaiamock3plus.sample_fit.joint_rv import AU_KM, DAY_S
from gaiamock3plus.sample_fit.paired_orbits import _velocity_columns
from gaiamock3plus.sample_fit.paired_rv import PairedRVProfile


def _observation_reference(windows, paired_rv):
    keys = ("time_scale", "reference_epoch_jd")
    if any(k in windows for k in keys) and not all(k in windows for k in keys):
        raise ValueError("declare both the window time scale and reference epoch")
    reference = _window_time_reference(windows)
    nested = windows.get("time_reference")
    if nested is not None:
        if reference is not None:
            _check_reference(reference, nested)
        reference = nested
    if reference is None:
        raise ValueError("the CCD windows and paired RVs require a declared common time reference")
    if windows.get("native_epoch_image", False):
        _check_reference(dict(time_scale="TCB", reference_epoch_jd=REFERENCE_EPOCH_JD_TCB), reference)
    ids = [_source_identifier(d["source_id"]) for d in (windows, paired_rv) if d.get("source_id") is not None]
    if len(ids) == 2 and ids[0] != ids[1]:
        raise ValueError("CCD windows and paired RVs refer to different source IDs")
    return reference


def _response_colours(windows):
    model = windows.get("lsf_model")
    if model is None:
        raise ValueError("supply an instrument response for the original CCD samples")
    kind = model["kind"]
    grid = gs.GAIA_NU if kind == "gaia_edr3" else model.get("nu")
    chromatic = kind in ("gaia_edr3", "colour") or (grid is not None and len(grid) > 1)
    colour = windows.get("nu")
    if colour is None and not chromatic:
        return None
    if (colour is None or np.any(np.ma.getmaskarray(colour))
            or np.shape(colour) != (2,) or not np.all(np.isfinite(colour))):
        raise ValueError("supply two finite effective wavenumbers for the inner light and the tertiary")
    if grid is not None and len(grid) > 1 and (np.min(colour) < grid[0] or np.max(colour) > grid[-1]):
        raise ValueError("source colour is outside the supported line-spread function grid")
    return tuple(float(v) for v in colour)


def _outer_velocity(p, t_day, c_funcs):
    outer = dict(zip(kw.OUTER_KEYS, p[kw.OFFSET:]))
    period, ecc = outer["period"], outer["ecc"]
    orbit = Orbit(period, ecc, outer["phi_p"] * period / (2*np.pi))
    # The tertiary-minus-binary displacement has the opposite sign to the
    # binary's barycentric displacement. The radius is the relative axis in AU.
    axis_au = outer["a_rel_mas"] / p[2]
    k = (2*np.pi * outer["mass_fraction"] * axis_au * AU_KM * np.sin(outer["inc"])
         / (period * DAY_S * np.sqrt(1 - ecc**2)))
    coefficients = -k * np.array([np.cos(outer["w"]), np.sin(outer["w"])])
    return _velocity_columns(t_day, orbit, c_funcs) @ coefficients, orbit, coefficients


def _rv_residual(pairs, beta, orbital_kms):
    observed, error = pairs.project(beta)
    offsets, residual, _, _ = _linear_fit(pairs.offset_design, observed - orbital_kms, error)
    return residual, offsets


def _rv_details(pairs, p, beta, c_funcs):
    signal, orbit, coefficients = _outer_velocity(p, pairs.time_days, c_funcs)
    residual, offsets = _rv_residual(pairs, beta, signal)
    common = signal + pairs.offset_design @ offsets
    observed, error = pairs.project(beta)
    # Closest velocity pair in its original covariance metric under w.v=common.
    weights = np.array([1.-beta, beta])
    cw = (pairs.cholesky @ (weights @ pairs.cholesky)[..., None])[..., 0]
    predicted = pairs.velocities - cw * ((observed-common) / error**2)[:, None]
    return dict(orbit=orbit, rv_orbit_coefficients_kms=coefficients,
                semiamplitude_kms=float(np.linalg.norm(coefficients)),
                argument_periastron_radians=float((p[kw.NAMES.index("outer_w")]+np.pi) % (2*np.pi)),
                effective_offsets_kms=dict(zip(pairs.labels, offsets)),
                predicted_common_kms=common, predicted_component_rvs_kms=predicted,
                profiled_velocity_separation_kms=predicted[:, 1]-predicted[:, 0],
                barycenter_kms=observed, barycenter_conditional_sigma_kms=error,
                chi2_rv=float(residual @ residual), components=pairs.components,
                mass_fraction=float(beta), time_reference=pairs.time_reference)


def _branch_fit(p0, active, bounds, options, d, pairs, fixed_beta, c_funcs, max_nfev):
    image_count = np.size(d["counts"])
    free_beta = fixed_beta is None
    scale, lo, hi = kw.SCALE[active], bounds[0][active], bounds[1][active]
    start = p0[active]
    if free_beta:
        signal = _outer_velocity(p0, pairs.time_days, c_funcs)[0]
        grid = np.linspace(0., 1., 17)
        scores = [np.sum(_rv_residual(pairs, b, signal)[0]**2) for b in grid]
        beta_start = .5 if np.ptp(scores) <= 1e-10 * max(1., min(scores)) else grid[np.argmin(scores)]
        start, scale = np.r_[start, beta_start], np.r_[scale, .1]
        lo, hi = np.r_[lo, 0.], np.r_[hi, 1.]

    def unpack(q):
        p = p0.copy()
        p[active] = q[:len(active)]
        return p, float(q[-1]) if free_beta else fixed_beta

    def residual(q):
        p, beta = unpack(q)
        image_and_prior = kw.sample_residual(p, d, c_funcs, **options)
        signal = _outer_velocity(p, pairs.time_days, c_funcs)[0]
        rv = _rv_residual(pairs, beta, signal)[0]
        return np.r_[image_and_prior[:image_count], rv, image_and_prior[image_count:]]

    r = residual(start)
    if not np.all(np.isfinite(r)):
        raise ValueError("nonfinite joint objective at the supplied start")
    if len(start):
        try:
            sol = least_squares(residual, start, bounds=(lo, hi), x_scale=scale,
                                diff_step=1e-6, max_nfev=max_nfev)
        except ValueError as error:
            # All inputs and the start residual have been validated. An invalid
            # subsequent trial or finite difference leaves this branch unfinished.
            raise FloatingPointError(f"joint optimizer could not evaluate a numerical trial: {error}") from error
        p, beta = unpack(sol.x)
        r, jac, mask = sol.fun, sol.jac, sol.active_mask
        status = dict(success=bool(sol.success and np.all(np.isfinite(r))),
                      optimizer_status=int(sol.status), nfev=int(sol.nfev), message=str(sol.message))
    else:
        p, beta = unpack(start)
        jac, mask = np.empty((len(r), 0)), np.empty(0, int)
        status = dict(success=True, optimizer_status=None, nfev=1,
                      message="evaluated specified geometry and mass fraction")
    n_data = image_count + len(pairs.time_days)
    status.update(p=p, mass_fraction=beta, chi2_window=float(r[:image_count] @ r[:image_count]),
                  chi2_rv=float(r[image_count:n_data] @ r[image_count:n_data]),
                  chi2_prior=float(r[n_data:] @ r[n_data:]), objective=float(r @ r))
    return status, jac, mask


def _local_uncertainty(p, active, jac, mask, free_beta, n_data):
    names = [kw.NAMES[i] for i in active] + (["paired_mass_fraction"] if free_beta else [])
    covariance, diagnostic = gs._scaled_covariance(jac)
    _, data_diagnostic = gs._scaled_covariance(jac[:n_data])
    valid = diagnostic["identifiable"].copy() & (mask == 0)
    covariance[~valid, :] = np.nan
    covariance[:, ~valid] = np.nan
    flags = []
    if diagnostic["rank"] < len(names):
        flags.append("rank_deficient_with_priors")
    if names and diagnostic["condition"] > 1e8:
        flags.append("ill_conditioned_with_priors")
    if data_diagnostic["rank"] < len(names):
        flags.append("parameters_require_external_information")
    if np.any(mask):
        flags.append("active_parameter_bound")
    a0, gradient, differentiable = kw._a0_gradient(p)
    idx = np.flatnonzero(gradient[active] != 0.)
    sigma_a0 = np.nan
    if differentiable and len(idx):
        g = gradient[active][idx]
        sigma_a0 = np.sqrt(np.maximum(g @ covariance[np.ix_(idx, idx)] @ g, 0.))
    return dict(free_parameters=names, conditional_parameter_covariance=covariance,
                covariance_diagnostics=diagnostic, data_covariance_diagnostics=data_diagnostic,
                active_bounds={k: int(v) for k, v in zip(names, mask) if v},
                a0_mas=a0, sigma_a0_mas=float(sigma_a0), flags=flags)


def _mass_identification(pairs, fit, free_beta):
    beta = fit["mass_fraction"]
    boundary = min(beta, 1. - beta) <= 1.e-6
    endpoint_delta = None
    if free_beta:
        # At fixed orbital geometry the CCD and prior terms cancel. Refit the
        # RV offsets at each endpoint. Allowing the orbit to move could only
        # lower these endpoint objectives further.
        orbital = fit["predicted_common_kms"] - np.array([fit["effective_offsets_kms"][k] for k in pairs.instrument])
        endpoint_delta = np.array([np.sum(_rv_residual(pairs, b, orbital)[0]**2) - fit["chi2_rv"]
                                   for b in (0., 1.)])
        # Constant component separation in each instrument is absorbed by its
        # offset. No velocity-amplitude lever arm remains for a mass ratio.
        separation = pairs.velocities[:, 1] - pairs.velocities[:, 0]
        contrast = max(np.ptp(separation[pairs.instrument == label]) for label in pairs.labels)
        tolerance = 64 * np.finfo(float).eps * max(1., np.max(np.abs(pairs.velocities)))
        identified = fit["covariance_diagnostics"]["identifiable"][-1] and contrast > tolerance
        if not identified:
            status = "unidentified"
        elif boundary:
            status = "boundary"
        elif np.max(endpoint_delta) <= 1.:
            status = "weakly_constrained"
        elif not pairs.separation_variation["excess_residuals"]:
            status = "separation_variation_unresolved"
        elif np.min(endpoint_delta) < -1.e-6:
            status = "lower_endpoint_score"
        else:
            status = "fitted"
    else:
        status = "fixed"
    report = status in ("fixed", "fitted") and not boundary
    sigma = np.nan
    if status == "fitted":
        sigma = np.sqrt(fit["conditional_parameter_covariance"][-1, -1])
    elif free_beta:
        fit["conditional_parameter_covariance"][-1, :] = np.nan
        fit["conditional_parameter_covariance"][:, -1] = np.nan
    return dict(mass_fraction_status=status, separation_variation=pairs.separation_variation,
                at_mass_fraction_boundary=boundary,
                mass_fraction_endpoint_delta_chi2=endpoint_delta,
                mass_fraction_endpoint_scope="beta=0 and 1, fixed geometry with offsets refitted",
                reported_mass_fraction=float(beta) if report else None,
                mass_ratio=float(beta / (1.-beta)) if report else None,
                conditional_mass_fraction_sigma=float(sigma))


def _node_comparison(records):
    successful = [r for r in records if r["success"]]
    if len(successful) < len(records):
        return "incomplete", None
    if len(successful) == 1:
        return "single_directed_start", None
    first, second = successful
    difference = abs(first["objective"]-second["objective"])
    if np.isclose(first["objective"], second["objective"], rtol=1e-10, atol=1e-7):
        angular_distance = [abs(kw._wrapped(first["outer"][k]-second["outer"][k])) for k in ("omega", "w")]
        return ("same_mode" if max(angular_distance) < 1.e-4 else "tied"), difference
    return "compared", difference


def fit_paired_windows(windows, paired_rv, *, inner_start=None, outer_start=None,
                       period_bounds=(10., 10000.), inner_period_bounds=(1., 1e7),
                       total_mass_prior=None, mass_fraction_prior=None, free_inner=None,
                       free_outer=None, prior=None, outer_priors=None, outer_prior_covariance=None,
                       mass_prior_covariance=None, window_photometry=True, paired_mass_fraction=None,
                       node_ambiguity="auto", paired_host="inner_binary", max_nfev=300, c_funcs=None):
    """Fit a local period mode to counts and measured velocities simultaneously.

    Supply one homogeneous class of 12/18-sample 1D windows, an explicit LSF,
    and correctly ordered clean velocity pairs from the inner binary. The
    start dictionaries, free parameter names and independent Gaussian priors
    use the conventions of keplerian_window. period_bounds applies to the
    outer orbit. inner_period_bounds bounds the inner photocenter period.
    The total mass (solar masses) and tertiary mass fraction require external
    Gaussian constraints. paired_mass_fraction fixes the inner fraction
    M2/(M1+M2) in the declared velocity order. Omit it to estimate that
    fraction jointly. No fitted image centroid or fitted SB2 barycenter is
    an input measurement.

    By default both sky-equivalent orientation starts are tried if both
    omega (ascending node) and w (argument of periastron) are free. A fixed
    angle is directed as supplied. Set node_ambiguity='sky_only' if supplied
    angles, including angle priors, permit the joint (omega+pi,w+pi) solution.
    Set 'directed' to try the supplied orientation alone. Local runs can reach
    the same solution. Independent directed angle priors stay fixed in 'auto'.
    The CCD likelihood assumes independent samples. A known nonzero shared
    transit displacement is unsupported. For repeated visits inspect the
    shared-transit flag and treat local uncertainty as conditional on this
    independence assumption. Separate fixed-geometry residual checks screen
    gross disagreements in the RV and CCD measurements.
    """
    if paired_host != "inner_binary":
        raise ValueError("the paired RV components must belong to the unresolved inner binary")
    if inner_start is None or outer_start is None:
        raise ValueError("the bound CCD and paired RV fit requires inner_start and outer_start")
    if node_ambiguity not in ("auto", "sky_only", "directed"):
        raise ValueError("node_ambiguity must be auto, sky_only or directed")
    shared = np.asarray(windows.get("shared_transit_sigma_mas", 0.), dtype=float)
    if not np.all(np.isfinite(shared)) or np.any(shared != 0.):
        raise ValueError("shared_transit_sigma_mas must be zero for the independent CCD likelihood")
    reference = _observation_reference(windows, paired_rv)
    pairs = PairedRVProfile(paired_rv, reference)
    if not window_photometry and not {"log10_N", "background"}.issubset(inner_start):
        raise ValueError("shared window photometry requires log10_N and background in inner_start")
    adopted_colours = _response_colours(windows)
    if windows.get("window", "1d") != "1d" or np.shape(windows["counts"])[-1:] not in ((12,), (18,)):
        raise ValueError("supply homogeneous 12- or 18-sample 1D CCD windows")
    if len(pairs.time_days) <= len(pairs.labels) + int(paired_mass_fraction is None):
        raise ValueError("too few pairs for instrument offsets and the requested inner mass fraction")
    if paired_mass_fraction is not None:
        pairs.project(paired_mass_fraction)
        paired_mass_fraction = float(paired_mass_fraction)
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    p0, active, lo, hi, options = kw._fit_setup(
        windows, inner_start, outer_start, prior=prior, outer_priors=outer_priors,
        total_mass_prior=total_mass_prior, mass_fraction_prior=mass_fraction_prior,
        free_inner=free_inner, free_outer=free_outer, window_photometry=window_photometry,
        max_nfev=max_nfev, period_bounds=inner_period_bounds, outer_period_bounds=period_bounds,
        outer_prior_covariance=outer_prior_covariance, mass_prior_covariance=mass_prior_covariance)
    angle_indices = [kw.NAMES.index("outer_"+key) for key in ("omega", "w")]
    both = node_ambiguity == "sky_only" or (node_ambiguity == "auto" and set(angle_indices) <= set(active))
    trials, solutions = [], []
    for branch in (("supplied", "mirrored") if both else ("supplied",)):
        start = p0.copy()
        branch_options = options.copy()
        if branch == "mirrored":
            start[angle_indices] += np.pi
            if node_ambiguity == "sky_only":
                branch_options["outer_priors"] = {
                    key: (mean + np.pi if key in ("omega", "w") else mean, sigma)
                    for key, (mean, sigma) in options["outer_priors"].items()}
        # Check the external covariance and input values before treating later
        # failures inside an optimizer as failed numerical branches.
        kw.prior_residual(start, windows, c_funcs, **{
            k: v for k, v in branch_options.items() if k != "window_photometry"})
        try:
            record, jac, mask = _branch_fit(start, active, (lo, hi), branch_options, windows,
                                            pairs, paired_mass_fraction, c_funcs, max_nfev)
        except (np.linalg.LinAlgError, FloatingPointError, OverflowError) as error:
            trials.append(dict(node_branch=branch, success=False, message=str(error), objective=None))
            continue
        record.update(node_branch=branch, outer=dict(zip(kw.OUTER_KEYS, record["p"][kw.OFFSET:])))
        record["chi2"] = record["chi2_window"] + record["chi2_rv"]
        trials.append(record)
        if record["success"]:
            record.update(_rv_details(pairs, record["p"], record["mass_fraction"], c_funcs))
            solutions.append((record, jac, mask, branch_options))
    node_status, node_gap = _node_comparison(trials)
    details = dict(node_trials=trials, node_status=node_status, node_delta_objective=node_gap,
                   node_ambiguity=node_ambiguity, period_alternatives="not_searched",
                   comparison_scope="local fits to a specified bound triple", paired_host=paired_host,
                   time_reference=reference, outer_period_bounds=tuple(period_bounds),
                   inner_period_bounds=tuple(inner_period_bounds))
    if not solutions:
        return dict(route="window_paired_rv", status="numerical_failure", fit=None, details=details)

    best, jac, mask, best_options = min(solutions, key=lambda row: row[0]["objective"])
    fit = dict(best)
    n_image, n_pair = np.size(windows["counts"]), len(pairs.time_days)
    free_beta = paired_mass_fraction is None
    fit.update(_local_uncertainty(fit["p"], active, jac, mask, free_beta, n_image+n_pair))
    fit.update(_mass_identification(pairs, fit, free_beta))
    fit.update(best_options)
    fit.update(model_kind="bound_windows_paired_rv", paired_host=paired_host,
               effective_wavenumbers_per_micron=adopted_colours,
               node_status=node_status, node_delta_objective=node_gap,
               rv_source=pairs.source, flux_ratio=float(10**fit["p"][16]),
               native_sample_model_compatible=False,
               n_window_samples=n_image, n_pairs=n_pair, n_rv=2*n_pair,
               n_profiled_inner_velocities=n_pair, n_instrument_offsets=len(pairs.labels),
               names=list(kw.NAMES), n_optimized=len(mask), period_alternatives="not_searched",
               uncertainty_scope="local, conditional on the selected mode, fixed geometry and calibration",
               hierarchical_stability="not_assessed", paired_mass_fraction=fit["mass_fraction"],
               fixed_outer_elements={key: fit["outer"][key] for i, key in enumerate(kw.OUTER_KEYS, kw.OFFSET)
                                     if i not in active},
               fixed_inner_elements={key: fit["p"][gs.NAMES.index(key)] for key in kw.DEFAULT_INNER_FREE
                                     if gs.NAMES.index(key) not in active})
    fit["flags"].extend(["local_mode_only", "fixed_LSF_calibration_uncertainty_omitted"])
    if node_status == "tied":
        fit["flags"].append("indistinguishable_node_solutions")
    if fit["fixed_outer_elements"]:
        fit["flags"].append("fixed_outer_element_uncertainty_omitted")
    if fit["fixed_inner_elements"]:
        fit["flags"].append("fixed_inner_element_uncertainty_omitted")
    n_photometry = 0
    if window_photometry:
        photo = kw._profile_photometry(fit["p"], windows, c_funcs)
        n_photometry = int(np.sum(photo["rank"]))
        fit.update(model_counts=photo["model"], window_counts=photo["counts"],
                   window_background=photo["background"], window_photometry_rank=photo["rank"])
        if np.any(photo["rank"] < 2):
            fit["flags"].append("rank_deficient_window_photometry")
        if np.any(photo["counts"] <= 0):
            fit["flags"].append("nonpositive_window_source_counts")
        if np.any(photo["background"] < 0):
            fit["flags"].append("negative_window_background")
    else:
        fit["model_counts"] = kw.model_counts(fit["p"], windows, c_funcs)
    # Each block is screened with the LARGEST plausible residual dof after
    # subtracting its own identifiable linear nuisance parameters. The shared
    # nonlinear parameters have not been allocated between CCDs and RVs.
    quality = dict(windows=residual_quality(fit["chi2_window"], n_image, n_photometry),
                   rv=residual_quality(fit["chi2_rv"], n_pair, len(pairs.labels)))
    fit["conditional_residual_quality_by_observable"] = quality
    fit["residual_quality_scope"] = ("diagnostic Gaussian upper-tail screens at fixed shared geometry and inner mass "
                                     "fraction; external prior rows excluded")
    if quality["windows"]["excess_residuals"]:
        fit["flags"].append("excess_sample_residuals")
    if quality["rv"]["excess_residuals"]:
        fit["flags"].append("excess_paired_rv_residuals")
    fit["n_profiled_window_parameters"] = n_photometry
    fit["degrees_of_freedom"] = n_image+n_pair-n_photometry-len(pairs.labels)-fit["data_covariance_diagnostics"]["rank"]
    fit["degrees_of_freedom_scope"] = "nominal local data degrees of freedom; profiled and data-Jacobian ranks subtracted"
    fit["ccd_covariance_assumption"] = "independent measured samples and windows at fixed calibration"
    transit = windows.get("transit_id")
    repeated = np.shape(windows["counts"])[1] > 1 or (transit is not None and np.unique(transit).size < len(windows["t"]))
    if repeated:
        fit["flags"].append("shared_transit_covariance_unmodelled")
    path = kw.outer_coordinates(fit["p"], np.array([0.]), c_funcs)
    fit.update(dynamical_total_mass_msun=path["total_mass_msun"], inner_mass_msun=path["inner_mass_msun"],
               tertiary_mass_msun=path["tertiary_mass_msun"], baseline_frame=path["baseline_frame"])
    review = (node_status in ("incomplete", "tied") or fit["mass_fraction_status"] not in ("fitted", "fixed")
              or any(flag in fit["flags"] for flag in ("rank_deficient_with_priors", "ill_conditioned_with_priors", "active_parameter_bound",
                                                       "rank_deficient_window_photometry", "nonpositive_window_source_counts",
                                                       "excess_sample_residuals", "excess_paired_rv_residuals")))
    status = "fit_requires_review" if review else "conditional_joint_fit"
    fit["status"] = status
    return dict(route="window_paired_rv", status=status, fit=fit, details=details)

"""Joint outer orbit with eclipse timings and one component's velocities."""
from copy import deepcopy

import numpy as np
from scipy.optimize import least_squares

from . import gaiamock_etv as et
from .gaiamock_orbits import Orbit, _native_basis
from .sample_fit.joint_rv import validate_rvs, whiten_rvs


def fit_eclipsing_sb1(astrometry, eclipse_times, rv, *, period_bounds=(30., 10000.),
                      quadratic_ephemeris=False, eccentricity_max=.9,
                      max_nfev=350, c_funcs=None):
    """Refine an AL + timing solution using individual stellar RVs.

    Pass calibrated ALData, EclipseTimes, and a clean single-component RV
    dictionary as for fit_orbits. All three need the same time reference.
    Bounds in days apply to orbit 2. Orbit 1 follows the eclipse period
    with a free RV phase. Only orbit 2 contributes to the sky motion.

    Conditional on the best AL + timing mode and the supplied cycle counts.
    See docs/eclipsing_sb1.md for assumptions and output conventions.
    """
    if astrometry is None or eclipse_times is None or rv is None:
        raise ValueError("supply astrometry, eclipse times and one component's RVs")
    reference = astrometry.time_reference
    if reference is None or eclipse_times.time_reference is None:
        raise ValueError("declare a common time reference")
    et._check_reference(reference, eclipse_times.time_reference)
    velocities = validate_rvs(rv, reference, rv.get("jitter_kms", 0.))
    if len(velocities["t_day"]) <= len(velocities["labels"]) + 4:
        raise ValueError("too few velocities for the inner orbit and instrument offsets")
    if period_bounds[0] <= eclipse_times.reference_period_days:
        raise ValueError("outer period bounds must exceed the inner period")
    data = et._JointData(astrometry, eclipse_times, None, 1, quadratic_ephemeris, True, c_funcs)
    initial = et.fit_eclipse_timing_orbit(
        astrometry, eclipse_times, period_bounds=period_bounds, c_funcs=data.c_funcs,
        quadratic_ephemeris=quadratic_ephemeris, eccentricity_max=eccentricity_max,
        max_nfev=max_nfev)
    evaluate, start, lower, upper = _problem(data, velocities, initial["best"],
                                              period_bounds, eccentricity_max)
    trials = [least_squares(evaluate, np.r_[start, phase, .1*eccentricity_max],
                            bounds=(lower, upper), x_scale="jac", max_nfev=max_nfev)
              for phase in (0., .25, .5, .75)]
    converged = [trial for trial in trials if trial.success and np.isfinite(trial.cost)]
    if not converged:
        raise RuntimeError("no converged joint SB1 fit")
    best = min(converged, key=lambda trial: trial.cost)
    fit = evaluate(best.x, report=True)
    fit["degrees_of_freedom"] = fit["n_obs"] - fit["n_parameters"]
    if fit["degrees_of_freedom"] <= 0:
        raise ValueError("joint fit has no residual degrees of freedom")
    fit["reduced_chi2"] = fit["chi2"]/fit["degrees_of_freedom"]
    # Linearize at the predicted data so RV profiling projects out the
    # instrument offsets and two orbital coefficients exactly.
    jac = least_squares(evaluate, best.x, kwargs={"noise": best.fun}, bounds=(lower, upper),
                        max_nfev=1).jac
    u, singular, _ = np.linalg.svd(jac, full_matrices=False)
    dof = {}
    for key, rows in dict(data.rows, rv=slice(data.n, None)).items():
        nu = len(u[rows]) - np.sum(u[rows]**2)
        if key == "rv":
            nu -= fit["n_parameters"] - len(best.x)
        valid = nu > 1.e-8 and singular[-1] > singular[0]*max(jac.shape)*np.finfo(float).eps
        dof[key] = float(nu) if valid else np.nan
        fit["reduced_chi2_"+key] = fit["chi2_"+key]/dof[key]
    fit["effective_dof"] = dof
    fit["bic"] = fit["chi2"] + fit["n_parameters"]*np.log(fit["n_obs"])
    fit["boundary"] = bool(np.any(best.active_mask))
    observations = dict(al=astrometry, times=eclipse_times, velocities=velocities)
    return dict(best=fit, astrometry_timing=initial, converged_starts=len(converged),
                observations=deepcopy(observations), solution=best.x.copy(),
                settings=dict(period_bounds=tuple(period_bounds), eccentricity_max=eccentricity_max,
                              quadratic_ephemeris=quadratic_ephemeris, max_nfev=max_nfev))


def _problem(data, velocities, seed, period_bounds, eccentricity_max):
    eclipse_times = data.etv
    t, y = velocities["t_day"], velocities["rv_kms"]
    offsets = np.eye(len(velocities["labels"]))[velocities["inverse"]]
    names = seed["names"]
    start = np.array([seed["parameters"][key] for key in names])
    lower, upper = np.full(len(start)+2, -np.inf), np.full(len(start)+2, np.inf)
    lower[0], upper[0] = np.log(period_bounds)
    lower[1], upper[1] = 0., eccentricity_max
    lower[4], upper[4] = -1., 1.
    lower[names.index("A_ltte_s")] = 0.
    lower[-1], upper[-1] = 0., eccentricity_max
    p0 = eclipse_times.reference_period_days
    ip = names.index("etv_period_correction_s_per_cycle")
    lower[ip], upper[ip] = -.25*p0*86400., .25*p0*86400.
    origin = eclipse_times.reference_epoch_days

    def evaluate(x, report=False, noise=None):
        period = np.exp(x[0])
        orbit = Orbit(period, x[1], period*x[2])
        design, columns = data.orbit_columns(orbit, x[3], x[4])
        if tuple(columns) != tuple(names[5:]):
            raise RuntimeError("inconsistent timing design")
        pred = design @ x[5:-2]
        params = dict(zip(names, x[:-2]))
        amp = params["A_ltte_s"]
        X, Y, E = _native_basis(t, orbit, data.c_funcs)
        delay = amp * (X*np.sin(x[3]) + Y*np.cos(x[3]))
        # Positive light delay increases the arrival time. Its derivative
        # gives the receding velocity of the inner binary's center of mass.
        rate = (-np.sin(E)*np.sin(x[3]) + np.sqrt(1-x[1]**2)*np.cos(E)*np.cos(x[3]))
        systemic = (amp * et.TAU * et.C_KM_S / (period*86400.) *
                    rate / (1.-x[1]*np.cos(E)))
        p1 = p0 + x[ip]/86400.
        q = params.get("etv_quadratic_s_per_cycle2", 0.)
        cycles = (t-origin)/p1
        emitted = t - (delay + .5*q*cycles**2)/86400.
        inner = Orbit(p1, x[-1], origin+p1*x[-2])
        xx, yy, _ = _native_basis(emitted, inner, data.c_funcs)
        radius = np.hypot(xx, yy)
        basis = np.column_stack((offsets, xx/radius + x[-1], yy/radius))
        matrix = whiten_rvs(basis, velocities)
        rhs = whiten_rvs(y-systemic, velocities)
        if noise is not None:
            rhs = rhs + noise[data.n:]
        coef, _, rank, _ = np.linalg.lstsq(matrix, rhs, rcond=None)
        residual = np.r_[(pred-data.y)/data.sigma, matrix@coef-rhs]
        if noise is not None:
            residual[:data.n] -= noise[:data.n]
        if not report:
            return residual
        if rank < basis.shape[1] or np.linalg.matrix_rank(design) < len(columns):
            raise ValueError("rank deficient orbital fit")
        return dict(outer=orbit, inner=inner, parameters=params,
                    inner_K_kms=float(np.hypot(*coef[-2:])),
                    inner_omega_rad=float(np.arctan2(-coef[-1], coef[-2]) % et.TAU),
                    offsets_kms=dict(zip(velocities["labels"], coef[:-2])),
                    predicted_al_mas=pred[data.rows["al"]],
                    predicted_oc_s=pred[data.rows["etv"]],
                    predicted_rv_kms=systemic+basis@coef,
                    outer_rv_kms=systemic, delay_at_rv_s=delay,
                    chi2_al=float(np.sum(residual[data.rows["al"]]**2)),
                    chi2_etv=float(np.sum(residual[data.rows["etv"]]**2)),
                    chi2_rv=float(np.sum(residual[data.n:]**2)),
                    chi2=float(residual@residual), n_obs=len(residual),
                    n_parameters=len(x)+len(coef))

    return evaluate, start, lower, upper

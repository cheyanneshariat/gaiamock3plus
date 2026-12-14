"""Light constraints from joint AL + RV orbit fits: the photocentre-to-primary scale.

For an orbit seen both in Gaia AL astrometry (photocentre, a0 in mas) and in the RVs of
one star (K), the ratio

    alpha_p = a0 / (parallax * a_1),   a_1 [au] = |K| P sqrt(1 - e^2) / (2 pi sin i)

is 1 when the companion is dark and smaller when it adds light. With mass fraction
B = M2/(M1+M2) and G-band light fraction beta = F2/(F1+F2), a0 = a |B - beta| and a_1 = a B,
so |alpha_p| = |1 - beta/B|. The sign is not measured: an anti-phased photocentre is
indistinguishable from the other node in AL data. This is the scale factor of the DPAC joint
astrometry + RVS fits (Segransan et al. 2026, Sect. 5.4, draft); there it is a free parameter
with a prior on (0, 1]; here it is derived and tested.

joint_covariance gives the local Gaussian covariance of ALL parameters of an OrbitFit (the
nonlinear P, e, periastron phase, omega and cos i as well as the linear terms), from a numerical
Jacobian at the best fit. OrbitFit.covariance alone holds the nonlinear elements fixed.
"""

import numpy as np

from gaiamock3plus.gaiamock_orbits import RV_TREND_NAMES, TAU, Orbit, _FitData, _fit_geometry, _Geometry

AU_KM = 149597870.700
SECONDS_PER_DAY = 86400.0
DR4_PARALLAX_BIAS_SIGMA_MAS = 0.007


def _model_settings(fit):
    names = fit.covariance_names
    motion_order = 3 if "jerk_east_mas_yr3" in names else 2 if "acceleration_east_mas_yr2" in names else 1
    trend = max([0] + [order for order, name in RV_TREND_NAMES.items() if name in names])
    harmonics = tuple(sorted({int(n.split("_")[2]) for n in names if n.startswith("scan_sin_")}))
    al = tuple(i for i, o in enumerate(fit.orbit_parameters) if "a0_mas" in o or "A" in o)
    rv = tuple(i for i, o in enumerate(fit.orbit_parameters) if "K_signed_kms" in o)
    return motion_order, trend, harmonics, al, rv


def joint_covariance(fit, astrometry, rv=None, *, c_funcs=None, steps=None):
    """Local covariance of all parameters of a gaiamock3+ OrbitFit.

    astrometry and rv must be the inputs of the fit (with rv['orbit_indices'] if used).
    Returns dict(names, values, covariance, chi2_check). Nonlinear names per orbit k:
    orbit{k}:log_period, orbit{k}:eccentricity, orbit{k}:periastron_phase and, where the orbit
    has an RV projection, orbit{k}:omega_rad and (if also in AL) orbit{k}:cos_inclination.
    """
    motion_order, trend, harmonics, al_idx, rv_idx = _model_settings(fit)
    prepared = _FitData(astrometry, rv, fit.mask if astrometry is not None else None, motion_order,
                        fit.time_reference if astrometry is None else None, c_funcs,
                        scan_harmonics=harmonics, rv_trend_order=trend)
    if prepared.rv_has_shared_error:
        raise ValueError("a shared RV error term is not supported here")
    geometry = _fit_geometry(fit)
    orbits = list(fit.orbits)
    theta, names, slots = [], [], []
    for k, orbit in enumerate(orbits):
        theta += [np.log(orbit.period_days), orbit.eccentricity, orbit.tp_days / orbit.period_days]
        names += [f"orbit{k}:log_period", f"orbit{k}:eccentricity", f"orbit{k}:periastron_phase"]
        slots += [(k, "logp"), (k, "e"), (k, "phase")]
        if geometry[k] is not None:
            theta.append(geometry[k].argument)
            names.append(f"orbit{k}:omega_rad")
            slots.append((k, "w"))
            if k in al_idx:
                theta.append(geometry[k].cos_inclination)
                names.append(f"orbit{k}:cos_inclination")
                slots.append((k, "cosi"))
    theta = np.array(theta, float)

    def unpack(values):
        new_orbits, new_geometry = [], list(geometry)
        state = {k: dict(logp=np.log(o.period_days), e=o.eccentricity, phase=o.tp_days / o.period_days)
                 for k, o in enumerate(orbits)}
        for (k, key), value in zip(slots, values):
            state[k][key] = value
        for k in range(len(orbits)):
            p = np.exp(state[k]["logp"])
            new_orbits.append(Orbit(p, max(state[k]["e"], 0.0), state[k]["phase"] * p))
            if geometry[k] is not None:
                new_geometry[k] = _Geometry(np.clip(state[k].get("cosi", geometry[k].cos_inclination), -1, 1),
                                            state[k].get("w", geometry[k].argument))
        return new_orbits, new_geometry

    def design(values):
        o, g = unpack(values)
        al, rvd, design_names, _, _ = prepared.design(o, g, al_idx, rv_idx)
        return np.vstack((al, prepared.rv_likelihood_design(rvd))), design_names

    d0, linear_names = design(theta)
    coeff = np.array([fit.parameters[n] for n in linear_names])
    residual = (prepared.observed - d0 @ coeff) / prepared.sigma
    default = {"logp": 1e-7, "e": 1e-5, "phase": 1e-6, "w": 1e-5, "cosi": 1e-5}
    jac_nl = np.empty((d0.shape[0], theta.size))
    for j, (k, key) in enumerate(slots):
        h = (steps or {}).get(key, default[key])
        up, dn = theta.copy(), theta.copy()
        up[j] += h
        dn[j] -= h
        if key == "e":
            dn[j] = max(dn[j], 0.0)
        if key == "cosi":
            up[j], dn[j] = min(up[j], 1.0), max(dn[j], -1.0)
        jac_nl[:, j] = (design(up)[0] @ coeff - design(dn)[0] @ coeff) / (up[j] - dn[j])
    jac = np.hstack((jac_nl, d0)) / prepared.sigma[:, None]
    try:
        covariance = np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        covariance = np.full((jac.shape[1],) * 2, np.nan)
    return dict(names=tuple(names + list(linear_names)), values=np.r_[theta, coeff], covariance=covariance,
                chi2_check=float(residual @ residual), chi2_fit=float(fit.chi2), al_orbits=al_idx, rv_orbits=rv_idx)


def photocentre_scale(fit, astrometry, rv, *, parallax_mas=None, parallax_bias_mas=None, n_draws=20000,
                      rng=None, c_funcs=None):
    """|alpha_p| = a0 / (parallax a_1) for every orbit seen in both AL and RVs.

    parallax_mas replaces the fitted parallax (an external, corrected value); parallax_bias_mas
    subtracts DR4's tentative_parallax_bias with a 7 uas error. Returns one dict per orbit with
    percentiles, the Wald z of alpha_p = 1 (dark companion), a_1 and the inclination.
    Uncertainties are local Gaussian (all parameters free), not posteriors.
    """
    cov = joint_covariance(fit, astrometry, rv, c_funcs=c_funcs)
    names = list(cov["names"])
    if not np.all(np.isfinite(cov["covariance"])):
        raise ValueError("the joint covariance is singular")
    rng = np.random.default_rng(1) if rng is None else rng
    draws = rng.multivariate_normal(cov["values"], cov["covariance"], size=n_draws, check_valid="ignore")
    col = {n: draws[:, i] for i, n in enumerate(names)}
    if parallax_mas is not None:
        plx = np.full(n_draws, float(parallax_mas))
    else:
        plx = col["parallax_mas"].copy()
        if parallax_bias_mas is not None:
            plx = plx - float(parallax_bias_mas) + rng.normal(0, DR4_PARALLAX_BIAS_SIGMA_MAS, n_draws)
    out = []
    for k in sorted(set(cov["al_orbits"]) & set(cov["rv_orbits"])):
        if f"orbit{k}:cos_inclination" not in col:
            continue
        a0 = np.hypot(col[f"orbit{k}:a_cos_node"], col[f"orbit{k}:a_sin_node"])
        period_s = np.exp(col[f"orbit{k}:log_period"]) * SECONDS_PER_DAY
        e = np.clip(col[f"orbit{k}:eccentricity"], 0, 0.999)
        sin_i = np.sqrt(np.clip(1 - col[f"orbit{k}:cos_inclination"] ** 2, 1e-12, None))
        a1 = np.abs(col[f"orbit{k}:K_signed_kms"]) * period_s * np.sqrt(1 - e ** 2) / (TAU * sin_i * AU_KM)
        alpha = a0 / (plx * a1)
        q = np.percentile(alpha, [2.5, 16, 50, 84, 97.5])
        sigma = (q[3] - q[1]) / 2
        out.append(dict(orbit=k, alpha_p_median=float(q[2]), alpha_p_16=float(q[1]), alpha_p_84=float(q[3]),
                        alpha_p_2p5=float(q[0]), alpha_p_97p5=float(q[4]),
                        z_dark=float((q[2] - 1.0) / sigma) if sigma > 0 else np.nan,
                        a1_au=float(np.median(a1)), a0_mas=float(np.median(a0)),
                        inclination_deg=float(np.degrees(np.arccos(np.median(col[f"orbit{k}:cos_inclination"])))),
                        basis="local Gaussian of all parameters; sign of alpha_p not measured"))
    return out


def light_fraction_from_scale(alpha_p, mass_fraction, same_side=True):
    """G-band light fraction beta = F2/(F1+F2) implied by |alpha_p| and B = M2/(M1+M2).

    same_side=True: photocentre on the RV star's side (beta < B); False: anti-phased (beta > B).
    """
    alpha_p, mass_fraction = np.asarray(alpha_p, float), np.asarray(mass_fraction, float)
    return mass_fraction * (1 - alpha_p) if same_side else mass_fraction * (1 + alpha_p)

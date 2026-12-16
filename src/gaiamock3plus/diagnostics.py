"""Conditional comparisons for competing periods and single-lined systems."""
from dataclasses import replace

import numpy as np

from .gaiamock_companions import primary_rv_companion_mass
from .gaiamock_orbits import ALData, _check_reference, search_orbits
from .gaiamock_resolved import ResolvedComponent, _component, _identifier, resolved_pull


def pair_templates(first, second, *, dra_mas, ddec_mas, dpmra, dpmdec,
                   g_first, g_second, nu_first=None, nu_second=None,
                   delta_parallax_mas=0.0):
    """Return two new components with reciprocal, transit-keyed light templates.

    Supply second minus first at the common epoch (east and north in mas,
    motion in mas/yr). Relative parallax affects only the AL projection.
    """
    if _identifier(first.source_id) == _identifier(second.source_id):
        raise ValueError("supply two distinct sources")
    _check_reference(first.data.time_reference, second.data.time_reference)

    def prepare(star, sign, g, other_g, nu):
        if star.pull_mas is not None:
            raise ValueError("supply components without existing light templates")
        _component(star)
        pull = resolved_pull(
            star.data, star.transit_id, dra_mas=sign*dra_mas, ddec_mas=sign*ddec_mas,
            dpmra=sign*dpmra, dpmdec=sign*dpmdec, g_mag=g, neighbor_g_mag=other_g,
            nu_eff=nu, delta_parallax_mas=sign*delta_parallax_mas,
        )
        return replace(star, pull_mas=pull)

    return (prepare(first, 1, g_first, g_second, nu_first),
            prepare(second, -1, g_second, g_first, nu_second))


def compare_periods(target, windows, *, motion_orders=(1, 2, 3), mask=None,
                    holdout=None, rv=None, rv_host=None, rv_trend_order=0,
                    scan_harmonics=(), options=None, c_funcs=None):
    """Refit one orbit in each period window and report every comparison.

    Pass calibrated ALData or one ResolvedComponent. In the latter case a
    nonzero pull adds a second set of fits with a free signed amplitude.
    True entries of mask are eligible. True entries of holdout are excluded
    from training and used only to score astrometric prediction. RVs are
    always training data. Return one dict per window, order and pull choice.
    """
    variants = {}
    if isinstance(target, ResolvedComponent):
        _identifier(target.source_id)
        data = target.data
        pull = _component(target)[-1]
    elif isinstance(target, ALData):
        data, pull = target, None
    else:
        raise TypeError("supply ALData or ResolvedComponent")
    if rv is not None and (rv_host is None or rv_host != rv.get("component")):
        raise ValueError("identify the same RV host as rv['component']")
    if rv is not None and isinstance(target, ResolvedComponent):
        if _identifier(rv_host) != _identifier(target.source_id):
            raise ValueError("RV host must match the resolved target")
    n = len(data.ast_obs)
    keep = np.ones(n, bool) if mask is None else np.asarray(mask)
    test = np.zeros(n, bool) if holdout is None else np.asarray(holdout)
    for arr in (keep, test):
        if arr.shape != (n,) or arr.dtype != bool:
            raise ValueError("use boolean masks matching the input rows")
    if np.any(test & ~keep):
        raise ValueError("held-out transits must be eligible")
    train = keep & ~test
    if not train.any():
        raise ValueError("no training transits")
    variants[False] = data
    if pull is not None and np.any(pull[train]):
        variants[True] = replace(data, extra_columns={"neighbor_amplitude": pull})
    windows = tuple(tuple(pair) for pair in windows)
    orders = tuple(motion_orders)
    harmonics = tuple(scan_harmonics)
    if not windows or not orders:
        raise ValueError("supply period windows and motion orders")
    rows = []
    for bounds in windows:
        for order in orders:
            for neighbor, series in variants.items():
                result = search_orbits(
                    series, bounds, motion_order=order, mask=train, c_funcs=c_funcs,
                    rv=rv, rv_trend_order=rv_trend_order, scan_harmonics=harmonics,
                    options=options,
                )
                fit = result["best"]
                score = None
                if fit is not None and test.any():
                    residual = (data.ast_obs[test] - fit.predicted_al_mas[test]) / data.ast_err[test]
                    score = float(residual @ residual)
                rows.append(dict(
                    period_bounds=bounds, motion_order=order, neighbor=neighbor,
                    status=result["status"], fit=fit, n_train_al=int(train.sum()),
                    n_test_al=int(test.sum()), test_chi2_al=score,
                    bic=None if fit is None else fit.bic,
                    period_assessment=result["period_assessment"],
                ))
    return rows


def component_masses(fit, primary_mass_msun, *, parallax_corrected_mas):
    """Conditional masses for one star tracing one or two single-lined orbits.

    Use only if the inner RV belongs to the primary and the outer signal
    traces its subsystem. Supply the corrected parallax once. No dynamical
    mass is assigned to a polynomial trend. No light ratio is imposed.
    """
    if not (fit.valid and fit.optimizer_success):
        raise ValueError("need a successful fit")
    mass = float(primary_mass_msun)
    plx = float(parallax_corrected_mas)
    if not np.isfinite([mass, plx]).all() or min(mass, plx) <= 0:
        raise ValueError("supply positive finite primary mass and corrected parallax")
    orbits = sorted(fit.orbit_parameters, key=lambda o: o["period_days"])
    if len(orbits) not in (1, 2) or len({o["period_days"] for o in orbits}) != len(orbits):
        raise ValueError("need one or two distinct periods")
    result = dict(m1_msun=mass, m2_msun=None, m3_msun=None, orbits=[])
    for index, orbit in enumerate(orbits, 1):
        if not {"inclination_deg", "K_signed_kms", "a0_mas"} <= orbit.keys():
            raise ValueError("each orbit needs both astrometry and single-lined velocities")
        period = orbit["period_days"]
        ecc = orbit["eccentricity"]
        inc = orbit["inclination_deg"]
        k = abs(orbit["K_signed_kms"])
        if k == 0:
            raise ValueError("a zero RV amplitude does not determine a companion mass")
        companion = primary_rv_companion_mass(period, ecc, inc, k, mass)
        # One astronomical unit in km. This prediction assumes the measured
        # star follows the photocenter, an assumption to check against K.
        radius = 149597870.7 * orbit["a0_mas"] / plx
        prediction = 2*np.pi * radius * np.sin(np.deg2rad(inc)) / (
            period * 86400 * np.sqrt(1 - ecc**2))
        result["orbits"].append(dict(period_days=period, k_kms=k,
                                     k_phot_kms=float(prediction), host_msun=mass))
        result[f"m{index + 1}_msun"] = companion
        mass += companion
    return result

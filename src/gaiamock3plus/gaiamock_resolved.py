"""Joint, single-host astrometric searches for two resolved sources."""
from dataclasses import dataclass
from collections.abc import Mapping
import numpy as np

from gaiamock3plus.gaiamock_orbits import ALData, SearchOptions, _check_reference, _reference_key, fit_fixed, search_orbits


@dataclass(frozen=True)
class ResolvedComponent:
    """One ALData with calibrated errors. Optional predicted AL shifts keyed by transit."""

    source_id: int | str
    transit_id: object
    data: ALData
    pull_mas: Mapping | None = None


def _identifier(x):
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer, str)):
        raise ValueError("use exact integer IDs or decimal strings")
    if not str(x).isascii() or not str(x).isdecimal() or not 0 < int(x) < 2**63:
        raise ValueError("invalid Gaia ID")
    return int(x)


def _component(c):
    d = c.data
    if d.time_reference is None or d.extra_columns or d.orbit_factor is not None:
        raise ValueError("supply unmodified ALData with a time reference")
    ids = [_identifier(x) for x in c.transit_id]
    if len(ids) != len(d.psi) or len(set(ids)) != len(ids):
        raise ValueError("one distinct transit ID per row required")
    values = [d.t_ast_yr, d.psi, d.plx_factor, d.ast_obs, d.ast_err]
    if not np.isfinite(values).all():
        raise ValueError("nonfinite astrometry")
    pull = np.zeros(len(ids))
    if c.pull_mas is not None:
        lookup = {_identifier(k): v for k, v in c.pull_mas.items()}
        if len(lookup) != len(c.pull_mas) or set(lookup) != set(ids):
            raise ValueError("pull keys must match transit IDs exactly")
        pull = np.asarray([lookup[x] for x in ids], float)
        if pull.shape != d.psi.shape or not np.isfinite(pull).all():
            raise ValueError("expected one finite AL shift per transit")
    return np.vstack([*values, pull])


def _groups(t):
    order = np.argsort(t)
    groups = np.empty(t.size, int)
    groups[order] = np.cumsum(np.r_[0, np.diff(t[order]) * 365.25 > 0.5])
    return groups


def _predictive_score(data, fit, order, c_funcs):
    """Linearized held-out RMS and Gaussian log score per datum in epoch-error units."""
    from gaiamock3plus.gaiamock_orbits import _baseline, _native_basis, Orbit, gm

    keep = fit.mask
    if keep.all() or not fit.optimizer_success or len(fit.orbits) > 1:
        return None
    x, _ = _baseline(data, order)
    if data.extra_columns:
        x = np.column_stack([x, *data.extra_columns.values()])
    if fit.orbits:
        orb = fit.orbits[0]
        if orb.eccentricity <= 1e-6 or orb.eccentricity >= 1-1e-6:
            return None
        lib = c_funcs if c_funcs is not None else gm.read_in_C_functions()
        coeff = np.array([fit.parameters["orbit0:"+k] for k in "ABFG"])
        c, s = np.cos(data.psi), np.sin(data.psi)
        if data.orbit_factor is not None:
            c, s = c*data.orbit_factor, s*data.orbit_factor

        def basis(q):
            u, v, _ = _native_basis(365.25*data.t_ast_yr, Orbit(*q), lib)
            return np.column_stack([c*u, s*u, c*v, s*v])

        q = np.array([orb.period_days, orb.eccentricity, orb.tp_days])
        x = np.column_stack([x, basis(q)])
        for delta in np.diag([q[0]*1e-6, 1e-6, 1e-5]):
            deriv = (basis(q+delta)-basis(q-delta)) @ coeff / (2*delta.sum())
            x = np.column_stack([x, deriv])
    if x.shape[1] != fit.n_parameters:
        return None
    x /= data.ast_err[:, None]
    scale = np.linalg.norm(x[keep], axis=0)
    if np.any(scale == 0):
        return None
    x /= scale
    try:
        _, sv, vt = np.linalg.svd(x[keep], full_matrices=False)
        if sv[-1] < sv[0]*1e-9:
            return None
        d = (x[~keep] @ vt.T)/sv
        chol = np.linalg.cholesky(np.eye(len(d))+d@d.T)
        z = ((data.ast_obs-fit.predicted_al_mas)/data.ast_err)[~keep]
        white = np.linalg.solve(chol, z)
    except np.linalg.LinAlgError:
        return None
    ms = float(np.mean(white**2))
    penalty = float(np.mean(np.log(np.diag(chol))))
    return dict(rms=np.sqrt(ms), nll=0.5*(ms+np.log(2*np.pi))+penalty,
                log_scale=penalty, n=len(z))


def _score(arr, ids, groups, keep, bounds, options, c_funcs, ref, orbit_motion_order, fields=None):
    t, psi, pf, y, err, pull, b = arr
    s, c = np.sin(psi), np.cos(psi)
    cols = dict(B_dra=b * s, B_ddec=b * c, B_pmra=b * t * s, B_pmdec=b * t * c)
    scores = {}
    if fields is not None:
        from gaiamock.dr4.template import template_score
        for j, (sid, T) in enumerate(zip(ids, fields)):
            m = keep & (b == j)
            scores[sid] = z = template_score(t[m], psi[m], pf[m], y[m], err[m], T[m])
            if abs(z) >= 4:
                cols[f"field_{sid}"] = T
    lights, power = {}, {}
    failures, fits = [], []
    designs = {}
    for j, sid in enumerate(ids):
        train = keep & (b == j)
        if train.sum() < 13:
            failures.append((sid, "too few visits for host search"))
        u = pull * (b == j)
        scale = np.max(abs(u[train]), initial=0.0)
        if scale > 1e-10:
            lights[f"light_{sid}"] = u / scale
            w = np.bincount(groups[train], weights=(u[train] / scale / err[train]) ** 2)
            power[sid] = w.max() / w.sum()

    def record(label, fit):
        if fit is None or not fit.valid or not np.isfinite(fit.bic):
            failures.append((label, "invalid fit"))
            return
        if not np.array_equal(keep, fit.mask):
            raise RuntimeError("fit changed the visit mask")
        z = (y - fit.predicted_al_mas) / err
        if not np.isclose(z[keep] @ z[keep], fit.chi2_al, rtol=1e-6):
            raise RuntimeError("inconsistent AL chi-square")
        if fit.n_parameters >= keep.sum():
            failures.append((label, "no degrees of freedom"))
            return
        fits.append((label, fit))

    for light in [False, True] if lights else [False]:
        for separate in (False, True):
            extra = cols.copy()
            if separate:
                extra["delta_parallax"] = b * pf
            if light:
                extra.update(lights)
            controls = (
                ("linear", "acceleration", "jerk")
                if orbit_motion_order in (3, "all")
                else ("linear", "acceleration")
            )
            orders = (1, 2, 3) if orbit_motion_order == "all" else (orbit_motion_order,)
            trials = [(name, i) for i, name in enumerate(controls, 1)]
            trials.extend((sid, i) for i in orders for sid in ids)
            for kind, order in trials:
                label = (kind, separate, light, order)
                x = extra.copy()
                if order >= 2:
                    x.update(B_acc_ra=b * t * t * s / 2, B_acc_dec=b * t * t * c / 2)
                if order == 3:
                    x.update(B_jerk_ra=b * t**3 * s / 6, B_jerk_dec=b * t**3 * c / 6)
                factor = None
                if kind in ids:
                    factor = (b == ids.index(kind)).astype(float)
                    if keep @ factor < 13 + 2 * (order - 1):
                        if keep @ factor >= 13:
                            failures.append((label, "insufficient visits for curvature"))
                        continue
                d = ALData(t, psi, pf, y, err, extra_columns=x, orbit_factor=factor, time_reference=ref)
                try:
                    if factor is None:
                        fit = fit_fixed(d, (), motion_order=order, mask=keep.copy(), c_funcs=c_funcs)
                    else:
                        fit = search_orbits(
                            d,
                            bounds,
                            options=options,
                            motion_order=order,
                            mask=keep.copy(),
                            c_funcs=c_funcs,
                        )["best"]
                except (ValueError, np.linalg.LinAlgError, FloatingPointError) as exc:
                    failures.append((label, str(exc)))
                    continue
                record(label, fit)
                designs[label] = d
    if not fits:
        return dict(
            field_z=scores,
            prediction=None, null_prediction=None,
            selected_order=None,
            host_gain=None,
            null_fit=None,
            null_rms=None,
            uncorrected_rms=None,
            fit=None,
            host=None,
            model=None,
            failures=failures,
            power=power,
            comparisons={},
            bic={},
            separate=None,
            light=None,
            red=None,
            test_rms=None,
            component_rms={},
        )

    def choose(pool):
        limit = min(f.bic for _, f in pool) + 10
        return min(
            ((k, f) for k, f in pool if f.bic <= limit),
            key=lambda item: (item[1].n_parameters, item[1].bic),
        )

    label, winner = choose(fits)
    nulls = [(k, f) for k, f in fits if k[0] not in ids]
    null_label, null = choose(nulls) if nulls else (None, None)
    kind, separate, light, selected_order = label
    z = (y - winner.predicted_al_mas) / err
    test = ~keep

    def rms(mask):
        return float(np.sqrt(np.mean(z[mask] ** 2))) if mask.any() else None

    def comparison(f):
        if f is None or not test.any():
            return None
        residual = (y - f.predicted_al_mas) / err
        return float(np.sqrt(np.mean(residual[test] ** 2)))

    uncorrected = [(k, f) for k, f in fits if not k[2]]
    plain = choose(uncorrected)[1] if uncorrected else None
    host_gain = None
    if kind in ids and null is not None and test.any():
        host_test = test & (b == ids.index(kind))
        z0 = (y - null.predicted_al_mas) / err
        if host_test.any():
            host_gain = float(np.mean((z0[host_test] ** 2 - z[host_test] ** 2)))
    return dict(
        prediction=_predictive_score(designs[label], winner, selected_order, c_funcs),
        null_prediction=(_predictive_score(designs[null_label], null, null_label[3], c_funcs)
                         if null is not None else None),
        field_z=scores,
        selected_order=selected_order,
        host_gain=host_gain,
        null_fit=null,
        null_rms=comparison(null),
        uncorrected_rms=comparison(plain),
        fit=winner,
        host=kind if kind in ids else None,
        model=kind,
        separate=separate,
        light=light,
        failures=failures,
        power=power,
        comparisons={k: dict(chi2=f.chi2_al, dof=int(keep.sum()) - f.n_parameters,
                             bic=f.bic, periods=[o.period_days for o in f.orbits])
                     for k, f in fits},
        bic={k: f.bic for k, f in fits},
        red=winner.chi2_al / (keep.sum() - winner.n_parameters),
        test_rms=rms(test),
        component_rms={sid: rms((test if test.any() else keep) & (b == j)) for j, sid in enumerate(ids)},
    )


def fit_resolved_pair(
    a, b, *, period_bounds=(10.0, 4000.0), options=None, c_funcs=None, orbit_motion_order=1, standard_bp_rp=None
):
    """Compare two parallaxes, light, acceleration and one orbit on either source.

    Rows in fits and masks are A followed by B in input order. Both held-out
    searches repeat model selection. Flags are review prompts, never detections.

    For standard single-peak DR4 transits sorted by time, pass standard_bp_rp
    as the two colors to test for a field offset separately on each star.
    Use TCB years from J2017.5 and errors already scaled by k.
    """
    if isinstance(orbit_motion_order, bool) or orbit_motion_order not in (1, 2, 3, "all"):
        raise ValueError("orbit_motion_order must be 1, 2, 3 or all")
    ids = tuple(_identifier(x.source_id) for x in (a, b))
    if ids[0] == ids[1]:
        raise ValueError("expected distinct source IDs")
    _check_reference(a.data.time_reference, b.data.time_reference)
    x, y = _component(a), _component(b)
    if min(x.shape[1], y.shape[1]) < 20:
        raise ValueError("need 20 visits per component")
    if not 0 < period_bounds[0] < period_bounds[1] < np.inf:
        raise ValueError("invalid period bounds")
    options = options or SearchOptions(backend="native", max_grid_size=6000, eccentricity_max=0.95)
    arr = np.vstack([np.hstack([x, y]), np.repeat([0.0, 1.0], [x.shape[1], y.shape[1]])])
    fields = None
    if standard_bp_rp is not None:
        from gaiamock.dr4.template import field_template

        if _reference_key(a.data.time_reference) != ("TCB", 2457936.875):
            raise ValueError("DR4 field offsets require TCB years from J2017.5")
        if len(standard_bp_rp) != 2:
            raise ValueError("supply one color per component")
        fields = []
        for j, component in enumerate((a, b)):
            t = component.data.t_ast_yr
            if np.any(np.diff(t) < 0):
                raise ValueError("sort the epochs and associated IDs first")
            tid = np.array([_identifier(v) for v in component.transit_id], dtype=np.int64)
            T = np.zeros(arr.shape[1])
            T[arr[-1] == j] = field_template(t, tid, standard_bp_rp[j])
            fields.append(T)
    g = _groups(arr[0])
    if g.max() < 4:
        raise ValueError("need at least five observing groups")
    splits = dict(full=g >= 0, interleaved=g % 5 != 4, late=g < 0.8 * g.max())
    result = {}
    flags = []
    for key, keep in splits.items():
        r = _score(
            arr, ids, g, keep, period_bounds, options, c_funcs, a.data.time_reference, orbit_motion_order, fields
        )
        result[key] = r
        if r["failures"]:
            flags.append(key + "_incomplete")
        if r["fit"] is None:
            continue
        if r["light"] and any(v > 0.9 for v in r["power"].values()):
            flags.append(key + "_concentrated_light")
        if not r["fit"].optimizer_success:
            flags.append(key + "_optimizer")
        if any(v is None or not np.isfinite(v) or v >= 1.5 for v in r["component_rms"].values()):
            flags.append(key + "_component")
    full = result["full"]
    if full["red"] is not None and full["red"] >= 1.5:
        flags.append("high_chi2")
    if full["fit"] is None:
        flags.append("no_fit")
    elif full["host"] is None:
        flags.append("no_orbit")
    else:
        orb = full["fit"].orbits[0]
        p = orb.period_days
        if abs(p / 365.25 - 1) < 0.03:
            flags.append("annual")
        if (
            orb.eccentricity >= options.eccentricity_max - 1e-4
            or p <= period_bounds[0] * 1.001
            or p >= period_bounds[1] * 0.999
        ):
            flags.append("boundary")
        for key in ("interleaved", "late"):
            r = result[key]
            if r.get("null_rms") is None or not r["test_rms"] < r["null_rms"]:
                flags.append(key + "_no_predictive_gain")
            if r["host"] != full["host"] or abs(r["fit"].orbits[0].period_days / p - 1) >= 0.1:
                flags.append(key + "_unstable")
    return dict(**result, orbit_motion_order=orbit_motion_order, flags=flags, groups=g, source_ids=ids)


def resolved_pull(
    data,
    transit_id,
    *,
    dra_mas,
    ddec_mas,
    dpmra,
    dpmdec,
    g_mag,
    neighbor_g_mag,
    nu_eff=None,
    delta_parallax_mas=0.0,
):
    """Predict a signed single-peak template from neighbor minus target.

    Supply east and north at the data reference epoch, relative motion in
    mas/yr, and G magnitudes. Differential parallax affects AL only.
    For a brighter neighbor the response can saturate the lookup table.
    """
    from gaiamock3plus import gaiamock_tertiary as gt

    if not np.isfinite(
        [dra_mas, ddec_mas, dpmra, dpmdec, g_mag, neighbor_g_mag, delta_parallax_mas]
    ).all():
        raise ValueError("finite geometry and magnitudes required")
    ids = [_identifier(x) for x in transit_id]
    if len(set(ids)) != len(ids) or len(ids) != len(data.psi):
        raise ValueError("one distinct transit ID per row required")
    x, y = gt.tertiary_offset(data.t_ast_yr, dra_mas, ddec_mas, dpmra, dpmdec)
    al = gt.along_scan_separation(data.psi, x, y) + delta_parallax_mas * data.plx_factor
    ac = gt.across_scan_separation(data.psi, x, y)
    bits = (np.asarray(ids, np.int64) >> 15) & 3
    optical = dict(
        g_mag=g_mag, nu_eff=nu_eff, t_ast_yr=data.t_ast_yr, fov=np.where(bits <= 1, bits + 1, 0)
    )
    shift = gt.centroid_bias(
        al,
        10 ** (-0.4 * (neighbor_g_mag - g_mag)),
        model=gt.dr4_calibrated_bias_model(optical),
        window=gt._window_for(optical, None),
        ac_mas=ac,
    )
    return dict(zip(ids, shift))

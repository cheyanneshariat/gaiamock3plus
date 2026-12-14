"""Fit an orbit to standard Gaia DR4 transits with an optional neighbor."""
import numpy as np
import ctypes as ct
try:
    from gaiamock.dr4 import template as tpl, catalog as cat, rules, epochs
except ImportError as exc:
    raise ImportError("Install the DR4 version of gaiamock described in docs/resolved.md") from exc
from . import gaiamock as gm
from .gaiamock_resolved import _identifier
from . import _dr4_partial as partial

lib = gm.read_in_C_functions()
fp = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
lib.gm3_dr4_search.argtypes = [fp] * 6 + [ct.c_double] * 2 + [fp, ct.c_int]
lib.gm3_dr4_search.restype = None
lib.gm3_profile_mask.argtypes = [fp] * 5 + [ct.c_int, np.ctypeslib.ndpointer(dtype=np.int32)]
lib.gm3_profile_mask.restype = None


def linear(D, y, w, m):
    A = D[m] / w[m, None]
    b = y[m] / w[m]
    q, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
    if rank != D.shape[1]:
        raise ValueError("Rank-deficient astrometric model")
    return q, (y - D @ q) / w


def search(data, T, pmin, mask=None):
    t, p, f, y, w = data
    n = len(t)
    if any(a.shape != (n,) for a in data) or len(T) > 2 or any(v.shape != (n,) for v in T.values()):
        raise ValueError("Misaligned observations")
    s, c = np.sin(p), np.cos(p)
    D = np.column_stack([s, c, f, t * s, t * c, *T.values()])
    padded = np.zeros((2, n))
    for i, h in enumerate(T.values()):
        padded[i] = h
    if mask is None:
        m = np.empty(n, np.int32)
        lib.gm3_profile_mask(*data, n, m)
        m = m.astype(bool)
    else:
        m = mask.copy()
    for step in range(6):
        nk = m.sum()
        r = np.full(8, np.nan)
        if nk <= D.shape[1] + 7:
            raise ValueError("Too few independent visits for the fit")
        lib.gm3_dr4_search(*(a[m] for a in data), padded[:, m].flatten(), pmin, 1e4, r, nk)
        P, h, e = r[:3]
        if not np.isfinite(r[:4]).all() or P <= 0:
            raise ArithmeticError("Period search failed")
        E = partial._kepler(2 * np.pi * 365.25 * t / P - h, e)
        X, Y = np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)
        H = np.column_stack([D, X * c, X * s, Y * c, Y * s])
        q, v = linear(H, y, w, m)
        chi = v[m] @ v[m]
        if not np.isclose(chi, r[3], rtol=1e-6, atol=2e-5):
            raise ArithmeticError("Native and Python fits disagree on chi-square")
        if mask is not None:
            break
        if step < 4:
            trial = abs(v) < 4 * max(1.0, 1.4826 * np.median(abs(v[m])))
            if trial.sum() < 20:
                trial[:] = True
            if not np.array_equal(m, trial):
                m = trial
                continue
        if (~m).sum() > 3:
            m[:] = True
            continue
        break
    # Include the period, phase and eccentricity derivatives in the covariance.
    A, B, F, G = q[-4:]
    u = A * c + B * s
    l = F * c + G * s
    b = np.sqrt(1 - e * e)
    d = (-u * np.sin(E) + l * b * np.cos(E)) / (1 - e * np.cos(E))
    J = (
        np.column_stack(
            [H, -2 * np.pi * 365.25 * t / P**2 * d, -d, d * np.sin(E) - u - l * e * np.sin(E) / b]
        )[m]
        / w[m, None]
    )
    k = J.shape[1]
    # CCD-equivalent covariance scaling. Reduced chi-square uses nk - k below.
    dof = 8 * nk - k
    scale = np.linalg.norm(J, axis=0)
    if min(scale) == 0:
        raise ValueError("Unconstrained orbital parameter")
    U, S, V = np.linalg.svd(J / scale, full_matrices=False)
    valid = S[-1] >= 1e-7 * S[0]
    cov = (
        (V.T / np.maximum(S, 1e-14) ** 2 @ V)
        / np.outer(scale, scale)
        * (7 * nk + chi)
        / dof
        / (1 - 2 / (9 * dof)) ** 3
    )
    left, axes, right = np.linalg.svd(q[-4:].reshape(2, 2))
    grad = np.outer(left[:, 0], right[0]).ravel()
    a = axes[0]
    sa = np.sqrt(grad @ cov[-7:-3, -7:-3] @ grad)
    pi = q[2]
    sp = np.sqrt(cov[2, 2])
    sP = np.sqrt(cov[-3, -3])
    gap = r[7] - chi
    V = linear(D, y, w, m)[1][m]
    chi0 = V @ V
    # Compare on the orbit mask with the same field and light columns.
    db = []
    for j in (3, 5, 7, 9):
        D = np.column_stack([D, np.sin(j * p), np.cos(j * p)])
        L = D[m] / w[m, None]
        b0 = y[m] / w[m]
        q0, _, rank, _ = np.linalg.lstsq(L, b0, rcond=None)
        vj = b0 - L @ q0
        db.append(vj @ vj - chi + (rank - k) * np.log(nk))
    red = chi / (nk - k)
    ok = bool(
        valid
        and a > 5 * sa
        and pi > 5 * sp
        and red < 2
        and P > 1.0001 * pmin
        and P < 9999
        and e < 0.9899
        and rules.passes("A", P, min(db), db[0], gap, r[4], sP)
    )
    if not valid:
        sa = sp = sP = np.nan
    return (
        dict(
            cov_valid=valid,
            P=P,
            h=h,
            e=e,
            a=a,
            sa=sa,
            sP=sP,
            pi=pi,
            spi=sp,
            chi=chi,
            red=red,
            chi0=chi0,
            dbic=min(db),
            dbic3=db[0],
            gap=gap,
            alt=r[4],
            n=nk,
            kpar=k,
            ok=ok,
            inc=np.degrees(np.arccos(np.clip((A * G - B * F) / a**2, -1, 1))),
            **dict(zip(T, q[5:-4])),
        ),
        m,
        H @ q,
        y - w * linear(H[:, :-4], y, w, m)[1],
    )


def select(data, T, pull, bias):
    t, p, f, y, w = data
    n, vis, c5 = cat.triage(*data)
    z = tpl.template_score(*data, T) if vis >= 12 else np.nan
    field = T if abs(z) >= 4 else None
    tri = cat.triage(*data, field)[2] if field is not None else c5
    pi, sp = cat.five_param(*data)
    pmin = 1.0 if pi - bias > 2 and pi / sp > 5 else 10.0
    E = {"alpha": field} if field is not None else {}
    if np.max(abs(pull)) > 1e-9:
        E["light"] = pull
    return E, pmin, dict(z=z, vis=vis, tri=tri, pi5=pi - bias, floor=pmin)


def check(data, T, H, meta, b, m):
    out = {}
    t = data[0]
    if b["partial"]:
        E = select(data, T, H, meta["bias"])[0]
        try:
            u = partial.sample_orbit(
                *(a[m] for a in data),
                b["P"],
                b["h"],
                b["e"],
                b["chi"],
                lib,
                source_id=b["source_id"],
                bias=meta["bias"],
                template=np.array(list(E.values()))[:, m] if E else None,
            )
            out.update(u)
            out["lp_flag"] = bool(partial.long_period_flag(b["P"], u["lp_a0_over_error"]))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
            out.update(lp_flag=True, lp_error=repr(exc)[:120])
    groups = np.cumsum(np.r_[False, np.diff(t) * 365.25 > 4])
    N = int(groups.max() + 1)

    def refit(mask):
        sub = tuple(v[mask] for v in data)
        E, lo, info = select(sub, T[mask], H[mask], meta["bias"])
        if len(sub[0]) < 20 or info["vis"] < 12:
            raise ValueError("Too few independent visits for the fit")
        a, k, pred, null = search(sub, E, lo)
        full = np.zeros(len(t), bool)
        full[mask] = k
        return a, full, {key: (T if key == "alpha" else H) for key in E}, info

    if b["fm"] > 1:
        good = failed = 0
        for j in range(N):
            try:
                r, _, _, i = refit(groups != j)
                good += int(r["ok"] and i["tri"] > 1.3 and abs(np.log10(r["P"] / b["P"])) < 0.05)
            except (ValueError, ArithmeticError, np.linalg.LinAlgError):
                failed += 1
        out.update(jack=good / N, jack_fail=failed, jack_n=N)
    ratios = []
    stable = 0
    amps = []
    failed = 0
    for mask in [groups < N // 2, groups >= N // 2, groups % 2 == 0, groups % 2 == 1]:
        try:
            r, k, E, info = refit(mask)
            t, p, f, y, w = data
            s, c = np.sin(p), np.cos(p)
            D = np.column_stack([s, c, f, t * s, t * c, *E.values()])
            e = r["e"]
            A = partial._kepler(2 * np.pi * 365.25 * t / r["P"] - r["h"], e)
            X, Y = np.cos(A) - e, np.sqrt(1 - e**2) * np.sin(A)
            v = linear(np.column_stack([D, X * c, X * s, Y * c, Y * s]), y, w, k)[1][~mask]
            v0 = linear(D, y, w, k)[1][~mask]
            ratios.append(np.linalg.norm(v) / np.linalg.norm(v0))
            stable += int(abs(r["P"] / b["P"] - 1) < 0.1)
            amps.append(abs(r["a"] / b["a"] - 1))
        except (ValueError, ArithmeticError, np.linalg.LinAlgError):
            failed += 1
    out.update(
        stable=stable,
        predict_wins=sum(v < 1 for v in ratios),
        worst_ratio=max(ratios, default=np.nan),
        max_da=max(amps, default=np.nan),
        split_fail=failed,
    )
    return out


def fit_dr4(
    t_ast_yr,
    psi,
    plx_factor,
    ast_obs,
    formal_error,
    transit_id,
    *,
    source_id,
    g_mag,
    bp_rp,
    parallax_bias_mas=None,
    pull_mas=None,
    perspective=None,
    gate4=False,
    verify=True,
):
    """Search one star's standard, single-peak Gaia DR4 transits.

    Pass years from J2017.5 (TCB), scan angles in radians, parallax factors,
    positions in mas and formal errors in mas before applying k. Supply exact
    integer transit IDs. Optional pull_mas maps each transit ID to a predicted
    shift in mas. The fit estimates its amplitude at each trial period.
    Supply perspective_inputs from gaiamock.dr4.epochs if appropriate.
    The screen is experimental. See docs/resolved.md for the returned checks.
    """
    sid = _identifier(source_id)
    ids = np.asarray([_identifier(i) for i in transit_id], dtype=np.int64)
    n = len(ids)
    if n < 20 or len(set(ids)) != n:
        raise ValueError("Need at least 20 distinct transits")
    raw = [np.asarray(a, dtype=float) for a in (t_ast_yr, psi, plx_factor, ast_obs, formal_error)]
    if any(a.shape != (n,) or not np.isfinite(a).all() for a in raw) or np.any(raw[-1] <= 0):
        raise ValueError("Supply aligned, finite vectors with positive formal errors")
    if not np.isfinite(g_mag) or (g_mag < 6) != bool(gate4):
        raise ValueError("Use gate-4 reductions for G < 6 and standard reductions otherwise")
    order = np.argsort(raw[0], kind="stable")
    t, p, f, y, w = [a[order] for a in raw]
    if cat.visibility_periods(t) < 12:
        raise ValueError("Need 12 visibility periods")
    col = np.nan if bp_rp is None else float(bp_rp)
    bias = np.nan if parallax_bias_mas is None else float(parallax_bias_mas)
    bias, filled = cat.fill_parallax_bias(bias, g_mag, col)
    k, origin = cat.k_for_fit(g_mag, col)
    w *= k
    applied = False
    if perspective is not None:
        corr = epochs.perspective_correction(t, p, f, **perspective)
        if not np.isfinite(corr).all():
            raise ValueError("Invalid perspective correction")
        if cat.perspective_dchi2(t, p, f, corr, w) > cat.PERSPECTIVE_DCHI2_MIN:
            y -= corr
            applied = True
    data = (t, p, f, y, w)
    H = np.zeros(n)
    if pull_mas is not None:
        lookup = {_identifier(i): float(v) for i, v in pull_mas.items()}
        if set(lookup) != set(ids) or len(pull_mas) != n:
            raise ValueError("Supply one shift per transit ID")
        H = np.array([lookup[i] for i in ids[order]])
        if not np.isfinite(H).all():
            raise ValueError("Invalid predicted shift")
    T = tpl.field_template(t, ids[order], col)
    E, lo, info = select(data, T, H, bias)
    b, m, pred, null = search(data, E, lo)
    pi = b["pi"] - bias
    fm = float(cat.mass_function(b["a"], b["P"], pi))
    screen = bool(
        b["ok"] and pi > 0 and g_mag + 5 * np.log10(b["pi"] / 100) < 22 and info["tri"] > 1.30
    )
    b.update(source_id=sid, partial=b["P"] > 1000, fm=fm)
    result = dict(
        source_id=sid,
        period_days=b["P"],
        eccentricity=b["e"],
        inclination_deg=b["inc"],
        a0_mas=b["a"],
        sigma_a0_mas=b["sa"],
        sigma_period_days=b["sP"],
        parallax_fitted_mas=b["pi"],
        parallax_corrected_mas=pi,
        sigma_parallax_mas=b["spi"],
        mass_function_msun=fm,
        chi2=b["chi"],
        reduced_chi2=b["red"],
        n_parameters=b["kpar"],
        n_epochs=b["n"],
        k=k,
        k_origin=origin,
        bias_mas=bias,
        bias_filled=filled,
        perspective_corrected=applied,
        template_z=info["z"],
        template_alpha=b.get("alpha"),
        neighbor_amplitude=b.get("light"),
        period_floor_days=lo,
        scan_delta_bic=b["dbic3"] if b["partial"] else b["dbic"],
        runner_up_days=b["alt"],
        delta_chi2_alt=b["gap"],
        covariance_valid=b["cov_valid"],
        screen_pass=screen,
        review=bool(screen and b["red"] >= 1.5),
        scan_window=any(l < b["P"] < u for l, u in cat.SCAN_WINDOWS),
        weak_parallax=not b["pi"] / b["spi"] > max(5, 500 * b["P"] ** (-2 / 3)),
        mask=m[np.argsort(order)],
        residual_mas=(y - pred)[np.argsort(order)],
        checks=None,
    )
    if "light" in E:
        ordinary = search(data, {key: value for key, value in E.items() if key != "light"}, lo, m)[
            0
        ]
        result.update(
            ordinary_period_days=ordinary["P"],
            ordinary_reduced_chi2=ordinary["red"],
            neighbor_delta_bic=ordinary["chi"] - b["chi"] - np.log(m.sum()),
        )
    if verify and screen:
        result["checks"] = check(data, T, H, dict(bias=bias), b, m)
    return result

"""Short-period candidates with an optional simultaneous neighbor fit."""
import ctypes as ct
import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_resolved import _component, _identifier, ResolvedComponent


def _backend():
    lib = gm.read_in_C_functions()
    ptr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    lib.gm3_joint_search.argtypes = [ptr] * 7 + [ct.c_int]
    lib.gm3_joint_search.restype = None
    return lib, ptr


def xy(t, q):
    P, h, e = q
    M = (2 * np.pi * 365.25 * t / P - h + np.pi) % (2 * np.pi) - np.pi
    E = M + 0.85 * e * np.sign(M)
    for _ in range(12):
        E -= (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return np.cos(E) - e, np.sqrt(1 - e * e) * np.sin(E)


def _fit(arr, T, clip=True):
    lib, ptr = _backend()
    t, p, f, y, w = map(np.asarray, arr)
    s, c = np.sin(p), np.cos(p)
    n = len(t)
    D = np.c_[s, s * t, c, c * t, f]
    T = np.asarray(T, float)
    if np.max(abs(T)) > 1e-10 and np.linalg.matrix_rank(np.c_[D, T]) == 6:
        D = np.c_[D, T]
    else:
        T = np.zeros(n)
    k = D.shape[1] + 7
    if n <= k:
        return dict(P=np.nan, passed=False, reason="insufficient")

    def H(q):
        X, Y = xy(t, q)
        return np.c_[D, s * X, s * Y, c * X, c * Y]

    keep = np.ones(n, bool)
    if clip:
        mask = np.ones(n, np.int32)
        lib.gm3_profile_mask.argtypes = [ptr] * 5 + [
            ct.c_int,
            np.ctypeslib.ndpointer(dtype=np.int32),
        ]
        lib.gm3_profile_mask.restype = None
        lib.gm3_profile_mask(
            *[np.ascontiguousarray(z, dtype=float) for z in arr], n, mask
        )
        keep = mask.astype(bool)

    def solve(M):
        A = M[keep] / w[keep, None]
        z = y[keep] / w[keep]
        m = np.linalg.lstsq(A, z, rcond=None)[0]
        return m, np.sum((A @ m - z) ** 2)

    for rep in range(6):
        if keep.sum() <= k or np.linalg.matrix_rank(D[keep]) < D.shape[1]:
            return dict(passed=False, reason="insufficient independent rows")
        r = np.full(8, np.nan)
        lib.gm3_joint_search(
            *[np.ascontiguousarray(z[keep], dtype=float) for z in [t, p, f, y, w, T]],
            r,
            int(sum(keep))
        )
        if not np.all(np.isfinite(r[:4])):
            return dict(passed=False, reason="search failed")
        q = r[:3]
        m, chi = solve(H(q))
        if not np.isclose(chi, r[3], rtol=2e-5, atol=1e-4):
            raise ValueError(("joint objective mismatch", r[3], chi))
        if not clip or rep == 5:
            break
        z = np.abs((H(q) @ m - y) / w)
        ok = z < 4 * max(1.0, 1.4826 * np.median(z[keep]))
        if sum(ok) < 20:
            ok[:] = True
        if rep == 4 or (np.array_equal(ok, keep) and sum(~ok) > 3):
            if sum(~keep) <= 3:
                break
            keep[:] = True
            clip = False
            continue
        if np.array_equal(ok, keep):
            break
        keep = ok
    nk = sum(keep)
    chi5 = solve(D[:, :5])[1] / (nk - 5)
    P, h, e = q
    # Dimensionless perturbations to preserve phase accuracy at short periods
    dq = np.array([1e-6 * P * P / (365.25 * np.ptp(t)), 1e-6, min(1e-6, (1 - e) * 0.1)])
    J = (
        np.c_[
            H(q),
            np.column_stack(
                [
                    (H(q + v) @ m - H(q - v) @ m) / (2 * v[i])
                    for i, v in enumerate(np.diag(dq))
                ]
            ),
        ][keep]
        / w[keep, None]
    )
    U, S, V = np.linalg.svd(J, full_matrices=False)
    if S[-1] <= 1e-12 * S[0]:
        return dict(P=P, passed=False, reason="singular covariance")
    cov = (V.T / S**2) @ V
    left, axes, right = np.linalg.svd(m[-4:].reshape(2, 2))
    a = axes[0]
    g = np.outer(left[:, 0], right[0]).ravel()
    sa = np.sqrt(max(g @ cov[-7:-3, -7:-3] @ g, 0))
    sp = np.sqrt(cov[4, 4])
    sP = np.sqrt(cov[-3, -3])
    X = D
    db = np.inf
    for l in [3, 5, 7, 9]:
        X = np.c_[X, np.sin(l * p), np.cos(l * p)]
        db = min(db, solve(X)[1] - chi + (X.shape[1] - k) * np.log(nk))
    alt = r[4]
    gap = r[7] - chi
    rc = chi / (nk - k)
    passed = bool(
        chi5 > 1.3
        and 1.0001 < P < 9999
        and e < 0.9899
        and a > 5 * sa > 0
        and m[4] > 5 * sp > 0
        and rc < 1.5
        and db >= 10
        and db + gap >= 90
        and (gap >= 5 or abs(alt - P) < 3 * sP)
        and S[-1] > 1e-12 * S[0]
    )
    return dict(
        removed_indices=np.flatnonzero(~keep),
        dof=int(nk - k),
        chi5=chi5,
        P=P,
        h=h,
        e=e,
        plx=m[4],
        sp=sp,
        a=a,
        sa=sa,
        sP=sP,
        amp=m[5] if k == 13 else 0,
        chi=rc,
        clip=n - nk,
        bic=db,
        gap=gap,
        alt=alt,
        passed=passed,
        raw=np.sum(((H(q) @ m - y) / w) ** 2) / (n - k),
        B=m[-4],
        G=m[-3],
        A=m[-2],
        F=m[-1],
    )


def fit_short_period(
    component: ResolvedComponent, *, parallax_bias_mas=None, clip=True
):
    """Screen one star for a 1–100 day orbit. Supply calibrated AL errors in mas.

    Keep a passing ordinary solution at any period. Otherwise fit the neighbor
    amplitude together with the orbit. Indices refer to the original input rows.
    The optional bias is subtracted only for the derived mass function.
    """
    source = _identifier(component.source_id)
    rows = _component(component)
    order = np.argsort(rows[0], kind="stable")
    t, p, f, y, w, T = rows[:, order]
    if len(t) < 20 or np.count_nonzero(np.diff(t) * 365.25 > 4) < 11:
        raise ValueError("need at least 20 transits and 12 visibility periods")
    if (
        np.linalg.matrix_rank(
            np.c_[np.sin(p), np.sin(p) * t, np.cos(p), np.cos(p) * t, f]
        )
        < 5
    ):
        raise ValueError("degenerate astrometry")
    if parallax_bias_mas is not None and not np.isfinite(float(parallax_bias_mas)):
        raise ValueError("expected a finite parallax bias")

    def run(template):
        fit = _fit((t, p, f, y, w), template, clip)
        if "removed_indices" in fit:
            fit["removed_indices"] = order[fit["removed_indices"]].tolist()
        return fit

    ordinary = run(np.zeros_like(T))
    joint = None
    if not ordinary["passed"] and np.max(np.abs(T)) > 1e-10:
        joint = run(T)
    selected = ordinary if joint is None else joint
    result = dict(
        source_id=source,
        ordinary=ordinary,
        joint=joint,
        selected=selected,
        candidate=bool(selected["passed"] and 1 <= selected["P"] <= 100),
        parallax_bias_mas=parallax_bias_mas,
        f_phot_msun=None,
    )
    if parallax_bias_mas is not None and selected["passed"]:
        corrected = selected["plx"] - float(parallax_bias_mas)
        if corrected > 0:
            result["f_phot_msun"] = (selected["a"] / corrected) ** 3 / (
                selected["P"] / 365.25
            ) ** 2
    return result

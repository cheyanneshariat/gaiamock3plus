"""Hidden-tertiary cascade for Gaia DR4 epoch astrometry of unresolved stars.

The cascade looks for an inner photocenter orbit plus a second signal from a third body: an outer orbit, an
acceleration or a jerk. It then asks whether the inner orbit is real and how massive the outer companion must be.
It is the code path of the 11 Dec 2026 200 pc run (work/gm3p_vet_20261211, "v5"), collected in one module.

Steps (run_cascade):
  1. errors    epoch errors x k. For DR4 take k(G, BP-RP) from El-Badry et al. (2026); this module does not
               ship that grid. fill_parallax_bias() fills a missing parallax zero point from cell medians.
  2. models    steady motion, scan-angle harmonics, trends (acceleration, jerk, quartic), one orbit, one orbit
               + acceleration / jerk / quartic, two orbits, two orbits + acceleration; P = 1-1e4 d, e <= 0.99,
               fine period grid (10,000 trial periods) by default.
  3. repair    gaiamock_vetting.repair_two_orbit_fit on both two-orbit models (multi-start, seeded by the
               one-orbit fits), then cross-model refinement; the competing period pair and its chi2.
  4. select    best simpler and best extended model by BIC; screen chi2_nu(5 par) > 1.3, chi2_nu(one orbit) > 1.3,
               chi2_nu(selected) < 1.5; two-signal when Delta BIC > 10.
  5. held out  every fifth visit group withheld, all models refit on the rest, predictions scored on the held-out
               groups (screen passes only).
  6. outer     the inner orbit is subtracted; the outer orbit is importance-sampled (prior uniform in 1/P over
               [max(3 P_in, 30 d), max(5e4 d, 2.5 P_start)], e uniform, phase uniform) -> 3-sigma lower limit
               on f_M and on a dark outer mass M3.
  7. vet       gaiamock_vetting.vet_inner_orbit: Kareem's basic cuts, alternate period, scan-angle model,
               five-fold jackknife, scanning-law and parallax-significance flags.
  8. keep      keep_inner_orbit(): strict cuts, the competing-pair cut, a transit-count floor and the
               1-3 d rule (an RV, eclipse or ESA period is required below 3 d).
Independent checks: rv_period_check() (blind Gaia epoch-RV period search), rv_expected_dchi2() (is the orbit
RV-detectable), compare_periods() (eclipse-timing or ESA reference orbits).

Validation numbers and the regimes that fail: work/gm3p_vet_20261211/VALIDATION.md in the project folder.
"""
from dataclasses import replace
from math import lgamma

import numpy as np

from gaiamock3plus.gaiamock_orbits import ALData, SearchOptions, _fit_quality, fit_fixed, search_orbits
from gaiamock3plus.gaiamock_systems import fit_system
from gaiamock3plus.gaiamock_vetting import refine_from_orbits, repair_two_orbit_fit, vet_inner_orbit

KEYS = ("t_ast_yr", "psi", "plx_factor", "ast_obs", "ast_err")
CLOCK = {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}
PERIOD_BOUNDS = (1.0, 1.0e4)
TRENDS = ("baseline", "scan_angle", "acceleration", "acceleration_and_scan_angle", "jerk", "quartic")
SIMPLER = TRENDS + ("one_orbit", "one_orbit_and_scan_angle")
EXTRA = ("one_orbit_and_acceleration", "one_orbit_and_jerk", "one_orbit_and_quartic", "two_orbits",
         "two_orbits_and_acceleration")
TWO_SIGNAL = EXTRA
MOTION_ORDER = {"acceleration": 2, "jerk": 3, "acceleration_and_scan_angle": 2, "quartic": 3,
                "one_orbit_and_acceleration": 2, "one_orbit_and_jerk": 3, "one_orbit_and_quartic": 3,
                "two_orbits": 1, "two_orbits_and_acceleration": 2}
SCAN = {"scan_angle", "acceleration_and_scan_angle", "one_orbit_and_scan_angle"}

SCREEN_CHI2NU = (1.3, 1.3, 1.5)      # 5-parameter, one-orbit (both must exceed), selected model (must be below)
DBIC_TWO_SIGNAL = 10.0
DCHI2_ALT_MIN = 25.0
DBIC_SCAN_MIN = 10.0
DCHI2_PAIR_MIN = 25.0                # competing pair with another INNER period: RV purity 41% below, 85% above (v5)
MIN_TRANSITS = 30                    # below this no injected strong orbit survives and no real kept orbit is RV-confirmed
FEW_TRANSITS = 60                    # 30-59 transits: kept, flagged (purity ~75% against ~88% above)
SHORT_PERIOD_DAYS = 3.0              # below this an inner orbit needs an RV, eclipse or ESA period
CONFIRMATIONS = ("rv", "eclipses", "esa_sb1", "esa_orbit")

# Janssens et al. (2022) M_G - mass relation, piecewise in log M (main sequence, no extinction)
_JE = np.array([.02, .6, .87, 1.55, 1.8, 7.6, 15.55, 22.9, 57.95])
_JA = np.array([-7.23, -19.58, -9.41, -10.51, -6.83, -6.07, -4.22, -3.31])
_JB = np.array([6.85, 4.11, 4.73, 4.93, 4.00, 3.33, 1.12, -.12])


# ----------------------------------------------------------------------------------------------- inputs

def search_options(fine=True, **changes):
    """Search options of the 200 pc run: native backend, e <= 0.99, 10,000 (fine) or 1,800 trial periods."""
    settings = dict(backend="native", eccentricity_max=0.99, max_grid_size=10000 if fine else 1800)
    settings.update(changes)
    return replace(SearchOptions(), **settings)


def epoch_data(epoch, k=1.0):
    """ALData from a dict of epoch arrays (KEYS), sorted in time, with errors multiplied by k."""
    order = np.argsort(np.asarray(epoch["t_ast_yr"], float), kind="stable")
    arrays = [np.asarray(epoch[key], float)[order] for key in KEYS]
    arrays[-1] = arrays[-1] * float(k)
    return ALData(*arrays, time_reference=CLOCK), arrays


def parallax_bias_cells(G, bp_rp, bias, step=0.25, n_min=10):
    """Median parallax bias in step x step cells of (G, BP-RP), a G-only row, and the overall median, from stars
    with a measured bias (finite, nonzero). Input for fill_parallax_bias()."""
    G, c, b = (np.asarray(x, float) for x in (G, bp_rp, bias))
    ok = np.isfinite(G) & np.isfinite(b) & (b != 0)
    cells = dict(step=step, color={}, G={}, all=float(np.median(b[ok])))
    gk = np.floor(G / step) * step
    ck = np.floor(c / step) * step
    for table, key, m in (("color", lambda i: f"{gk[i]:.2f}_{ck[i]:.2f}", ok & np.isfinite(c)),
                          ("G", lambda i: f"{gk[i]:.2f}", ok)):
        groups = {}
        for i in np.flatnonzero(m):
            groups.setdefault(key(i), []).append(b[i])
        cells[table] = {k: float(np.median(v)) for k, v in groups.items() if len(v) >= n_min}
    return cells


def fill_parallax_bias(G, bp_rp, bias, cells):
    """(bias, source): the star's own bias if finite and nonzero, else the cell median in (G, BP-RP), the G-only
    row, or the overall median (El-Badry et al. 2026, Sect. 2.5 practice)."""
    if bias is not None and np.isfinite(bias) and bias != 0.0:
        return float(bias), "gaia_source"
    s = cells.get("step", 0.25)
    if np.isfinite(bp_rp):
        key = f"{np.floor(G / s) * s:.2f}_{np.floor(bp_rp / s) * s:.2f}"
        if key in cells["color"]:
            return cells["color"][key], "cell_median_G_bprp"
    key = f"{np.floor(G / s) * s:.2f}"
    if key in cells["G"]:
        return cells["G"][key], "cell_median_G"
    return cells["all"], "median_all"


# ----------------------------------------------------------------------------------------------- models

def with_quartic(data):
    t = data.t_ast_yr
    return replace(data, extra_columns={**(data.extra_columns or {}),
                                        "quartic_east_mas_yr4": t ** 4 * np.sin(data.psi) / 24,
                                        "quartic_north_mas_yr4": t ** 4 * np.cos(data.psi) / 24})


def valid(fit):
    return fit is not None and fit.valid and fit.optimizer_success and np.isfinite(fit.bic)


def fit_models(data, source_id=None, *, c_funcs=None, options=None, period_bounds=PERIOD_BOUNDS):
    """All models of the cascade. Returns {name: {'fit': OrbitFit, 'assessment': [...]}}."""
    options = options if options is not None else search_options()
    result = fit_system(data, source_id=source_id, max_orbits=2, period_bounds=period_bounds,
                        search_options=options, c_funcs=c_funcs)
    record = result["models"]
    q = with_quartic(data)
    record["quartic"] = {"fit": fit_fixed(q, motion_order=3, c_funcs=c_funcs), "assessment": []}
    s = search_orbits(q, period_bounds, n_orbits=1, motion_order=3, options=options, c_funcs=c_funcs)
    record["one_orbit_and_quartic"] = {"fit": s["best"], "assessment": s["period_assessment"]}
    return record


def describe(fit):
    if fit is None or not fit.valid or not fit.optimizer_success:
        return None
    return dict(periods=[o.period_days for o in fit.orbits], eccentricities=[o.eccentricity for o in fit.orbits],
                amplitudes=[p.get("a0_mas") for p in fit.orbit_parameters], chi2=fit.chi2,
                dof=int(fit.mask.sum()) - fit.n_parameters, bic=fit.bic, quality=_fit_quality(fit))


def model_stats(name, model):
    s = describe(model["fit"])
    if s is None:
        return None
    s["reduced_chi2"] = s["chi2"] / s["dof"]
    s["assessment"] = [{k: a.get(k) for k in ("status", "period_days", "reported_period_days", "reasons", "al_support")}
                       for a in model["assessment"]]
    s["parallax_mas"] = model["fit"].parameters["parallax_mas"]
    s["motion_derivatives"] = {k: v for k, v in model["fit"].parameters.items()
                               if k.startswith(("acceleration_", "jerk_", "quartic_"))}
    return s


def best(group, record):
    return min((n for n in group if n in record and valid(record[n]["fit"])), key=lambda n: record[n]["fit"].bic)


def seed_orbits(record):
    """Orbits of the best one-orbit fits (plain and with acceleration): prewhitening seeds for the repair."""
    seeds = []
    for name in ("one_orbit", "one_orbit_and_acceleration"):
        if name in record and valid(record[name]["fit"]) and len(record[name]["fit"].orbits) == 1:
            o = record[name]["fit"].orbits[0]
            if all(abs(np.log(o.period_days / s.period_days)) > 0.01 for s in seeds):
                seeds.append(o)
    return tuple(seeds)


def repair_models(data, record, *, c_funcs=None, options=None, period_bounds=PERIOD_BOUNDS):
    """Repair both two-orbit models in place (multi-start, seeded by the one-orbit fits), then refine each from the
    other model's orbits; track the best competing period pair. Returns {model: info}."""
    p_min, p_max = period_bounds
    names = [n for n in ("two_orbits", "two_orbits_and_acceleration") if n in record and valid(record[n]["fit"])]
    seeds, rep = seed_orbits(record), {}
    for name in names:
        try:
            f1, info = repair_two_orbit_fit(data, record[name]["fit"], motion_order=MOTION_ORDER[name], p_min=p_min,
                                            p_max=p_max, seeds=seeds, c_funcs=c_funcs, options=options)
        except Exception as exc:                      # kept as a failed repair, never dropped
            f1, info = None, dict(repaired=False, reason=repr(exc)[:200])
        rep[name] = info
        if info.get("repaired") and valid(f1):
            record[name]["fit"] = f1
    if len(names) == 2:
        orbits = {n: tuple(record[n]["fit"].orbits) for n in names}
        for name, other in (names, names[::-1]):
            try:
                f1, better = refine_from_orbits(data, record[name]["fit"], orbits[other],
                                                motion_order=MOTION_ORDER[name], p_max=p_max, c_funcs=c_funcs,
                                                options=options)
            except Exception:
                f1, better = None, False
            if better and valid(f1):
                old = (rep[name].get("chi2_repaired", rep[name].get("chi2_input")),
                       rep[name].get("P_repaired", rep[name].get("P_input")))
                record[name]["fit"] = f1
                rep[name].update(cross=True, chi2_cross=float(f1.chi2_al),
                                 P_cross=sorted(float(o.period_days) for o in f1.orbits))
                new = np.array(rep[name]["P_cross"])
                alts = [(c, P) for c, P in (old, (rep[name].get("chi2_alt_pair"), rep[name].get("P_alt_pair")))
                        if c is not None and P is not None
                        and np.max(np.abs(np.log(np.array(sorted(P)) / new))) > 0.05]
                c, P = min(alts, key=lambda a: a[0]) if alts else (None, None)
                rep[name].update(chi2_alt_pair=c, P_alt_pair=P)
    return rep


def _predict_heldout(name, fit, full, train, c_funcs):
    data = with_quartic(full) if name.endswith("quartic") else full
    replay = fit_fixed(data, fit.orbits, motion_order=MOTION_ORDER.get(name, 1),
                       scan_harmonics=(3, 5) if name in SCAN else (), mask=train, c_funcs=c_funcs)
    if not replay.valid:
        return None
    resid = (full.ast_obs - replay.predicted_al_mas)[~train]
    return dict(chi2=float(np.sum((resid / full.ast_err[~train]) ** 2)), rms_mas=float(np.sqrt(np.mean(resid ** 2))),
                n=int(len(resid)))


def holdout_check(data, arrays, selected, scores, source_id=None, *, c_funcs=None, options=None,
                  period_bounds=PERIOD_BOUNDS, template=None, fold=2, repair=False):
    """Withhold every fifth visit group (gaps > 0.5 d), refit all models on the rest and score predictions.
    Passes when the training data select the same extended model with periods within 10%."""
    from .unresolved import _select
    group = np.cumsum(np.r_[0, np.diff(data.t_ast_yr) * 365.25 > 0.5])
    train = group % 5 != fold
    if train.all() or not train.any():
        raise ValueError("empty training or prediction split")
    data, selection = _select(data, template, train)
    columns = {name: values[train] for name, values in (data.extra_columns or {}).items()}
    trained = ALData(*(v[train] for v in arrays), time_reference=CLOCK, extra_columns=columns or None)
    rec = fit_models(trained, source_id, c_funcs=c_funcs, options=options, period_bounds=period_bounds)
    if repair:
        repair_models(trained, rec, c_funcs=c_funcs, options=options, period_bounds=period_bounds)
    alt, win = best(SIMPLER, rec), best(EXTRA, rec)
    loss = {k: _predict_heldout(k, rec[k]["fit"], data, train, c_funcs)
            for k in dict.fromkeys((alt, "one_orbit", win, selected)) if k in rec and valid(rec[k]["fit"])}
    p_full, p_train = scores[selected]["periods"], describe(rec[win]["fit"])["periods"]
    match = len(p_full) == len(p_train) and bool(np.all(abs(np.sort(p_train) / np.sort(p_full) - 1) < 0.10))
    result = dict(alternative=alt, winner=win, loss=loss, same_model=selected == win, periods_match=match,
                  passed=bool(selected == win and match))
    if repair or template is not None:
        extended, simple = loss.get(selected), loss.get(alt)
        delta = simple["chi2"] - extended["chi2"] if simple and extended else None
        result.update(fold=fold, calibration=selection, training_periods=sorted(p_train),
                      prediction_delta_chi2=delta)
    return result


# ----------------------------------------------------------------------------------------------- outer mass

def m1_from_absolute_g(mg):
    """Main-sequence mass [Msun] from M_G (Janssens et al. 2022); NaN outside the relation."""
    if not np.isfinite(mg):
        return np.nan
    m = 10 ** ((mg - _JB) / _JA)
    b = np.clip(m, _JE[:-1], _JE[1:])
    return float(b[np.argmin(np.abs(_JA * np.log10(b) + _JB - mg))])


def m3_from_fm(fm, host):
    """Minimum dark companion mass [Msun] (edge-on) solving M3^3 / (host + M3)^2 = f_M."""
    if not np.isfinite(fm) or fm <= 0 or not np.isfinite(host):
        return 0.0 if np.isfinite(host) else np.nan
    if fm > 1e3:
        return np.inf
    from scipy.optimize import brentq
    return float(brentq(lambda m: m ** 3 / (host + m) ** 2 - fm, 1e-8, 1e5))


def _kepler_xy(t_yr, P, phi, e, c_funcs):
    """X = cos E - e, Y = sqrt(1 - e^2) sin E at mean anomaly M = 2 pi t[d] / P - phi (gaiamock's phi_p)."""
    from gaiamock3plus.gaiamock import solve_kepler_eqn_on_array
    M = 2 * np.pi * t_yr * 365.25 / P - phi
    E = solve_kepler_eqn_on_array(M=M, ecc=e, c_funcs=c_funcs)
    return np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)


def orbit_design(t_yr, psi, pf, P, phi, e, c_funcs):
    """AL design matrix of gaiamock's nine linear parameters (ra_off, pmra, dec_off, pmdec, parallax, B, G, A, F)."""
    X, Y = _kepler_xy(t_yr, P, phi, e, c_funcs)
    s, c = np.sin(psi), np.cos(psi)
    return np.column_stack([s, t_yr * s, c, t_yr * c, pf, X * s, Y * s, X * c, Y * c])


def a0_from_thiele_innes(A, B, F, G):
    u = (A ** 2 + B ** 2 + F ** 2 + G ** 2) / 2
    v = A * G - B * F
    return np.sqrt(u + np.sqrt(np.maximum((u + v) * (u - v), 0)))


def _lnlike(arrays, P, phi, e):
    from gaiamock3plus.gaiamock import get_astrometric_likelihoods_worker
    t, psi, pf, y, err = arrays
    return get_astrometric_likelihoods_worker(t, psi, pf, y, err, (np.asarray(P, float), np.asarray(e, float),
                                                                    np.asarray(phi, float)))


def _wrap(x):
    return (x + np.pi) % (2 * np.pi) - np.pi


def _t_logpdf(x, centers, Ls, nu=4.0):
    """log of an equal-weight mixture of 3-D Student-t kernels at points x (n, 3). Ls: one Cholesky factor per
    centre (or a single shared one). The third coordinate is a phase, compared at its nearest image."""
    Ls = np.broadcast_to(Ls, (len(centers), 3, 3)) if np.ndim(Ls) == 2 else np.asarray(Ls)
    Lis = np.linalg.inv(Ls)
    logdet = 2 * np.sum(np.log(np.diagonal(Ls, axis1=1, axis2=2)), axis=1)
    const = lgamma((nu + 3) / 2) - lgamma(nu / 2) - 1.5 * np.log(nu * np.pi) - 0.5 * logdet
    out = np.full(len(x), -np.inf)
    for a in range(0, len(x), 20000):
        d = x[a:a + 20000, None, :] - centers[None, :, :]
        d[..., 2] = _wrap(d[..., 2])
        z = np.einsum("kij,nkj->nki", Lis, d)
        lp = const[None, :] - (nu + 3) / 2 * np.log1p(np.sum(z ** 2, -1) / nu)
        out[a:a + 20000] = np.logaddexp.reduce(lp, axis=1) - np.log(len(centers))
    return out


def _local_factors(X, p, centers, cov, h=0.25, floor=0.05):
    """Cholesky factors of local weighted covariances around each centre (weights p times a Gaussian of width h
    in the metric of the global covariance), so that separate period modes get their own narrow kernels."""
    Lg = np.linalg.cholesky(cov)
    Lgi = np.linalg.inv(Lg)
    out = []
    for c in centers:
        d = X - c
        d[:, 2] = _wrap(d[:, 2])
        k = p * np.exp(-0.5 * np.sum((d @ Lgi.T) ** 2, 1) / h ** 2)
        local = (h ** 2) * cov
        if k.sum() > 0 and _ess(k) >= 10:
            local = np.cov(d.T, aweights=k) + (floor * h) ** 2 * cov
        out.append(np.linalg.cholesky(local + np.diag([1e-14, 1e-10, 1e-8])))
    return np.array(out)


def _ess(w):
    return float(w.sum() ** 2 / np.sum(w ** 2)) if w.sum() > 0 else 0.0


def _wquantile(x, w, q):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(np.interp(q * c[-1], c, x[o]))


def outer_mass_limit(t_yr, psi, pf, y, err, *, P_in, start, c_funcs, parallax_bias=0.0, seed=0, stab=3.0,
                     p_lo_min=30.0, p_hi_min=5.0e4, n_prior=100000, n_round=20000, n_centers=30, ess_min=3000,
                     max_rounds=8, n_resample=8000, n_lin=3, e_max=0.99):
    """Posterior of a single outer Keplerian on AL residuals y (inner orbit removed), and the 3-sigma lower limit
    of its mass function f_M = (a0 / parallax)^3 / P_yr^2 with the parallax bias subtracted.

    Prior: uniform in 1/P over [P_lo, P_hi], P_lo = max(stab P_in, p_lo_min), P_hi = max(p_hi_min, 2.5 P_start);
    e uniform on [0, e_max); phase uniform. Likelihood exp(-chi2 / 2) at the best nine linear parameters
    (gaiamock.get_astrometric_likelihoods_worker). Importance sampling: prior draws, a Student-t kernel at the start
    solution, then adaptive rounds of Student-t kernels on weight-resampled centres until the effective sample size
    reaches ess_min (each kernel has the local weighted covariance around its centre, so separate period modes are
    sampled); every draw is weighted by prior x likelihood / (mixture of all proposals used). sampler_ok is False when
    the effective sample size stays below 0.3 ess_min: then the limit is not reliable. Then n_resample
    draws are resampled and the linear parameters drawn n_lin times each from their Gaussian at fixed (P, e, phase).
    start = (P, e, tp_days, chi2) of the best single Keplerian (tp relative to the reference epoch)."""
    rng = np.random.default_rng(int(seed) % (2 ** 63))
    arrays = [np.ascontiguousarray(v, float) for v in (t_yr, psi, pf, y, err)]
    P0, e0, tp0, chi20 = start
    P_lo = max(stab * float(P_in), p_lo_min) if np.isfinite(P_in) else p_lo_min
    P_hi = max(p_hi_min, 2.5 * P0)
    f_lo, f_hi = 1 / P_hi, 1 / P_lo
    span = np.ptp(arrays[0]) * 365.25
    log_prior = -np.log((f_hi - f_lo) * e_max * 2 * np.pi)

    def in_support(x):
        return (x[:, 0] >= f_lo) & (x[:, 0] <= f_hi) & (x[:, 1] >= 0) & (x[:, 1] < e_max)

    def evaluate(x):
        ok = in_support(x)
        ln = np.full(len(x), -np.inf)
        if ok.any():
            ln[ok] = _lnlike(arrays, 1 / x[ok, 0], np.mod(x[ok, 2], 2 * np.pi), x[ok, 1])
        return ln

    proposals = []                                    # (n, kind, centers, L)
    X = np.column_stack([rng.uniform(f_lo, f_hi, n_prior), rng.uniform(0, e_max, n_prior),
                         rng.uniform(0, 2 * np.pi, n_prior)])
    proposals.append((n_prior, "prior", None, None))
    LN = evaluate(X)
    f0, phi0 = 1 / P0, np.mod(2 * np.pi * tp0 / P0, 2 * np.pi)
    if f_lo <= f0 <= f_hi:
        L0 = np.diag([0.2 / span, 0.1, 0.3])
        Z = np.array([f0, min(e0, e_max - 1e-3), phi0]) + (L0 @ rng.standard_t(4.0, (3, n_round))).T
        proposals.append((n_round, "t", np.array([[f0, min(e0, e_max - 1e-3), phi0]]), L0))
        X, LN = np.vstack([X, Z]), np.r_[LN, evaluate(Z)]

    def weights():
        n_tot = sum(p[0] for p in proposals)
        logq = np.full(len(X), -np.inf)
        for n, kind, cen, L in proposals:
            lq = np.where(in_support(X), log_prior, -np.inf) if kind == "prior" else _t_logpdf(X, cen, L)
            logq = np.logaddexp(logq, np.log(n / n_tot) + lq)
        lw = np.where(np.isfinite(LN), LN + log_prior - logq, -np.inf)
        return np.exp(lw - np.max(lw))

    w = weights()
    rounds = 0
    while _ess(w) < ess_min and rounds < max_rounds:
        p = w / w.sum()
        idx = rng.choice(len(X), n_centers, p=p)
        cen = X[idx]
        m = np.average(X, axis=0, weights=p)
        d = X - m
        d[:, 2] = _wrap(X[:, 2] - np.angle(np.sum(p * np.exp(1j * X[:, 2]))))
        cov = np.cov(d.T, aweights=p) + np.diag([1e-12, 1e-8, 1e-6])
        Ls = _local_factors(X, p, cen, cov)
        pick_c = rng.integers(0, n_centers, n_round)
        Z = cen[pick_c] + np.einsum("nij,jn->ni", Ls[pick_c], rng.standard_t(4.0, (3, n_round)))
        proposals.append((n_round, "t", cen, Ls))
        X, LN = np.vstack([X, Z]), np.r_[LN, evaluate(Z)]
        w = weights()
        rounds += 1
    ess = _ess(w)
    i_best = int(np.argmax(np.where(np.isfinite(LN), LN, -np.inf)))
    pick = rng.choice(len(X), n_resample, p=w / w.sum())
    t, psi_, pf_, yy, ee = arrays
    P_d, fm, a0s, plxs, ecc = [], [], [], [], []
    for i in pick:
        P, e, phi = 1 / X[i, 0], X[i, 1], np.mod(X[i, 2], 2 * np.pi)
        D = orbit_design(t, psi_, pf_, P, phi, e, c_funcs) / ee[:, None]
        cov = np.linalg.inv(D.T @ D)
        cov = 0.5 * (cov + cov.T)
        mu = cov @ (D.T @ (yy / ee))
        draws = rng.multivariate_normal(mu, cov, n_lin, method="eigh", check_valid="ignore")
        a0 = a0_from_thiele_innes(draws[:, 7], draws[:, 5], draws[:, 8], draws[:, 6])
        plx = draws[:, 4] - parallax_bias
        f = np.where(plx > 0, (a0 / np.where(plx > 0, plx, 1)) ** 3 / (P / 365.25) ** 2, np.inf)
        P_d += [P] * n_lin
        ecc += [e] * n_lin
        fm += list(f)
        a0s += list(a0)
        plxs += list(plx)
    P_d, fm, a0s, plxs, ecc = (np.asarray(v) for v in (P_d, fm, a0s, plxs, ecc))
    W = np.ones(len(fm))
    q = {f"fm_q{k}": _wquantile(fm, W, v) for k, v in (("00135", 0.00135), ("02275", 0.02275), ("16", .16),
                                                        ("50", .5), ("84", .84))}
    a16, a50, a84 = (np.percentile(a0s, x) for x in (16, 50, 84))
    return dict(P_lo=P_lo, P_hi=P_hi, P_start=P0, e_start=e0, chi2_start=chi20, ess=ess, n_draws=int(len(X)),
                n_rounds=rounds, sampler_ok=bool(ess >= 0.3 * ess_min), P_max_like=float(1 / X[i_best, 0]),
                chi2_max_like=float(-2 * LN[i_best]), a0_over_error=float(a50 / max(0.5 * (a84 - a16), 1e-12)), **q,
                P_q00135=float(np.percentile(P_d, 0.135)), P_q16=float(np.percentile(P_d, 16)),
                P_q50=float(np.percentile(P_d, 50)), P_q84=float(np.percentile(P_d, 84)),
                e_q50=float(np.median(ecc)), a0_q50=float(a50), frac_P_at_lo=float(np.mean(P_d < 1.2 * P_lo)),
                frac_plx_nonpos=float(np.mean(plxs <= 0)))


def outer_stage(data, fit, *, G, parallax_bias=0.0, c_funcs=None, options=None, seed=0, **sampler):
    """Outer-companion mass limit for a two-signal fit: subtract the inner (shortest-period) orbit, inflate errors so
    the adopted model has chi2_nu >= 1, find the best single Keplerian over [max(3 P_in, 30 d), 3e4 d], then sample.
    Host mass M1 from M_G (dark companions assumed); M3 limits for host M1 and for M1 + M2,in."""
    ops, orbs = list(fit.orbit_parameters), list(fit.orbits)
    i_in = int(np.argmin([o.period_days for o in orbs]))
    P_in, a0_in = float(orbs[i_in].period_days), float(ops[i_in]["a0_mas"])
    resid = np.asarray(data.ast_obs, float) - np.asarray(fit.orbit_al_mas[i_in], float)
    bias = float(parallax_bias) if np.isfinite(parallax_bias) else 0.0
    plx = float(fit.parameters["parallax_mas"]) - bias
    MG = G + 5 * np.log10(plx / 100) if plx > 0 else np.nan
    m1 = m1_from_absolute_g(MG)
    fm_in = (a0_in / plx) ** 3 / (P_in / 365.25) ** 2 if plx > 0 else np.nan
    m2_in = m3_from_fm(fm_in, m1) if np.isfinite(m1) else np.nan
    chi2nu = float(fit.chi2_al) / max(len(resid) - fit.n_parameters, 1)
    infl = float(np.sqrt(max(1.0, chi2nu)))
    err = np.asarray(data.ast_err, float) * infl
    rdata = ALData(data.t_ast_yr, data.psi, data.plx_factor, resid, err, time_reference=CLOCK)
    P_lo = max(3.0 * P_in, 30.0)
    s = search_orbits(rdata, (P_lo, 3.0e4), n_orbits=1, options=options, c_funcs=c_funcs)
    b = s["best"]
    if not valid(b):
        return dict(outer_status="start_fit_failed", P_in=P_in, m1=m1, MG=MG, plx_corr=plx)
    o = b.orbits[0]
    summ = outer_mass_limit(data.t_ast_yr, data.psi, data.plx_factor, resid, err, P_in=P_in,
                            start=(o.period_days, o.eccentricity, o.tp_days, float(b.chi2_al)), c_funcs=c_funcs,
                            parallax_bias=bias, seed=seed, **sampler)
    out = dict(outer_status="ok" if summ["sampler_ok"] else "low_ess", chi2nu_model=chi2nu, err_inflation=infl, P_in=P_in, a0_in=a0_in, fm_in=fm_in, m1=m1,
               m2_in=m2_in, MG=MG, plx_corr=plx, bias=bias, **summ)
    for tag, host in (("m1", m1), ("m1m2", m1 + (m2_in if np.isfinite(m2_in) else 0.0))):
        out[f"m3_3sig_{tag}"] = m3_from_fm(summ["fm_q00135"], host)
        out[f"m3_med_{tag}"] = m3_from_fm(summ["fm_q50"], host)
    return out


# ----------------------------------------------------------------------------------------------- decisions

def keep_inner_orbit(vet, n_transits, *, confirmed_by=None, dchi2_pair_min=DCHI2_PAIR_MIN, min_transits=MIN_TRANSITS,
                     few_transits=FEW_TRANSITS, short_period=SHORT_PERIOD_DAYS):
    """Decide whether to keep a vetted inner orbit.

    strict   basic cuts (chi2_nu < 3), jackknife >= 4/5, no scanning-law or parallax flag, dchi2_alt >= 25,
             dbic_scan >= 10 (gaiamock_vetting.gold).
    pair     no competing solution within dchi2_pair_min whose inner period differs by more than 5% (None = none
             found). A competing solution that changes only the outer period keeps the orbit and adds the reason
             'outer_period_ambiguous' (the outer-mass limit is then less secure).
    floor    n_transits >= min_transits.
    short    P_in < short_period needs confirmed_by in CONFIRMATIONS (RV period, eclipses, ESA orbit).
    Returns dict(keep, tier, reasons). tier: 'gold' (all), 'silver' (strict only: competing inner period),
    'needs_confirmation' (P_in < 3 d, otherwise gold or silver), 'rejected'. reasons lists every failed test;
    'few_transits' marks a kept orbit with fewer than few_transits transits."""
    reasons = []
    if not vet or vet.get("vet_status") != "ok":
        return dict(keep=False, tier="rejected", reasons=["not_vetted"])
    for key, ok in (("basic", vet.get("basic")), ("jackknife", vet.get("jackknife_pass")),
                    ("flag_scan_window", not vet.get("flag_scan_window")), ("flag_plx_sig", not vet.get("flag_plx_sig")),
                    ("dchi2_alt", (vet.get("dchi2_alt") or -np.inf) >= DCHI2_ALT_MIN),
                    ("dbic_scan", (vet.get("dbic_scan") or -np.inf) >= DBIC_SCAN_MIN)):
        if not ok:
            reasons.append(key)
    strict = not reasons
    if n_transits < min_transits:
        reasons.append("below_transit_floor")
    pair = vet.get("dchi2_alt_pair")
    close = pair is not None and np.isfinite(pair) and pair < dchi2_pair_min
    alt = vet.get("P_alt_pair")
    same_inner = bool(close and alt and np.isfinite(vet.get("P_in", np.nan))
                      and abs(np.log(min(alt) / vet["P_in"])) < 0.05)
    pair_ok = not close or same_inner
    if not pair_ok:
        reasons.append("competing_inner_period")
    elif close:
        reasons.append("outer_period_ambiguous")
    short = vet.get("P_in", np.inf) < short_period
    confirmed = confirmed_by in CONFIRMATIONS
    if short and not confirmed:
        reasons.append("short_period_unconfirmed")
    if not strict or n_transits < min_transits:
        tier = "rejected"
    elif short and not confirmed:
        tier = "needs_confirmation"
    else:
        tier = "gold" if pair_ok else "silver"
    if tier in ("gold", "silver") and n_transits < few_transits:
        reasons.append("few_transits")
    return dict(keep=tier in ("gold", "silver"), tier=tier, reasons=reasons)


# ----------------------------------------------------------------------------------------------- independent checks

def _rv_periodogram(x, y, w, B, f):
    """chi2 drop for a sinusoid at each frequency added to the baseline design B (exact linear least squares)."""
    Q, _ = np.linalg.qr(B * w[:, None])
    yw = y * w
    r0 = yw - Q @ (Q.T @ yw)
    out = np.empty(len(f))
    for a in range(0, len(f), 4000):
        ph = 2 * np.pi * np.outer(x, f[a:a + 4000])
        S = np.stack([np.sin(ph), np.cos(ph)], axis=-1) * w[:, None, None]
        S = S - np.einsum("nk,kfj->nfj", Q, np.einsum("nk,nfj->kfj", Q, S))
        Gm = np.einsum("nfi,nfj->fij", S, S)
        b = np.einsum("nfi,n->fi", S, r0)
        det = Gm[:, 0, 0] * Gm[:, 1, 1] - Gm[:, 0, 1] ** 2
        det = np.where(det > 1e-12, det, np.inf)
        out[a:a + 4000] = (Gm[:, 1, 1] * b[:, 0] ** 2 - 2 * Gm[:, 0, 1] * b[:, 0] * b[:, 1]
                           + Gm[:, 0, 0] * b[:, 1] ** 2) / det
    return out, float(r0 @ r0)


def rv_period_check(t_day, rv, rv_err, P_in, *, P_out=None, n_min=10, min_span=30.0, p_range=(0.5, 3000.0),
                    oversample=10, dchi2_min=25.0):
    """Blind period search of epoch RVs (clean RVs only; for Gaia DR4: rv_validity_flag, rv_invalid_reason = 0,
    outlier_status = 0, not rv_assumed_sb2). Baseline: a constant plus a sinusoid at P_out (if given) or a quadratic.
    Confirmed when the highest peak lies within 1/span in frequency of 1/P_in and lowers chi2 by more than dchi2_min."""
    x, y, e = (np.asarray(v, float) for v in (t_day, rv, rv_err))
    n = len(x)
    out = dict(n_rv=n, confirmed=False, P_rv=np.nan, dchi2_top=np.nan, span=float(np.ptp(x)) if n else 0.0)
    if n < n_min or out["span"] < min_span:
        return out
    w = 1 / e
    xs = (x - x.mean()) / 1000.0
    cols = [np.ones_like(x)]
    cols += ([np.sin(2 * np.pi * x / P_out), np.cos(2 * np.pi * x / P_out)] if P_out is not None and np.isfinite(P_out)
             else [xs, xs ** 2])
    B = np.vstack(cols).T
    span = out["span"]
    f = np.arange(1 / p_range[1], 1 / p_range[0], 1 / (oversample * span))
    pg, c0 = _rv_periodogram(x, y, w, B, f)
    i = int(np.argmax(pg))
    near = np.abs(f - 1 / P_in) <= 1 / span
    out.update(P_rv=float(1 / f[i]), dchi2_top=float(pg[i]), chi2_base=c0,
               dchi2_at_P_in=float(pg[near].max()) if near.any() else np.nan,
               confirmed=bool(abs(f[i] - 1 / P_in) <= 1 / span and pg[i] > dchi2_min))
    return out


def rv_expected_dchi2(a0_mas, parallax_mas, P_days, e, rv_err_kms, sin_i=0.5):
    """Expected chi2 drop of a sinusoid at the inner period, taking the photocenter orbit as the orbit of the luminous
    star (dark companion; a luminous companion raises K): K = 2 pi a1 sin i / (P sqrt(1 - e^2)), a1 = a0 / parallax.
    sin i = 0.5 is exceeded by 87% of isotropic orbits. An orbit with a value > 100 should be RV-detected."""
    AU_KM, DAY_S = 1.495978707e8, 86400.0
    K = 2 * np.pi * (a0_mas / parallax_mas) * AU_KM * sin_i / (P_days * DAY_S * np.sqrt(1 - min(e, 0.99) ** 2))
    return float(0.5 * K ** 2 * np.sum(1 / np.asarray(rv_err_kms, float) ** 2))


def compare_periods(P, P_ref, tolerance=0.10):
    """True when P agrees with a reference period (eclipse-timing outer orbit, ESA NSS orbit) within tolerance."""
    return bool(np.isfinite(P) and np.isfinite(P_ref) and abs(P / P_ref - 1) <= tolerance)


# ----------------------------------------------------------------------------------------------- driver

def run_cascade(epoch, *, k=1.0, source_id=None, G=np.nan, parallax_bias=0.0, c_funcs=None, fine=True,
                period_bounds=PERIOD_BOUNDS, options=None, holdout=True, outer=True, vet=True, confirmed_by=None,
                sampler=None, return_fits=False, template=None, supplementary=False, all_folds=False):
    """Run the cascade on one star. epoch: dict of KEYS arrays (AL positions and formal errors in mas, t in years
    from the DR4 reference epoch). k multiplies the errors. G and parallax_bias (mas, subtracted) enter the
    outer-mass stage. Optional template values (mas) follow the input order. With a template,
    the conditional outer-mass stage is disabled. Use sample_two_orbits instead.
    supplementary extends holdout checks up to reduced chi-square 2 without changing the
    primary cut. all_folds repeats training with orbit repair on all five visit splits.
    Set return_fits=True to retain predictions for plotting. By default returns a JSON-ready dict; exceptions inside optional stages are recorded, not raised."""
    from gaiamock3plus.gaiamock import read_in_C_functions
    c_funcs = c_funcs if c_funcs is not None else read_in_C_functions()
    options = options if options is not None else search_options(fine)
    from .unresolved import _prepare, _select, COLUMN
    data, arrays, template, calibration = _prepare(epoch, k, template)
    record = fit_models(data, source_id, c_funcs=c_funcs, options=options, period_bounds=period_bounds)
    repair = repair_models(data, record, c_funcs=c_funcs, options=options, period_bounds=period_bounds)
    scores = {name: model_stats(name, model) for name, model in record.items()}
    simpler, higher = best(SIMPLER, record), best(EXTRA, record)
    b5, b12 = scores["baseline"]["reduced_chi2"], scores["one_orbit"]["reduced_chi2"]
    gain = scores[simpler]["bic"] - scores[higher]["bic"]
    screen = bool(b5 > SCREEN_CHI2NU[0] and b12 > SCREEN_CHI2NU[1] and scores[higher]["reduced_chi2"] < SCREEN_CHI2NU[2])
    out = dict(source_id=source_id, n=len(arrays[0]), k=float(k), span_d=float(np.ptp(data.t_ast_yr) * 365.25),
               reduced_chi2_5=b5, reduced_chi2_12=b12, selected=higher, simpler=simpler, bic_gain=gain,
               thresholds_pass=screen, fit_models=scores, repair=repair)
    if return_fits:
        out["fits"] = {name: entry["fit"] for name, entry in record.items()}
    two_signal = higher in TWO_SIGNAL and gain > DBIC_TWO_SIGNAL
    out["two_signal"] = bool(two_signal)
    if calibration is not None:
        out["calibration"] = calibration
        for name, score in scores.items():
            if score is not None:
                score[COLUMN] = record[name]["fit"].parameters.get(COLUMN)
    review = (b5 > SCREEN_CHI2NU[0] and b12 > SCREEN_CHI2NU[1]
              and SCREEN_CHI2NU[2] <= scores[higher]["reduced_chi2"] < 2)
    if supplementary:
        out["supplementary"] = bool(review)
    if holdout and (screen or (supplementary and review)) and gain > 0 and scores[higher]["chi2"] < scores["one_orbit"]["chi2"]:
        checks = []
        for fold in (range(5) if all_folds else [2]):
            try:
                check = holdout_check(data, arrays, higher, scores, source_id, c_funcs=c_funcs, options=options,
                                      period_bounds=period_bounds, template=template, fold=fold,
                                      repair=all_folds or template is not None)
            except Exception as exc:
                check = dict(status="holdout_error", fold=fold, reason=repr(exc)[:300])
            checks.append(check)
        out["holdout"] = checks[2 if all_folds else 0]
        if all_folds:
            out["folds"] = checks
    if not two_signal:
        out["keep"] = dict(keep=False, tier="rejected", reasons=["not_two_signal"])
        return out
    fit = record[higher]["fit"]
    if outer and template is not None:
        out["outer"] = dict(outer_status="requires_joint_sampling")
    elif outer:
        try:
            out["outer"] = outer_stage(data, fit, G=G, parallax_bias=parallax_bias, c_funcs=c_funcs, options=options,
                                       seed=int(source_id) if str(source_id).isdigit() else 0, **(sampler or {}))
        except Exception as exc:
            out["outer"] = dict(outer_status="outer_error", reason=repr(exc)[:300])
    if vet:
        try:
            v = vet_inner_orbit(with_quartic(data) if higher.endswith("quartic") else data, fit,
                                motion_order=MOTION_ORDER[higher], p_min=period_bounds[0], p_max=period_bounds[1],
                                chi2nu_max=3.0, c_funcs=c_funcs, options=options,
                                fold_transform=None if template is None else
                                lambda subset, mask: _select(subset, template[mask])[0])
            alt = (repair.get(higher) or {}).get("chi2_alt_pair")
            v["dchi2_alt_pair"] = float(alt) - float(fit.chi2_al) if alt is not None else None
            v["P_alt_pair"] = (repair.get(higher) or {}).get("P_alt_pair")
        except Exception as exc:
            v = dict(vet_status="vet_error", reason=repr(exc)[:300])
        out["vet"] = v
        out["keep"] = keep_inner_orbit(v, out["n"], confirmed_by=confirmed_by)
    return out

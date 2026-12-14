"""Posterior orbit page for one Gaia astrometric binary, built only from gaiamock functions.

Money page for blended orbits: the gaiamock3+ posterior orbit page (gaiamock3plus-fit skill, 7 Dec 2026) with hooks for blended stars:
  resid_rows: the residual block compares two fits (list of dicts r, err, label, flag);
  rv_ref:     callable(t_yr_from_2017.5) -> reference RV curve (km/s, systemic 0), e.g. the DR4 SB1 orbit; each draw takes the sign
              closest to it;
  ref_Pe:     (P, e) of a reference orbit, marked on the f_M-P and e-P panels;
  extra_row:  callable(fig, subplotspec) for a third row of panels.
Everything else is unchanged.

Sampling (gaiamock native):
  1. Prior draws in (P, e, phi_p): gaiamock.generate_prior_samples (uniform in 1/P, e and phi_p).
  2. Profile likelihood of each draw: gaiamock.get_astrometric_likelihoods_worker (the C code solves the 9 linear terms).
  3. Rejection: keep a draw with probability exp(lnL - max lnL).
  4. For each kept draw, the 9 linear terms (position, proper motion, parallax, Thiele-Innes B, G, A, F) are drawn from
     their conditional Gaussian (same design matrix as the C code).
  5. If fewer than n_min draws survive (narrow posterior), the page uses gaiamock.mcmc_fit_with_thiele_innes_elements
     started at the best prior draw. The method used is returned and printed in the page footer-free summary dict.
Derived: a0, i, omega from gaiamock.get_Campbell_elements; f_M = (a0/plx)^3 / P_yr^2; dark-companion M2 from
gaiamock.get_companion_mass_from_mass_function; dark-companion RV curves from gaiamock.predict_radial_velocities.

Page (2 x 3, minimal text; Cheyanne's style: short titles, numbers in one corner box):
  photocentre orbit with posterior orbits | along-scan residuals (5-parameter and orbit) | f_M against P (colour e)
  CMD on the 100 pc reference (optional)  | predicted dark-companion RV curves           | e against P (colour log f_M)

Conventions (gaiamock): t years from J2017.5; psi scan angle [rad]; AL = dRA* sin psi + dDec cos psi;
M = 2 pi t_days / P - phi_p; dRA* = B X + G Y, dDec = A X + F Y.

    import posterior_orbit_page as POP
    res = POP.posterior_orbit_page(epochs=dict(t=t, psi=psi, pf=pf, obs=obs, err=err), source_id=sid,
                                   out_stem="figures/sid_posterior", G=12.8, bp_rp=3.0, A_V=1.36, m1=1.0)
Run with /usr/local/bin/python3 (Cheyanne's Mac) with the gaiamock checkout on sys.path or GAIAMOCK_DIR set.
"""
import os
import sys

import numpy as np
import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, os.environ.get("GAIAMOCK_DIR", os.path.dirname(os.path.abspath(__file__))))
from gaiamock3plus import gaiamock as gm  # noqa: E402

BLUE = "#1f78b4"
STAR = "#b2182b"
RC = {"font.family": "serif", "mathtext.fontset": "dejavuserif", "font.size": 12, "axes.labelsize": 13,
      "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 9, "xtick.direction": "in",
      "ytick.direction": "in", "xtick.top": True, "ytick.right": True}
REF_CMD = os.environ.get("GAIA_CMD_REF", "data/gaia_100pc_cleaned.parquet")
KMS = 4.740470446   # km/s per AU/yr


def _xy(t_yr, P, e, phi):
    """Normalised Thiele-Innes X, Y for arrays of epochs (rows) and samples (columns)."""
    M = 2 * np.pi * np.outer(t_yr, 1 / P) * 365.25 - phi
    E = M.copy()
    for _ in range(50):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)


def _design(ep, P, e, phi):
    """Design matrix for one (P, e, phi): columns in gaiamock order ra_off, pmra, dec_off, pmdec, plx, B, G, A, F."""
    X, Y = (a[:, 0] for a in _xy(ep["t"], np.atleast_1d(P), e, phi))
    s, c = np.sin(ep["psi"]), np.cos(ep["psi"])
    return np.column_stack([s, ep["t"] * s, c, ep["t"] * c, ep["pf"], X * s, Y * s, X * c, Y * c])


def _linear_draw(ep, P, e, phi, rng):
    D = _design(ep, P, e, phi) / ep["err"][:, None]
    cov = np.linalg.inv(D.T @ D)
    mu = cov @ D.T @ (ep["obs"] / ep["err"])
    return rng.multivariate_normal(mu, cov), mu


def sample_posterior(ep, n_prior=10 ** 7, P_range=(10, 1e4), n_min=500, n_keep=2000, seed=1, chunk=10 ** 6):
    """gaiamock rejection sampling with an MCMC fallback. Returns dict of posterior arrays and the method used."""
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    P, e, phi, lnL = [], [], [], []
    for k in range(0, int(n_prior), chunk):
        s = gm.generate_prior_samples(min(chunk, int(n_prior) - k), P_range=list(P_range))
        lnL.append(gm.get_astrometric_likelihoods_worker(ep["t"], ep["psi"], ep["pf"], ep["obs"], ep["err"], s))
        P.append(s[0]), e.append(s[1]), phi.append(s[2])
    P, e, phi, lnL = map(np.concatenate, (P, e, phi, lnL))
    best = np.nanargmax(lnL)
    keep = np.flatnonzero(rng.uniform(size=len(lnL)) < np.exp(lnL - lnL[best]))
    if len(keep) >= n_min:
        method = f"rejection sampling, {len(keep)} accepted of {int(n_prior):.0e}"
        keep = rng.choice(keep, min(n_keep, len(keep)), replace=False)
        lin = np.array([_linear_draw(ep, P[i], e[i], phi[i], rng)[0] for i in keep])
        Pk, ek, phik = P[keep], e[keep], phi[keep]
    else:
        _, mu = _linear_draw(ep, P[best], e[best], phi[best], rng)
        p0 = [mu[0], mu[2], mu[4], mu[1], mu[3], P[best], min(e[best], 0.98), phi[best], mu[7], mu[5], mu[8], mu[6]]
        c_funcs = gm.read_in_C_functions()
        sampler = gm.mcmc_fit_with_thiele_innes_elements(ep["t"], ep["psi"], ep["pf"], ep["obs"], ep["err"], c_funcs, p0)
        ch = sampler.get_chain(flat=True)
        ch = ch[rng.choice(len(ch), min(n_keep, len(ch)), replace=False)]
        method = f"gaiamock MCMC (rejection sampling accepted {len(keep)} of {int(n_prior):.0e})"
        Pk, ek, phik = ch[:, 5], ch[:, 6], ch[:, 7]
        # back to gaiamock linear order ra_off, pmra, dec_off, pmdec, plx, B, G, A, F
        lin = np.column_stack([ch[:, 0], ch[:, 3], ch[:, 1], ch[:, 4], ch[:, 2], ch[:, 9], ch[:, 11], ch[:, 8], ch[:, 10]])
    B, G, A, F = lin[:, 5], lin[:, 6], lin[:, 7], lin[:, 8]
    a0, Omega, w, inc = gm.get_Campbell_elements(A, B, F, G)
    plx = lin[:, 4]
    fm = (a0 / plx) ** 3 / (Pk / 365.25) ** 2
    ibest = np.argmin([_chi2(ep, Pk[j], ek[j], phik[j]) for j in range(len(Pk))])
    return dict(P=Pk, e=ek, phi=phik, lin=lin, a0=a0, inc=np.degrees(inc), w=w, plx=plx, fm=fm, ibest=ibest,
                method=method, lnL_best=float(lnL[best]), P_range=tuple(P_range))


def _chi2(ep, P, e, phi):
    D = _design(ep, P, e, phi)
    W = 1 / ep["err"]
    coef, *_ = np.linalg.lstsq(D * W[:, None], ep["obs"] * W, rcond=None)
    return float(np.sum(((ep["obs"] - D @ coef) * W) ** 2))


def _q(x):
    return np.nanpercentile(x, [16, 50, 84])


def _fmt(q, nd=2):
    return f"{q[1]:.{nd}f}$_{{-{q[1] - q[0]:.{nd}f}}}^{{+{q[2] - q[1]:.{nd}f}}}$"


def _fmt_sig(q, sig=2):
    """Median and 16-84% interval to `sig` significant figures of the smaller error. Wide intervals (>1 dex) are
    written as a range, which reads better than a huge asymmetric error."""
    lo, med, hi = q
    if lo > 0 and hi / lo > 10:
        def g(x):
            r = float(f"{x:.{sig}g}")
            return f"{r:.0f}" if 100 <= abs(r) < 1e6 else (f"{r:g}" if abs(r) >= 1e-3 else f"{r:.1e}")
        return f"{g(med)} ({g(lo)}–{g(hi)})"
    err = min(med - lo, hi - med)
    nd = max(0, sig - 1 - int(np.floor(np.log10(err)))) if err > 0 else 2
    return _fmt(q, nd)


def _log_ticks(ax):
    """Plain-number log ticks; label minor ticks only when the axis spans less than one decade."""
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    lo, hi = ax.get_ylim()
    if hi / lo < 10:
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    else:
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())


def _ref_cloud(ax, P, y, ref_post, key):
    """Gray reference posterior behind a P panel; x range covers both clouds (log axis if they differ by > 40 %)."""
    if ref_post is None:
        return
    rP, ry = np.asarray(ref_post["P"]), np.asarray(ref_post[key])
    ax.scatter(rP, ry, color="0.65", s=4, alpha=0.6, zorder=0, rasterized=True)
    lo, hi = min(np.min(P), np.min(rP)), max(np.max(P), np.max(rP))
    if hi / lo > 1.4:
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.05, hi * 1.05)
        nice = sorted(m * 10.0 ** k for k in range(0, 5) for m in (1, 1.5, 2, 3, 4, 5, 6, 8))
        ticks = [t for t in nice if lo / 1.05 <= t <= hi * 1.05]
        while len(ticks) > 5:
            ticks = ticks[::2]
        ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    else:
        pad = 0.04 * (hi - lo)
        ax.set_xlim(lo - pad, hi + pad)


def posterior_orbit_page(epochs, source_id, out_stem, G=None, bp_rp=None, A_V=None, m1=1.0, title=None,
                         rv_window_yr=None, post=None, parallax_bias_mas=0.0, fm_line=None, rvs=None,
                         plx_fixed=None, cmd_iso=None, resid_rows=None, rv_ref=None, ref_Pe=None,
                         extra_row=None, ref_post=None, **sample_kw):
    """Sample (unless post is given) and draw the page. Returns the posterior dict with quantiles added.
    plx_fixed=(plx, sigma) in mas (true parallax, e.g. a cluster's 1/d): f_M and M2 use draws of this parallax instead
    of the fitted one. The orbit is still sampled with a free parallax term (first-look approximation).
    cmd_iso=(bp_rp0, M_G0, label): optional dereddened isochrone drawn on the CMD panel.
    ref_post: a second posterior (dict with P, e, fm), e.g. the plain orbit without the neighbour model, drawn in gray behind
    the P-f_M and P-e panels."""
    ep = {k: np.asarray(v, float) for k, v in epochs.items()}
    post = post or sample_posterior(ep, **sample_kw)
    if parallax_bias_mas:   # corrected parallax = fitted - bias (Gaia sign convention); f_M and M2 use it
        post["plx"] = post["lin"][:, 4] - parallax_bias_mas
        post["fm"] = (post["a0"] / post["plx"]) ** 3 / (post["P"] / 365.25) ** 2
    if plx_fixed is not None:
        rng_px = np.random.default_rng(7)
        post["plx"] = rng_px.normal(plx_fixed[0], plx_fixed[1], len(post["a0"]))
        post["fm"] = (post["a0"] / post["plx"]) ** 3 / (post["P"] / 365.25) ** 2
    P, e, phi, lin, fm = post["P"], post["e"], post["phi"], post["lin"], post["fm"]
    j = post["ibest"]
    c_funcs = gm.read_in_C_functions()
    q = {k: _q(v) for k, v in dict(P=P, e=e, fm=fm, a0=post["a0"], inc=post["inc"], plx=post["plx"]).items()}
    m2 = np.array([gm.get_companion_mass_from_mass_function(m1, a, p, x, 0.0) if x > 0 else np.nan
                   for a, p, x in zip(post["a0"][:300], P[:300], post["plx"][:300])])
    q["m2"] = _q(m2)
    post["quantiles"] = q

    plt.rcParams.update(RC)
    if extra_row is None:
        fig = plt.figure(figsize=(17, 10))
        g = fig.add_gridspec(2, 3, wspace=0.32, hspace=0.3)
    else:
        fig = plt.figure(figsize=(17, 15.2))
        g = fig.add_gridspec(3, 3, wspace=0.32, hspace=0.34)

    # (a) photocentre orbit
    ax = fig.add_subplot(g[0, 0])
    for k in np.random.default_rng(2).choice(len(P), min(40, len(P)), replace=False):
        tgrid = np.linspace(0, P[k] / 365.25, 400)
        X, Y = (a[:, 0] for a in _xy(tgrid, np.array([P[k]]), e[k], phi[k]))
        B, Gt, A, F = lin[k, 5:9]
        ax.plot(B * X + Gt * Y, A * X + F * Y, color="0.75", lw=0.6, zorder=1)
    B, Gt, A, F = lin[j, 5:9]
    tgrid = np.linspace(0, P[j] / 365.25, 600)
    X, Y = (a[:, 0] for a in _xy(tgrid, np.array([P[j]]), e[j], phi[j]))
    ax.plot(B * X + Gt * Y, A * X + F * Y, color=BLUE, lw=1.8, zorder=3)
    D = _design(ep, P[j], e[j], phi[j])
    W = 1 / ep["err"]
    coef, *_ = np.linalg.lstsq(D * W[:, None], ep["obs"] * W, rcond=None)
    Xe, Ye = (a[:, 0] for a in _xy(ep["t"], np.array([P[j]]), e[j], phi[j]))
    xo, yo = coef[5] * Xe + coef[6] * Ye, coef[7] * Xe + coef[8] * Ye
    res = ep["obs"] - D @ coef
    s, c = np.sin(ep["psi"]), np.cos(ep["psi"])
    for k in range(len(res)):
        ax.plot(xo[k] + s[k] * (res[k] + np.array([-1, 1]) * ep["err"][k]),
                yo[k] + c[k] * (res[k] + np.array([-1, 1]) * ep["err"][k]), color="k", lw=0.8, zorder=4)
    ax.plot(xo + s * res, yo + c * res, "o", color="k", ms=3.5, zorder=5)
    ax.plot(0, 0, "+", color="k", ms=12, mew=1.5, zorder=6)
    # Equal scales on both axes, set by hand: keep all the data, add empty space below the orbit for the label,
    # then widen whichever axis is short so that 1 mas has the same length in x and y on this panel.
    xl, xh = ax.get_xlim()
    yl, yh = ax.get_ylim()
    yl -= 0.45 * (yh - yl)
    bb = ax.get_position()
    box = (bb.height * fig.get_figheight()) / (bb.width * fig.get_figwidth())
    xs, ys = xh - xl, yh - yl
    if ys / xs > box:
        xs = ys / box
    else:
        yl -= xs * box - ys
        ys = xs * box
    xc = 0.5 * (xl + xh)
    ax.set_xlim(xc + xs / 2, xc - xs / 2)   # east to the left
    ax.set_ylim(yl, yl + ys)
    ax.set_xlabel(r"$\Delta\alpha^*$ [mas]")
    ax.set_ylabel(r"$\Delta\delta$ [mas]")
    ax.set_title("Photocenter orbit")
    ax.text(0.03, 0.03, f"$P$ = {_fmt_sig(q['P'])} d\n$e$ = {_fmt_sig(q['e'])}\n$a_0$ = {_fmt_sig(q['a0'])} mas, "
            f"$i$ = {q['inc'][1]:.0f}°", transform=ax.transAxes, fontsize=10.5, va="bottom", zorder=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))

    # (b) residuals: 5-parameter and orbit
    sub = g[0, 1].subgridspec(2, 1, hspace=0.08)
    D5 = D[:, :5] * W[:, None]
    c5, *_ = np.linalg.lstsq(D5, ep["obs"] * W, rcond=None)
    r5 = ep["obs"] - D[:, :5] @ c5
    yr = 2017.5 + ep["t"]
    n = len(res)
    rows_ = resid_rows or [dict(r=r5, err=ep["err"], label=f"5-parameter: $\\chi^2_\\nu$ = {np.sum((r5 * W) ** 2) / (n - 5):.2f}"),
                           dict(r=res, err=ep["err"], label=f"orbit: $\\chi^2_\\nu$ = {np.sum((res * W) ** 2) / (n - 12):.2f}")]
    axs_res = []
    for row, row_ in enumerate(rows_):
        r, er_, lab = row_["r"], row_["err"], row_["label"]
        fl = np.asarray(row_.get("flag", np.zeros(len(r), bool)), bool)
        a = fig.add_subplot(sub[row])
        axs_res.append(a)
        a.errorbar(yr[~fl], r[~fl], er_[~fl], fmt="o", color="k", ms=3, lw=0.8)
        if fl.any():
            a.errorbar(yr[fl], r[fl], er_[fl], fmt="o", color="C1", ms=3, lw=0.8)
        a.axhline(0, color="0.5", lw=0.8, ls="--")
        lo, hi = a.get_ylim()
        a.set_ylim(lo, hi + 0.3 * (hi - lo))   # room for the label
        a.text(0.02, 0.95, lab, transform=a.transAxes,
               va="top", fontsize=10.5,
               bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        if row == 0 and fl.any():   # colour key: DR4 multipeak flag
            a.text(0.98, 0.95, "single peak", color="k", transform=a.transAxes, ha="right", va="top", fontsize=10.5)
            a.text(0.98, 0.80, "multipeak", color="C1", transform=a.transAxes, ha="right", va="top", fontsize=10.5)
        if len(rows_) == 2:   # one label centred on the two stacked panels
            if row == 1:
                a.set_ylabel("AL residual [mas]")
                a.yaxis.set_label_coords(-0.11, 1.06)
        else:
            a.set_ylabel("AL residual [mas]")
        if row == 0:
            a.set_title(f"$f_M$ = {_fmt_sig(q['fm'])} M$_\\odot$")
            a.tick_params(labelbottom=False)
        else:
            a.set_xlabel("year")
    if resid_rows:
        lo_ = min(a.get_ylim()[0] for a in axs_res)
        hi_ = max(a.get_ylim()[1] for a in axs_res)
        for a in axs_res:
            a.set_ylim(lo_, hi_)

    # (c) f_M against P, colour e
    ax = fig.add_subplot(g[0, 2])
    sc = ax.scatter(P, fm, c=e, s=4, cmap="viridis", vmin=0, vmax=1, rasterized=True)
    ax.set_yscale("log")
    _ref_cloud(ax, P, fm, ref_post, "fm")
    if ref_post is not None:
        ax.text(0.03, 0.97, ref_post.get("label", "gray: no neighbor model"), transform=ax.transAxes, va="top", fontsize=10.5,
                color="0.4", bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.5))
    ax.set_xlabel("$P$ [d]")
    ax.set_ylabel(r"$f_M$ [M$_\odot$]")
    if fm_line is not None:
        ax.axhline(fm_line, color=STAR, lw=1.2)
    if ref_Pe is not None:
        ax.axvline(ref_Pe[0], color="k", ls=":", lw=1.2)
    pr = post["P_range"]
    how = "rejection" if post["method"].startswith("rejection") else "MCMC"
    ax.set_title(f"{how}, $P$ = {pr[0]:.0f}–{pr[1]:.0f} d", fontsize=12)
    _log_ticks(ax)
    fig.colorbar(sc, ax=ax, pad=0.02).set_label("$e$")

    # (d) CMD
    ax = fig.add_subplot(g[1, 0])
    if G is not None and bp_rp is not None and os.path.exists(REF_CMD):
        import pandas as pd
        ref = pd.read_parquet(REF_CMD, columns=["bp_rp0", "M_G0"])
        ax.plot(ref.bp_rp0, ref.M_G0, ",", color="0.7", rasterized=True)
        MG = G + 5 * np.log10(q["plx"][1] / 100)
        if A_V is not None:
            ag, ebr = 0.83 * A_V, 0.43 * A_V   # approximate Gaia extinction coefficients for a K star; label says so
            ax.annotate("", xy=(bp_rp - ebr, MG - ag), xytext=(bp_rp, MG),
                        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.4))
            ax.text(0.97, 0.03, f"arrow: $A_V$ = {A_V:.2f}", transform=ax.transAxes, ha="right", fontsize=10)
        if cmd_iso is not None:
            ax.plot(cmd_iso[0], cmd_iso[1], "-", color="k", lw=1.2, zorder=4)
            ax.text(0.97, 0.10, cmd_iso[2], transform=ax.transAxes, ha="right", fontsize=10)
        ax.plot(bp_rp, MG, "*", ms=18, mfc=STAR, mec="k", zorder=5)
        ax.set_xlim(-0.6, max(4.0, bp_rp + 0.4))
        top = MG - (0.83 * A_V if A_V is not None else 0)
        if cmd_iso is not None:   # show the whole isochrone, including red (super)giants
            top = min(top, float(np.nanmin(cmd_iso[1])) + 0.5)
        ax.set_ylim(16, min(-1, top - 1.0))
        ax.set_xlabel(r"$G_\mathrm{BP}-G_\mathrm{RP}$ [mag]")
        ax.set_ylabel("$M_G$ [mag]")
        ax.set_title(f"$G$ = {G:.2f}, $\\varpi$ = {q['plx'][1]:.3f} mas")
    else:
        ax.axis("off")

    # (e) dark-companion RV curve. Astrometry alone fixes the orbit only up to (omega, Omega) -> (omega + pi, Omega + pi),
    # which flips the sign of the RV curve. Without RVs both signs are drawn. With measured RVs (rvs = dict(t, rv, err),
    # t in years from 2017.5), each posterior draw takes the sign and systemic velocity that fit them best; the curves
    # are then the astrometric orbit overlaid on the data, not a joint fit.
    ax = fig.add_subplot(g[1, 1])
    have_rv = rvs is not None and len(rvs["t"]) >= 3
    if have_rv:
        tr, vr, er = (np.asarray(rvs[k], float) for k in ("t", "rv", "err"))
        t0, t1 = 2017.5 + tr.min() - 0.15, 2017.5 + tr.max() + 0.15
    else:
        t0 = rv_window_yr[0] if rv_window_yr else 2026.9
        t1 = rv_window_yr[1] if rv_window_yr else t0 + max(2.0, 1.3 * q["P"][1] / 365.25)
    tt = np.linspace(t0, t1, 800)
    chi_orbit = []
    for n_k, k in enumerate(np.random.default_rng(3).choice(len(P), min(50, len(P)), replace=False)):
        a1_au = post["a0"][k] / post["plx"][k]
        K = 2 * np.pi * a1_au * np.sin(np.radians(post["inc"][k])) / (P[k] / 365.25) / np.sqrt(1 - e[k] ** 2) * KMS
        Tp = phi[k] * P[k] / (2 * np.pi)
        rv = gm.predict_radial_velocities((tt - 2017.5) * 365.25, P[k], Tp, e[k], post["w"][k], K, 0.0, c_funcs)
        if rv_ref is not None and not have_rv:
            ref_ = rv_ref(tt - 2017.5)
            sgn = 1 if np.sum((rv - ref_) ** 2) <= np.sum((rv + ref_) ** 2) else -1
            ax.plot(tt, sgn * rv, color=BLUE, lw=0.6, alpha=0.35)
            continue
        if have_rv:
            m = gm.predict_radial_velocities(tr * 365.25, P[k], Tp, e[k], post["w"][k], K, 0.0, c_funcs)
            best = None
            for sgn in (1, -1):
                gam = np.sum((vr - sgn * m) / er ** 2) / np.sum(1 / er ** 2)
                chi = np.sum(((vr - sgn * m - gam) / er) ** 2)
                if best is None or chi < best[0]:
                    best = (chi, sgn, gam)
            chi_orbit.append(best[0])
            ax.plot(tt, best[1] * rv + best[2], color=BLUE, lw=0.6, alpha=0.35)
        else:
            ax.plot(tt, (1 if n_k % 2 == 0 else -1) * rv, color=BLUE, lw=0.6, alpha=0.35)
    if have_rv:
        ax.errorbar(2017.5 + tr, vr, er, fmt="o", color="k", ms=3.5, lw=0.8, zorder=5)
        gam0 = np.sum(vr / er ** 2) / np.sum(1 / er ** 2)
        if rv_ref is not None:   # reference orbit (e.g. DR4 SB1) with its systemic velocity fitted to the same data
            gref = np.sum((vr - rv_ref(tr)) / er ** 2) / np.sum(1 / er ** 2)
            ax.plot(tt, rv_ref(tt - 2017.5) + gref, color="k", lw=1.4, ls="--", zorder=4)
        dof = max(len(vr) - 1, 1)
        ax.text(0.02, 0.97, f"$\\chi^2_\\nu$: orbit {np.median(chi_orbit) / dof:.1f}, constant "
                f"{np.sum(((vr - gam0) / er) ** 2) / dof:.1f}", transform=ax.transAxes, va="top", fontsize=10.5,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
        lo, hi = ax.get_ylim()
        ax.set_ylim(lo, hi + 0.15 * (hi - lo))
        ax.set_ylabel("RV [km s$^{-1}$]")
        ax.set_title(f"Gaia RVS ({len(vr)} epochs)" + (", SB1 orbit dashed" if rv_ref is not None else ""), fontsize=12)
    elif rv_ref is not None:
        ax.plot(tt, rv_ref(tt - 2017.5), color="k", lw=2.2, zorder=5)
        ax.set_ylabel("relative RV [km s$^{-1}$]")
        ax.set_title("Predicted RV (blue) and DR4 SB1 orbit (black)", fontsize=12)
    else:
        ax.set_ylabel("relative RV [km s$^{-1}$]")
        ax.set_title("Predicted RV (dark companion)")
    ax.set_xlabel("year")

    # (f) e against P, colour log f_M
    ax = fig.add_subplot(g[1, 2])
    sc = ax.scatter(P, e, c=np.log10(fm), s=4, cmap="plasma", rasterized=True)
    _ref_cloud(ax, P, e, ref_post, "e")
    ax.plot(P[j], e[j], "x", color="k", ms=10, mew=2)
    if ref_Pe is not None:
        ax.plot(ref_Pe[0], ref_Pe[1], "*", ms=15, mfc="none", mec="k", mew=1.4, zorder=6)
    ax.set_xlabel("$P$ [d]")
    ax.set_ylabel("$e$")
    ax.set_ylim(0, 1)
    ax.set_title(f"$M_2$ = {_fmt_sig(q['m2'])} M$_\\odot$ if dark ($M_1$ = {m1:g})", fontsize=12)
    fig.colorbar(sc, ax=ax, pad=0.02).set_label(r"log $f_M$/M$_\odot$")

    if extra_row is not None:
        extra_row(fig, g[2, :])
    fig.suptitle(title or f"Gaia DR4 {source_id}", y=0.95 if extra_row is None else 0.925, fontsize=15)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_stem}.{ext}", dpi=180 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    return post

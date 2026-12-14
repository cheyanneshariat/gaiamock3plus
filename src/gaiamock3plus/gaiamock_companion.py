"""
Companion-aware astrometric orbits next to a resolved or marginally resolved neighbour (Gaia DR4 epoch astrometry).

This wraps gaiamock_blends.fit_blended_orbit (orbit + linear neighbour pull at the catalogue position) with two changes measured on
REAL DR4 epochs of close pairs (s1 development stars of the B1 benchmark; work/companion_aware_20261211):

1. Noise model s1_v2. The extra per-transit noise of a blend depends on the neighbour's along-scan offset |s|, its across-scan offset u
   and the size of the pull itself:  sigma_ex^2 = [f(|s|) exp(-u^2 / 2 w^2)]^2 + (c |A T|)^2, multipeak transits a constant. s1_v1 had
   no pull term, was 30-70 % high at |s| 400-700 mas, and assumed Gaussian errors.
2. Student-t likelihood. Close-pair residuals have heavy tails (nu ~ 3 near the neighbour, ~5 for isolated stars). A Gaussian fit lets a
   few bad transits create false periods and drive e to its bound. The fit uses iteratively reweighted least squares: after each pass
   the transit weights are w = (nu + 1) / (nu + z^2) (z = residual / sigma), which is the exact stationary point of the Student-t
   likelihood, and the period search reruns with errors sigma / sqrt(w). A per-star scale of the excess noise is fitted by the
   Student-t likelihood. Linear-parameter errors are multiplied by sqrt((nu + 3) / (nu + 1)) (Fisher information of the t location
   against the IRLS weights), averaged over the transits by their weight.

    from gaiamock3plus import gaiamock as gm, gaiamock_blends as gb, gaiamock_companion as gc
    out = gc.fit_companion_aware(d, [gb.neighbour_from_gaia(target_row, neighbour_row)], gm.read_in_C_functions())
    out['detected'], out['orbit'], out['passes']

out has the keys of fit_blended_orbit plus: likelihood, nu (per transit), weights, noise_scale_t, passes (period and significance
after each pass), sigma_factor (the t error factor), significance_gauss (the first, Gaussian pass).
"""
import warnings

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_blends as gb

TAU = 2 * np.pi

# Calibrated on s1 half A (498 stars, 36,343 transits; REAL DR4 full-transit epochs at the Gaia SB1 clock); half B check: robust scale
# ratio 0.87-1.06 in every |s| bin (work/companion_aware_20261211/noise/noise_s1_v2.json).
NOISE_S1_V2 = dict(name='s1_v2', s_nodes_mas=(0.0, 100.0, 200.0, 300.0, 400.0, 550.0, 700.0, 1000.0, 1500.0, 1800.0),
                   sigma_mas=(0.1117, 0.1617, 0.273, 0.1394, 0.1562, 0.0815, 0.0474, 0.0155, 0.0118, 0.0), ac_width_mas=948.9,
                   pull_frac=0.1239, sigma_multipeak_mas=0.09, nu_near=3.37, nu_far=2.7, nu_multipeak=3.26, nu_isolated=4.77,
                   near_mas=400.0)
NOISE_SCALE_BOUNDS = (0.3, 6.0)


def excess_noise(d, neighbours, table=NOISE_S1_V2):
    """Base excess noise (mas, without the pull term) and the Student-t nu per transit, for the neighbours inside the window."""
    n = len(d['t_ast_yr'])
    ex2 = np.zeros(n)
    near = np.zeros(n, bool)
    inwin = np.zeros(n, bool)
    for nb in neighbours:
        w = gb.neighbour_in_window(d, nb)
        if not w.any():
            continue
        s, u = gb.neighbour_separations(d, nb)
        f = np.interp(np.abs(s), table['s_nodes_mas'], table['sigma_mas'], right=0.0) * np.exp(-0.5 * (u / table['ac_width_mas']) ** 2)
        ex2 += f ** 2
        inwin |= w
        near |= w & (np.abs(s) < table['near_mas'])
    mp = np.asarray(d.get('multipeak', np.zeros(n, bool)), bool)
    ex2 = np.where(mp, table['sigma_multipeak_mas'] ** 2, ex2)
    nu = np.where(mp, table['nu_multipeak'], np.where(near, table['nu_near'], np.where(inwin, table['nu_far'], table['nu_isolated'])))
    return np.sqrt(ex2), nu


def _model_of(dd, rec, T, c_funcs, harmonics):
    """Along-scan model of a fit record: exact linear fit (5 parameters, orbit terms, pull, acceleration or scan harmonics) at its
    (P, phi_p, e)."""
    P, e = rec['period_days'], rec['eccentricity']
    theta = (P, np.mod(TAU * rec['tp_days'] / P, TAU), e)
    v = rec['variant']
    extra = None
    if v.endswith('_acc'):
        extra = gb.accel_columns(dd)
    if v == 'harmonic':
        psi = np.asarray(dd['psi'], float)
        n = len(psi)
        H = tuple(harmonics[:max(0, int((n / 2 - 12) // 2))])
        extra = np.column_stack([f(h * psi) for h in H for f in (np.sin, np.cos)]) if H else None
    if v in ('plain', 'harmonic'):
        Tm, amp = np.zeros(len(dd['t_ast_yr'])), 0.0
    else:
        Tm, amp = T, (1.0 if v in ('pull_lin', 'pull_lin_acc') else None)
    mu, cov, model = gb._linear_solve(dd, theta, c_funcs, Tm, amp, extra=extra)
    A = float(amp) if amp is not None else float(mu[9])
    return model, A


def _null_model(dd, T, blended):
    t, psi, pf = (np.asarray(dd[k], float) for k in ('t_ast_yr', 'psi', 'plx_factor'))
    w = 1 / np.asarray(dd['ast_err'], float) ** 2
    M = np.c_[np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), pf]
    if blended:
        M = np.c_[M, T]
    beta = np.linalg.lstsq(M * np.sqrt(w)[:, None], np.asarray(dd['ast_obs'], float) * np.sqrt(w), rcond=None)[0]
    return M @ beta, (float(beta[5]) if blended else 0.0)


def _t_scale(r, err, ex, nu):
    """Per-star scale k of the excess noise by the Student-t likelihood: sigma^2 = err^2 + k^2 ex^2."""
    from scipy.optimize import minimize_scalar
    from scipy.special import gammaln

    def nll(lk):
        sig = np.sqrt(err ** 2 + np.exp(2 * lk) * ex ** 2)
        return float(np.sum(np.log(sig) + (nu + 1) / 2 * np.log1p((r / sig) ** 2 / nu)))
    if np.sum(ex > 1e-6) < 10:
        return 1.0
    return float(np.exp(minimize_scalar(nll, bounds=np.log(NOISE_SCALE_BOUNDS), method='bounded').x))


def neighbour_motion_hypotheses(nb, host_parallax, host_pmra, host_pmdec, field_parallax=0.0):
    """
    Two motions for a neighbour without its own parallax and proper motion (a DR4 two-parameter source).
    'common': bound companion; it shares the host's parallax and proper motion (dplx = 0, pmra_rel = pmdec_rel = 0).
    'field': distant field star at rest; parallax field_parallax and zero proper motion (dplx = field_parallax - host_parallax,
    pm_rel = -host pm). Over the 5.5-yr DR4 baseline a field star next to a nearby host moves by hundreds of mas relative to it,
    so its pull changes with time. host_parallax, host_pm*: the host's five-parameter values (mas, mas/yr).
    Returns {'common': nb_common, 'field': nb_field}.
    """
    c = dict(nb, dplx=0.0, pmra_rel=(0.0, 1.0), pmdec_rel=(0.0, 1.0), motion='common')
    f = dict(nb, dplx=float(field_parallax) - float(host_parallax), pmra_rel=(-float(host_pmra), 1.0), pmdec_rel=(-float(host_pmdec), 1.0),
             motion='field')
    c.pop('bound', None), f.pop('bound', None)
    return {'common': c, 'field': f}


def no_orbit_chi2_pull(d, neighbours, table=NOISE_S1_V2):
    """chi2 of the five-parameter model plus one free pull amplitude on the summed neighbour templates, with the s1_v2 base excess
    noise in quadrature (no orbit). Lower is better; it compares neighbour positions or motions with the same number of parameters."""
    neighbours = [dict(nb) for nb in neighbours]
    n = len(d['t_ast_yr'])
    T = np.zeros(n)
    for nb in neighbours:
        T = T + gb.pull_template(d, nb)
    ex0, _ = excess_noise(d, neighbours, table)
    dd = dict(d, ast_err=np.sqrt(np.asarray(d['ast_err'], float) ** 2 + ex0 ** 2))
    if not np.any(T != 0):
        return gb.no_orbit_chi2(dd)
    return gb.no_orbit_chi2(dd, T, amplitude=None)


def choose_neighbour_motion(d, hypotheses, table=NOISE_S1_V2):
    """
    Pick between neighbour motions by the no-orbit chi2 (no_orbit_chi2_pull).
    hypotheses: {name: list of neighbour dicts}, e.g. from neighbour_motion_hypotheses for each two-parameter neighbour.
    Returns (best name, {name: chi2}).
    """
    chi2 = {k: no_orbit_chi2_pull(d, v, table) for k, v in hypotheses.items()}
    return min(chi2, key=chi2.get), chi2


def fit_companion_aware(d, neighbours=(), c_funcs=None, *, likelihood='t', table=NOISE_S1_V2, n_irls=2, min_obs=25,
                        harmonics=(3, 5, 7, 9, 11, 13, 15, 17), **kw):
    """
    Orbit of a source next to zero, one or more neighbours with the s1_v2 noise model and (likelihood='t') a Student-t likelihood.
    d, neighbours, kw: as gaiamock_blends.fit_blended_orbit (period_bounds, max_ecc, acceleration, pull_scale_table, optimizer, ...).
    likelihood: 't' (default) or 'gauss' (noise s1_v2 and the Student-t scale, one pass, no reweighting).
    n_irls: number of reweighted passes after the first (Gaussian) pass.
    """
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    kw = dict(kw)
    kw.pop('noise', None), kw.pop('noise_scale', None)
    neighbours = [dict(nb) for nb in neighbours]
    n = len(d['t_ast_yr'])
    err = np.asarray(d['ast_err'], float)
    ex0, nu = excess_noise(d, neighbours, table)
    T = np.zeros(n)
    blended = False
    for nb in neighbours:
        if gb.neighbour_in_window(d, nb).any():
            blended = True
            T = T + gb.pull_template(d, nb) * (gb.pull_scale(nb, kw['pull_scale_table']) if kw.get('pull_scale_table') else 1.0)
    passes = []

    def run(sig):
        dd = dict(d, ast_err=sig)
        out = gb.fit_blended_orbit(dd, neighbours, c_funcs, noise=None, noise_scale=None, min_obs=min_obs, harmonics=harmonics, **kw)
        return dd, out

    A = 1.0
    k = 1.0
    ex = np.sqrt(ex0 ** 2 + (table['pull_frac'] * np.abs(A * T)) ** 2)
    sig = np.sqrt(err ** 2 + ex ** 2)
    dd, out = run(sig)
    if n < min_obs or out['orbit'] is None:
        out.update(likelihood=likelihood, passes=passes, nu=nu, weights=np.ones(n), noise_scale_t=k, sigma_factor=1.0,
                   significance_gauss=np.nan, noise='s1_v2')
        return out

    def residual_model(dd, out):
        # weights from the best orbit model even when it is not significant: weights from the no-orbit model would down-weight the
        # transits that carry a weak orbit (s1 half A, full-transit epochs: 5 of 54 orbits at 0.3-0.6" lost that way)
        o = out['orbit']
        if o is not None:
            try:
                return _model_of(dd, o, T, c_funcs, harmonics)
            except Exception:
                pass
        return _null_model(dd, T, blended)

    passes.append(dict(P=out['orbit']['period_days'], significance=out['significance'], model=out['model'], k=k))
    sig_gauss = out['significance']
    # Student-t scale of the excess noise from the first-pass residuals (also for the 'gauss' option)
    model, A = residual_model(dd, out)
    r = np.asarray(d['ast_obs'], float) - model
    ex = np.sqrt(ex0 ** 2 + (table['pull_frac'] * np.abs(A * T)) ** 2)
    k = _t_scale(r, err, ex, nu) if blended else 1.0
    sig = np.sqrt(err ** 2 + (k * ex) ** 2)
    w = np.ones(n)
    if likelihood == 'gauss':
        dd, out = run(sig)
        passes.append(dict(P=out['orbit']['period_days'] if out['orbit'] else np.nan, significance=out['significance'], model=out['model'], k=k))
    else:
        for _ in range(int(n_irls)):
            z = r / sig
            w = (nu + 1) / (nu + z ** 2)
            dd, out = run(sig / np.sqrt(w))
            if out['orbit'] is None:
                break
            passes.append(dict(P=out['orbit']['period_days'], significance=out['significance'], model=out['model'], k=k))
            model, A = residual_model(dd, out)
            r = np.asarray(d['ast_obs'], float) - model
    # Student-t error factor for the linear parameters (information-weighted over transits)
    fac = 1.0
    if likelihood == 't':
        iw = w / sig ** 2
        fac = float(np.sqrt(np.sum(iw * (nu + 3) / (nu + 1)) / np.sum(iw)))
        for rec in out['records']:
            for key in ('sigma_a0_mas', 'sigma_period_days', 'sigma_parallax_mas', 'sigma_pull_amplitude'):
                if key in rec and np.isfinite(rec.get(key, np.nan)):
                    rec[key] = rec[key] * fac
            rec['significance'] = gb.significance(rec)
        o = out['orbit']
        if o is not None:
            match = [x for x in out['records'] if x['variant'] == o['variant']]
            if match:
                o.update({kk: match[0][kk] for kk in ('sigma_a0_mas', 'sigma_period_days', 'sigma_parallax_mas', 'significance')
                          if kk in match[0]})
            out['significance'] = o['significance']
            out['detected'] = bool(o['significance'] >= kw.get('min_significance', gb.SEARCH_MIN_SIGNIFICANCE))
            harm_disagree = out['model'] == 'harmonic' and any('disagree' in x for x in out['flags'])
            out['secure'] = bool(out['detected'] and not any('scanning-law' in x for x in out['flags']) and not harm_disagree)
    out.update(likelihood=likelihood, passes=passes, nu=nu, weights=w, noise_scale_t=k, sigma_factor=fac, significance_gauss=sig_gauss,
               noise='s1_v2')
    return out

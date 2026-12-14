"""
Orbits of binaries whose Gaia astrometry is blended by a neighbour star.

A neighbour 0.1-1.5" away puts light in the binary's measurement window and shifts the along-scan centroid by an amount that depends
on the scan angle. This module fits one source with several blend models side by side and compares the orbits:

    plain       orbit only (the neighbour is ignored)
    pull        orbit + the calibrated neighbour pull (gaiamock_tertiary), neighbour position and flux from the catalogue
    pull_free   the same with a free pull amplitude (the DR4 pull amplitude is not yet physical; see docs/dr4_neighbor_calibration.md)
    harmonic    orbit + free odd scan-angle harmonics (default 3-17; gaiamock_orbits). Needs no window profile. A fixed neighbour shifts
                the centroid by an odd function of the scan angle; the first harmonic is absorbed by the position, so the pull shows up in
                the higher odd harmonics. A sharp pull needs many of them: in simulations with a neighbour at 0.25-0.9" (flux ratio 0.3),
                harmonics 3-5 leave chi2_nu = 46-180 and bias e and a0, while 3-17 bring chi2_nu to 1.2-1.6 at 250-450 mas.
    excluded    orbit only, after removing the transits in which the neighbour falls inside the window

An orbit that is real should survive all of them. compare_with_sb1 tests a fitted orbit against an independent spectroscopic orbit
(P, e, omega, periastron phase and the photocentre size implied by K).

    from gaiamock3plus import gaiamock as gm, gaiamock_blends as gb
    c_funcs = gm.read_in_C_functions()
    out = gb.fit_blend_variants(d, neighbour, c_funcs)       # d: DR4 dict (gaiamock_tertiary.epoch_astrometry_from_dr4 or epochs_from_arrays)
    gb.summary_table(out)
"""
import warnings

import numpy as np

from gaiamock3plus import gaiamock_orbits as go
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus.gaiamock_dr4_screen import SCAN_LAW_PERIODS_DAYS, SECURE_MAX_CHI2_NU, orbit_security_failures

TAU = 2 * np.pi
AU_PER_KMS_DAY = 86400.0 / (TAU * 1.495978707e8)      # a1 sin i [au] = AU_PER_KMS_DAY * K [km/s] * P [d] * sqrt(1 - e^2)
VARIANTS = ('plain', 'pull', 'pull_free', 'harmonic', 'excluded')


def epochs_from_arrays(t_ast_yr, psi, plx_factor, ast_obs, ast_err, transit_id=None, g_mag=np.nan, nu_eff=np.nan,
                       *, multipeak=None, v2_calibration=None):
    """DR4 epoch arrays. Supply v2_calibration only with unscaled v2 errors."""
    n = len(np.atleast_1d(t_ast_yr))
    tid = np.zeros(n, np.int64) if transit_id is None else np.asarray(transit_id, np.int64)
    fov_bits = (tid >> 15) & 0x03
    peaks = np.zeros(n, bool) if multipeak is None else np.asarray(multipeak)
    if peaks.shape != (n,) or not np.isin(peaks, (0, 1)).all():
        raise ValueError('multipeak must contain one known flag per transit')
    calibration = {} if v2_calibration is None else {
        'v2_error_scale': v2_calibration.multiplier, 'v2_error_origin': v2_calibration.origin}
    error = np.asarray(ast_err, float) if v2_calibration is None else v2_calibration.apply(ast_err)
    return dict(t_ast_yr=np.asarray(t_ast_yr, float), psi=np.asarray(psi, float), plx_factor=np.asarray(plx_factor, float),
                ast_obs=np.asarray(ast_obs, float), ast_err=error, transit_id=tid, multipeak=peaks.astype(bool),
                blended=np.zeros(n, bool), binned=True, g_mag=float(g_mag), nu_eff=float(nu_eff), n_ccd=np.full(n, 8),
                fov=np.where(fov_bits <= 1, 1 + fov_bits, 0), **calibration)


def _value(x):
    return float(x[0] if isinstance(x, (tuple, list)) else x)


def neighbour_separations(d, neighbour):
    '''Along-scan (s) and across-scan (u) offsets of the neighbour from the source at each transit (mas), with its relative motion.'''
    t = d['t_ast_yr']
    x, y = gt.tertiary_offset(t, _value(neighbour['dra']), _value(neighbour['ddec']), _value(neighbour.get('pmra_rel', 0.0)),
                              _value(neighbour.get('pmdec_rel', 0.0)))
    s = gt.along_scan_separation(d['psi'], x, y) + _value(neighbour.get('dplx', 0.0)) * d['plx_factor']
    return s, gt.across_scan_separation(d['psi'], x, y)


def neighbour_in_window(d, neighbour, half_al_mas=900.0, n_sigma_ac=2.0):
    '''True where the neighbour can put light in the window: |s| < half_al_mas (window half-width ~530 mas plus the profile wing) and
    |u| < u0 + n_sigma_ac * w of the calibrated across-scan cut (gaiamock_tertiary.DR4_AC_WINDOW).'''
    s, u = neighbour_separations(d, neighbour)
    w = gt.DR4_AC_WINDOW
    return (np.abs(s) < half_al_mas) & (np.abs(u) < w['u0_mas'] + n_sigma_ac * w['w_mas'])


# Extra per-transit noise from a blend, added in quadrature to ast_err (REAL DR4, full-transit epochs from the Bhumi mirror).
# Calibrated on the s1 calibration half of the B1 benchmark only: residuals of 63 recovered blended SB1 stars (4,387 transits) after the
# calibrated pull fit. Single-peak transits: robust residual scatter by along-scan offset |s| minus the median formal error in quadrature,
# times a Gaussian across-scan factor (width from a Student-t likelihood fit). Multipeak transits: one constant. After inflation the MAD of
# the normalised residuals is 0.9-1.2 in every |s| and |u| bin; the rms is 1.2-2.1 (heavy tails remain). Within single stars, transits
# with |s| < 300 mas scatter about 3 times more than those with |s| > 600 mas, so the term depends on the transit, not on the star.
BLEND_JITTER_S1_V1 = dict(name='s1_v1', s_nodes_mas=(0.0, 50.0, 100.0, 300.0, 400.0, 600.0, 750.0, 1500.0, 1800.0),
                          sigma_mas=(0.12, 0.25, 0.27, 0.22, 0.13, 0.13, 0.03, 0.03, 0.0), ac_width_mas=1200.0, sigma_multipeak_mas=0.08)


def blend_jitter(d, neighbour, table=BLEND_JITTER_S1_V1):
    '''Extra noise (mas) per transit from the neighbour: table['sigma_mas'] interpolated in |s| (zero beyond the last node) times
    exp(-u^2 / 2 w^2); multipeak transits (d['multipeak']) get table['sigma_multipeak_mas'] instead.'''
    s, u = neighbour_separations(d, neighbour)
    sig = np.interp(np.abs(s), table['s_nodes_mas'], table['sigma_mas'], right=0.0) * np.exp(-0.5 * (u / table['ac_width_mas']) ** 2)
    mp = np.asarray(d.get('multipeak', np.zeros(len(s), bool)), bool)
    return np.where(mp, table['sigma_multipeak_mas'], sig)


def with_blend_jitter(d, neighbour, table=BLEND_JITTER_S1_V1):
    '''Copy of d with ast_err = sqrt(ast_err^2 + blend_jitter^2).'''
    out = dict(d)
    out['ast_err'] = np.sqrt(np.asarray(d['ast_err'], float) ** 2 + blend_jitter(d, neighbour, table) ** 2)
    return out


def _subset(d, keep):
    out = dict(d)
    for k, v in d.items():
        if isinstance(v, np.ndarray) and v.shape[:1] == keep.shape:
            out[k] = v[keep]
    return out


def _tertiary_record(fit, label, n):
    th = fit['theta']
    rec = dict(variant=label, ok=True, n_obs=int(n), chi2=float(fit['chi2']), n_par=int(fit['n_par']),
               chi2_nu=float(fit['chi2'] / max(fit['nu'], 1)), period_days=float(th[5]), eccentricity=float(th[6]),
               a0_mas=float(fit['a0_mas']), sigma_a0_mas=float(fit['sigma_a0_mas']), inclination_deg=float(fit['inc_deg']),
               sigma_period_days=float(fit['errors'][5]), parallax_mas=float(th[2]), sigma_parallax_mas=float(fit['errors'][2]),
               period_at_bound=bool(fit.get('period_at_bound', False)))
    A, B, F, G = th[8:12]
    summ = go._photocenter_summary(np.array([A, B, F, G]), None)
    rec.update(omega_deg=float(np.degrees(summ['argument_periastron_radians'])), node_deg=float(np.degrees(summ['node_radians'])),
               tp_days=float(th[7] * th[5] / TAU),        # gaiamock: M = 2 pi t / P - phi_p, so periastron at t = phi_p P / (2 pi)
               ti_mas=[float(A), float(B), float(F), float(G)])
    vals = (fit.get('tertiary') or {}).get('values', {})
    if 'log10_bias_scale' in vals:                    # free pull amplitude, relative to the calibrated model
        rec['pull_amplitude'] = float(10 ** vals['log10_bias_scale'])
    return rec


def _a0_sigma_from_ti(ti, cov):
    '''Linearised sigma of the photocentre semimajor axis a0 from Thiele-Innes (A, B, F, G) and their 4x4 covariance (same formula as
    gaiamock_samples.fit_samples).'''
    A, B, F, G = ti
    u, v = 0.5 * (A ** 2 + B ** 2 + F ** 2 + G ** 2), A * G - B * F
    rt = np.sqrt(max(u ** 2 - v ** 2, 1e-300))
    a0 = np.sqrt(u + rt)
    grad = np.array([A + (A * u - G * v) / rt, B + (B * u + F * v) / rt, F + (F * u + B * v) / rt, G + (G * u - A * v) / rt]) / (2 * a0)
    var = grad @ cov @ grad
    return float(np.sqrt(var)) if np.isfinite(var) and var > 0 else np.nan


def _harmonic_record(res, n, label='harmonic'):
    best = res['best']
    orb = best.orbit_parameters[0]
    names = list(best.covariance_names)
    rec = dict(variant=label, ok=bool(best.valid), n_obs=int(n), chi2=float(best.chi2), n_par=int(best.n_parameters),
               chi2_nu=float(best.chi2 / max(n - best.n_parameters, 1)), period_days=float(orb['period_days']),
               eccentricity=float(orb['eccentricity']), a0_mas=float(orb['a0_mas']), inclination_deg=float(orb['inclination_deg']),
               omega_deg=float(np.degrees(orb['argument_periastron_radians'])), node_deg=float(np.degrees(orb['node_radians'])),
               tp_days=float(orb['tp_days']),
               period_at_bound=any(':log_period:' in name for name in best.boundary_parameters),
               ti_mas=[float(orb[k]) for k in 'ABFG'] if all(k in orb for k in 'ABFG') else None)
    ti_names = ['orbit0:' + k for k in 'ABFG']
    if all(k in names for k in ti_names):                     # conditional on the fitted P, e, Tp (linear covariance only)
        ix = [names.index(k) for k in ti_names]
        rec['sigma_a0_mas'] = _a0_sigma_from_ti([orb[k] for k in 'ABFG'], np.asarray(best.covariance)[np.ix_(ix, ix)])
        rec['sigma_a0_conditional'] = True
    harm = [k for k in names if 'harm' in k.lower() or 'scan' in k.lower()]
    if harm:
        rec['harmonic_amplitude_mas'] = float(np.sqrt(sum(best.parameters[k] ** 2 for k in harm)))
    if 'parallax' in best.parameters:
        rec['parallax_mas'] = float(best.parameters['parallax'])
    return rec


def tertiary_prior_from_neighbour(neighbour, free_amplitude=False):
    '''Prior for gaiamock_tertiary from a neighbour dict (dra, ddec, flux_ratio and optional pmra_rel, pmdec_rel, dplx as values or
    (value, sigma)); missing sigmas: 2 mas in position, 10 % in flux, 1 mas/yr in proper motion.'''
    def pair(k, default_sigma):
        v = neighbour[k]
        return (float(v[0]), float(v[1])) if isinstance(v, (tuple, list)) else (float(v), default_sigma)
    prior = dict(dra=pair('dra', 2.0), ddec=pair('ddec', 2.0))
    f = pair('flux_ratio', 0.0)
    prior['flux_ratio'] = (f[0], f[1] if f[1] > 0 else 0.1 * f[0])
    for k in ('pmra_rel', 'pmdec_rel'):
        if k in neighbour:
            prior[k] = pair(k, 1.0)
    if 'dplx' in neighbour:
        prior['dplx'] = pair('dplx', 0.5)
    return prior


def fit_blend_variants(d, neighbour, c_funcs, variants=VARIANTS, period_bounds=(20.0, 4000.0), max_ecc=0.95, harmonics=(3, 5, 7, 9, 11, 13, 15, 17),
                       min_obs=25, jitter=None, verbose=False):
    '''
    Fit one source with each blend model in `variants` (see the module docstring). d: DR4-style dict; neighbour: dict(dra, ddec,
    flux_ratio[, pmra_rel, pmdec_rel, dplx]) at the Gaia reference epoch (gaiamock_tertiary.prior_from_environment gives one).
    Returns dict(records=[one dict per variant: P, e, a0, omega, node, tp, chi2_nu, ...], in_window=bool array, n_in_window).
    A variant that fails or has fewer than min_obs transits gets ok=False and the reason.
    jitter: None, or a blend-jitter table (e.g. BLEND_JITTER_S1_V1); every variant then uses the inflated errors (with_blend_jitter).
    '''
    L = np.array([period_bounds[0], 0.0, 0.0]); U = np.array([period_bounds[1], TAU, max_ecc])
    inwin = neighbour_in_window(d, neighbour)
    if jitter is not None:
        d = with_blend_jitter(d, neighbour, jitter)
    recs = []
    n = len(d['t_ast_yr'])
    if n < min_obs:                                                 # an orbit + motion + blend model has 12-16 parameters
        recs = [dict(variant=v, ok=False, n_obs=n, reason=f'only {n} transits (< {min_obs})') for v in variants]
        return dict(records=recs, in_window=inwin, n_in_window=int(inwin.sum()))
    for v in variants:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                if v == 'plain':
                    recs.append(_tertiary_record(gt.fit_orbital_solution_with_tertiary(d, c_funcs, None, L=L, U=U), v, n))
                elif v in ('pull', 'pull_free'):
                    fit = gt.fit_orbital_solution_with_tertiary(d, c_funcs, tertiary_prior_from_neighbour(neighbour), motion='linear',
                                                                bias_model=gt.dr4_calibrated_bias_model(d), fit_bias_scale=(v == 'pull_free'),
                                                                L=L, U=U)
                    recs.append(_tertiary_record(fit, v, n))
                elif v in ('pull_lin', 'pull_lin_free', 'pull_lin_acc', 'pull_lin_free_acc'):   # linear pull, neighbour at the catalog
                    acc = neighbour.get('accel_sigma') if v.endswith('_acc') else None
                    fit = fit_linear_pull(d, neighbour, c_funcs, amplitude=1.0 if v.startswith('pull_lin_acc') or v == 'pull_lin' else None,
                                          L=L, U=U, accel_sigma=acc)
                    recs.append(_linpull_record(fit, v, n))
                elif v == 'harmonic':
                    H = tuple(harmonics[:max(0, int((n / 2 - 12) // 2))])       # 12 orbit + motion terms; keep two transits per parameter
                    data = go.ALData(d['t_ast_yr'], d['psi'], d['plx_factor'], d['ast_obs'], d['ast_err'])
                    res = go.search_orbits(data, period_bounds, scan_harmonics=H, c_funcs=c_funcs)
                    recs.append(_harmonic_record(res, n))
                elif v == 'excluded':
                    keep = ~inwin
                    if keep.sum() < min_obs:
                        recs.append(dict(variant=v, ok=False, n_obs=int(keep.sum()), reason=f'only {int(keep.sum())} transits without the neighbour'))
                        continue
                    recs.append(_tertiary_record(gt.fit_orbital_solution_with_tertiary(_subset(d, keep), c_funcs, None, L=L, U=U), v,
                                                 int(keep.sum())))
                else:
                    raise ValueError('unknown variant ' + v)
        except Exception as exc:                                    # record and continue: one failed model must not stop the others
            recs.append(dict(variant=v, ok=False, n_obs=n, reason=f'{type(exc).__name__}: {str(exc)[:160]}'))
        if verbose:
            print(recs[-1])
    return dict(records=recs, in_window=inwin, n_in_window=int(inwin.sum()))


def orbit_agreement(records, tol_frac=0.05):
    '''Do the variants agree on the period? Returns dict(n_ok, n_agree (with the median period of the ok variants, within tol_frac),
    period_spread_frac, a0_spread_frac).'''
    ok = [r for r in records if r.get('ok') and np.isfinite(r.get('period_days', np.nan))]
    if not ok:
        return dict(n_ok=0, n_agree=0, period_spread_frac=np.nan, a0_spread_frac=np.nan)
    P = np.array([r['period_days'] for r in ok]); a0 = np.array([r['a0_mas'] for r in ok])
    Pm = np.median(P)
    return dict(n_ok=len(ok), n_agree=int(np.sum(np.abs(P / Pm - 1) < tol_frac)), period_spread_frac=float(np.ptp(P) / Pm),
                a0_spread_frac=float(np.ptp(a0) / np.median(a0)) if np.median(a0) > 0 else np.nan)


def significance(rec):
    """a0 / sigma_a0 with sigma_a0 scaled by sqrt(max(chi2_nu, 1)): the formal errors of a fit with chi2_nu >> 1 understate the noise."""
    s = rec.get('sigma_a0_mas', np.nan)
    if not (np.isfinite(s) and s > 0):
        return np.nan
    return float(rec['a0_mas'] / (s * np.sqrt(max(rec.get('chi2_nu', 1.0), 1.0))))


def recommend(records, tol_frac=0.05, variants=None, min_significance=None):
    """
    One orbit per star for a search: the ok variant with the lowest BIC (chi2 + n_par ln n_obs, on the transits it used; the excluded
    variant uses fewer transits, so it is compared only when it is the only ok fit). robust = at least three ok variants agree with its
    period within tol_frac. Returns dict(variant, period_days, a0_mas, ..., robust, n_agree, significance) or None.
    variants: choose only among these models (e.g. SEARCH_VARIANTS_BLENDED for a star whose neighbour is in the window).
    min_significance: return None unless the chosen orbit has significance(rec) >= this (no orbit reported).
    """
    pool = [r for r in records if variants is None or r['variant'] in variants]
    ok = [r for r in pool if r.get('ok') and np.isfinite(r.get('chi2', np.nan)) and r['variant'] != 'excluded']
    if not ok:
        ok = [r for r in pool if r.get('ok') and np.isfinite(r.get('chi2', np.nan))]
    if not ok:
        return None
    bic = [r['chi2'] + r['n_par'] * np.log(max(r['n_obs'], 2)) for r in ok]
    best = dict(ok[int(np.argmin(bic))])
    allok = [r for r in records if r.get('ok') and np.isfinite(r.get('period_days', np.nan))]
    n_agree = int(sum(abs(r['period_days'] / best['period_days'] - 1) < tol_frac for r in allok))
    best.update(robust=n_agree >= 3, n_agree=n_agree, bic=float(min(bic)), significance=significance(best))
    if min_significance is not None and not (best['significance'] >= min_significance):
        return None
    return best


# Search rule from the B1 training sample (s1, REAL DR4 v2 epochs; work/blend_benchmark_20261206/ITERATIONS.md, iteration 7):
# with a neighbour in the window, choose between the two pull models only, and report an orbit only at scaled significance >= 5.
SEARCH_VARIANTS_BLENDED = ('pull', 'pull_free')
SEARCH_VARIANTS_ISOLATED = ('plain', 'harmonic')
SEARCH_MIN_SIGNIFICANCE = 5.0


def recommend_search(records, n_in_window, version=1):
    """recommend() with the search rule: pull models when the neighbour enters any window, plain/harmonic otherwise; significance >= 5.
    version 1 (frozen for the B1 holdout, iteration 7): pull / pull_free; version 2: the linear-pull models pull_lin / pull_lin_free;
    version 3: pull_lin_acc / pull_lin_free_acc (version 2 plus a bound-neighbour barycentre acceleration)."""
    blended = {1: SEARCH_VARIANTS_BLENDED, 2: SEARCH_VARIANTS_BLENDED_V2, 3: SEARCH_VARIANTS_BLENDED_V3}[version]
    v = blended if n_in_window > 0 else SEARCH_VARIANTS_ISOLATED
    return recommend(records, variants=v, min_significance=SEARCH_MIN_SIGNIFICANCE)


def orbit_al_signal(rec, d, c_funcs):
    '''Along-scan displacement [mas] of the photocentre orbit in a fit record (period_days, eccentricity, tp_days, ti_mas = Thiele-Innes
    A, B, F, G) at the epochs of d. Subtracting it leaves the star's real noise, neighbour pull and five-parameter motion, e.g. for
    injection tests into real epochs.'''
    A, B, F, G = rec['ti_mas']
    P = rec['period_days']
    X, Y = gt._orbit_basis(np.asarray(d['t_ast_yr'], float), P, TAU * rec['tp_days'] / P, rec['eccentricity'], c_funcs)
    return gt.along_scan_separation(np.asarray(d['psi'], float), B * X + G * Y, A * X + F * Y)


def compare_with_sb1(rec, sb1, parallax_mas):
    '''
    Compare a fitted photocentre orbit (one record of fit_blend_variants) with an independent spectroscopic (SB1) orbit of the primary.
    sb1: dict(period, eccentricity, arg_periastron [deg], t_periastron [days, same time origin as the fit], semi_amplitude_primary [km/s]).
    parallax_mas: the parallax to convert a1 sin i to mas (use the bias-corrected one).
    Returns dict:
        period_ratio      P_fit / P_sb1
        d_ecc             e_fit - e_sb1
        d_omega_deg       omega_fit - omega_sb1, folded to [-90, 90): astrometry alone fixes omega only modulo 180 deg
        d_phase           (tp_fit - tp_sb1) / P_sb1, folded to [-0.5, 0.5)
        a1sini_mas        parallax * a1 sin i from K, P, e
        size_ratio        a0 sin(i_fit) / a1sini_mas. Equals 1 - beta / B for a photocentre that moves with the primary (beta = light
                          fraction of the companion, B = its mass fraction): 1 for a dark companion, below 1 for a luminous one, and
                          above 1 only if the astrometric orbit is too large (for example an unmodelled neighbour pull).
    '''
    P, e = float(sb1['period']), float(sb1['eccentricity'])
    a1sini = AU_PER_KMS_DAY * float(sb1['semi_amplitude_primary']) * P * np.sqrt(1 - e ** 2) * float(parallax_mas)
    out = dict(period_ratio=rec['period_days'] / P, d_ecc=rec['eccentricity'] - e, a1sini_mas=a1sini)
    dw = (rec['omega_deg'] - float(sb1['arg_periastron']) + 90.0) % 180.0 - 90.0
    out['d_omega_deg'] = dw
    if 't_periastron' in sb1 and np.isfinite(sb1['t_periastron']):
        out['d_phase'] = ((rec['tp_days'] - float(sb1['t_periastron'])) / P + 0.5) % 1.0 - 0.5
    out['size_ratio'] = rec['a0_mas'] * np.sin(np.radians(rec['inclination_deg'])) / a1sini if a1sini > 0 else np.nan
    return out


def summary_table(out, fmt='{variant:10s} {ok!s:5s} n={n_obs:4d}  P={period_days:9.2f} d  e={eccentricity:5.3f}  a0={a0_mas:7.3f} mas  '
                           'chi2nu={chi2_nu:6.2f}'):
    '''Text table of the variants.'''
    lines = []
    for r in out['records']:
        if r.get('ok') and 'period_days' in r:
            lines.append(fmt.format(**r))
        else:
            lines.append(f"{r['variant']:10s} failed: {r.get('reason', '')}")
    lines.append(f"neighbour inside the window in {out['n_in_window']} transits")
    return '\n'.join(lines)


# ------------------------------------------------------------------------------------------------ scene priors when the catalogue has no neighbour
def neighbour_prior_from_multipeak(psi, multipeak, flux_ratio=None, min_dlnL=5.0, branch_mas=600.0, max_dlnL_branch=10.0, **locate_kw):
    """
    Neighbour scene proposals from the DR4 per-transit multipeak flags (the IPD split the window into two peaks), via
    gaiamock_tertiary.locate_from_multipeak_rho. The flags fix the position angle modulo 180 deg, so every scene comes with its mirror.
    The separation is two-fold ambiguous: a near neighbour that crosses the along-scan split threshold (|s| > s0) and a far one cut off
    by the across-scan window edge (|t| < t_max) flag the same scan angles (simulation: rho = 300 mas gives an equal or better flag
    likelihood at rho ~ 1200 mas). So the best scene below and above branch_mas are both kept if their profile likelihood is within
    max_dlnL_branch of the best. A Gaia2D map or imaging breaks the ambiguity (neighbour_prior_from_map).
    flux_ratio: (value, sigma) if known, else free. Returns dict(scenes=[...], locate=locator output); scenes=[] if the flags do not
    localize a neighbour (dlnL < min_dlnL against a constant multipeak rate).
    """
    loc = gt.locate_from_multipeak_rho(psi, multipeak, **locate_kw)
    if not np.isfinite(loc.get('dlnL', np.nan)) or loc['dlnL'] < min_dlnL:
        return dict(scenes=[], locate=loc)
    th = np.radians(loc['theta_deg'])
    rg, pr = np.asarray(loc['rho_grid']), np.asarray(loc['profile_rho'])
    f = flux_ratio if flux_ratio is not None else (0.3, np.inf)
    scenes = []
    for sel in (rg < branch_mas, rg >= branch_mas):
        if not sel.any() or pr[sel].max() < pr.max() - max_dlnL_branch:
            continue
        j = np.flatnonzero(sel)[int(np.argmax(pr[sel]))]
        rho = float(rg[j])
        ok = sel & (pr >= pr[j] - 0.5)
        sig = float(np.hypot(max((rg[ok].max() - rg[ok].min()) / 2, 0.1 * rho), rho * np.radians(max(loc['sigma_theta_deg'], 1.0))))
        for sgn in (1.0, -1.0):
            scenes.append(dict(dra=(sgn * rho * np.sin(th), sig), ddec=(sgn * rho * np.cos(th), sig), flux_ratio=f))
    return dict(scenes=scenes, locate=loc)


def neighbour_prior_from_map(dra_mas, ddec_mas, flux_ratio, sigma_mas=20.0, sigma_flux_frac=0.3):
    """Neighbour prior from a reconstructed sky map (e.g. a Gaia2D peak): offset (mas) east and north of the source at J2017.5 and the
    flux ratio of the peak, with deliberately wide default uncertainties (map peaks are biased by the profile and the scan coverage)."""
    return dict(dra=(float(dra_mas), sigma_mas), ddec=(float(ddec_mas), sigma_mas),
                flux_ratio=(float(flux_ratio), sigma_flux_frac * float(flux_ratio)))


def fit_blend_scenes(d, scenes, c_funcs, **kw):
    """fit_blend_variants for each proposed scene (e.g. the two mirror scenes from the multipeak flags); for each variant keep the fit
    with the lowest chi2. Returns the same structure as fit_blend_variants plus 'scene_index' in every record."""
    best, inwin = {}, None
    for i, nb in enumerate(scenes):
        out = fit_blend_variants(d, nb, c_funcs, **kw)
        inwin = out['in_window'] if inwin is None else inwin | out['in_window']
        for r in out['records']:
            r = dict(r, scene_index=i)
            old = best.get(r['variant'])
            if old is None or (r.get('ok') and (not old.get('ok') or r['chi2'] < old['chi2'])):
                best[r['variant']] = r
    recs = list(best.values())
    return dict(records=recs, in_window=inwin, n_in_window=int(inwin.sum()) if inwin is not None else 0)


# ------------------------------------------------------------------------------------------------- linear pull (gaiamock-native search)
# With the neighbour's position, flux ratio and relative motion held at their catalog values, the pull in each transit is a fixed
# template T (the calibrated DR4 pull at amplitude 1; zero on multipeak transits) and its amplitude A enters linearly. On real DR4
# blended SB1 stars the data barely constrain the neighbour position (a 20 mas instead of 2 mas prior moves it by a median 25 mas and
# lowers chi2_nu by 1.5 %), so fixing it costs little. The model is gaiamock's 12-parameter orbit plus one linear column. For fixed
# (P, phi_p, ecc), gaiamock's chi2 of the data y - A T is exactly quadratic in A, so three calls to gaiamock's C likelihood give the
# profile chi2 (minimised over the nine linear orbit terms and A) and the best A. gaiamock's period search and its rejection sampler
# then work unchanged. Linear terms are profiled (maximised), as in gaiamock's own rejection sampler, not marginalised.
import ctypes                                                                  # noqa: E402

from gaiamock3plus import gaiamock as gm                                                          # noqa: E402

LINPULL_VARIANTS = ('pull_lin', 'pull_lin_free')
SEARCH_VARIANTS_BLENDED_V2 = LINPULL_VARIANTS
# v3: as v2 plus a constant barycentre acceleration with a zero-mean Gaussian prior of width neighbour['accel_sigma'] (mas/yr^2) for a
# neighbour at the binary's distance (bound candidate); without 'accel_sigma' these equal pull_lin / pull_lin_free.
LINPULL_ACC_VARIANTS = ('pull_lin_acc', 'pull_lin_free_acc')
SEARCH_VARIANTS_BLENDED_V3 = LINPULL_ACC_VARIANTS


def pull_template(d, neighbour, window=None):
    '''Along-scan centroid shift (mas) per transit at pull amplitude 1 from the neighbour at its catalog position, flux ratio and relative
    motion (gaiamock_tertiary.dr4_calibrated_bias_model; the binary's own orbital motion is neglected); zero on multipeak transits.'''
    s, u = neighbour_separations(d, neighbour)
    T = gt.centroid_bias(s, _value(neighbour['flux_ratio']), model=gt.dr4_calibrated_bias_model(d), window=gt._window_for(d, window), ac_mas=u)
    mp = d.get('multipeak')
    return np.where(np.asarray(mp, bool), 0.0, T) if mp is not None else T


def pull_shape_columns(d, neighbour, T, n_knots=3):
    """Columns that let the pull amplitude vary with along-scan separation: T x B_j(|s|) for tent functions B_j on n_knots knots at
    quantiles (0, ..., 1) of |s| over the transits with T != 0. The tents sum to 1, so equal coefficients give the single-amplitude pull
    (pull_lin_free); fit_linear_pull(shape=cols[:, 1:], T=cols[:, 0], amplitude=None) then fits n_knots amplitudes. Returns (n x n_knots)."""
    s, _ = neighbour_separations(d, neighbour)
    a = np.abs(np.asarray(s, float))
    on = np.abs(T) > 0
    if on.sum() < 3 * n_knots or n_knots < 2:
        return T[:, None]
    knots = np.quantile(a[on], np.linspace(0, 1, n_knots))
    knots = np.maximum.accumulate(knots + 1e-6 * np.arange(n_knots))
    B = np.empty((len(a), n_knots))
    for j in range(n_knots):
        y = np.zeros(n_knots); y[j] = 1.0
        B[:, j] = np.interp(a, knots, y)
    return T[:, None] * B


def _chi2_batch(d, y, P, phi_p, ecc, c_funcs):
    '''gaiamock's chi2 (nine linear terms solved) of data y at each (P, phi_p, ecc); C get_likelihoods_astrometry.'''
    P, phi_p, ecc = (np.ascontiguousarray(np.atleast_1d(x), dtype=np.double) for x in (P, phi_p, ecc))
    arr = [np.ascontiguousarray(d[k], dtype=np.double) for k in ('t_ast_yr', 'psi', 'plx_factor')]
    y = np.ascontiguousarray(y, dtype=np.double); err = np.ascontiguousarray(d['ast_err'], dtype=np.double)
    lnL = np.empty(len(P), dtype=np.double)
    c_funcs.get_likelihoods_astrometry(ctypes.c_int(len(y)), ctypes.c_int(len(P)), *[ctypes.c_void_p(a.ctypes.data) for a in arr],
                                       ctypes.c_void_p(y.ctypes.data), ctypes.c_void_p(err.ctypes.data), ctypes.c_void_p(P.ctypes.data),
                                       ctypes.c_void_p(phi_p.ctypes.data), ctypes.c_void_p(ecc.ctypes.data), ctypes.c_void_p(lnL.ctypes.data))
    return -2.0 * lnL


def accel_columns(d):
    """Along-scan design columns of a constant sky acceleration (accra, accdec in mas/yr^2): 0.5 t^2 sin(psi), 0.5 t^2 cos(psi)."""
    t, psi = np.asarray(d['t_ast_yr'], float), np.asarray(d['psi'], float)
    return np.c_[0.5 * t ** 2 * np.sin(psi), 0.5 * t ** 2 * np.cos(psi)]


def _extra_setup(d, T, amplitude, extra=None, extra_prior=None):
    """Data after fixed terms, extra linear columns and their Gaussian priors (mean, precision; precision 0 = flat).
    Columns: [T if the amplitude is free] + extra columns."""
    y = np.asarray(d['ast_obs'], float)
    fixed = amplitude is not None and np.isscalar(amplitude)
    cols, mu, prec = [], [], []
    if fixed:
        y = y - float(amplitude) * T
    else:
        cols.append(T)
        mu.append(0.0 if amplitude is None else float(amplitude[0]))
        prec.append(0.0 if amplitude is None else 1 / float(amplitude[1]) ** 2)
    if extra is not None:
        extra = np.atleast_2d(np.asarray(extra, float).T).T
        m0, s0 = (np.zeros(extra.shape[1]), np.full(extra.shape[1], np.inf)) if extra_prior is None else (np.broadcast_to(extra_prior[0], extra.shape[1]), np.broadcast_to(extra_prior[1], extra.shape[1]))
        for j in range(extra.shape[1]):
            cols.append(extra[:, j]); mu.append(float(m0[j])); prec.append(0.0 if not np.isfinite(s0[j]) else 1 / float(s0[j]) ** 2)
    C = np.vstack(cols).T if cols else np.zeros((len(y), 0))
    return y, C, np.array(mu), np.array(prec)


def linear_columns_profile(d, y, C, prior_mu, prior_prec, P, phi_p, ecc, c_funcs):
    """
    Profile chi2 of y - C a over gaiamock's nine linear orbit terms and the k extra coefficients a, at each (P, phi_p, ecc).
    For fixed (P, phi_p, ecc) gaiamock's chi2 of y - C a is exactly quadratic, c - 2 b.a + a.Q.a, so 1 + 2k + k(k-1)/2 calls to
    gaiamock's C likelihood give c, b and Q exactly (steps scaled per column for round-off). Gaussian priors (mean, precision) on a.
    Returns dict(chi2 = data chi2, chi2_total = data + prior, coef = best a (n x k)).
    """
    k = C.shape[1]
    q0 = _chi2_batch(d, y, P, phi_p, ecc, c_funcs)
    n = len(q0)
    if k == 0:
        return dict(chi2=q0, chi2_total=q0, coef=np.zeros((n, 0)))
    w = 1 / np.asarray(d['ast_err'], float) ** 2
    h = 10.0 / np.sqrt(np.maximum((w[:, None] * C ** 2).sum(0), 1e-300))       # step that moves chi2 by ~100 before the orbit absorbs it
    qp = np.empty((n, k)); qm = np.empty((n, k))
    for j in range(k):
        qp[:, j] = _chi2_batch(d, y - h[j] * C[:, j], P, phi_p, ecc, c_funcs)
        qm[:, j] = _chi2_batch(d, y + h[j] * C[:, j], P, phi_p, ecc, c_funcs)
    Qv = np.zeros((n, k, k))
    bv = 0.25 * (qm - qp)
    for j in range(k):
        Qv[:, j, j] = 0.5 * (qp[:, j] + qm[:, j]) - q0
    for j in range(k):
        for l in range(j + 1, k):
            qjl = _chi2_batch(d, y - h[j] * C[:, j] - h[l] * C[:, l], P, phi_p, ecc, c_funcs)
            Qv[:, j, l] = Qv[:, l, j] = 0.5 * (qjl - q0 + 2 * (bv[:, j] + bv[:, l]) - Qv[:, j, j] - Qv[:, l, l])
    Q = Qv / np.outer(h, h)[None]                                              # back to the coefficient scale a = h v
    b = bv / h[None]
    Qp = Q + np.diag(prior_prec)[None]
    bp = b + (prior_prec * prior_mu)[None]
    ridge = 1e-12 * np.maximum(np.abs(np.diagonal(Qp, axis1=1, axis2=2)), 1e-300)
    a = np.linalg.solve(Qp + ridge[:, :, None] * np.eye(k)[None], bp[:, :, None])[:, :, 0]
    chi2 = q0 - 2 * np.einsum('nj,nj->n', b, a) + np.einsum('nj,njl,nl->n', a, Q, a)
    return dict(chi2=chi2, chi2_total=chi2 + ((a - prior_mu[None]) ** 2 * prior_prec[None]).sum(1), coef=a)


def linpull_profile(d, T, P, phi_p, ecc, c_funcs, amplitude=None, extra=None, extra_prior=None):
    """Profile chi2 over the nine linear orbit terms, the pull amplitude A and optional extra linear columns at each (P, phi_p, ecc).
    amplitude: None = A free (flat prior); a float = A fixed; (A0, sigma) = Gaussian prior (its chi2 term is in chi2_total only).
    extra: (n_obs x k) columns, e.g. accel_columns(d); extra_prior: (mean, sigma) per column (sigma inf = flat).
    Returns dict(chi2 = data chi2, chi2_total = data + prior, amplitude = best A, extra = best extra coefficients)."""
    y, C, m, pr = _extra_setup(d, T, amplitude, extra, extra_prior)
    out = linear_columns_profile(d, y, C, m, pr, np.atleast_1d(P), np.atleast_1d(phi_p), np.atleast_1d(ecc), c_funcs)
    fixed = amplitude is not None and np.isscalar(amplitude)
    A = np.full(len(out['chi2']), float(amplitude)) if fixed else out['coef'][:, 0]
    return dict(chi2=out['chi2'], chi2_total=out['chi2_total'], amplitude=A, extra=out['coef'][:, (0 if fixed else 1):])


def _design(d, P, phi_p, ecc, c_funcs, T=None, extra=None):
    """gaiamock's linear design matrix (ra_off, pmra, dec_off, pmdec, parallax, B, G, A, F) at one (P, phi_p, ecc), then T and extra columns."""
    t, psi, pf = d['t_ast_yr'], d['psi'], d['plx_factor']
    E = gm.solve_kepler_eqn_on_array(M=2 * np.pi / P * t * 365.25 - phi_p, ecc=ecc, c_funcs=c_funcs)
    X, Y = np.cos(E) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(E)
    cols = [np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), pf, X * np.sin(psi), Y * np.sin(psi), X * np.cos(psi), Y * np.cos(psi)]
    if T is not None:
        cols.append(T)
    M = np.vstack(cols).T
    return M if extra is None else np.hstack([M, np.atleast_2d(np.asarray(extra, float).T).T])


def _linear_solve(d, theta, c_funcs, T, amplitude, extra=None, extra_prior=None):
    """Linear terms at fixed theta = (P, phi_p, ecc): returns (mu, covariance, model) with mu = 9 orbit terms (+ A if free) (+ extra)."""
    w = 1 / np.asarray(d['ast_err'], float) ** 2
    y, C, m, pr = _extra_setup(d, T, amplitude, extra, extra_prior)
    M = np.hstack([_design(d, *theta, c_funcs), C])
    Fm, rhs = M.T @ (M * w[:, None]), M.T @ (w * y)
    Fm[9:, 9:] += np.diag(pr); rhs[9:] += pr * m                               # Gaussian prior rows
    cov = np.linalg.inv(Fm)
    mu = cov @ rhs
    fixed = amplitude is not None and np.isscalar(amplitude)
    model = M @ mu + (float(amplitude) * T if fixed else 0.0)
    return mu, cov, model


def no_orbit_chi2(d, T=None, amplitude=None, extra=None, extra_prior=None):
    """chi2 of the five-parameter astrometric model without an orbit (plus the pull template T: fixed if amplitude is a float, free
    otherwise, and extra linear columns with Gaussian priors). With the orbit model's chi2 it gives dchi2_orbit = chi2_no_orbit - chi2."""
    t, psi, pf = (np.asarray(d[k], float) for k in ('t_ast_yr', 'psi', 'plx_factor'))
    w = 1 / np.asarray(d['ast_err'], float) ** 2
    M5 = np.c_[np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), pf]
    if T is None:
        y, C, m, pr = np.asarray(d['ast_obs'], float), np.zeros((len(t), 0)), np.zeros(0), np.zeros(0)
    else:
        y, C, m, pr = _extra_setup(d, T, amplitude, extra, extra_prior)
    M = np.hstack([M5, C])
    Fm, rhs = M.T @ (M * w[:, None]), M.T @ (w * y)
    Fm[5:, 5:] += np.diag(pr); rhs[5:] += pr * m
    mu = np.linalg.lstsq(Fm, rhs, rcond=None)[0]
    return float(np.sum(w * (y - M @ mu) ** 2))


def fit_linear_pull(d, neighbour, c_funcs, amplitude=1.0, L=np.array([20.0, 0.0, 0.0]), U=np.array([4000.0, 2 * np.pi, 0.95]), n_cycles=3,
                    optimizer=None, T=None, accel_sigma=None, shape=None):
    """
    Orbit + linear pull. amplitude: 1.0 (calibrated pull, fixed), None (free, flat prior) or (A0, sigma).
    accel_sigma: None, or sigma (mas/yr^2) of a zero-mean Gaussian prior on a constant sky acceleration of the binary's barycentre
    (accra, accdec; two more linear columns), e.g. the physical limit G m3 / rho^2 for a bound neighbour (physical_acceleration_prior).
    Search: gaiamock.fit_orbital_solution_nonlinear on y - A T (- acceleration), alternating with the exact best linear extras
    (n_cycles), from A = start and A = 0; then a Nelder-Mead polish of the exact profile chi2 in (log P, phi_p, ecc). Uncertainties: full
    Fisher matrix of all parameters (nonlinear by finite differences of the model), as gaiamock (not scaled by chi2_nu).
    Returns dict(theta = (P, phi_p, ecc), mu, amplitude, sigma_amplitude, accel (2), sigma_accel (2), chi2, chi2_total, n_par, nu,
    covariance (full), names, T, model).
    """
    if optimizer is None:
        optimizer = "v2" if L[0] < 20 else "periodogram_multistart"
    from scipy.optimize import minimize
    T = pull_template(d, neighbour) if T is None else T
    t, psi, pf, err = d['t_ast_yr'], d['psi'], d['plx_factor'], d['ast_err']
    y = np.asarray(d['ast_obs'], float)
    fixed = amplitude is not None and np.isscalar(amplitude)
    ex, exp_ = (accel_columns(d), (0.0, float(accel_sigma))) if accel_sigma is not None else (None, None)
    nx = 0 if ex is None else ex.shape[1]
    ns = 0
    if shape is not None:                                                      # extra pull-shape columns (pull_shape_columns), flat prior
        S = np.atleast_2d(np.asarray(shape, float).T).T
        ns = S.shape[1]
        if ex is None:
            ex, exp_ = S, (np.zeros(ns), np.full(ns, np.inf))
        else:
            ex = np.hstack([S, ex])
            exp_ = (np.zeros(ns + nx), np.r_[np.full(ns, np.inf), np.full(nx, float(accel_sigma))])
        nx = ex.shape[1]
    tol_ex = 1e-3 * (max(float(accel_sigma), 1e-3) if accel_sigma is not None else 1.0)
    prof_full = lambda th: linpull_profile(d, T, th[0], th[1], th[2], c_funcs, amplitude, ex, exp_)
    prof = lambda th: float(prof_full(th)['chi2_total'][0])
    starts = [float(amplitude)] if fixed else [1.0 if amplitude is None else float(amplitude[0]), 0.0]
    best = None
    for A in starts:
        a_ex = np.zeros(nx)
        for _ in range(1 if (fixed and nx == 0) else n_cycles):
            yy = y - A * T - (ex @ a_ex if nx else 0.0)
            th = np.asarray(gm.fit_orbital_solution_nonlinear(t, psi, pf, yy, err, c_funcs, L=L, U=U, optimizer=optimizer), float)
            p = prof_full(th)
            c, A_new, ex_new = float(p['chi2_total'][0]), float(p['amplitude'][0]), p['extra'][0]
            if best is None or c < best[0]:
                best = (c, th.copy())
            if abs(A_new - A) < 1e-3 and (nx == 0 or np.all(np.abs(ex_new - a_ex) < tol_ex)):
                break
            A, a_ex = A_new, ex_new
    th0 = best[1]

    def obj(z):
        P, ph, e = np.exp(z[0]), np.mod(z[1], 2 * np.pi), z[2]
        if not (L[0] <= P <= U[0]) or not (0.0 <= e <= U[2]):
            return 1e30
        return prof((P, ph, e))
    res = minimize(obj, [np.log(th0[0]), th0[1], th0[2]], method='Nelder-Mead', options=dict(xatol=1e-6, fatol=1e-6, maxiter=2000))
    th = np.array([np.exp(res.x[0]), np.mod(res.x[1], 2 * np.pi), res.x[2]]) if res.fun <= best[0] else th0
    mu, cov_lin, model = _linear_solve(d, th, c_funcs, T, amplitude, ex, exp_)
    p = prof_full(th)
    # full Fisher matrix: linear columns + numerical derivatives of the model in (P, phi_p, ecc) at fixed linear terms
    w = 1 / np.asarray(err, float) ** 2
    Tcol = None if fixed else T
    Mfull = _design(d, *th, c_funcs, T=Tcol, extra=ex)
    lin = mu[:Mfull.shape[1]]
    J = [Mfull]
    for k, h in ((0, 1e-5 * th[0]), (1, 1e-5), (2, 1e-5)):
        tp, tm = th.copy(), th.copy(); tp[k] += h; tm[k] -= h
        J.append(((_design(d, *tp, c_funcs, T=Tcol, extra=ex) @ lin) - (_design(d, *tm, c_funcs, T=Tcol, extra=ex) @ lin))[:, None] / (2 * h))
    J = np.hstack(J)
    Fm = J.T @ (J * w[:, None])
    _, _, _, pr = _extra_setup(d, T, amplitude, ex, exp_)
    Fm[9:9 + len(pr), 9:9 + len(pr)] += np.diag(pr)
    try:
        cov = np.linalg.inv(Fm)
    except np.linalg.LinAlgError:
        cov = np.full_like(Fm, np.nan)
    has_acc = accel_sigma is not None
    names = (['ra_off', 'pmra', 'dec_off', 'pmdec', 'parallax', 'B', 'G', 'A', 'F'] + ([] if fixed else ['amplitude']) +
             [f'shape_{j}' for j in range(ns)] + (['acc_ra', 'acc_dec'] if has_acc else []) + ['period', 'phi_p', 'ecc'])
    n_par = 12 + (0 if fixed else 1) + nx
    ia = [names.index(k) for k in ('acc_ra', 'acc_dec')] if has_acc else []
    return dict(theta=th, mu=mu, amplitude=float(p['amplitude'][0]), sigma_amplitude=np.nan if fixed else float(np.sqrt(cov[9, 9])),
                accel=np.array([mu[i] for i in ia]) if has_acc else np.full(2, np.nan),
                sigma_accel=np.array([np.sqrt(cov[i, i]) for i in ia]) if has_acc else np.full(2, np.nan), accel_sigma_prior=accel_sigma,
                shape_coef=np.array(mu[10:10 + ns]) if ns else None,
                chi2=float(p['chi2'][0]), chi2_total=float(p['chi2_total'][0]), n_par=n_par, nu=len(y) - n_par, covariance=cov, names=names,
                T=T, model=model, period_at_bound=bool(th[0] < 1.01 * L[0] or th[0] > 0.99 * U[0]),
                chi2_no_orbit=no_orbit_chi2(d, T, amplitude, ex, exp_))


def _linpull_record(fit, label, n):
    nm, cov, mu = fit['names'], fit['covariance'], fit['mu']
    B, G, A, F = mu[5], mu[6], mu[7], mu[8]
    ix = [nm.index(k) for k in ('A', 'B', 'F', 'G')]
    summ = go._photocenter_summary(np.array([A, B, F, G]), None)
    P, ph, e = fit['theta']
    sd = lambda k: float(np.sqrt(cov[nm.index(k), nm.index(k)]))
    return dict(variant=label, ok=True, n_obs=int(n), chi2=fit['chi2'], n_par=fit['n_par'], chi2_nu=fit['chi2'] / max(fit['nu'], 1),
                period_days=float(P), eccentricity=float(e), a0_mas=float(summ['a0_mas']),
                sigma_a0_mas=_a0_sigma_from_ti([A, B, F, G], cov[np.ix_(ix, ix)]), inclination_deg=float(summ['inclination_deg']),
                sigma_period_days=sd('period'), parallax_mas=float(mu[4]), sigma_parallax_mas=sd('parallax'),
                period_at_bound=fit['period_at_bound'], omega_deg=float(np.degrees(summ['argument_periastron_radians'])),
                node_deg=float(np.degrees(summ['node_radians'])), tp_days=float(ph * P / TAU), ti_mas=[float(A), float(B), float(F), float(G)],
                pull_amplitude=fit['amplitude'], sigma_pull_amplitude=fit['sigma_amplitude'],
                acc_ra=float(fit.get('accel', [np.nan] * 2)[0]), acc_dec=float(fit.get('accel', [np.nan] * 2)[1]),
                sigma_acc_ra=float(fit.get('sigma_accel', [np.nan] * 2)[0]), sigma_acc_dec=float(fit.get('sigma_accel', [np.nan] * 2)[1]),
                acc_prior_sigma=float(fit['accel_sigma_prior']) if fit.get('accel_sigma_prior') is not None else np.nan,
                dchi2_orbit=float(fit['chi2_no_orbit'] - fit['chi2']) if 'chi2_no_orbit' in fit else np.nan)


def sample_linear_pull_posterior(d, T, c_funcs, amplitude=None, n_draws=2_000_000, P_range=(20.0, 4000.0), max_ecc=0.95, error_scale=1.0,
                                 chunk=200_000, n_linear_max=5000, seed=0, accel_sigma=None):
    '''
    Rejection sampling of (P, phi_p, ecc) as gaiamock (gaiamock.generate_prior_samples / get_astrometric_likelihoods): prior uniform in
    frequency 1/P, in ecc (up to max_ecc) and in phi_p; likelihood exp(-chi2_profile / 2 / error_scale^2), with the nine linear orbit terms
    and the pull amplitude profiled. Accepted draws then get their linear terms drawn from the conditional Gaussian, so a0, A, B, F, G,
    parallax and the pull amplitude are posterior samples too. A few accepted draws (n_accept < ~100) mean the posterior is too narrow for
    rejection sampling: use MCMC (gaiamock_tertiary.sample_tertiary_posterior) or more draws.
    Returns dict(P, phi_p, ecc, amplitude, a0_mas, parallax_mas, thiele_innes (n x 4: A, B, F, G), n_draws, n_accept, chi2_min, error_scale).
    '''
    rng = np.random.default_rng(seed)
    ex, exp_ = (accel_columns(d), (0.0, float(accel_sigma))) if accel_sigma is not None else (None, None)
    keep = []
    lnmax = -np.inf
    for i0 in range(0, int(n_draws), int(chunk)):
        m = min(int(chunk), int(n_draws) - i0)
        P = 1 / rng.uniform(1 / P_range[1], 1 / P_range[0], m)
        e = rng.uniform(0, max_ecc, m); ph = rng.uniform(0, 2 * np.pi, m)
        lnL = -0.5 * linpull_profile(d, T, P, ph, e, c_funcs, amplitude, ex, exp_)['chi2_total'] / error_scale ** 2
        lnmax = max(lnmax, lnL.max())
        sel = lnL > lnmax - 50.0                                               # keep candidates within 50 of the running maximum
        keep.append(np.c_[P[sel], ph[sel], e[sel], lnL[sel]])
    K = np.vstack(keep)
    acc = K[np.log(rng.uniform(size=len(K))) < K[:, 3] - lnmax]
    rng.shuffle(acc)
    out = dict(P=acc[:, 0], phi_p=acc[:, 1], ecc=acc[:, 2], n_draws=int(n_draws), n_accept=len(acc), chi2_min=float(-2 * lnmax * error_scale ** 2),
               error_scale=error_scale)
    lin = []
    for P, ph, e, _ in acc[:n_linear_max]:
        mu, cov, _ = _linear_solve(d, (P, ph, e), c_funcs, T, amplitude, ex, exp_)
        lin.append(rng.multivariate_normal(mu, cov * error_scale ** 2))
    fixed = amplitude is not None and np.isscalar(amplitude)
    lin = np.array(lin).reshape(-1, 9 + (0 if fixed else 1) + (0 if ex is None else 2))
    B, G, A, F = lin[:, 5], lin[:, 6], lin[:, 7], lin[:, 8]
    u = 0.5 * (A ** 2 + B ** 2 + F ** 2 + G ** 2); v = A * G - B * F
    out.update(a0_mas=np.sqrt(u + np.sqrt(np.maximum(u ** 2 - v ** 2, 0))), parallax_mas=lin[:, 4], thiele_innes=np.c_[A, B, F, G],
               amplitude=np.full(len(lin), float(amplitude)) if fixed else lin[:, 9],
               accel=lin[:, -2:] if ex is not None else np.full((len(lin), 2), np.nan))
    return out


# ------------------------------------------------------------------------------------------------------------------- front door (one call)
# fit_blended_orbit runs the configuration validated on the B1 calibration half (s1; work/blend_benchmark_20261206/ITERATIONS.md,
# iterations 10-14): per-transit blend noise s1_v1, the linear pull at the catalog neighbour position (fixed calibrated amplitude and free
# amplitude), plain + harmonic for a star whose neighbours never enter the window, the search rule (lowest BIC among the models for that
# class, scaled significance >= 5), and a bound-neighbour barycentre acceleration where it can matter.
SAME_DISTANCE_FRAC = 0.3          # |varpi_nb - varpi| / varpi below this: bound candidate (iteration 14)
NEIGHBOUR_MASS_FACTOR = 2.0       # neighbour mass limit = 2 x its main-sequence mass (room for an unresolved binary neighbour)
ACCEL_MIN_CURVATURE_MAS = 0.1     # fit the acceleration only if the physical limit can bend the track by this much over the data span
ACCEL_MAX_OVER_BOUND = 2.0        # reject an acceleration model whose |a| exceeds this multiple of the physical limit (iteration 14)
NOISE_SCALE_BOUNDS = (0.3, 6.0)    # per-star blend-noise scale for noise_scale='ml'
NOISE_SCALE_MIN_TRANSITS = 10     # transits with blend noise needed to fit the scale
NOISE_TABLES = {'s1_v1': BLEND_JITTER_S1_V1}
# Pull scale (s1, REAL DR4 full-transit epochs, blend noise s1_v1): free-amplitude fits of 225 blended SB1 stars with a well-measured
# amplitude give ln A = 0.652 - 1.17 log10(rho / 500 mas) + 0.284 (dG - 2), intrinsic scatter 0.79 in ln A (errors 0.055, 0.24, 0.048).
# The calibrated DR4 pull model (gaiamock_tertiary.dr4_calibrated_bias_model) is about 2.2 times too small at the median.
PULL_SCALE_S1_V1 = dict(name='s1_v1', c0=0.652, c_rho=-1.17, c_dg=0.284, rho0_mas=500.0, dg0=2.0, ln_scatter=0.787, clip=(0.5, 6.0))


def pull_scale(nb, table=PULL_SCALE_S1_V1):
    '''Expected pull amplitude for one neighbour (relative to the calibrated DR4 pull model) from its separation and contrast.'''
    rho = nb.get('rho_mas', np.hypot(_value(nb['dra']), _value(nb['ddec'])))
    dg = nb.get('delta_g', -2.5 * np.log10(max(_value(nb['flux_ratio']), 1e-12)))
    lnA = table['c0'] + table['c_rho'] * np.log10(max(rho, 1.0) / table['rho0_mas']) + table['c_dg'] * (dg - table['dg0'])
    return float(np.clip(np.exp(lnA), *table['clip']))


def neighbour_mass_limit(abs_g):
    """Generous mass (Msun) of a neighbour at absolute G magnitude abs_g: NEIGHBOUR_MASS_FACTOR x the main-sequence mass; 2 Msun when
    abs_g is unknown or off the table. A white-dwarf neighbour can exceed it."""
    if not np.isfinite(abs_g):
        return 2.0
    m, MG = gt._main_sequence_table()
    o = np.argsort(MG)
    m_ms = float(np.interp(abs_g, MG[o], m[o], left=np.nan, right=np.nan))
    return NEIGHBOUR_MASS_FACTOR * m_ms if np.isfinite(m_ms) else 2.0


def neighbour_from_gaia(target, neighbour, parallax_bias=0.0):
    """
    Neighbour dict for fit_blended_orbit from two Gaia DR4 gaia_source rows (mappings with ra, dec [deg], phot_g_mean_mag and, if
    available, pmra, pmdec [mas/yr], parallax [mas], ra_error, dec_error [mas]); positions at the DR4 reference epoch J2017.5.
    Bound candidate (|varpi_nb - varpi| < 0.3 varpi): the pair shares the parallax (dplx = 0) and gets accel_sigma = G m3 / rho^2
    (physical_acceleration_prior; m3 = neighbour_mass_limit at the binary's distance). Otherwise dplx = max(varpi_nb, 0) - varpi.
    parallax_bias: subtracted from the target parallax for the acceleration limit (DR4 tentative_parallax_bias).
    """
    g = lambda r, k, default=np.nan: float(r[k]) if k in r and r[k] is not None and np.isfinite(float(r[k])) else default
    dec0 = np.radians(g(target, 'dec'))
    dra = (g(neighbour, 'ra') - g(target, 'ra')) * np.cos(dec0) * 3.6e6
    ddec = (g(neighbour, 'dec') - g(target, 'dec')) * 3.6e6
    dG = g(neighbour, 'phot_g_mean_mag') - g(target, 'phot_g_mean_mag')
    sig = max(2.0, float(np.hypot(g(neighbour, 'ra_error', 2.0), g(neighbour, 'dec_error', 2.0))))
    f = 10 ** (-0.4 * dG)
    nb = dict(dra=(dra, sig), ddec=(ddec, sig), flux_ratio=(f, 0.4 * np.log(10) * 0.1 * f), delta_g=dG, rho_mas=float(np.hypot(dra, ddec)),
              source_id=neighbour.get('source_id') if hasattr(neighbour, 'get') else None)
    for k, c in (('pmra_rel', 'pmra'), ('pmdec_rel', 'pmdec')):
        if np.isfinite(g(neighbour, c)) and np.isfinite(g(target, c)):
            nb[k] = (g(neighbour, c) - g(target, c), 1.0)       # the binary's catalog motion is perturbed by its orbit
    plx, plx_nb = g(target, 'parallax'), g(neighbour, 'parallax')
    nb['bound'] = bool(np.isfinite(plx) and plx > 0 and np.isfinite(plx_nb) and abs(plx_nb - plx) / plx < SAME_DISTANCE_FRAC)
    if nb['bound']:
        nb['dplx'] = 0.0
        p = plx - parallax_bias
        if p > 0:
            m3 = neighbour_mass_limit(g(neighbour, 'phot_g_mean_mag') + 5 * np.log10(p) - 10)
            nb['mass_limit'] = m3
            nb['accel_sigma'] = float(gt.physical_acceleration_prior(nb['rho_mas'], p, m3, m3 + 2.0)['limits']['acc_binary'])
    elif np.isfinite(plx) and np.isfinite(plx_nb):
        nb['dplx'] = max(plx_nb, 0.0) - plx
    return nb


def _jitter_multi(d, neighbours, table):
    sig2 = np.zeros(len(d['t_ast_yr']))
    for nb in neighbours:
        sig2 += blend_jitter(d, nb, table) ** 2
    if neighbours:                                                    # the multipeak constant once, not once per neighbour
        mp = np.asarray(d.get('multipeak', np.zeros(len(sig2), bool)), bool)
        sig2 = np.where(mp, table['sigma_multipeak_mas'] ** 2, sig2)
    return np.sqrt(sig2)


def fit_blended_orbit(d, neighbours=(), c_funcs=None, *, noise='s1_v1', acceleration='auto', period_bounds=(20.0, 4000.0), max_ecc=0.95,
                      min_significance=SEARCH_MIN_SIGNIFICANCE, harmonics=(3, 5, 7, 9, 11, 13, 15, 17), min_obs=25, keep_fits=True,
                      noise_scale='ml', pull_scale_table=None, pull_shape=None, clip=None, ecc_retry=None, pull_prior=None,
                      optimizer=None):
    """
    Astrometric orbit of a source with zero, one or several neighbours, in one call.

    d: DR4-style epoch dict with every transit (epochs_from_bhumi_h5, gaiamock_tertiary.epoch_astrometry_from_dr4 or epochs_from_arrays;
       keep the multipeak flags if you have them). neighbours: list of dicts from neighbour_from_gaia (or dicts with dra, ddec [mas] and
       flux_ratio, optionally pmra_rel, pmdec_rel [mas/yr], dplx [mas], accel_sigma [mas/yr^2]). Empty: isolated star.
    noise: 's1_v1' (calibrated per-transit blend noise added to the formal errors) or None.
    pull_scale_table: None (template at the calibrated DR4 pull model) or PULL_SCALE_S1_V1 (each neighbour's template scaled by its
       expected amplitude from separation and contrast; the free amplitude is then relative to that).
    noise_scale: 'ml' (default; B1 s1: same recovery as None, blended chi2_nu 1.23 instead of 1.80) or None: after a first pass, scale the blend noise of this star by the maximum-likelihood factor k (bounds
       NOISE_SCALE_BOUNDS) from the chosen model's residuals, then refit (k in out['noise_scale']).
    acceleration: 'auto' (bound neighbours whose physical limit can bend the track by >= 0.1 mas), True, or False.
    pull_prior: None, or a width w: replaces pull_lin_free by pull_lin_prior, whose amplitude has a Gaussian prior with mean 1 and width w
       (relative to the template; use with pull_scale_table, which sets the expected amplitude per neighbour; s1 scatter 0.79 in ln A).
    ecc_retry: None, or an eccentricity cap (e.g. 0.8): if the chosen orbit has e > 0.9, every model is refit with max_ecc = ecc_retry and
       the capped solution is kept when its significance is higher (flagged; out['ecc_capped'] = True).
    clip: None, or a threshold c: with a neighbour in the window, transits whose residual from the first-pass chosen model exceeds
       c x their error are dropped (up to 10 % of the transits, worst first) and every model is refit (after the noise scale, if any);
       out['n_clipped'] gives the number.
    optimizer: None (gaiamock's default 'periodogram_multistart', as frozen in v1) or a gaiamock optimizer name for the plain and pull
       models. Use 'periodogram_multistart_v2' with period_bounds below about 20 d: its grid is uniform in frequency, while the default
       log grid undersamples short periods (peak width P/T in ln P).
    pull_shape: None, or a number of knots (>= 2): adds the model pull_shape, whose pull amplitude varies with along-scan separation
       (pull_shape_columns, on the neighbour with the most in-window transits).

    Models: with a neighbour inside the window in any transit, the linear pull at the catalog position with the calibrated amplitude
    (pull_lin) and with a free amplitude (pull_lin_free), plus the same with a barycentre acceleration (pull_lin_acc, pull_lin_free_acc)
    when applicable; otherwise plain and harmonic. The orbit reported is the lowest-BIC model of that class, if its significance
    a0 / (sigma_a0 sqrt(max(chi2_nu, 1))) >= min_significance.

    Returns dict(detected, secure (passes the fit-quality and period checks below), secure_reasons (failed checks),
    orbit (record of the chosen model or None), model, significance, records (every model), fits (fit dicts of the
    linear models), neighbours (with n_in_window), n_in_window, noise, flags (list of warnings), d (epochs with the noise added), T
    (summed pull template at amplitude 1)).
    """
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    neighbours = [dict(nb) for nb in neighbours]
    L = np.array([period_bounds[0], 0.0, 0.0]); U = np.array([period_bounds[1], TAU, max_ecc])
    if optimizer is None and period_bounds[0] < 20:
        optimizer = "v2"
    OPT = {} if optimizer is None else dict(optimizer=optimizer)
    n = len(d['t_ast_yr'])
    inwin = np.zeros(n, bool)
    T = np.zeros(n)
    for nb in neighbours:
        w = neighbour_in_window(d, nb)
        nb['n_in_window'] = int(w.sum())
        inwin |= w
        if w.any():
            nb['pull_scale'] = pull_scale(nb, pull_scale_table) if pull_scale_table is not None else 1.0
            T = T + nb['pull_scale'] * pull_template(d, nb)
    table = NOISE_TABLES.get(noise) if isinstance(noise, str) else noise
    dd = dict(d)
    if table is not None and neighbours:
        dd['ast_err'] = np.sqrt(np.asarray(d['ast_err'], float) ** 2 + _jitter_multi(d, [nb for nb in neighbours if nb['n_in_window'] > 0], table) ** 2)
    blended = bool(inwin.any())
    span = float(np.ptp(d['t_ast_yr'])) if n else 0.0
    acc_bound = float(np.sqrt(sum(nb.get('accel_sigma', 0.0) ** 2 for nb in neighbours if nb.get('bound'))))
    use_acc = blended and acc_bound > 0 and (acceleration is True or (acceleration == 'auto' and 0.5 * acc_bound * (span / 2) ** 2 >= ACCEL_MIN_CURVATURE_MAS))
    models = (['pull_lin', 'pull_lin_free'] + (['pull_lin_acc', 'pull_lin_free_acc'] if use_acc else [])) if blended else ['plain', 'harmonic']
    if blended and pull_prior is not None:
        models = [('pull_lin_prior' if v == 'pull_lin_free' else 'pull_lin_prior_acc' if v == 'pull_lin_free_acc' else v) for v in models]
    SH = None
    if blended and pull_shape:
        main = max((nb for nb in neighbours if nb['n_in_window'] > 0), key=lambda nb: nb['n_in_window'] * _value(nb['flux_ratio']))
        SH = pull_shape_columns(d, main, T, int(pull_shape))
        if SH.shape[1] > 1:
            models.append('pull_shape')
    out = dict(detected=False, secure=False, secure_reasons=('insufficient_transits',),
               orbit=None, model=None, significance=np.nan, records=[], fits={}, neighbours=neighbours, n_in_window=int(inwin.sum()),
               noise=table.get('name', 'custom') if table is not None else None, flags=[], d=dd, T=T, accel_bound=acc_bound, noise_scale=1.0)
    if n < min_obs:
        out['flags'].append(f'only {n} transits (< {min_obs}); no fit')
        return out

    def run(dd):
        recs, fits = [], {}
        for v in models:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    if v == 'plain':
                        rec = _tertiary_record(gt.fit_orbital_solution_with_tertiary(dd, c_funcs, None, L=L, U=U, **OPT), v, n)
                        rec['dchi2_orbit'] = no_orbit_chi2(dd) - rec['chi2'] if rec.get('ok') else np.nan
                    elif v == 'harmonic':
                        H = tuple(harmonics[:max(0, int((n / 2 - 12) // 2))])
                        data = go.ALData(dd['t_ast_yr'], dd['psi'], dd['plx_factor'], dd['ast_obs'], dd['ast_err'])
                        rec = _harmonic_record(go.search_orbits(data, period_bounds, scan_harmonics=H, c_funcs=c_funcs), n)
                        rec['dchi2_orbit'] = no_orbit_chi2(dd) - rec['chi2'] if rec.get('ok') and 'chi2' in rec else np.nan
                    elif v == 'pull_shape':
                        fit = fit_linear_pull(dd, None, c_funcs, amplitude=None, L=L, U=U, T=SH[:, 0], shape=SH[:, 1:], **OPT)
                        rec = _linpull_record(fit, v, n)
                        rec['shape_coef'] = [float(fit['amplitude'])] + [float(x) for x in fit['shape_coef']]
                        fits[v] = fit
                    else:
                        fixed = v in ('pull_lin', 'pull_lin_acc')
                        amp = 1.0 if fixed else ((1.0, float(pull_prior)) if v.startswith('pull_lin_prior') else None)
                        fit = fit_linear_pull(dd, None, c_funcs, amplitude=amp, L=L, U=U, T=T,
                                              accel_sigma=acc_bound if v.endswith('_acc') else None, **OPT)
                        rec = _linpull_record(fit, v, n)
                        fits[v] = fit
                        if v.endswith('_acc'):
                            rec['acc_over_bound'] = float(np.hypot(rec['acc_ra'], rec['acc_dec']) / acc_bound)
                            if rec['acc_over_bound'] > ACCEL_MAX_OVER_BOUND:
                                rec['ok_for_search'] = False
                recs.append(rec)
            except Exception as exc:                                # record and continue
                recs.append(dict(variant=v, ok=False, n_obs=n, reason=f'{type(exc).__name__}: {str(exc)[:160]}'))
        pool = [r for r in recs if r.get('ok_for_search', True)]
        return recs, fits, recommend(pool, variants=models)

    recs, fits, best = run(dd)
    if noise_scale == 'ml' and blended and table is not None and best is not None and best['variant'] in fits:
        # per-star scale k of the blend noise: maximum likelihood of the chosen model's residuals, sigma^2 = err^2 + k^2 jitter^2
        from scipy.optimize import minimize_scalar
        sf2 = np.asarray(d['ast_err'], float) ** 2
        sb2 = np.asarray(dd['ast_err'], float) ** 2 - sf2
        r2 = (np.asarray(d['ast_obs'], float) - fits[best['variant']]['model']) ** 2
        if np.sum(sb2 > 1e-12) >= NOISE_SCALE_MIN_TRANSITS:
            nll = lambda lk: float(np.sum(r2 / (sf2 + np.exp(2 * lk) * sb2) + np.log(sf2 + np.exp(2 * lk) * sb2)))
            k = float(np.exp(minimize_scalar(nll, bounds=np.log(NOISE_SCALE_BOUNDS), method='bounded').x))
            dd = dict(d, ast_err=np.sqrt(sf2 + k ** 2 * sb2))
            out.update(d=dd, noise_scale=k)
            recs, fits, best = run(dd)
    out['n_clipped'] = 0
    if clip is not None and blended and best is not None and best['variant'] in fits:
        dd = out['d']
        z = np.abs(np.asarray(dd['ast_obs'], float) - fits[best['variant']]['model']) / np.asarray(dd['ast_err'], float)
        n_max = int(0.1 * n)
        bad = np.argsort(-z)[:n_max]
        bad = bad[z[bad] > float(clip)]
        if len(bad) and n - len(bad) >= min_obs:
            keep = np.ones(n, bool); keep[bad] = False
            dd = _subset(dd, keep)
            T = T[keep]
            if SH is not None:
                SH = SH[keep]
            n = int(keep.sum())
            out.update(d=dd, T=T, n_clipped=int(len(bad)), clipped_transits=np.flatnonzero(~keep))
            recs, fits, best = run(dd)
    out['ecc_capped'] = False
    if ecc_retry is not None and best is not None and best['eccentricity'] > 0.9 and ecc_retry < U[2]:
        U0 = U
        U = U.copy(); U[2] = float(ecc_retry)
        recs2, fits2, best2 = run(out['d'])
        if best2 is not None and best2['significance'] > best['significance']:
            recs, fits, best = recs2, fits2, best2
            out['ecc_capped'] = True
            out['flags'].append(f"first solution at e > 0.9 had a poorly measured a0; refit with e <= {ecc_retry:.2f} (check the eccentricity)")
        else:
            U = U0
    out['records'] = recs
    out['fits'] = fits if keep_fits else {}
    if best is not None:
        out.update(orbit=best, model=best['variant'], significance=best['significance'], detected=bool(best['significance'] >= min_significance))
    out['flags'] = _fit_flags(out, span, min_significance)
    out['secure_reasons'] = orbit_security_failures(
        out['orbit'], out['records'], detected=out['detected'], span_days=span * 365.25,
        error_origin=d.get('v2_error_origin'))
    out['secure'] = not out['secure_reasons']
    return out


def _fit_flags(out, span, min_significance):
    f = list(out['flags'])
    o = out['orbit']
    if o is None:
        return f + ['no model converged']
    if not out['detected']:
        f.append(f"orbit below the significance criterion ({o['significance']:.1f}; require {min_significance:g})")
    P = o['period_days']
    if any(lo <= P <= hi for lo, hi in SCAN_LAW_PERIODS_DAYS):
        f.append(f'period {P:.1f} d is near a scanning-law period (31.5, 46.8, 91-96, 183 d)')
    if P > 1.5 * span * 365.25:
        f.append(f'period {P:.0f} d exceeds 1.5 x the data span ({span * 365.25:.0f} d); P, e and a0 are poorly constrained')
    if o.get('period_at_bound'):
        f.append('period at the search bound')
    if o.get('chi2_nu', 0) > SECURE_MAX_CHI2_NU:
        f.append(f"chi2_nu = {o['chi2_nu']:.1f} > 3: residual structure the model does not describe; the formal errors are too small "
                 "(real-epoch injections: by 1.3-2x even after scaling by sqrt(chi2_nu))")
    if o['variant'] in ('pull_lin_free', 'pull_lin_free_acc', 'pull_lin_prior', 'pull_lin_prior_acc'):
        A, sA = o.get('pull_amplitude', np.nan), o.get('sigma_pull_amplitude', np.nan)
        if np.isfinite(A) and (A < 0.3 or A > 3.0):
            f.append(f'fitted pull amplitude {A:.2f} +- {sA:.2f} is far from the calibrated value 1')
    ok = [r for r in out['records'] if r.get('ok') and np.isfinite(r.get('period_days', np.nan))]
    dis = [r['variant'] for r in ok if abs(r['period_days'] / P - 1) > 0.05]
    if dis:
        f.append('models disagree on the period: ' + ', '.join(f"{r['variant']} {r['period_days']:.1f} d" for r in ok if r['variant'] in dis))
    if out['n_in_window'] and any(nb.get('rho_mas', 1e9) < 150 for nb in out['neighbours']):
        f.append('neighbor closer than 0.15": the pull calibration has few stars there; simulated false detections are 1-5 %')
    f.append('photocenter orbit: a0 is the photocenter size; a dark companion needs a luminosity constraint (e.g. RV semi-amplitude)')
    return f


def summarize_blended_fit(out):
    """Short text summary of fit_blended_orbit."""
    L = [f"transits {len(out['d']['t_ast_yr'])}; neighbor in window in {out['n_in_window']}; noise {out['noise']}; "
         f"neighbors: " + (', '.join(f"{nb.get('rho_mas', np.hypot(_value(nb['dra']), _value(nb['ddec']))):.0f} mas dG {nb.get('delta_g', -2.5 * np.log10(max(_value(nb['flux_ratio']), 1e-12))):.1f}"
                                     + (' (bound candidate)' if nb.get('bound') else '') for nb in out['neighbours']) or 'none')]
    for r in out['records']:
        if r.get('ok'):
            L.append(f"  {r['variant']:18s} P = {r['period_days']:9.2f} d  e = {r['eccentricity']:.3f}  a0 = {r['a0_mas']:.3f} +- "
                     f"{r.get('sigma_a0_mas', np.nan):.3f} mas  chi2_nu = {r['chi2_nu']:.2f}" + (f"  A = {r['pull_amplitude']:.2f}" if np.isfinite(r.get('pull_amplitude', np.nan)) and r['variant'] not in ('pull_lin', 'pull_lin_acc', 'plain', 'harmonic') else '')
                     + ('  (rejected: |a| > 2 x physical limit)' if r.get('ok_for_search') is False else ''))
        else:
            L.append(f"  {r['variant']:18s} failed: {r.get('reason', '')}")
    if out['orbit'] is not None:
        o = out['orbit']
        L.append(f"chosen: {out['model']}  P = {o['period_days']:.2f} +- {o.get('sigma_period_days', np.nan):.2f} d  a0 = {o['a0_mas']:.3f} mas  "
                 f"significance {out['significance']:.1f}  -> {('SECURE' if out['secure'] else 'DETECTED, not secure') if out['detected'] else 'not detected'}")
        if out.get('secure_reasons'):
            L.append("  security checks: " + ", ".join(out['secure_reasons']))
    L += ['  note: ' + x for x in out['flags']]
    return '\n'.join(L)


CLOCK_DCHI2_THRESHOLD = None    # set from the wrong-clock nulls (work/blend_clock_20261211); None = report only


def orbit_columns(d, period, eccentricity, t_periastron, c_funcs):
    """Four along-scan columns (X sin psi, Y sin psi, X cos psi, Y cos psi) of a Keplerian orbit at a fixed clock; their coefficients are the
    Thiele-Innes constants (B, G, A, F)."""
    M = _design(d, period, np.mod(TAU * t_periastron / period, TAU), eccentricity, c_funcs)
    return M[:, 5:9]


def fit_clocked_orbit(d, clock, c_funcs=None, *, T=None, amplitude=(1.0, 1.0), accel_sigma=None, extra_orbits=(), refine=True,
                      max_ecc=0.95):
    """
    Photocentre orbit at an external clock: the period, eccentricity and periastron time of a spectroscopic (SB1) orbit, an eclipse
    ephemeris or a pulsation timing solution. The astrometry then fits only the four Thiele-Innes terms (a0, inclination, node, omega),
    the five-parameter motion, the neighbour pull and optional acceleration, so a weak photocentre orbit can be measured where the blind
    period search fails (close blends).

    d: epochs with the blend noise already added (out['d'] of fit_blended_orbit). T: summed pull template at amplitude 1 (out['T']);
       None or all zeros for an isolated star.
    clock: dict(period [d], eccentricity, t_periastron [d, same origin as d: J2017.5 for DR4], optional sigma_period,
       sigma_eccentricity, sigma_t_periastron and arg_periastron [deg]). With refine and finite sigmas, the clock moves inside these
       Gaussian priors (the prior term is part of the minimised chi2, not of the reported data chi2).
    amplitude: pull amplitude relative to T: (A0, sigma) Gaussian prior (default (1, 1)), None (free) or a float (fixed).
    accel_sigma: None, or the sigma (mas/yr^2) of a zero-mean prior on a barycentre acceleration (bound neighbour).
    extra_orbits: clocks (dicts with period, eccentricity, t_periastron) of other orbits fitted in both the null and the clocked model
       (four free Thiele-Innes terms each), e.g. a known inner binary while testing an outer clock, or a star's own orbit while
       calibrating false alarms with unrelated clocks.

    Returns a record (keys as the blind fit records) plus:
       dchi2_orbit   chi2 without the orbit (same noise, pull and acceleration) minus chi2 with it. With the clock held fixed this is
                     chi2-distributed with 4 degrees of freedom for pure noise; use the wrong-clock calibration for real data.
       fap_4dof      chi-square tail probability of dchi2_orbit with 4 degrees of freedom.
       significance  a0 / (sigma_a0 sqrt(max(chi2_nu, 1))), as the blind fit.
       clock_pull    (P, e, Tp) shift from the input clock in units of its sigmas (refine only).
       d_omega_deg   omega_photocentre - arg_periastron of the clock, folded to [-90, 90) (astrometry fixes omega modulo 180 deg).
    The Thiele-Innes errors are conditional on the clock.
    """
    from scipy.optimize import minimize
    from scipy.stats import chi2 as chi2_dist
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    n = len(d['t_ast_yr'])
    T = np.zeros(n) if T is None else np.asarray(T, float)
    if not np.any(np.abs(T) > 1e-12):
        amplitude = 0.0
    cols, sig_ex = [], []
    if accel_sigma:
        cols.append(accel_columns(d)); sig_ex += [float(accel_sigma)] * 2
    for k in extra_orbits:
        cols.append(orbit_columns(d, float(k['period']), float(k['eccentricity']), float(k['t_periastron']), c_funcs)); sig_ex += [np.inf] * 4
    ex = np.hstack(cols) if cols else None
    exp_ = (np.zeros(len(sig_ex)), np.array(sig_ex)) if cols else None
    z0 = np.array([float(clock['period']), float(clock['eccentricity']), float(clock['t_periastron'])])
    sig = np.array([float(clock.get(k, np.nan)) for k in ('sigma_period', 'sigma_eccentricity', 'sigma_t_periastron')])
    free = np.isfinite(sig) & (sig > 0) if refine else np.zeros(3, bool)

    def theta(z):
        return np.array([z[0], np.mod(TAU * z[2] / z[0], TAU), z[1]])

    def obj(u):
        z = z0.copy()
        z[free] = z0[free] + u * sig[free]
        if z[0] <= 0 or not (0.0 <= z[1] <= max_ecc):
            return 1e30
        p = linpull_profile(d, T, *theta(z), c_funcs, amplitude=amplitude, extra=ex, extra_prior=exp_)
        return float(p['chi2_total'][0]) + float(np.sum(u ** 2))

    z = z0.copy()
    z[1] = min(max(z[1], 0.0), max_ecc)
    if free.any():
        res = minimize(obj, np.zeros(free.sum()), method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-4, maxiter=600))
        if res.fun < obj(np.zeros(free.sum())):
            z[free] = z0[free] + res.x * sig[free]
    th = theta(z)
    mu, cov, model = _linear_solve(d, th, c_funcs, T, amplitude, ex, exp_)
    p = linpull_profile(d, T, *th, c_funcs, amplitude=amplitude, extra=ex, extra_prior=exp_)
    chi2 = float(p['chi2'][0])
    chi2_0 = no_orbit_chi2(d, T, amplitude, ex, exp_)
    fixed = np.isscalar(amplitude)
    names = (['ra_off', 'pmra', 'dec_off', 'pmdec', 'parallax', 'B', 'G', 'A', 'F'] + ([] if fixed else ['amplitude']) +
             (['acc_ra', 'acc_dec'] if accel_sigma else []) + [f'extra{j}_{t}' for j in range(len(extra_orbits)) for t in 'BGAF'])
    n_par = len(names)
    B, G, A, F = mu[5], mu[6], mu[7], mu[8]
    ix = [names.index(k) for k in ('A', 'B', 'F', 'G')]
    summ = go._photocenter_summary(np.array([A, B, F, G]), None)
    sd = lambda k: float(np.sqrt(cov[names.index(k), names.index(k)]))
    rec = dict(variant='clocked', ok=True, n_obs=int(n), chi2=chi2, n_par=n_par, chi2_nu=chi2 / max(n - n_par, 1),
               period_days=float(z[0]), eccentricity=float(z[1]), a0_mas=float(summ['a0_mas']),
               sigma_a0_mas=_a0_sigma_from_ti([A, B, F, G], cov[np.ix_(ix, ix)]), inclination_deg=float(summ['inclination_deg']),
               parallax_mas=float(mu[4]), sigma_parallax_mas=sd('parallax'), period_at_bound=False,
               omega_deg=float(np.degrees(summ['argument_periastron_radians'])), node_deg=float(np.degrees(summ['node_radians'])),
               ti_mas=[float(A), float(B), float(F), float(G)], pull_amplitude=float(p['amplitude'][0]),
               sigma_pull_amplitude=np.nan if fixed else sd('amplitude'))
    if accel_sigma:
        rec.update(acc_ra=float(mu[names.index('acc_ra')]), acc_dec=float(mu[names.index('acc_dec')]), acc_prior_sigma=float(accel_sigma))
    rec['sigma_period_days'] = float(sig[0]) if np.isfinite(sig[0]) else np.nan
    rec['tp_days'] = float(z[2])
    dchi2 = float(chi2_0 - chi2)
    rec.update(dchi2_orbit=dchi2, fap_4dof=float(chi2_dist.sf(max(dchi2, 0.0), 4)),
               significance=float(rec['a0_mas'] / (rec['sigma_a0_mas'] * np.sqrt(max(rec['chi2_nu'], 1.0)))),
               clock_pull=[float(x) for x in np.where(free, (z - z0) / np.where(free, sig, 1.0), 0.0)], model_al=model)
    if 'arg_periastron' in clock and np.isfinite(clock['arg_periastron']):
        rec['d_omega_deg'] = float((rec['omega_deg'] - float(clock['arg_periastron']) + 90.0) % 180.0 - 90.0)
    return rec


def clocked_from_blended_fit(out, clock, c_funcs=None, **kw):
    """fit_clocked_orbit with the epochs, noise, pull template and acceleration prior of a fit_blended_orbit result."""
    acc = out.get('accel_bound', 0.0) if any(str(r.get('variant', '')).endswith('_acc') for r in out.get('records', [])) else None
    return fit_clocked_orbit(out['d'], clock, c_funcs, T=out.get('T'), accel_sigma=acc or None, **kw)


def epochs_from_bhumi_h5(path, source_id=None, **kw):
    """Epoch dict (every transit that gaiamock_tertiary.epoch_astrometry_from_dr4 keeps, with the multipeak/blended flags) from a Flatiron
    mirror (Bhumi) per-star DR4 HDF5 file. Use the raw groups: the mirror's /derived parallax is zero-point corrected. Also returns the raw
    gaia_source row as d['gaia_source']."""
    import h5py

    class _Rows:
        def __init__(self, cols):
            self._c, self.colnames = cols, list(cols)

        def __getitem__(self, k):
            return self._c[k]

        def __len__(self):
            return len(self._c['transit_id'])
    with h5py.File(path, 'r') as f:
        sid = str(f.attrs['source_id'])
        if source_id is not None and sid != str(source_id):
            raise ValueError(f'{path}: source_id {sid} != {source_id}')
        g = f['timeseries/epoch_astrometry']
        cols = {}
        for k in g:
            v = g[k][()]
            cols[k] = [np.asarray(row, float if v.dtype.kind == 'f' else v.dtype) for row in v] if v.ndim == 2 else np.asarray(v)
        src = {}
        if 'gaia_source' in f:
            gs = f['gaia_source']
            if hasattr(gs, 'dtype') and gs.dtype.names:
                row = gs[()][0] if gs.shape else gs[()]
                src = {k: (row[k].decode() if isinstance(row[k], bytes) else row[k]) for k in gs.dtype.names}
            elif hasattr(gs, 'keys'):
                for k in gs:
                    v = gs[k][()]
                    src[k] = v[0] if np.ndim(v) else v
    d = gt.epoch_astrometry_from_dr4(_Rows(cols), **kw)
    d['source_id'] = sid
    d['gaia_source'] = src
    if src.get('phot_g_mean_mag') is not None:
        d['g_mag'] = float(src['phot_g_mean_mag'])
    return d


def profile_periodogram(d, T, c_funcs, amplitude=None, period_bounds=(20.0, 4000.0), n_period=400, n_phase=16,
                        eccs=(0.0, 0.2, 0.4, 0.6, 0.8, 0.9)):
    """Profile chi2 (minimised over phase, a coarse eccentricity grid, the nine linear terms and the pull amplitude) on a log period grid.
    amplitude as in linpull_profile (0.0 = no pull: a plain orbit). Returns (periods, chi2)."""
    P = np.geomspace(period_bounds[0], period_bounds[1], n_period)
    ph = np.linspace(0, TAU, n_phase, endpoint=False)
    PP, HH, EE = np.meshgrid(P, ph, eccs, indexing='ij')
    c2 = linpull_profile(d, T, PP.ravel(), HH.ravel(), EE.ravel(), c_funcs, amplitude)['chi2_total']
    return P, c2.reshape(PP.shape).min(axis=(1, 2))


def plot_blended_fit(out, path=None, c_funcs=None, true_period=None, title=None):
    """
    Four-panel diagnostic page for fit_blended_orbit:
      a  profile chi2 against period for the chosen model and for an orbit without the neighbour pull
      b  along-scan pull signal (data minus the fitted orbit and motion) against the brightest neighbour's along-scan offset, with the
         fitted pull; for an isolated star, residuals against time
      c  photocentre orbit on the sky (model) with the transit epochs
      d  normalised residuals of the chosen model against time (multipeak transits marked)
    Returns the matplotlib figure; saves PNG and PDF if path (without extension) is given.
    """
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'mathtext.fontset': 'stix',
                                'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'font.size': 11})
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    d, o = out['d'], out['orbit']
    t, y, err = np.asarray(d['t_ast_yr']), np.asarray(d['ast_obs']), np.asarray(d['ast_err'])
    mp = np.asarray(d.get('multipeak', np.zeros(len(t), bool)), bool)
    fig, ax = plt.subplots(2, 2, figsize=(10, 7.6))
    ax = ax.ravel()
    T = out['T']
    blended = out['n_in_window'] > 0
    # a: periodograms
    P0, c0 = profile_periodogram(d, np.zeros(len(t)), c_funcs, amplitude=0.0)
    ax[0].plot(P0, c0 - c0.min() + 1, color='0.6', lw=1, label='no pull')
    if blended:
        amp = 1.0 if (o is not None and o['variant'] in ('pull_lin', 'pull_lin_acc')) else None
        P1, c1 = profile_periodogram(d, T, c_funcs, amplitude=amp)
        ax[0].plot(P1, c1 - c1.min() + 1, color='C0', lw=1.2, label='pull' + (' (A = 1)' if amp == 1.0 else ' (free A)'))
    if o is not None:
        ax[0].axvline(o['period_days'], color='C3', lw=0.8, ls='--', ymax=0.85)
    if true_period is not None:
        ax[0].axvline(true_period, color='k', lw=0.8, ls=':', ymax=0.85, label='reference P')
    ax[0].set(xscale='log', yscale='log', xlabel='Period [d]', ylabel=r'$\Delta\chi^2 + 1$')
    ax[0].legend(frameon=False, fontsize=9, loc='lower left')
    # model of the chosen fit
    if o is not None and o['variant'] in out['fits']:
        fit = out['fits'][o['variant']]
        model, A = fit['model'], fit['amplitude']
    elif o is not None:
        th = (o['period_days'], TAU * o['tp_days'] / o['period_days'], o['eccentricity'])
        _, _, model = _linear_solve(d, th, c_funcs, np.zeros(len(t)), 0.0)
        A = 0.0
    else:
        model, A = np.zeros(len(t)), 0.0
    # b: pull signal against along-scan offset
    if blended and o is not None:
        nb = max(out['neighbours'], key=lambda x: _value(x['flux_ratio']) * (x.get('n_in_window', 0) > 0))
        s, _ = neighbour_separations(d, nb)
        sig = y - (model - A * T)
        ax[1].errorbar(s[~mp], sig[~mp], err[~mp], fmt='o', ms=3, color='k', elinewidth=0.6, label='single peak')
        ax[1].errorbar(s[mp], sig[mp], err[mp], fmt='o', ms=3, mfc='w', color='0.45', elinewidth=0.6, label='multipeak')
        ax[1].plot(s, A * T, '_', color='C0', ms=8, mew=1.5, label=f'fitted pull (A = {A:.2f})')
        ax[1].set(xlabel='Neighbor along-scan offset [mas]', ylabel='Data $-$ orbit $-$ motion [mas]')
        ax[1].legend(frameon=False, fontsize=8, loc='best')
    else:
        ax[1].errorbar(t, y - model, err, fmt='o', ms=3, color='k', elinewidth=0.6)
        ax[1].set(xlabel='Time [yr from J2017.5]', ylabel='Residual [mas]')
    # c: photocentre orbit on the sky
    if o is not None and o.get('ti_mas') is not None:
        Aa, Bb, Ff, Gg = o['ti_mas']
        ph = TAU * o['tp_days'] / o['period_days']
        tt = np.linspace(0, o['period_days'] / 365.25, 400)
        X, Y = gt._orbit_basis(tt, o['period_days'], ph, o['eccentricity'], c_funcs)
        ax[2].plot(Bb * X + Gg * Y, Aa * X + Ff * Y, color='C0', lw=1)
        Xe, Ye = gt._orbit_basis(t, o['period_days'], ph, o['eccentricity'], c_funcs)
        ax[2].scatter(Bb * Xe + Gg * Ye, Aa * Xe + Ff * Ye, s=10, c=t, cmap='viridis', zorder=3)
        ax[2].plot(0, 0, '+', color='k')
        ax[2].set_aspect('equal', adjustable='datalim')
        ax[2].invert_xaxis()
    ax[2].set(xlabel=r'$\Delta\alpha^*$ [mas]', ylabel=r'$\Delta\delta$ [mas]')
    # d: normalised residuals
    r = (y - model) / err
    ax[3].plot(t[~mp], r[~mp], 'o', ms=3, color='k')
    ax[3].plot(t[mp], r[mp], 'o', ms=3, mfc='w', color='0.45')
    ax[3].axhline(0, color='0.6', lw=0.8)
    ax[3].set(xlabel='Time [yr from J2017.5]', ylabel='Residual / error')
    for a, lab in zip(ax, 'abcd'):
        a.text(0.97, 0.95, lab, transform=a.transAxes, ha='right', va='top', fontsize=12, fontweight='bold')
    head = (title + ': ') if title else (f"{d.get('source_id', '')}  " if d.get('source_id') else '')
    if o is not None:
        head += f"{out['model']}: P = {o['period_days']:.1f} d, e = {o['eccentricity']:.2f}, a$_0$ = {o['a0_mas']:.2f} mas, signif. {out['significance']:.0f}"
    fig.suptitle(head, fontsize=11)
    fig.tight_layout()
    if path:
        fig.savefig(path + '.png', dpi=200)
        fig.savefig(path + '.pdf')
    return fig



# ------------------------------------------------------------------------------------------------------------- Gaia2D scan image
def scan_image(scans, psi, profile, half=600.0, step=20.0, n_iter=80):
    """
    Gaia2D image: a multi-frame Richardson-Lucy reconstruction of the sky around a source from its 1D along-scan scans.
      scans    (n, m) along-scan profiles, background removed, each divided by its fitted flux and registered on the target
               (a 2D window summed across scan is one scan)
      psi      (n,) scan angles [rad]
      profile  callable(eta, j) -> (len(eta), m): response of scan j to a unit source at along-scan offset eta [mas] from the target
               (e.g. the LSF at the scan's sample positions; for 2D windows, the PSF summed across scan)
      half, step  image half-size and pixel [mas]
    A sky pixel (dra*, ddec) projects to eta = dra* sin(psi) + ddec cos(psi). Returns (image normalised to unit sum, axis [mas]);
    image[iy, ix] is at (dra* = axis[ix], ddec = axis[iy]). Memory: n * m * (2 half / step + 1)^2 float32.
    """
    scans = np.asarray(scans, float)
    axis = np.arange(-half, half + 1e-9, step)
    gx, gy = np.meshgrid(axis, axis)
    px, py = gx.ravel(), gy.ravel()
    sp, cp = np.sin(psi), np.cos(psi)
    a = np.vstack([np.asarray(profile(px * sp[j] + py * cp[j], j), np.float32).T for j in range(len(scans))])
    d = np.clip(scans, 0, None).ravel().astype(np.float32)
    img = np.full(a.shape[1], 1.0 / a.shape[1], np.float32)
    norm = np.maximum(a.sum(0), 1e-12)
    for _ in range(n_iter):
        img *= (a.T @ (d / np.maximum(a @ img, 1e-12))) / norm
    img = img.reshape(gx.shape)
    return img / img.sum(), axis


def tabulated_scan_profile(grid, table):
    """profile(eta, j) for scan_image from a table: table[k, j] = response of scan j (m samples) to a unit source at along-scan offset
    grid[k] [mas, uniform] from the target; linear interpolation in eta."""
    grid, table = np.asarray(grid, float), np.asarray(table, np.float32)
    step = grid[1] - grid[0]

    def profile(eta, j):
        x = (np.asarray(eta, float) - grid[0]) / step
        i0 = np.clip(np.floor(x).astype(int), 0, len(grid) - 2)
        w = np.clip(x - i0, 0.0, 1.0)[:, None]
        return (1 - w) * table[i0, j] + w * table[i0 + 1, j]
    return profile

# ------------------------------------------------------------------------------------------------------------- simulated blended binary
def simulate_blended_binary(ra, dec, g_mag, parallax, neighbour=None, period=None, ecc=0.0, a0_mas=0.0, inc_deg=60.0, omega_deg=30.0,
                            node_deg=100.0, tp_days=0.0, pmra=5.0, pmdec=-5.0, pull_scatter=0.0, noise_scale=1.0, seed=0, c_funcs=None):
    """
    Simulated DR4 epoch astrometry of a photocentre orbit next to a neighbour (the recipe of the semi-empirical validation campaign,
    work/blend_validation_20261206/simulate.py). gaiamock's DR4 scanning law and per-transit errors at (ra, dec, g_mag); then, if a
    neighbour dict (dra, ddec [mas], flux_ratio, optional pmra_rel, pmdec_rel [mas/yr]) is given:
      multipeak flag  P = 1 / (1 + exp(-(|s| - 153 mas) / 20 mas)) for |s| < 530 mas and |u| < 1000 mas
      pull            A x pull_template, A = pull_scale(neighbour) x exp(N(0, pull_scatter)); zero on multipeak transits
      blend noise     noise_scale x blend_jitter (s1_v1), Student-t (nu = 4) draws
    The orbit (period [d], ecc, a0_mas, angles [deg], tp_days from J2017.5) adds the photocentre motion. Returns (d, truth).
    """
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    rng = np.random.default_rng(seed)
    np.random.seed(int(rng.integers(2 ** 31)))
    t, psi, pf, obs, err = gm.predict_astrometry_binary_in_terms_of_a0(ra, dec, parallax, pmra, pmdec, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                                                       g_mag, 'dr4', c_funcs)
    d = epochs_from_arrays(t, psi, pf, obs, err, g_mag=g_mag, nu_eff=1.5)
    truth = dict(period=period, ecc=ecc, a0_mas=a0_mas, pull_amplitude=0.0)
    if period is not None and a0_mas > 0:
        i, w, O = np.radians(inc_deg), np.radians(omega_deg), np.radians(node_deg)
        A = a0_mas * (np.cos(w) * np.cos(O) - np.sin(w) * np.sin(O) * np.cos(i))
        B = a0_mas * (np.cos(w) * np.sin(O) + np.sin(w) * np.cos(O) * np.cos(i))
        F = -a0_mas * (np.sin(w) * np.cos(O) + np.cos(w) * np.sin(O) * np.cos(i))
        G = -a0_mas * (np.sin(w) * np.sin(O) - np.cos(w) * np.cos(O) * np.cos(i))
        M = _design(d, period, TAU * tp_days / period, ecc, c_funcs)
        d['ast_obs'] = d['ast_obs'] + M[:, 5:9] @ np.array([B, G, A, F])
    if neighbour is not None:
        s, u = neighbour_separations(d, neighbour)
        p_mp = 1 / (1 + np.exp(-(np.abs(s) - 153.0) / 20.0))
        d['multipeak'] = (rng.uniform(size=len(s)) < p_mp) & (np.abs(s) < 530) & (np.abs(u) < 1000)
        A = pull_scale(neighbour) * float(np.exp(rng.normal(0, pull_scatter)))
        sig_b = noise_scale * blend_jitter(d, neighbour)
        d['ast_obs'] = d['ast_obs'] + A * pull_template(d, neighbour) + sig_b * rng.standard_t(4, len(s)) / np.sqrt(2.0)
        truth.update(pull_amplitude=A, n_multipeak=int(d['multipeak'].sum()))
    return d, truth

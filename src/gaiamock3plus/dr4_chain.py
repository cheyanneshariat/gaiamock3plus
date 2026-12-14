'''
DR4 noise model and an emulator of the DPAC processing chain for UNRESOLVED sources (photocentre motion only).

Purpose: simulate Gaia DR4 epoch astrometry at CCD level with DR4-like noise, then process it the way DPAC does, so that mock
systems receive the DR4 catalogue outcome (Orbital, OrbitalPoorlyConstrained, JerkColour or none) and the cut that decided it.

Sources (private DPAC drafts, 2026; page numbers are PDF pages):
  ast  = Hernandez et al., The astrometric solution (7 Nov 2026)
  216  = Arenou et al., Astrometric binary processing (27 Nov 2026)
Pre-release data: GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml (12 sources).

What follows the papers (with page):
  - per-CCD AL error sqrt(sigma_IPD^2 + eps_cal^2), independent between CCDs (ast p14, p44; independence verified on the
    pre-release in work/dr4_noise_structure_20261129/transit_correlation.py)
  - AGIS single-star rejection at |r|/sigma > 4.83 (ast p15)
  - NSS transit binning: CCDs more than 3 sigma from the transit median rejected, >= 5 CCDs, inverse-variance mean; CCD errors
    multiplied by tuwe when tuwe > 1.1 (216 p3)
  - JerkColour model, Eq. 4 with T_A = 1.5 yr, T_B = 2.0 yr; significance max(s7, s9), Eqs. 5-6 (216 p4); fitted on CCD data
    (AGIS, unbinned), chi2 and BIC re-evaluated on binned transits (216 p3)
  - orbital model: periods >= 10 d; at most one transit rejected; jitter added in quadrature; significance a0/sigma_a0;
    Orbital if > 5, else OrbitalPoorlyConstrained (216 p4)
  - BIC = chi2 + k ln N - 2 ln L0, ln L0 = -sum ln sqrt(2 pi sigma_i^2), sigma_i including jitter; lowest BIC among valid
    models wins (216 p3)
  - execution minima, acceptance and publication criteria (216 App. B, p14; sigma_parallax < sqrt(0.5) mas checked on the
    rendered page)
  - scan-angle model Eq. 14 (216 p6) for SA_ASTRO_3PSI; thresholds 10 (all models) and 5 (orbits with P < 1 yr)
  - input lists (216 App. A, p14), simplified as noted in input_lists()

ASSUMED (not stated in the papers; change when DR4 documentation gives the recipe):
  - the noise table below (pre-release medians of 12 sources; G 15-18 interpolated)
  - AGIS source excess noise from chi2_nu = 1; uwe used in place of RUWE (no renormalisation table)
  - jitter from chi2_nu = 1 on binned transits; orbit outlier rejected only if its |r|/sigma > 5
  - gof (F2) for the cuts computed from the pre-jitter chi2 on binned transits
  - no pseudocolour term, no VIM models, no perspective acceleration, no near-circular / face-on refits, efficiency > 0
  - IPD statistics (ipd_gof_harmonic_amplitude, ipd_frac_multi_peak, multi-peak counts) = 0 and SA_PHOTO_2PSI = 0
    (unresolved, constant-flux source)
  - orbit errors from the Jacobian covariance; Campbell errors by Monte Carlo from that covariance
  - SA_ASTRO_3PSI for the cuts is computed on the residuals of each candidate model (sa_mode='residual', default). The literal
    Eq. 14 (5 parameters + 3 theta terms on w) gives large values for genuine large orbits (a 1 mas, 300 d orbit at G = 12
    gave 19.5), which the published catalogue cannot be doing. The alternative pipeline computes its harmonic diagnostics
    against the fitted model (248 p3). sa_mode='eq14' applies the literal version; both values are recorded.
'''
import math
import numpy as np
from gaiamock3plus import gaiamock as gm

MAS_PER_YR_DAYS = 365.25
TA_YR, TB_YR = 1.5, 2.0

# ------------------------------------------------------------------------------------------------------------- noise tables
# Pre-release medians over used CCDs (work/dr4_noise_structure_20261129/noise_level_check.txt). sigma_ipd = ipd_error_al,
# eps_cal = sqrt(centroid_pos_error_al^2 - ipd_error_al^2). The four G ~ 14 sources are averaged into one knot.
DR4_NOISE_TABLES = {
    'dr4_prerelease_v0': dict(
        G=np.array([7.15, 8.97, 11.23, 11.91, 14.07, 18.97, 19.75, 19.89, 20.46]),
        sigma_ipd=np.array([0.087, 0.060, 0.055, 0.057, 0.1305, 1.884, 3.364, 3.506, 4.325]),
        eps_cal=np.array([0.091, 0.083, 0.059, 0.058, 0.066, 0.253, 0.472, 0.495, 0.810]),
        note='PROVISIONAL: 12 pre-release sources; G 14-19 log-interpolated; flat outside 7.15-20.46. Replace on release day.'),
}


def dr4_al_noise_per_ccd(G, table='dr4_prerelease_v0'):
    '''(sigma_ipd, eps_cal) in mas per AF CCD at magnitude G: log-linear interpolation in G of the chosen table.'''
    t = DR4_NOISE_TABLES[table]
    g = np.clip(np.asarray(G, float), t['G'][0], t['G'][-1])
    s = 10 ** np.interp(g, t['G'], np.log10(t['sigma_ipd']))
    c = 10 ** np.interp(g, t['G'], np.log10(t['eps_cal']))
    return s, c


# ----------------------------------------------------------------------------------------------------------- geometry, signal
def scan_geometry(ra, dec, rng, drop_frac=0.13, data_release='dr4'):
    '''Transit times, scan angles and AL parallax factors from gaiamock's scanning law (nearest healpix-64 pixel), with a random
    fraction of transits removed (pre-release: AGIS used CCDs in a median 87% of modelled transits).'''
    tab = gm.get_gost_one_position(ra, dec, data_release=data_release)
    psi, pf, jd = gm.fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan',
                                          'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], tab)
    keep = rng.uniform(size=len(jd)) > drop_frac
    jd, psi, pf = np.asarray(jd, float)[keep], np.asarray(psi, float)[keep], np.asarray(pf, float)[keep]
    return dict(t_ast_yr=gm.rescale_times_astrometry(jd, data_release), psi=psi, plx_factor=pf, jd=jd)


def thiele_innes(a0, inc, Omega, omega):
    A = a0 * (np.cos(omega) * np.cos(Omega) - np.sin(omega) * np.sin(Omega) * np.cos(inc))
    B = a0 * (np.cos(omega) * np.sin(Omega) + np.sin(omega) * np.cos(Omega) * np.cos(inc))
    F = -a0 * (np.sin(omega) * np.cos(Omega) + np.cos(omega) * np.sin(Omega) * np.cos(inc))
    G = -a0 * (np.sin(omega) * np.sin(Omega) - np.cos(omega) * np.cos(Omega) * np.cos(inc))
    return A, B, F, G


def keplerian_al(t_ast_yr, psi, orbit, c_funcs):
    '''Along-scan photocentre displacement (mas) of one Keplerian orbit, gaiamock convention.
    orbit = dict(P [d], Tp [d, relative to the reference epoch], e, a0 [mas], inc, Omega, omega [rad]).'''
    EE = gm.solve_kepler_eqn_on_array(M=2 * np.pi / orbit['P'] * (t_ast_yr * MAS_PER_YR_DAYS - orbit['Tp']), ecc=orbit['e'],
                                      c_funcs=c_funcs)
    A, B, F, G = thiele_innes(orbit['a0'], orbit['inc'], orbit['Omega'], orbit['omega'])
    X, Y = np.cos(EE) - orbit['e'], np.sqrt(1 - orbit['e'] ** 2) * np.sin(EE)
    x, y = B * X + G * Y, A * X + F * Y
    return y * np.cos(psi) + x * np.sin(psi)


def photocentre_al(geom, astrometry, orbits, c_funcs):
    '''Noise-free AL position per transit: 5-parameter motion plus the sum of photocentre Keplerians (unresolved light only).
    astrometry = (dra, ddec, parallax, pmra, pmdec) in mas, mas/yr. A hierarchical triple enters as two orbits.'''
    t, psi, pf = geom['t_ast_yr'], geom['psi'], geom['plx_factor']
    dra, ddec, plx, pmra, pmdec = astrometry
    w = (dra + pmra * t) * np.sin(psi) + (ddec + pmdec * t) * np.cos(psi) + plx * pf
    for orb in orbits:
        w = w + keplerian_al(t, psi, orb, c_funcs)
    return w


def simulate_ccd_epochs(geom, signal, G, rng, noise='dr4_prerelease_v0', n_af=9, p_drop_last=0.15, source_excess_mas=0.0):
    '''CCD-level epoch astrometry: n_af AF CCDs per transit (the last one missing with probability p_drop_last, as AF9 in the
    pre-release), independent per-CCD noise sqrt(sigma_ipd^2 + eps_cal^2), and optional source excess noise added once per
    transit (transit-coherent, as seen in the pre-release). Returns per-CCD arrays.'''
    s_ipd, e_cal = dr4_al_noise_per_ccd(G, noise)
    s_tot = float(np.hypot(s_ipd, e_cal))
    rows = []
    for i in range(len(signal)):
        n = n_af - (1 if rng.uniform() < p_drop_last else 0)
        coherent = source_excess_mas * rng.normal() if source_excess_mas > 0 else 0.0
        w = signal[i] + coherent + s_tot * rng.normal(size=n)
        rows.append((np.full(n, i), w))
    tid = np.concatenate([r[0] for r in rows])
    w = np.concatenate([r[1] for r in rows])
    return dict(transit=tid, t_ast_yr=geom['t_ast_yr'][tid], psi=geom['psi'][tid], plx_factor=geom['plx_factor'][tid],
                w=w, err=np.full(len(w), s_tot), err_ipd=np.full(len(w), float(s_ipd)), G=float(G),
                jd=geom['jd'][tid] if 'jd' in geom else None)


# ------------------------------------------------------------------------------------------------------------- helpers
def gof_F2(chi2, nu):
    '''Gaussianised goodness of fit (Wilson-Hilferty), as Gaia's F2.'''
    if nu <= 0:
        return np.nan
    return float(np.sqrt(9 * nu / 2) * ((chi2 / nu) ** (1 / 3) + 2 / (9 * nu) - 1))


def visibility_periods(t_ast_yr, gap_days=4.0):
    '''Number of groups of observations separated by gaps of at least four days (216 p3).'''
    d = np.sort(np.asarray(t_ast_yr) * MAS_PER_YR_DAYS)
    return int(1 + np.sum(np.diff(d) >= gap_days)) if len(d) else 0


def _design_5p(t, psi, pf):
    return np.vstack([np.sin(psi), np.cos(psi), pf, t * np.sin(psi), t * np.cos(psi)]).T


def _design_jerk(t, psi, pf):
    s, c = np.sin(psi), np.cos(psi)
    acc = 0.5 * (t ** 2 - TA_YR ** 2)
    jerk = (t ** 2 - TB_YR ** 2) * t / 6.0
    return np.vstack([s, c, pf, t * s, t * c, acc * s, acc * c, jerk * s, jerk * c]).T


def _wls(A, y, err):
    Aw = A / err[:, None]
    cov = np.linalg.inv(Aw.T @ Aw)
    p = cov @ (Aw.T @ (y / err))
    r = y - A @ p
    return p, cov, r, float(np.sum((r / err) ** 2))


def _sig2d(p, cov, i, j):
    '''Significance of a 2-vector (Eqs. 5-6 of 216): sqrt(v^T C^-1 v).'''
    v = p[[i, j]]
    C = cov[np.ix_([i, j], [i, j])]
    return float(np.sqrt(v @ np.linalg.solve(C, v)))


def _excess_noise(r, err, k):
    '''Excess noise eps with sum r^2 / (err^2 + eps^2) = N - k (0 if chi2_nu <= 1).'''
    nu = len(r) - k
    if np.sum((r / err) ** 2) <= nu:
        return 0.0
    lo, hi = 0.0, 10 * np.std(r) + 1e-6
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if np.sum(r ** 2 / (err ** 2 + mid ** 2)) > nu:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --------------------------------------------------------------------------------------------------------------- AGIS
def agis_single_star(ccd, reject=4.83, n_iter=3):
    '''AGIS-like five-parameter solution on CCD data: weighted fit, source excess noise, Heaviside rejection at |r|/sigma > 4.83
    (ast p15). Returns parameters (dra, ddec, plx, pmra, pmdec), covariance (with excess noise), excess noise, uwe, F2, mask.'''
    t, psi, pf, w, err = ccd['t_ast_yr'], ccd['psi'], ccd['plx_factor'], ccd['w'], ccd['err']
    A = _design_5p(t, psi, pf)
    use = np.ones(len(w), bool)
    eps = 0.0
    for _ in range(n_iter):
        e_tot = np.sqrt(err ** 2 + eps ** 2)
        p, cov, r, chi2 = _wls(A[use], w[use], e_tot[use])
        eps = _excess_noise(r, err[use], 5)
        e_tot = np.sqrt(err ** 2 + eps ** 2)
        r_all = w - A @ p
        use = np.abs(r_all / e_tot) <= reject
    e_tot = np.sqrt(err ** 2 + eps ** 2)
    p, cov, r, chi2_eps = _wls(A[use], w[use], e_tot[use])
    chi2 = float(np.sum((r / err[use]) ** 2))
    nu = int(use.sum()) - 5
    sig = np.sqrt(np.diag(cov))
    return dict(params=p, cov=cov, sigma=sig, excess_noise=eps, uwe=float(np.sqrt(chi2 / nu)), F2=gof_F2(chi2, nu),
                used=use, n_used=int(use.sum()), sigma5d_max=float(np.sqrt(np.max(np.linalg.eigvalsh(cov)))),
                visibility_periods=visibility_periods(t[use]))


def agis_acceleration(ccd, agis):
    '''JerkColour fit on CCD data with the AGIS weights (errors with AGIS excess noise, AGIS-used CCDs). Returns parameters,
    covariance, s7, s9 and the significance max(s7, s9).'''
    use = agis['used']
    e = np.sqrt(ccd['err'] ** 2 + agis['excess_noise'] ** 2)
    A = _design_jerk(ccd['t_ast_yr'], ccd['psi'], ccd['plx_factor'])
    p, cov, r, chi2 = _wls(A[use], ccd['w'][use], e[use])
    s7, s9 = _sig2d(p, cov, 5, 6), _sig2d(p, cov, 7, 8)
    return dict(params=p, cov=cov, s7=s7, s9=s9, significance=max(s7, s9))


# ------------------------------------------------------------------------------------------------------- NSS binning
def dpac_bin(ccd, clip=3.0, min_ccd=5, tuwe_threshold=1.1):
    '''NSS preprocessing (216 p3): per transit, reject CCDs more than clip x error from the transit median, keep transits with
    >= min_ccd CCDs, inverse-variance mean. tuwe = sqrt(sum of within-transit chi2 / sum(n - 1)); if tuwe > 1.1 the CCD errors
    are multiplied by tuwe before binning.'''
    tid, w, err = ccd['transit'], ccd['w'], ccd['err']
    groups = []
    intra, dof = 0.0, 0
    for i in np.unique(tid):
        m = np.where(tid == i)[0]
        med = np.median(w[m])
        k = m[np.abs(w[m] - med) <= clip * err[m]]
        if len(k) < min_ccd:
            continue
        wt = 1 / err[k] ** 2
        mu = np.sum(w[k] * wt) / np.sum(wt)
        intra += np.sum(((w[k] - mu) / err[k]) ** 2)
        dof += len(k) - 1
        groups.append(k)
    tuwe = float(np.sqrt(intra / dof)) if dof > 0 else 1.0
    scale = tuwe if tuwe > tuwe_threshold else 1.0
    out = {key: [] for key in ('t_ast_yr', 'psi', 'plx_factor', 'w', 'err', 'n_ccd')}
    for k in groups:
        e = err[k] * scale
        wt = 1 / e ** 2
        out['t_ast_yr'].append(np.mean(ccd['t_ast_yr'][k]))
        out['psi'].append(np.arctan2(np.mean(np.sin(ccd['psi'][k])), np.mean(np.cos(ccd['psi'][k]))))
        out['plx_factor'].append(np.mean(ccd['plx_factor'][k]))
        out['w'].append(np.sum(w[k] * wt) / np.sum(wt))
        out['err'].append(np.sqrt(1 / np.sum(wt)))
        out['n_ccd'].append(len(k))
    out = {key: np.asarray(v, float) for key, v in out.items()}
    out['tuwe'] = tuwe
    out['tuwe_applied'] = scale > 1.0
    return out


# ------------------------------------------------------------------------------------------------------- NSS models
def ln_L0(sigma):
    return float(-np.sum(np.log(np.sqrt(2 * np.pi) * sigma)))


def bic(chi2, k, sigma):
    return float(chi2 + k * np.log(len(sigma)) - 2 * ln_L0(sigma))


def scan_angle_3psi(binned):
    '''SA_ASTRO_3PSI: significance of the cos/sin 3 theta terms in the scan-angle model (216 Eq. 14).'''
    t, psi, pf, w, e = binned['t_ast_yr'], binned['psi'], binned['plx_factor'], binned['w'], binned['err']
    A = np.vstack([np.ones_like(t), np.sin(psi), np.cos(psi), pf, t * np.sin(psi), t * np.cos(psi), np.cos(3 * psi), np.sin(3 * psi)]).T
    p, cov, r, chi2 = _wls(A, w, e)
    return _sig2d(p, cov, 6, 7)


def sa3_on_residuals(r, err, psi):
    """Significance of cos/sin 3 theta terms fitted (with an offset) to model residuals."""
    A = np.vstack([np.ones_like(psi), np.cos(3 * psi), np.sin(3 * psi)]).T
    p, cov, rr, chi2 = _wls(A, r, err)
    return _sig2d(p, cov, 1, 2)


def jerk_on_binned(binned, acc):
    '''chi2, gof and BIC of the AGIS JerkColour solution re-evaluated on the binned transits (216 p3). The model has no jitter.'''
    A = _design_jerk(binned['t_ast_yr'], binned['psi'], binned['plx_factor'])
    r = binned['w'] - A @ acc['params']
    chi2 = float(np.sum((r / binned['err']) ** 2))
    k = 9
    nu = len(r) - k
    return dict(chi2=chi2, dof=nu, gof=gof_F2(chi2, nu), bic=bic(chi2, k, binned['err']),
                sa3_residual=sa3_on_residuals(r, binned['err'], binned['psi']))


def _orbit_cov(b, err, p0, c_funcs):
    def resid(theta):
        return gm.get_astrometric_residuals_12par(b['t_ast_yr'], b['psi'], b['plx_factor'], b['w'], err, np.asarray(theta, float), c_funcs)
    J = np.zeros((len(err), 12))
    p0 = np.asarray(p0, float)
    for i in range(12):
        h = 1e-6 * max(1.0, abs(p0[i]))
        up, dn = p0.copy(), p0.copy()
        up[i] += h
        dn[i] -= h
        J[:, i] = (resid(up) - resid(dn)) / (2 * h)
    return np.linalg.inv(J.T @ J)


def _campbell_errors(p0, cov, rng, n=2000):
    '''a0, inclination, eccentricity and their spreads from Monte Carlo draws of the 12-parameter covariance.'''
    try:
        draws = rng.multivariate_normal(p0, cov, size=n, method='svd', check_valid='raise')
    except (ValueError, np.linalg.LinAlgError):
        return np.nan, np.nan, np.nan, np.nan, np.nan
    A, B, F, G = draws[:, 8], draws[:, 9], draws[:, 10], draws[:, 11]
    a0, Om, om, inc = gm.get_Campbell_elements(A, B, F, G)
    a0_0, _, _, inc_0 = gm.get_Campbell_elements(*[float(x) for x in p0[8:12]])
    return float(a0_0), float(np.std(a0)), float(inc_0), float(np.std(inc)), float(np.std(np.clip(draws[:, 6], 0, 1)))


def _search_orbit(binned, err, c_funcs, P_min, P_max, optimizer):
    t, psi, pf, w = (binned[key] for key in ('t_ast_yr', 'psi', 'plx_factor', 'w'))
    P, phi, ecc = gm.fit_orbital_solution_nonlinear(
        t, psi, pf, w, err, c_funcs,
        L=np.array([P_min, 0, 0]), U=np.array([P_max, 2 * np.pi, 0.99]), optimizer=optimizer,
    )
    chi2, mu = gm.get_astrometric_chi2(t, psi, pf, w, err, P=P, phi_p=phi, ecc=ecc, c_funcs=c_funcs)
    ra, pmra, dec, pmdec, plx, B, G, A, F = mu
    return np.array([ra, dec, plx, pmra, pmdec, P, ecc, phi, A, B, F, G]), float(chi2)


def fit_orbital(binned, c_funcs, rng, P_min=10.0, P_max=1e4, outlier_sigma=5.0, optimizer='periodogram_multistart'):
    '''DR4-like orbital solution on binned transits (216 p4): nonlinear search (gaiamock periodogram multistart, P >= 10 d),
    at most one transit outlier, jitter added in quadrature, refit; statistics for the cuts.'''
    b = {k: np.asarray(v) for k, v in binned.items() if isinstance(v, np.ndarray)}
    err = b['err'].copy()
    keep = np.ones(len(err), bool)

    p0, chi2 = _search_orbit(b, err, c_funcs, P_min, P_max, optimizer)
    r = gm.get_astrometric_residuals_12par(b['t_ast_yr'], b['psi'], b['plx_factor'], b['w'], err, p0, c_funcs)
    imax = int(np.argmax(np.abs(r)))
    n_rejected = 0
    if abs(r[imax]) > outlier_sigma:
        keep[imax] = False
        n_rejected = 1
    bk = {k: v[keep] for k, v in b.items() if len(v) == len(keep)}
    ek = err[keep]
    p0, chi2_nojit = _search_orbit(bk, ek, c_funcs, P_min, P_max, optimizer)
    nu = len(ek) - 12
    r = gm.get_astrometric_residuals_12par(bk['t_ast_yr'], bk['psi'], bk['plx_factor'], bk['w'], ek, p0, c_funcs) * ek
    jitter = _excess_noise(r, ek, 12)
    ej = np.sqrt(ek ** 2 + jitter ** 2)
    if jitter > 0:
        p0, chi2 = _search_orbit(bk, ej, c_funcs, P_min, P_max, optimizer)
    else:
        chi2 = chi2_nojit
    try:
        cov = _orbit_cov(bk, ej, p0, c_funcs)
        var = np.diag(cov)
        if not np.all(np.isfinite(cov)) or np.any(var <= 0):
            raise np.linalg.LinAlgError('invalid orbital covariance')
        sig = np.sqrt(var)
        a0, s_a0, inc, s_inc, s_e = _campbell_errors(p0, cov, rng)
    except np.linalg.LinAlgError:
        sig = np.full(12, np.nan)
        a0, s_a0, inc, s_inc, s_e = np.nan, np.nan, np.nan, np.nan, np.nan
    s = a0 / s_a0 if s_a0 and np.isfinite(s_a0) and s_a0 > 0 else 0.0
    r_fin = gm.get_astrometric_residuals_12par(bk['t_ast_yr'], bk['psi'], bk['plx_factor'], bk['w'], ej, p0, c_funcs) * ej
    sa3_res = sa3_on_residuals(r_fin, ej, bk['psi'])
    return dict(P=float(p0[5]), sigma_P=float(sig[5]), e=float(p0[6]), a0=a0, sigma_a0=s_a0,
                significance=float(s), inc=inc, sigma_inc=s_inc,
                sigma_e=float(sig[6]) if np.isfinite(sig[6]) else np.nan, parallax=float(p0[2]), sigma_parallax=float(sig[2]),
                jitter=float(jitter), n_rejected=n_rejected, rejected_transit=imax if n_rejected else None,
                P_min=float(P_min), P_max=float(P_max), optimizer=optimizer,
                dof=int(nu), chi2=float(chi2), gof=gof_F2(chi2_nojit, nu),
                bic=bic(chi2, 12, ej), salt=float(a0 / (sig[2] * np.sqrt(max(nu, 1)))) if np.isfinite(sig[2]) else 0.0,
                visibility_periods=visibility_periods(bk['t_ast_yr']), sa3_residual=sa3_res, params=p0)


def bootstrap_orbit_reliability(binned, orbit, c_funcs, rng, *, n_resamples=500, sigma_limit=3.5, optimizer=None):
    """Check the stability of P and a0 using fits to whole-transit resamples.

    Pass the same one-row-per-transit data used for the nominal orbit. Draw
    its retained transits with replacement and search the full period range
    again, allowing aliases. This emulator holds the nominal jitter and the
    outlier mask fixed. The nominal covariance supplies the errors. It uses
    the handoff's percentile rule and does not emulate DPAC's optimizer.

    `passed` is None if a required uncertainty or bootstrap fit is missing.
    The 16th and 84th percentiles are returned in days and mas.
    """
    if not isinstance(n_resamples, (int, np.integer)) or n_resamples < 1:
        raise ValueError('n_resamples must be a positive integer')
    if not np.isfinite(sigma_limit) or sigma_limit <= 0:
        raise ValueError('sigma_limit must be finite and positive')
    center = np.array([orbit['P'], orbit['a0']], dtype=float)
    errors = np.array([orbit['sigma_P'], orbit['sigma_a0']], dtype=float)
    result = dict(passed=None, n_resamples=int(n_resamples), n_valid=0)
    if not np.all(np.isfinite(np.r_[center, errors])) or np.any(errors <= 0) or np.any(center <= 0):
        return dict(result, reason='missing_nominal_estimate_or_error')

    epochs = {key: np.asarray(binned[key], dtype=float)
              for key in ('t_ast_yr', 'psi', 'plx_factor', 'w', 'err')}
    keep = np.ones(len(epochs['w']), dtype=bool)
    if orbit['rejected_transit'] is not None:
        keep[orbit['rejected_transit']] = False
    kept = np.flatnonzero(keep)
    kept = kept[np.argsort(epochs['t_ast_yr'][kept], kind='stable')]
    if len(kept) <= 12:
        return dict(result, reason='insufficient_transits')
    err = np.hypot(epochs['err'], orbit['jitter'])
    optimizer = orbit['optimizer'] if optimizer is None else optimizer
    period_min, period_max = orbit['P_min'], orbit['P_max']
    samples = []
    for _ in range(n_resamples):
        indices = kept[np.sort(rng.integers(len(kept), size=len(kept)))]
        if len(np.unique(indices)) <= 12:
            continue
        resampled = {key: values[indices] for key, values in epochs.items()}
        try:
            params, chi2 = _search_orbit(resampled, err[indices], c_funcs,
                                        period_min, period_max, optimizer)
        except np.linalg.LinAlgError:
            continue
        if not np.all(np.isfinite(params)) or not np.isfinite(chi2):
            continue
        period = min(max(float(params[5]), period_min), period_max)
        # The native search converts log P back to days. An exact bound can
        # round a few ulps beyond itself (e.g. 10000.00000000001 d).
        if abs(period - params[5]) > 16 * np.finfo(float).eps * period or not 0 <= params[6] < 1:
            continue
        a0, _, _, _ = gm.get_Campbell_elements(*params[8:12])
        if np.isfinite(a0) and a0 > 0:
            samples.append((period, a0))
    result['n_valid'] = len(samples)
    if len(samples) != n_resamples:
        return dict(result, reason='incomplete_resample_fits')
    quantiles = np.percentile(samples, [16, 84], axis=0)
    max_offset_sigma = np.max(np.abs((quantiles - center) / errors), axis=0)
    return dict(result, passed=bool(np.all(max_offset_sigma <= sigma_limit)),
                P_16=float(quantiles[0, 0]), P_84=float(quantiles[1, 0]),
                a0_16=float(quantiles[0, 1]), a0_84=float(quantiles[1, 1]),
                P_max_offset_sigma=float(max_offset_sigma[0]), a0_max_offset_sigma=float(max_offset_sigma[1]))


# --------------------------------------------------------------------------------------------------------- selection
def input_lists(agis, G):
    '''Which DR4 NSS input lists (216 App. A) the source enters. Simplified: astrometric_params = 95 is assumed, the resolved-pair
    and black-hole lists are not emulated, and uwe stands in for RUWE.'''
    plx, s_plx = agis['params'][2], agis['sigma'][2]
    vp = agis['visibility_periods']
    lists = []
    if plx + 2 * s_plx > 2 and plx > 3 * s_plx and vp > 12:
        lists.append('distance')
    if G < 16.5 and agis['F2'] > 0 and plx > 0.1 and vp > 12:
        lists.append('magnitude')
    acc = agis.get('acceleration')
    if acc is not None and G < 18 and plx > 0.5 and plx / s_plx > 20 and (acc['s7'] > 3 or acc['s9'] > 3) and vp > 11 \
            and agis['sigma5d_max'] < 100:
        lists.append('agis_acceleration')
    if agis['uwe'] > 1.15 and 16.5 < G < 19 and plx + 2 * s_plx < 2:
        lists.append('high_mass_function')
    return lists


def common_criteria(G, sigma_parallax, sa3, gof):
    '''Common acceptance criteria for all models (216 App. B). IPD statistics and SA_PHOTO_2PSI are 0 for unresolved,
    constant-flux sources (ASSUMED); efficiency > 0 assumed.'''
    fails = []
    if G < 18 and not sigma_parallax < math.sqrt(0.5):
        fails.append('sigma_parallax >= sqrt(0.5) mas')
    if not (sa3 < 5.2 or gof < 3):
        fails.append('SA_ASTRO_3PSI >= 5.2 and gof >= 3')
    if not sa3 < 10:
        fails.append('SA_ASTRO_3PSI >= 10')
    return fails


def nss_binned_epochs(ccd, agis, *, use_agis_mask=True):
    """Bin the AF observations, optionally retaining CCDs rejected by AGIS."""
    if not use_agis_mask:
        return dpac_bin(ccd)
    used = agis['used']
    selected = {key: (v[used] if isinstance(v, np.ndarray) and len(v) == len(used) else v)
                for key, v in ccd.items()}
    return dpac_bin(selected)


def orbital_publication_failures(orbit, orbtype):
    """Publication cuts evaluated on one orbital fit, irrespective of input or acceptance."""
    P = orbit['P']
    po = orbit['parallax'] / orbit['sigma_parallax']
    se_ok = orbit['sigma_e'] <= 0.5 if np.isfinite(orbit['sigma_e']) else orbit['e'] <= 0.2
    fails = []
    if orbtype == 'Orbital':
        if not po > max(7, 700 / P ** (2 / 3)):
            fails.append('parallax/error <= max(7, 700/P^(2/3))')
        if not orbit['sigma_inc'] <= np.pi / 2.5:
            fails.append('sigma_i > pi/2.5')
    else:
        if not po > max(15, 1500 / P ** (2 / 3)):
            fails.append('parallax/error <= max(15, 1500/P^(2/3))')
        if not orbit['e'] <= 0.95:
            fails.append('e > 0.95')
        if not orbit['sigma_inc'] <= np.pi:
            fails.append('sigma_i > pi')
        if not orbit['gof'] < 6:
            fails.append('gof >= 6')
        if not P >= 365.25:
            fails.append('P < 1 yr')
        if not orbit['significance'] >= 1:
            fails.append('significance < 1')
    if not orbit['dof'] >= 25:
        fails.append('DoF < 25')
    if not orbit['visibility_periods'] >= 25:
        fails.append('visibility periods < 25')
    if not se_ok:
        fails.append('sigma_e > 0.5')
    return fails


def nss_outcome(ccd, c_funcs, rng, G=None, run_orbit=True, sa_mode='residual', *,
                refit_all=False, optimizer='periodogram_multistart', use_agis_mask=True, return_binned=False):
    '''Process one mock source through the emulated DR4 chain. Returns a dict with the DR4 outcome
    ('Orbital', 'OrbitalPoorlyConstrained', 'JerkColour', 'none', or 'not_in_input'), the published flag, the deciding reasons,
    and the statistics of every model. With refit_all=True also fit sources
    outside the input lists, without changing their catalogue outcome.
    return_binned includes the epochs for diagnostics or resampling.'''
    G = ccd['G'] if G is None else G
    agis = agis_single_star(ccd)
    agis['acceleration'] = agis_acceleration(ccd, agis)
    lists = input_lists(agis, G)
    out = dict(G=G, agis=dict(parallax=float(agis['params'][2]), sigma_parallax=float(agis['sigma'][2]), uwe=agis['uwe'],
                              F2=agis['F2'], excess_noise=agis['excess_noise'], visibility_periods=agis['visibility_periods']),
               input_lists=lists, reasons=[])
    if not lists:
        out.update(outcome='not_in_input', published=False)
        out['reasons'].append('no NSS input list')
        if not refit_all:
            return out
    b = nss_binned_epochs(ccd, agis, use_agis_mask=use_agis_mask)
    if return_binned:
        out['binned'] = b
    out['n_transits'] = int(len(b['w']))
    out['tuwe'] = b['tuwe']
    if len(b['w']) <= 11:
        if lists:
            out.update(outcome='none', published=False)
        out['reasons'].append('insufficient binned transits')
        return out
    sa3_eq14 = scan_angle_3psi(b)
    out['SA_ASTRO_3PSI_eq14'] = sa3_eq14
    out['sa_mode'] = sa_mode
    valid = {}
    acc = agis['acceleration']
    jb = jerk_on_binned(b, acc)
    out['jerk'] = dict(significance=acc['significance'], s7=acc['s7'], s9=acc['s9'], **jb)
    if len(b['w']) > 11:
        sa3 = sa3_eq14 if sa_mode == 'eq14' else jb['sa3_residual']
        fails = common_criteria(G, agis['sigma'][2], sa3, jb['gof'])
        if not jb['gof'] < 25:
            fails.append('gof >= 25')
        if not agis['params'][2] / agis['sigma'][2] > 20:
            fails.append('parallax/error <= 20')
        if not acc['significance'] > 5:
            fails.append('significance <= 5')
        if not jb['dof'] >= 20:
            fails.append('DoF < 20')
        out['jerk']['fails'] = fails
        if not fails:
            valid['JerkColour'] = jb['bic']
    if run_orbit and len(b['w']) > 13 and visibility_periods(b['t_ast_yr']) >= 13:
        orb = fit_orbital(b, c_funcs, rng, optimizer=optimizer)
        out['orbit'] = {k: v for k, v in orb.items() if k != 'params'}
        P = orb['P']
        po = orb['parallax'] / orb['sigma_parallax'] if orb['sigma_parallax'] > 0 else 0.0
        sa3 = sa3_eq14 if sa_mode == 'eq14' else orb['sa3_residual']
        fails = common_criteria(G, orb['sigma_parallax'], sa3, orb['gof'])
        if not po > max(5, 500 / P ** (2 / 3)):
            fails.append('parallax/error <= max(5, 500/P^(2/3))')
        if not orb['gof'] < 25:
            fails.append('gof >= 25')
        if not P > 10:
            fails.append('P <= 10 d')
        if not orb['dof'] >= 20:
            fails.append('DoF < 20')
        if P < 365.25 and not sa3 < 5:
            fails.append('P < 1 yr and SA_ASTRO_3PSI >= 5')
        orbtype = 'Orbital' if orb['significance'] > 5 else 'OrbitalPoorlyConstrained'
        if orbtype == 'OrbitalPoorlyConstrained' and not orb['salt'] > 2:
            fails.append('OrbitalPoorlyConstrained with salt <= 2')
        out['orbit']['type'] = orbtype
        out['orbit']['fails'] = fails
        out['orbit']['publication_fails'] = orbital_publication_failures(orb, orbtype)
        if not fails:
            valid[orbtype] = orb['bic']
    if not lists:
        return out
    if not valid:
        out.update(outcome='none', published=False)
        out['reasons'].append('no valid model')
        return out
    best = min(valid, key=valid.get)
    out['outcome'] = best
    out['valid_bic'] = valid
    pub_fail = out['orbit']['publication_fails'] if best in ('Orbital', 'OrbitalPoorlyConstrained') else []
    out['published'] = not pub_fail
    out['reasons'] += pub_fail
    return out

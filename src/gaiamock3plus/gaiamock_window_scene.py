'''
gaiamock_tertiary: Gaia epoch astrometry of an astrometric binary that has a marginally resolved third star (about 50-1500 mas away).

The third star (the "tertiary") is fainter than the inner binary, and its position and brightness are known approximately, e.g. from a
Gaia 2D image reconstruction (such as the DR4 residual_image product), from gaia_source_environment, or from high-resolution imaging.
Its light pulls the 1D along-scan centroid of the binary by an amount that depends on the scan angle. Without a model, this pull can
bias or hide the photocenter orbit. This module adds that pull to gaiamock's epoch-astrometry model, so the orbit of the inner binary
can be fitted in the presence of the tertiary.

It uses gaiamock unchanged for: the scanning law and epoch errors, the Kepler solver, the Thiele-Innes conventions, the global
(P, phi_p, ecc) search, Campbell elements, and the residual plots. Model of one along-scan measurement:

    eta = (ra_off + pmra t + 0.5 acc_ra t^2 + B X + G Y) sin(psi) + (dec_off + pmdec t + 0.5 acc_dec t^2 + A X + F Y) cos(psi) + parallax * plx_factor
          + centroid_bias(s(t), flux_ratio)

    s(t) = along-scan separation of the tertiary from the inner photocenter = (x3(t) - x1(t)) sin(psi) + (y3(t) - y1(t)) cos(psi),
    where (x3, y3) = tertiary offset (dra*, ddec) from the inner photocenter, with optional linear / quadratic relative motion,
    and (x1, y1) = the photocenter orbit (B X + G Y, A X + F Y). Including (x1, y1) gives the dilution of the orbit when the tertiary is blended.

centroid_bias:
    'lsf_diffraction' (default) / 'lsf_gauss': lookup table (data/tertiary_centroid_bias.npz) of the shift of a single-source LSF fit to a
        noise-free 1D window that contains the tertiary (as the IPD does for single-peak windows). Built by tertiary_validation/make_bias_table.py with an
        ASSUMED LSF (band-averaged sinc^2 of a 1.45 m aperture plus 20 mas smear, or a Gaussian of sigma 38 mas). The table is not
        calibrated on real Gaia data. The two LSFs agree within |s| < 250 mas; at larger |s| the result depends on the LSF wings.
    'lindegren': gaiamock.al_bias_binary with q = 0 (centroid at the peak of the combined profile, Lindegren et al. 2022, u = 90 mas).
    A free amplitude (fit_bias_scale = True) can absorb an error in the bias normalization.

Coordinates: (x, y) = (Delta ra*, Delta dec) in mas; t in years from the Gaia reference epoch (gaiamock convention); psi in radians.
flux_ratio = F_tertiary / F_inner (G band), 0.002 <= flux_ratio <= 1 for the lookup tables (the window is assumed centred on the binary).
'''
import os
import numpy as np
from gaiamock3plus import gaiamock as gm
from scipy.optimize import least_squares

_HERE = os.path.dirname(os.path.abspath(__file__))
_TABLE = {}
_TABLE_2D = {}
MAS_PER_YR_PER_KMS_AT_1MAS = 1 / 4.740470446          # v [mas/yr] = v [km/s] * parallax [mas] / 4.74047


# ---------------------------------------------------------------------------------------------------------------- centroid bias
def _bias_table():
    if not _TABLE:
        z = np.load(os.path.join(_HERE, 'data', 'tertiary_centroid_bias.npz'))
        _TABLE.update({k: z[k] for k in z.files if k != 'note'})
    return _TABLE


def default_window(g_mag):
    '''Window for a G magnitude (onboard G; Rowell et al. 2021, Table 1): '2d' for G < 13 (2D windows), 18 samples for 13 <= G <= 16, else 12.
    The fitters keep window=18 as their default (results of earlier versions unchanged); pass window=default_window(G) to use this rule.'''
    return '2d' if g_mag < 13 else (18 if g_mag <= 16 else 12)


def _bias_table_2d():
    if not _TABLE_2D:
        z = np.load(os.path.join(_HERE, 'data', 'tertiary_centroid_bias_2d.npz'))
        _TABLE_2D.update({k: z[k] for k in z.files if k != 'note'})
    return _TABLE_2D


def _centroid_bias_2d(s, ac, f, kind):
    '''AL shift for 2D windows (G < 13) from data/tertiary_centroid_bias_2d.npz (tertiary_validation/make_bias_table_2d.py): linear
    interpolation of shift x (1 + f) / f in |s|, |ac| and log f; the shift is antisymmetric in s and symmetric in ac; 0 beyond the grid (|s| > 2500, |ac| > 3000 mas).'''
    from scipy.interpolate import RegularGridInterpolator
    T = _bias_table_2d()
    S, Z, F = T['s_mas'], T['ac_mas'], T['flux_ratio']
    key = kind + '_2d'
    if ('interp', key) not in T:      # interpolate pull x (1 + f) / f, which changes slowly with f (the pull itself ~ f / (1 + f) near s = 0)
        norm = T[key].astype(float) * ((1 + F) / F)[None, None, :]
        T[('interp', key)] = RegularGridInterpolator((S, Z, np.log(F)), norm, bounds_error=False, fill_value=0.0)
    s, ac = np.broadcast_arrays(np.asarray(s, dtype=float), np.asarray(ac, dtype=float))
    fc = np.clip(f, F[0], F[-1])
    pts = np.stack([np.abs(s), np.abs(ac), np.full(s.shape, np.log(fc))], -1)
    out = np.sign(s) * T[('interp', key)](pts.reshape(-1, 3)).reshape(s.shape) * fc / (1 + fc)
    return out * (f / F[0] if f < F[0] else 1.0)


def centroid_bias(s_mas, flux_ratio, model='lsf_diffraction', window=18, scale=1.0, deblend_above=None, lsf_wing=1.0, ac_mas=None):
    '''
    Along-scan shift (mas) of the measured centroid caused by a fainter star at projected along-scan separation s_mas (vectorized).
    flux_ratio = F_tertiary / F_inner. window = 12 or 18 samples (1D windows; gaiamock: 18 for G <= 16, else 12), or '2d' for the 2D windows of
    G < 13 (default_window): then ac_mas, the across-scan offset of the star (across_scan_separation), is needed, and the shift comes from
    data/tertiary_centroid_bias_2d.npz (gaiamock_window 2D fit, mean over AF1 and AF2-9; ASSUMED separable PSF). scale multiplies the result.
    model: 'lsf_diffraction' (default), 'lsf_gauss' (lookup tables), 'lsf_mix' ((1 - lsf_wing) * gauss + lsf_wing * diffraction; the LSF-wing
           weight is unknown until calibrated on DR4 data and can be fitted) or 'lindegren' (gaiamock.al_bias_binary with q = 0).
    deblend_above: if set (mas), the shift is zero for |s| > deblend_above (windows in which the IPD fits the two peaks separately; DR4 'multipeak').
    '''
    s = np.atleast_1d(np.asarray(s_mas, dtype=float))
    f = float(flux_ratio)
    if f <= 0:
        return np.zeros_like(s)
    if window == '2d':
        if ac_mas is None:
            raise ValueError("window='2d' needs ac_mas (across-scan offsets)")
        if model == 'lindegren':
            raise ValueError("model='lindegren' has no 2D-window version")
    if model == 'lindegren':
        out = scale * np.array([gm.al_bias_binary(x, q=0.0, f=f) for x in s])
        return out if deblend_above is None else np.where(np.abs(s) > deblend_above, 0.0, out)
    if model == 'lsf_mix':        # (1 - wing) * Gaussian-LSF table + wing * diffraction-LSF table: the wing weight can be fitted ('lsf_wing')
        return ((1 - lsf_wing) * centroid_bias(s, f, 'lsf_gauss', window, scale, deblend_above, ac_mas=ac_mas)
                + lsf_wing * centroid_bias(s, f, 'lsf_diffraction', window, scale, deblend_above, ac_mas=ac_mas))
    if window == '2d':
        out = _centroid_bias_2d(s, ac_mas, f, {'lsf_diffraction': 'diffraction', 'lsf_gauss': 'gauss'}[model])
        if deblend_above is not None:
            out = np.where(np.abs(s) > deblend_above, 0.0, out)
        return scale * out
    T = _bias_table()
    key = {'lsf_diffraction': 'diffraction', 'lsf_gauss': 'gauss'}[model] + '_%d' % window
    S, F, tab = T['s_mas'], T['flux_ratio'], T[key]
    fc = np.clip(f, F[0], F[-1])
    j = np.clip(np.searchsorted(F, fc) - 1, 0, len(F) - 2)
    wf = (np.log(fc) - np.log(F[j])) / (np.log(F[j + 1]) - np.log(F[j]))
    col = (1 - wf) * tab[:, j] + wf * tab[:, j + 1]
    out = np.interp(s, S, col, left=0.0, right=0.0)
    if f < F[0]:                                     # below the table: the shift is proportional to f
        out *= f / F[0]
    if deblend_above is not None:
        out = np.where(np.abs(s) > deblend_above, 0.0, out)
    return scale * out


def along_scan_separation(psi, x, y):
    '''projection of a sky offset (x = Delta ra*, y = Delta dec; mas) on the along-scan direction, in gaiamock's convention'''
    return x * np.sin(psi) + y * np.cos(psi)


def across_scan_separation(psi, x, y):
    '''projection of a sky offset (mas) on the across-scan direction, perpendicular to along_scan_separation (needed for 2D windows)'''
    return -x * np.cos(psi) + y * np.sin(psi)


def tertiary_offset(t_ast_yr, dra, ddec, pmra_rel=0.0, pmdec_rel=0.0, accra_rel=0.0, accdec_rel=0.0, jerkra_rel=0.0, jerkdec_rel=0.0):
    '''tertiary position relative to the inner photocenter (mas) at times t_ast_yr, for linear / quadratic / cubic relative motion'''
    t = np.asarray(t_ast_yr, dtype=float)
    return (dra + pmra_rel * t + 0.5 * accra_rel * t ** 2 + jerkra_rel * t ** 3 / 6,
            ddec + pmdec_rel * t + 0.5 * accdec_rel * t ** 2 + jerkdec_rel * t ** 3 / 6)


def keplerian_relative_orbit(t_ast_yr, period, Tp, ecc, omega, inc, w, a_rel_mas, c_funcs):
    '''position (mas) of the tertiary relative to the inner binary on a Keplerian outer orbit (period, Tp in days; angles in radians;
    same Thiele-Innes conventions as gaiamock.predict_astrometry_binary_in_terms_of_a0)'''
    EE = gm.solve_kepler_eqn_on_array(M=2 * np.pi / period * (np.asarray(t_ast_yr) * 365.25 - Tp), ecc=ecc, c_funcs=c_funcs)
    A = a_rel_mas * (np.cos(w) * np.cos(omega) - np.sin(w) * np.sin(omega) * np.cos(inc))
    B = a_rel_mas * (np.cos(w) * np.sin(omega) + np.sin(w) * np.cos(omega) * np.cos(inc))
    F = -a_rel_mas * (np.sin(w) * np.cos(omega) + np.cos(w) * np.sin(omega) * np.cos(inc))
    G = -a_rel_mas * (np.sin(w) * np.sin(omega) - np.cos(w) * np.cos(omega) * np.cos(inc))
    X, Y = np.cos(EE) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(EE)
    return B * X + G * Y, A * X + F * Y


# ---------------------------------------------------------------------------------------------------------------- simulation
def predict_astrometry_triple(ra, dec, parallax, pmra, pmdec, period, Tp, ecc, omega, inc, w, a0_mas, phot_g_mean_mag, data_release,
                              c_funcs, tertiary, bias_model='lsf_diffraction', window=None, bias_scale=1.0, return_truth=False, noise=True):
    '''
    Like gaiamock.predict_astrometry_binary_in_terms_of_a0, plus a tertiary. phot_g_mean_mag is the G magnitude of the INNER binary
    (it sets the epoch errors; the tertiary adds little light at these flux ratios). parallax, pmra, pmdec refer to the triple's barycenter.

    tertiary: dict with
        'flux_ratio'   F_tertiary / F_inner
        and EITHER 'orbit' = dict(period, Tp, ecc, omega, inc, w, a_rel_mas, mass_fraction): Keplerian outer orbit of the tertiary
                   relative to the inner binary; mass_fraction = M3 / (M_inner + M3) sets the reflex motion of the inner binary,
                   (x1, y1)_reflex = -mass_fraction * (x_rel, y_rel)
        OR 'dra', 'ddec' (mas) and optional 'pmra_rel', 'pmdec_rel' (mas/yr), 'accra_rel', 'accdec_rel' (mas/yr^2), 'bary_acc' = (a_ra, a_dec)
                   (mas/yr^2, acceleration of the inner binary's photocenter).
        optional 'dplx' (mas): parallax of the tertiary minus that of the binary (a background star; 0 for a bound one).
    Returns t_ast_yr, psi, plx_factor, ast_obs, ast_err (as gaiamock), plus a dict of true model terms if return_truth. noise=False: no noise.
    '''
    t = gm.get_gost_one_position(ra, dec, data_release=data_release)
    t = t[np.random.uniform(0, 1, len(t)) > 0.1]
    psi, plx_factor, jds = gm.fetch_table_element(['scanAngle[rad]', 'parallaxFactorAlongScan', 'ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]'], t)
    t_ast_yr = gm.rescale_times_astrometry(jd=jds, data_release=data_release)
    window = window or (18 if phot_g_mean_mag <= 16 else 12)
    err = gm.al_uncertainty_per_ccd_interp(G=phot_g_mean_mag) / np.sqrt(8)
    extra_noise = np.random.uniform(0, 0.04) if phot_g_mean_mag < 13 else 0

    x1, y1 = keplerian_relative_orbit(t_ast_yr, period, Tp, ecc, omega, inc, w, a0_mas, c_funcs)          # inner photocenter orbit (mas)
    xr, yr, xb, yb, s, bias = _tertiary_signal(t_ast_yr, psi, plx_factor, tertiary, x1, y1, c_funcs, bias_model, window, bias_scale)
    eta_bary = pmra * t_ast_yr * np.sin(psi) + pmdec * t_ast_yr * np.cos(psi) + parallax * plx_factor
    eta = eta_bary + along_scan_separation(psi, x1 + xb, y1 + yb) + bias
    if noise:
        eta = eta + err * np.random.randn(len(psi)) + extra_noise * np.random.randn(len(psi))
    out = (t_ast_yr, psi, plx_factor, eta, err * np.ones(len(eta)))
    if return_truth:
        return out + (dict(s=s, bias=bias, x_rel=xr, y_rel=yr, x1=x1, y1=y1, window=window),)
    return out


def _tertiary_signal(t_ast_yr, psi, plx_factor, tertiary, x1, y1, c_funcs, bias_model, window, bias_scale=1.0):
    '''tertiary path (xr, yr), reflex of the inner binary (xb, yb), along-scan offset s and centroid shift, for a tertiary dict as in predict_astrometry_triple'''
    if 'orbit' in tertiary:
        o = tertiary['orbit']
        xr, yr = keplerian_relative_orbit(t_ast_yr, o['period'], o['Tp'], o['ecc'], o['omega'], o['inc'], o['w'], o['a_rel_mas'], c_funcs)
        xb, yb = -o['mass_fraction'] * xr, -o['mass_fraction'] * yr                                       # reflex of the inner binary
    else:
        xr, yr = tertiary_offset(t_ast_yr, tertiary['dra'], tertiary['ddec'], *[tertiary.get(q, 0.0) for q in _MOTION_NAMES])
        ba = tertiary.get('bary_acc', (0.0, 0.0)); xb, yb = 0.5 * ba[0] * t_ast_yr ** 2, 0.5 * ba[1] * t_ast_yr ** 2
    s = along_scan_separation(psi, xr - x1, yr - y1) + tertiary.get('dplx', 0.0) * plx_factor   # tertiary relative to the inner photocenter (incl. its orbit)
    ac = across_scan_separation(psi, xr - x1, yr - y1) if window == '2d' else None             # AC parallax difference neglected
    bias = centroid_bias(s, tertiary['flux_ratio'], model=bias_model, window=window, scale=bias_scale, ac_mas=ac)
    return xr, yr, xb, yb, s, bias


def add_tertiary_to_epoch_astrometry(t_ast_yr, psi, plx_factor, ast_obs, tertiary, c_funcs, photocenter_xy=(0.0, 0.0), bias_model='lsf_diffraction',
                                     window=18, bias_scale=1.0):
    '''
    Inject a tertiary into existing epoch astrometry (e.g. real DR4 data of a source without a tertiary): adds the tertiary's centroid shift and
    the reflex motion of the inner binary (tertiary['orbit'] with mass_fraction), with the same model as predict_astrometry_triple. No noise is added;
    the tertiary's extra light is assumed not to change the epoch errors.
    photocenter_xy: (x1, y1) of the inner photocenter orbit at each epoch (mas), e.g. from a fit to the data before the injection
                    (x1 = B X + G Y, y1 = A X + F Y); it enters the along-scan separation s.
    Returns (ast_obs_with_tertiary, truth dict with s, bias, x_rel, y_rel, reflex).
    '''
    x1, y1 = photocenter_xy
    xr, yr, xb, yb, s, bias = _tertiary_signal(np.asarray(t_ast_yr, float), np.asarray(psi, float), np.asarray(plx_factor, float), tertiary, x1, y1,
                                               c_funcs, bias_model, window, bias_scale)
    reflex = along_scan_separation(psi, xb, yb)
    return np.asarray(ast_obs, float) + reflex + bias, dict(s=s, bias=bias, x_rel=xr, y_rel=yr, reflex=reflex)


# ---------------------------------------------------------------------------------------------------------------- linear model
def add_neighbours_to_epoch_astrometry(t_ast_yr, psi, plx_factor, ast_obs, neighbours, photocenter_xy=(0.0, 0.0), window=18,
                                      lsf='diffraction', settings=None, random_phases=None, n_ccd=9):
    '''
    Add the pull of several neighbours (window-level model, gaiamock_window.transit_shift) to epoch astrometry. neighbours: list of dicts with
    'dra', 'ddec' (mas, at t = 0), 'flux_ratio', optional motion keys ('pmra_rel', ...) and 'dplx' (as a tertiary dict without 'orbit').
    photocenter_xy: the inner photocenter orbit (x1, y1) per transit (mas). window: 12, 18 or '2d'. settings: dict as SCENE_FIT (default:
    SCENE_FIT; the truth then uses the same window model as the fitter). No reflex motion of the binary is added.
    random_phases: None = the phase-mean pull (as the fitter's model); a numpy Generator = realistic transits: each of the n_ccd CCDs of a
    transit gets a random AL sub-pixel phase (and a random AC phase for '2d'), and the transit pull is the mean over these CCDs (for '2d',
    1 AF1 + the rest AF2-9). This puts the phase scatter (gaiamock_window phase_std) into the data.
    Returns (ast_obs + pull, pull).
    '''
    from gaiamock3plus import gaiamock_window as gw
    st = dict(SCENE_FIT, **(settings or {}))
    t, psi_, pf = (np.asarray(a, float) for a in (t_ast_yr, psi, plx_factor))
    s_cols, ac_cols = [], []
    for nb in neighbours:
        xr, yr = tertiary_offset(t, nb['dra'], nb['ddec'], *[nb.get(q, 0.0) for q in _MOTION_NAMES])
        s_cols.append(along_scan_separation(psi_, xr - photocenter_xy[0], yr - photocenter_xy[1]) + nb.get('dplx', 0.0) * pf)
        ac_cols.append(across_scan_separation(psi_, xr - photocenter_xy[0], yr - photocenter_xy[1]))
    s_ = np.stack(np.broadcast_arrays(*s_cols), -1)
    ac_ = np.stack(np.broadcast_arrays(*ac_cols), -1)
    fr = np.array([nb['flux_ratio'] for nb in neighbours])
    spec_lsf = (lsf, None, st['lsf_interp'])
    if random_phases is None:
        pull = gw.transit_shift(s_, ac_, fr, window, spec_lsf, st['start'], gw.symmetric_phases(st['n_phases']), n_ac_phases=st['n_ac_phases'])
        return np.asarray(ast_obs, float) + pull, pull
    rng = random_phases
    half_al = gw.GAIA_AL_PIXEL_MAS / 2
    pull = np.zeros(len(t))
    for c in range(n_ccd):
        ph = rng.uniform(-half_al, half_al, len(t))
        if window == '2d':
            spec = gw.window_spec(0, 'AF1' if c == 0 else 'AF2-9')
            width = spec['ac_bin'] * gw.AC_PIXEL_MAS
            pull += gw.window_centroid_2d(s_, ac_, fr, spec['n_al'], spec['n_ac'], spec['ac_bin'], spec_lsf, ph, rng.uniform(-width / 2, width / 2, len(t)),
                                          start=st['start'])[0]
        else:
            f_ac = fr * np.stack([gw.relative_ac_flux(ac_[:, k], lsf) for k in range(len(fr))], -1)
            pull += gw.window_centroid_al(s_, f_ac, window, spec_lsf, ph, start=st['start'])[0]
    pull /= n_ccd
    return np.asarray(ast_obs, float) + pull, pull


def _orbit_basis(t_ast_yr, P, phi_p, ecc, c_funcs):
    EE = gm.solve_kepler_eqn_on_array(M=2 * np.pi * t_ast_yr * 365.25 / P - phi_p, ecc=ecc, c_funcs=c_funcs)
    return np.cos(EE) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(EE)


def _design(t, psi, plx_factor, X=None, Y=None, acc=False):
    '''design matrix; columns follow gaiamock's mu ordering (ra_off, pmra, dec_off, pmdec, parallax, B, G, A, F) [+ acc_ra, acc_dec]'''
    sp, cp = np.sin(psi), np.cos(psi)
    cols = [sp, t * sp, cp, t * cp, plx_factor]
    if X is not None:
        cols += [X * sp, Y * sp, X * cp, Y * cp]
    if acc:                                          # acceleration of the inner photocenter (as gaiamock's 7-parameter model)
        cols += [0.5 * t ** 2 * sp, 0.5 * t ** 2 * cp]
    if acc == 'jerk':                                # plus jerk (as gaiamock's 9-parameter model and the DR4 Jerk solutions)
        cols += [t ** 3 / 6 * sp, t ** 3 / 6 * cp]
    return np.column_stack(cols)


def _linear_solve(M, y, err, prior_rows=None, prior_targets=None):
    '''weighted linear least squares; prior_rows (m x n_par, already divided by the prior sigmas) and prior_targets (m; prior means divided
    by the sigmas, default 0) add Gaussian priors on linear parameters. Returns (mu, whitened residuals); with prior_rows the m prior
    pseudo-residuals are appended.'''
    A = M / err[:, None]; b = y / err
    if prior_rows is not None:
        A = np.vstack([A, prior_rows]); b = np.concatenate([b, np.zeros(len(prior_rows)) if prior_targets is None else prior_targets])
    mu, *_ = np.linalg.lstsq(A, b, rcond=None)
    return mu, b - A @ mu


def _n_coupled(motion, acc, coupling):
    '''number of inner-photocenter acceleration/jerk terms tied to the tertiary's relative motion by coupling'''
    if coupling is None or not acc or motion not in ('quadratic', 'cubic'):
        return 0
    return 4 if (acc == 'jerk' and motion == 'cubic') else 2


def _lin_prior(n_lin, orbit, acc, data, d, motion):
    '''prior rows and targets on the linear parameters: zero-mean acc_prior rows plus the coupling of the inner photocenter's
    acceleration (and jerk) to the tertiary's relative acceleration (and jerk), a_inner = -a_rel / k with k = M_total / m3'''
    R0 = _acc_prior_rows(n_lin, orbit, acc, data.get('acc_prior'))
    rows, tg = ([R0], [np.zeros(len(R0))]) if R0 is not None else ([], [])
    nc = _n_coupled(motion, acc, data.get('coupling'))
    if nc:
        k, sk = data['coupling']; i0 = 9 if orbit else 5
        pairs = [('accra_rel', i0), ('accdec_rel', i0 + 1)] + ([('jerkra_rel', i0 + 2), ('jerkdec_rel', i0 + 3)] if nc == 4 else [])
        Rc = np.zeros((nc, n_lin)); tc = np.zeros(nc)
        for r, (nm, i) in enumerate(pairs):
            mean = -d[nm] / k
            sg = abs(mean) * sk / k + 1e-6 * (1.0 + abs(mean))          # sigma from the uncertainty of k, plus a small floor
            Rc[r, i] = 1.0 / sg; tc[r] = mean / sg
        rows.append(Rc); tg.append(tc)
    nbp = data.get('nb_parallax')
    if nbp:                         # Gaia parallax of neighbour k: plx_k = plx_binary + dplx_k ~ N(m, s), with the FITTED binary parallax
        Rp = np.zeros((len(nbp), n_lin)); tp = np.zeros(len(nbp))
        for r, (kk, m, sd) in enumerate(nbp):
            Rp[r, 4] = 1.0 / sd; tp[r] = (m - d['neighbours'][kk]['dplx']) / sd
        rows.append(Rp); tg.append(tp)
    if not rows:
        return None, None
    return np.vstack(rows), np.concatenate(tg)


def _acc_prior_rows(n_lin, orbit, acc, acc_prior):
    '''prior rows for the acceleration (and jerk) of the inner photocenter: acc_prior = (sigma_acc [mas/yr^2], sigma_jerk [mas/yr^3])'''
    if not acc or acc_prior is None:
        return None
    i0 = 9 if orbit else 5; sa, sj = acc_prior
    rows = [(i0, sa), (i0 + 1, sa)] + ([(i0 + 2, sj), (i0 + 3, sj)] if acc == 'jerk' else [])
    R = np.zeros((len(rows), n_lin))
    for r, (i, sg) in enumerate(rows):
        R[r, i] = 1.0 / sg
    return R


# ---------------------------------------------------------------------------------------------------------------- fitter
_MOTION_NPAR = {'none': 0, 'linear': 2, 'quadratic': 4, 'cubic': 6}
_MOTION_NAMES = ['pmra_rel', 'pmdec_rel', 'accra_rel', 'accdec_rel', 'jerkra_rel', 'jerkdec_rel']


class _TertiaryModel:
    '''bookkeeping for the tertiary parameters: [dra, ddec, log10 flux_ratio] + motion terms + [log10 bias_scale]'''
    def __init__(self, prior, motion, fit_bias_scale, prior_epoch_yr):
        self.motion, self.fit_scale, self.t_prior = motion, fit_bias_scale, prior_epoch_yr
        self.names = ['dra', 'ddec', 'log10_flux_ratio'] + _MOTION_NAMES[:_MOTION_NPAR[motion]] + (['log10_bias_scale'] if fit_bias_scale else []) \
                     + (['dplx'] if 'dplx' in prior else []) + (['lsf_wing'] if 'lsf_wing' in prior else [])
        def get(k, default):
            v = prior.get(k, default)
            return (float(v[0]), None if v[1] is None else float(v[1])) if isinstance(v, (tuple, list)) else (float(v), None)
        p = {'dra': get('dra', None), 'ddec': get('ddec', None)}
        fr = get('flux_ratio', None)
        p['log10_flux_ratio'] = (np.log10(fr[0]), None if fr[1] is None else (np.inf if not np.isfinite(fr[1]) else fr[1] / (fr[0] * np.log(10))))
        for k in _MOTION_NAMES:
            p[k] = get(k, (0.0, np.inf))
        p['log10_bias_scale'] = get('log10_bias_scale', (0.0, np.inf))
        p['dplx'] = get('dplx', (0.0, None))
        p['lsf_wing'] = get('lsf_wing', (1.0, None))
        self.prior = [p[n] for n in self.names]
        self.free = np.array([s is None or s > 0 for (_, s) in self.prior]) & np.array([s is not None for (_, s) in self.prior])
        self.p0 = np.array([m for (m, _) in self.prior])

    def unpack(self, p):
        d = dict(zip(self.names, p)); d.setdefault('log10_bias_scale', 0.0); d.setdefault('dplx', 0.0); d.setdefault('lsf_wing', 1.0)
        for k in _MOTION_NAMES: d.setdefault(k, 0.0)
        return d

    def prior_resid(self, p):
        '''Gaussian priors as pseudo-residuals; position priors apply at the prior epoch (imaging epoch) through the motion model'''
        d = self.unpack(p); r = []
        for i, (n, (m, s)) in enumerate(zip(self.names, self.prior)):
            if s is None or not np.isfinite(s) or not self.free[i]:
                continue
            v = p[i]
            if n in ('dra', 'ddec') and self.t_prior is not None:
                x, y = tertiary_offset(self.t_prior, *[d[q] for q in ['dra', 'ddec'] + _MOTION_NAMES]); v = x if n == 'dra' else y
            r.append((v - m) / s)
        return np.array(r)


class _SceneModel:
    '''several neighbours: one _TertiaryModel block per neighbour ([dra, ddec, log10 flux_ratio] + motion [+ dplx]); names get a suffix _k'''
    def __init__(self, priors, motion, prior_epoch_yr):
        motions = [motion] * len(priors) if isinstance(motion, str) else list(motion)
        self.blocks = [_TertiaryModel(pr, mo, False, prior_epoch_yr) for pr, mo in zip(priors, motions)]
        for b in self.blocks:
            if 'lsf_wing' in b.names:
                raise ValueError('lsf_wing is not supported with several neighbours')
        self.motion = motions
        self.sizes = [len(b.names) for b in self.blocks]
        self.names = [f'{n}_{k}' for k, b in enumerate(self.blocks) for n in b.names]
        self.base_names = [n for b in self.blocks for n in b.names]
        self.prior = [pr for b in self.blocks for pr in b.prior]
        self.free = np.concatenate([b.free for b in self.blocks])
        self.p0 = np.concatenate([b.p0 for b in self.blocks])

    def _split(self, p):
        return np.split(np.asarray(p, float), np.cumsum(self.sizes)[:-1])

    def unpack(self, p):
        '''per-neighbour dicts in key 'neighbours' (the other keys are for the single-tertiary code paths: no coupling with several neighbours)'''
        return dict(neighbours=[b.unpack(q) for b, q in zip(self.blocks, self._split(p))], **{k: 0.0 for k in _MOTION_NAMES})

    def prior_resid(self, p):
        return np.concatenate([b.prior_resid(q) for b, q in zip(self.blocks, self._split(p))])


SCENE_FIT = dict(lsf_interp='cubic', start='smooth', n_phases=4, n_ac_phases=2, phase_ccds=9, tol_mas=1e-6, diff_step=1e-3, two_stage=False, fallback_p=0.05)
"""Settings of the window model inside the fitter (several neighbours): cubic LSF interpolation and smooth start (smooth in the parameters,
gaiamock_window step 5a), 4 symmetric AL phases, 2 AC phases (2D), and the phase spread divided by sqrt(phase_ccds) added to the transit
errors (ASSUMED: the 9 CCDs of a transit sample independent sub-pixel phases); window fits converged to tol_mas, so finite-difference
steps in the tertiary parameters are diff_step (relative, >= diff_step absolute): smaller steps change the pull by ~tol_mas only.
two_stage: run the multi-start search with the sum of single-neighbour table pulls (fast, approximate, no phase spread) and then one
exact window-model fit from its best solution (the final values, errors and covariance always come from the exact model); if that fit's
chi2 has a p-value < fallback_p, the full exact multi-start fit is also run and the better one is kept."""


def _scene_offsets(p, tm, data, xy1):
    '''AL and AC offsets (n_transits, n_neighbours) of the neighbours from the inner photocenter, and their flux ratios'''
    s_cols, ac_cols, fr = [], [], []
    for d in tm.unpack(p)['neighbours']:
        xr, yr = tertiary_offset(data['t'], *[d[q] for q in ['dra', 'ddec'] + _MOTION_NAMES])
        s_cols.append(along_scan_separation(data['psi'], xr - xy1[0], yr - xy1[1]) + d['dplx'] * data['pf'])
        ac_cols.append(across_scan_separation(data['psi'], xr - xy1[0], yr - xy1[1]))
        fr.append(10 ** d['log10_flux_ratio'])
    s_ = np.stack(np.broadcast_arrays(*s_cols), -1)
    ac_ = np.stack(np.broadcast_arrays(*ac_cols), -1)
    return s_, ac_, np.array(fr)


def _table_pull_sum(s_, ac_, fr, kind, window):
    '''APPROXIMATE pull of several neighbours: the sum of single-neighbour table pulls (1D table x AC light fraction, or the 2D table),
    per element (flux varies per transit through the AC fraction). Ignores that blended pulls do not add; for the search stage only.'''
    from gaiamock3plus import gaiamock_window as gw
    from scipy.interpolate import RegularGridInterpolator
    key = ('sum_interp', kind, window)
    if window == '2d':
        T = _bias_table_2d()
        if key not in T:
            norm = T[kind + '_2d'].astype(float) * ((1 + T['flux_ratio']) / T['flux_ratio'])[None, None, :]
            T[key] = RegularGridInterpolator((T['s_mas'], T['ac_mas'], np.log(T['flux_ratio'])), norm, bounds_error=False, fill_value=0.0)
        F = T['flux_ratio']
        out = 0.0
        for k in range(s_.shape[-1]):
            fc = np.clip(np.full(s_.shape[0], fr[k]), F[0], F[-1])
            pts = np.stack([np.abs(s_[:, k]), np.abs(ac_[:, k]), np.log(fc)], -1)
            out = out + np.sign(s_[:, k]) * T[key](pts) * fc / (1 + fc) * (fr[k] / F[0] if fr[k] < F[0] else 1.0)
        return out
    T = _bias_table()
    if key not in T:
        T[key] = RegularGridInterpolator((T['s_mas'], np.log(T['flux_ratio'])), T['%s_%d' % (kind, window)].astype(float), bounds_error=False, fill_value=0.0)
    F = T['flux_ratio']
    out = 0.0
    for k in range(s_.shape[-1]):
        f_eff = fr[k] * gw.relative_ac_flux(ac_[:, k], kind)
        fc = np.clip(f_eff, F[0], F[-1])
        val = T[key](np.stack([s_[:, k], np.log(fc)], -1))
        out = out + np.where(f_eff < F[0], val * f_eff / F[0], val)
    return out


def _scene_bias(p, tm, data, bias_model, window, xy1=(0.0, 0.0), phase_std=False):
    '''pull of all neighbours together per transit (gaiamock_window.transit_shift with SCENE_FIT); optionally the phase spread.
    data['approx'] (two-stage search): the sum of single-neighbour table pulls instead (_table_pull_sum).'''
    from gaiamock3plus import gaiamock_window as gw
    kind = {'lsf_diffraction': 'diffraction', 'lsf_gauss': 'gauss'}.get(bias_model)
    if kind is None:
        raise ValueError("several neighbours need bias_model 'lsf_diffraction' or 'lsf_gauss'")
    s_, ac_, fr = _scene_offsets(p, tm, data, xy1)
    if data.get('approx'):
        b = _table_pull_sum(s_, ac_, fr, kind, window)
        if data.get('no_shift') is not None:
            b = np.where(data['no_shift'], 0.0, b)
        return (b, np.zeros(len(b))) if phase_std else b
    out = gw.transit_shift(s_, ac_, fr, window, (kind, None, SCENE_FIT['lsf_interp']), SCENE_FIT['start'], gw.symmetric_phases(SCENE_FIT['n_phases']),
                           phase_std=phase_std, n_ac_phases=SCENE_FIT['n_ac_phases'], tol_mas=SCENE_FIT['tol_mas'])
    b, sd = out if phase_std else (out, None)
    if data.get('no_shift') is not None:
        b = np.where(data['no_shift'], 0.0, b)
        sd = None if sd is None else np.where(data['no_shift'], 0.0, sd)
    return (b, sd) if phase_std else b


def _update_phase_noise(p, tm, data, xy1):
    '''several neighbours: transit errors = sqrt(err0^2 + (phase spread / sqrt(phase_ccds))^2) at the current parameters (held fixed in between)'''
    if not isinstance(tm, _SceneModel) or data.get('approx'):
        return
    _, sd = _scene_bias(p, tm, data, data['bias_model'], data['window'], xy1, phase_std=True)
    data['err'] = np.sqrt(data['err0'] ** 2 + (sd / np.sqrt(SCENE_FIT['phase_ccds'])) ** 2)


def _tertiary_bias(p, tm, data, bias_model, window, xy1=(0.0, 0.0)):
    if isinstance(tm, _SceneModel):
        return _scene_bias(p, tm, data, bias_model, window, xy1)
    d = tm.unpack(p)
    xr, yr = tertiary_offset(data['t'], *[d[q] for q in ['dra', 'ddec'] + _MOTION_NAMES])
    s = along_scan_separation(data['psi'], xr - xy1[0], yr - xy1[1]) + d['dplx'] * data['pf']      # dplx: parallax difference (background star)
    ac = across_scan_separation(data['psi'], xr - xy1[0], yr - xy1[1]) if window == '2d' else None  # AC parallax difference neglected
    b = centroid_bias(s, 10 ** d['log10_flux_ratio'], model=bias_model, window=window, scale=10 ** d['log10_bias_scale'], deblend_above=data.get('deblend_above'),
                      lsf_wing=d['lsf_wing'], ac_mas=ac)
    if data.get('no_shift') is not None:          # observations whose windows the IPD split into separate peaks (DR4 'multipeak'): no single-peak shift
        b = np.where(data['no_shift'], 0.0, b)
    return b


def _model_resid(theta_nl, tm, p_fixed, data, c_funcs, bias_model, window, orbit, acc, return_all=False):
    '''whitened residuals for nonlinear parameters theta_nl = [(P, phi_p, ecc) if orbit] + free tertiary parameters; the linear
    parameters are solved for. The inner-orbit term in s(t) is data['xy1'], held FIXED here (updated between optimizations).'''
    t, psi, pf, obs, err = data['t'], data['psi'], data['pf'], data['obs'], data['err']
    k = 3 if orbit else 0
    p = p_fixed.copy(); p[tm.free] = theta_nl[k:]
    if orbit:
        P, phi_p, ecc = theta_nl[:3]
        if not (P > 0 and 0 <= ecc < 0.999):
            n_lin = 9 + (0 if not acc else 4 if acc == 'jerk' else 2)
            R, _ = _lin_prior(n_lin, orbit, acc, data, tm.unpack(p), tm.motion)
            return np.full(len(t) + (0 if R is None else len(R)) + len(tm.prior_resid(p)), 1e6)
        X, Y = _orbit_basis(t, P, phi_p, ecc, c_funcs)
    else:
        X = Y = None
    bias = _tertiary_bias(p, tm, data, bias_model, window, data.get('xy1', (0.0, 0.0)) if orbit else (0.0, 0.0))
    M = _design(t, psi, pf, X, Y, acc)
    mu, r = _linear_solve(M, obs - bias, err, *_lin_prior(M.shape[1], orbit, acc, data, tm.unpack(p), tm.motion))
    res = np.concatenate([r, tm.prior_resid(p)])
    if return_all:
        xy1 = (mu[5] * X + mu[6] * Y, mu[7] * X + mu[8] * Y) if orbit else (0.0, 0.0)
        return res, mu, bias, p, xy1
    return res


def _dr4_unpack(d, no_shift='auto', drop_blended=False):
    '''Arrays of a DR4 dict (from epoch_astrometry_from_dr4) for the fitters: (t, psi, plx_factor, ast_obs, ast_err), no_shift and binned.
    no_shift: 'auto' = the DR4 multipeak flags; False or None = no flags; an array = the caller's own flags (override).
    drop_blended: remove transits flagged 'blended'.'''
    keep = np.ones(len(d['t_ast_yr']), bool)
    if drop_blended:
        keep &= ~np.asarray(d.get('blended', np.zeros(len(keep), bool)), bool)
    if isinstance(no_shift, str) and no_shift == 'auto':
        ns = np.asarray(d.get('multipeak', np.zeros(len(keep), bool)), bool)[keep]
    elif no_shift is None or no_shift is False:
        ns = None
    else:
        ns = np.asarray(no_shift, bool)[keep]
    arrays = tuple(np.asarray(d[k])[keep] for k in ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err'))
    return arrays, ns, bool(d.get('binned', True))


def fit_orbital_solution_with_tertiary(t_ast_yr, psi=None, plx_factor=None, ast_obs=None, ast_err=None, c_funcs=None, tertiary_prior=None, motion='none', bary_acc=False,
                                       bias_model='lsf_diffraction', window=18, fit_bias_scale=False, prior_epoch_yr=None, orbit=True,
                                       L=np.array([10, 0, 0]), U=np.array([1e4, 2 * np.pi, 0.99]), optimizer='periodogram_multistart',
                                       n_iter=4, binned=None, init=None, deblend_above=None, no_shift='auto', acc_prior=None, coupling=None, refine_start=True,
                                       drop_blended=False, verbose=False, _approx=False):
    '''
    Fit gaiamock-style epoch astrometry with a photocenter orbit (orbit=True; 12 parameters as in gaiamock) or a single-star model
    (orbit=False; 5 parameters), plus a marginally resolved tertiary whose light biases the along-scan centroid.
    DR4 input: pass the dict from epoch_astrometry_from_dr4 as the first argument, e.g. fit_orbital_solution_with_tertiary(dr4, c_funcs, prior);
    then binned follows the dict and no_shift='auto' uses its multipeak flags (override with an array, or no_shift=False for no flags);
    drop_blended=True removes 'blended' transits (default: keep them; they are the windows that contain the neighbour).

    tertiary_prior: dict of (value, sigma) pairs. sigma = None fixes a parameter; sigma = np.inf leaves it free (flat prior):
        'dra', 'ddec'    tertiary offset from the inner photocenter (mas), at prior_epoch_yr (years from the Gaia reference epoch;
                         None = the reference epoch), e.g. from a Gaia 2D reconstruction or high-resolution imaging
        'flux_ratio'     F_tertiary / F_inner in G (sigma in the same units); e.g. from a measured Delta G or a main-sequence assumption
        optional motion priors 'pmra_rel', 'pmdec_rel' (mas/yr), 'accra_rel', 'accdec_rel' (mas/yr^2); default free
        optional 'dplx' = parallax of the tertiary minus that of the binary (mas). Leave it out for a bound star (= 0). Give e.g. (0, np.inf)
                         to fit it: a background star has dplx ~ -parallax, so the fit tells a bound star from a background one.
    window: 12 or 18 (1D windows) or '2d' (G < 13; default_window(G) gives the rule; the default 18 is kept from earlier versions).
    deblend_above: zero the centroid shift for |s| > deblend_above mas (two-peak windows that the IPD separates)
    no_shift: boolean array (one per observation); True = no centroid shift for that observation, e.g. DR4 transits with multipeak = True
              (pass epoch_astrometry_from_dr4(...)['multipeak']). Optional prior key 'lsf_wing' = (value, sigma) fits the LSF-wing weight of
              bias_model='lsf_mix'.
    motion: 'none' | 'linear' | 'quadratic' | 'cubic'   relative motion of the tertiary (see expected_relative_motion for when it matters)
    bary_acc: False | True | 'jerk'. True adds an acceleration of the inner photocenter (the tertiary's pull on the inner binary; as gaiamock's
              7-parameter model); 'jerk' adds acceleration and jerk (as the 9-parameter model). Needed when the outer period is short.
    fit_bias_scale: fit a free multiplicative amplitude of centroid_bias (guards against an error in the assumed LSF)
    acc_prior: (sigma_acc [mas/yr^2], sigma_jerk [mas/yr^3]) zero-mean Gaussian priors on the acceleration (and jerk) of the inner photocenter
               (bary_acc models), e.g. the bound from physical_acceleration_prior. The prior terms are added to chi2_prior.
    coupling: (k, sigma_k) with k = M_total / m3 (inner binary + tertiary over tertiary mass), for a BOUND tertiary. Ties the inner photocenter's
              acceleration (and jerk) to the tertiary's relative acceleration (and jerk): a_inner = -a_rel / k (Newton: both are the same
              separation vector, scaled by m3 and M_total). Applies when bary_acc and motion = 'quadratic' or 'cubic'; the tied terms are not
              counted in n_par. sigma_k sets how tight the tie is.
    init: optional starting point, e.g. the 'init' entry of a previous (simpler) fit: dict(orbit=(P, phi_p, ecc), tertiary={name: value})
    refine_start: without init, fit twice and keep the better (chi2 + chi2_prior): once from the prior, once after refining the tertiary's
                  position, flux and proper motion with a 5-parameter (no orbit) model. Near the binary a few mas of prior error can lock the
                  period search onto a wrong period; for a large orbit the refinement itself can go wrong, hence both (default True;
                  False = prior start only, 'only' = refined start only).

    Algorithm: alternate (a) gaiamock's global (P, phi_p, ecc) search on the data with the current tertiary pull removed and (b) a fit of
    the tertiary parameters at fixed (P, phi_p, ecc); then (c) a joint least-squares polish of all nonlinear parameters. The linear
    parameters are solved at every step. The inner-orbit term in s(t) is updated between steps. Uncertainties from the Jacobian of all
    parameters (linear + nonlinear), as in gaiamock.get_uncertainties_at_best_fit_binary_solution (without its binned-to-unbinned rescaling).

    Returns a dict:
        'theta'          gaiamock order (ra_off, dec_off, parallax, pmra, pmdec, period, ecc, phi_p, A, B, F, G); orbit=False: first 5.
                         Usable with gaiamock.plot_residuals on 'ast_obs_corrected'.
        'errors'         1-sigma uncertainties of theta;  'a0_mas', 'sigma_a0_mas', 'inc_deg' (orbit=True)
        'tertiary'       fitted tertiary parameters and errors;  'bary_acc' (if fitted)
        'chi2', 'nu', 'F2', 'ast_obs_corrected' (= ast_obs - fitted tertiary pull), 'bias'
    '''
    if isinstance(t_ast_yr, dict):                       # DR4 dict: positional (dict, c_funcs, prior) shift by four places
        if c_funcs is None:
            c_funcs, tertiary_prior = psi, plx_factor
        (t_ast_yr, psi, plx_factor, ast_obs, ast_err), no_shift, b = _dr4_unpack(t_ast_yr, no_shift, drop_blended)
        binned = b if binned is None else binned
    elif isinstance(no_shift, str) or no_shift is False:
        no_shift = None
    binned = True if binned is None else binned
    if isinstance(tertiary_prior, (list, tuple)) and SCENE_FIT['two_stage'] and not _approx and init is None and refine_start is True:
        # two-stage fit (several neighbours): multi-start search with the approximate pull, then one exact fit from its best solution
        kw2 = dict(t_ast_yr=t_ast_yr, psi=psi, plx_factor=plx_factor, ast_obs=ast_obs, ast_err=ast_err, c_funcs=c_funcs, tertiary_prior=tertiary_prior,
                   motion=motion, bary_acc=bary_acc, bias_model=bias_model, window=window, fit_bias_scale=fit_bias_scale, prior_epoch_yr=prior_epoch_yr,
                   orbit=orbit, L=L, U=U, optimizer=optimizer, n_iter=n_iter, binned=binned, deblend_above=deblend_above, no_shift=no_shift,
                   acc_prior=acc_prior, coupling=coupling, drop_blended=drop_blended, verbose=verbose)
        rough = fit_orbital_solution_with_tertiary(refine_start=True, _approx=True, **kw2)
        fit = fit_orbital_solution_with_tertiary(refine_start=False, init=rough['init'], **kw2)
        from scipy.stats import chi2 as _chi2
        if _chi2.sf(fit['chi2'], max(fit['nu'], 1)) < SCENE_FIT['fallback_p']:
            # poor fit: the approximate search may have led to a wrong minimum (seen in 2 of 40 held-out simulations; p < 0.01 caught one of them,
            # p < 0.05 both) -> also run the full exact multi-start fit and keep the better one. A wrong minimum that fits well is not caught.
            two = SCENE_FIT['two_stage']
            SCENE_FIT['two_stage'] = False
            try:
                full = fit_orbital_solution_with_tertiary(refine_start=True, **kw2)
            finally:
                SCENE_FIT['two_stage'] = two
            fit = min((fit, full), key=lambda f: f['chi2'] + f['chi2_prior'])
            fit['two_stage_fallback'] = True
        return fit
    if refine_start is True and orbit and init is None:   # start both from the prior and from the refined tertiary; keep the better fit
        args = dict(t_ast_yr=t_ast_yr, psi=psi, plx_factor=plx_factor, ast_obs=ast_obs, ast_err=ast_err, c_funcs=c_funcs, tertiary_prior=tertiary_prior,
                    motion=motion, bary_acc=bary_acc, bias_model=bias_model, window=window, fit_bias_scale=fit_bias_scale, prior_epoch_yr=prior_epoch_yr,
                    orbit=orbit, L=L, U=U, optimizer=optimizer, n_iter=n_iter, binned=binned, init=init, deblend_above=deblend_above, no_shift=no_shift,
                    acc_prior=acc_prior, coupling=coupling, verbose=verbose, _approx=_approx)
        fits = [fit_orbital_solution_with_tertiary(refine_start=False, **args), fit_orbital_solution_with_tertiary(refine_start='only', **args)]
        scene_motion = isinstance(tertiary_prior, (list, tuple)) and any(m != 'none' for m in ([motion] if isinstance(motion, str) else motion))
        if scene_motion:   # several neighbours with motion: a third start from the solution without motion (blended scenes can trap both other starts)
            f0 = fit_orbital_solution_with_tertiary(refine_start=True, **dict(args, motion='none'))
            fits.append(fit_orbital_solution_with_tertiary(refine_start=False, **dict(args, init=f0['init'])))
        return min(fits, key=lambda f: f['chi2'] + f['chi2_prior'])
    data = dict(t=np.asarray(t_ast_yr, float), psi=np.asarray(psi, float), pf=np.asarray(plx_factor, float), obs=np.asarray(ast_obs, float), err=np.asarray(ast_err, float),
                deblend_above=deblend_above, no_shift=None if no_shift is None else np.asarray(no_shift, bool), acc_prior=acc_prior, coupling=coupling,
                approx=_approx)
    if isinstance(tertiary_prior, (list, tuple)):        # several neighbours: window-level model (gaiamock_window)
        if coupling is not None or fit_bias_scale:
            raise ValueError('coupling and fit_bias_scale are not supported with several neighbours')
        tm = _SceneModel(tertiary_prior, motion, prior_epoch_yr)
        data.update(err0=data['err'].copy(), bias_model=bias_model, window=window,
                    nb_parallax=[(kk, float(pr['parallax'][0]), float(pr['parallax'][1])) for kk, pr in enumerate(tertiary_prior) if 'parallax' in pr])
    else:
        tm = _TertiaryModel(tertiary_prior, motion, fit_bias_scale, prior_epoch_yr)
    p = tm.p0.copy(); fr = tm.free; nl = np.array([]); data['xy1'] = (0.0, 0.0)
    _update_phase_noise(p, tm, data, data['xy1'])
    k = 3 if orbit else 0
    if init is not None:
        for i, nme in enumerate(tm.names):
            if fr[i] and nme in init.get('tertiary', {}):
                p[i] = init['tertiary'][nme]
        if orbit and init.get('orbit') is not None:
            nl = np.array(init['orbit'], float)
    if orbit and init is None and refine_start == 'only' and fr.any():
        # refine the tertiary's position, flux and proper motion with a 5-parameter (no orbit) model before the period search: near the binary
        # an error of a few mas in the prior position changes the pull by more than a small orbit, and the period search then locks onto a
        # wrong period (found in simulations: prior 6 mas off, f = 0.27 at 146 mas, a0 = 0.68 mas)
        sub = fr & np.isin(getattr(tm, 'base_names', tm.names), ['dra', 'ddec', 'log10_flux_ratio', 'pmra_rel', 'pmdec_rel'])
        if sub.any():
            def fun0(q):
                pp = p.copy(); pp[sub] = q
                return _model_resid(pp[fr], tm, pp, data, c_funcs, bias_model, window, False, bary_acc)
            p[sub] = least_squares(fun0, p[sub], method='trf', x_scale='jac', diff_step=1e-3).x
    chi2_of = lambda nlq: float(np.sum(_model_resid(np.concatenate([nlq, p[fr]]), tm, p, data, c_funcs, bias_model, window, orbit, bary_acc) ** 2))
    acc_term = np.zeros(len(data['t']))
    if orbit and bary_acc:   # starting acceleration (and jerk) of the inner photocenter from a fit without an orbit
        b0 = _tertiary_bias(p, tm, data, bias_model, window)
        M0 = _design(data['t'], data['psi'], data['pf'], None, None, bary_acc)
        mu0, _ = _linear_solve(M0, data['obs'] - b0, data['err'], _acc_prior_rows(M0.shape[1], False, bary_acc, acc_prior))
        acc_term = _design(data['t'], data['psi'], data['pf'], None, None, bary_acc)[:, 5:] @ mu0[5:]
    for it in range(n_iter if orbit else 1):
        if orbit:   # (a) global orbit search (gaiamock's C optimizer has no acceleration terms) on the data with the current tertiary pull
                    #     and the current acceleration/jerk of the inner photocenter removed
            bias = _tertiary_bias(p, tm, data, bias_model, window, data['xy1'])
            cand = np.array(gm.fit_orbital_solution_nonlinear(data['t'], data['psi'], data['pf'], data['obs'] - bias - acc_term, data['err'], c_funcs, L=L, U=U, optimizer=optimizer), float)
            if len(nl) == 0 or chi2_of(cand) < chi2_of(nl):    # keep the better of the new global solution and the current one
                nl = cand
            _, mu_it, _, _, data['xy1'] = _model_resid(np.concatenate([nl, p[fr]]), tm, p, data, c_funcs, bias_model, window, orbit, bary_acc, return_all=True)
            _update_phase_noise(p, tm, data, data['xy1'])
            if bary_acc:
                acc_term = _design(data['t'], data['psi'], data['pf'], None, None, bary_acc)[:, 5:] @ mu_it[9:]
        if fr.any():  # (b) tertiary parameters at fixed orbit
            fun = lambda q: _model_resid(np.concatenate([nl, q]), tm, p, data, c_funcs, bias_model, window, orbit, bary_acc)
            p[fr] = least_squares(fun, p[fr], method='trf', x_scale='jac', diff_step=1e-3).x
        if verbose:
            print('iteration', it, 'orbit', np.round(nl, 4), 'tertiary', dict(zip(np.array(tm.names)[fr], np.round(p[fr], 3))))
    # (c) joint polish of all nonlinear parameters (inner-orbit term refreshed between the two passes)
    x0 = np.concatenate([nl, p[fr]])
    lo = np.concatenate([[L[0], -np.inf, 0.0] if orbit else [], np.full(fr.sum(), -np.inf)]); hi = np.concatenate([[U[0], np.inf, 0.99] if orbit else [], np.full(fr.sum(), np.inf)])
    scene = isinstance(tm, _SceneModel)
    polish_step = np.concatenate([np.full(k, 1e-5), np.full(fr.sum(), SCENE_FIT['diff_step'] if scene else 1e-5)])
    for _ in range(2):
        fun = lambda q: _model_resid(q, tm, p, data, c_funcs, bias_model, window, orbit, bary_acc)
        x0 = least_squares(fun, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), method='trf', x_scale='jac', diff_step=polish_step).x
        if orbit:
            data['xy1'] = _model_resid(x0, tm, p, data, c_funcs, bias_model, window, orbit, bary_acc, return_all=True)[4]
        pq = p.copy(); pq[fr] = x0[k:]
        _update_phase_noise(pq, tm, data, data['xy1'])
    res, mu, bias, p, _ = _model_resid(x0, tm, p, data, c_funcs, bias_model, window, orbit, bary_acc, return_all=True)
    n = len(data['t']); chi2 = float(np.sum(res[:n] ** 2)); npar = len(mu) + len(x0) - _n_coupled(motion, bary_acc, coupling); nu = n - npar

    def full_resid(q):    # whitened residuals as a function of ALL parameters, with the inner-orbit term computed self-consistently
        nlq, linq, terq = q[:k], q[k:k + len(mu)], q[k + len(mu):]
        pp = p.copy(); pp[fr] = terq
        X, Y = _orbit_basis(data['t'], *nlq, c_funcs) if orbit else (None, None)
        xy1 = (linq[5] * X + linq[6] * Y, linq[7] * X + linq[8] * Y) if orbit else (0.0, 0.0)
        b = _tertiary_bias(pp, tm, data, bias_model, window, xy1)
        Mq = _design(data['t'], data['psi'], data['pf'], X, Y, bary_acc); R, tg = _lin_prior(Mq.shape[1], orbit, bary_acc, data, tm.unpack(pp), tm.motion)
        return np.concatenate([(data['obs'] - b - Mq @ linq) / data['err'], [] if R is None else tg - R @ linq, tm.prior_resid(pp)])
    q0 = np.concatenate([x0[:k], mu, p[fr]])
    J = np.zeros((len(full_resid(q0)), len(q0)))
    for i in range(len(q0)):
        h = 1e-7 * q0[0] if (orbit and i == 0) else 1e-6 * max(1.0, abs(q0[i]))
        if scene and i >= k + len(mu):                     # tertiary parameters with the window model: steps well above its convergence noise
            h = SCENE_FIT['diff_step'] * max(1.0, abs(q0[i]))
        e = np.zeros(len(q0)); e[i] = h
        J[:, i] = (full_resid(q0 + e) - full_resid(q0 - e)) / (2 * h)
    cov = np.linalg.pinv(J.T @ J)
    # as gaiamock.get_uncertainties_at_best_fit_binary_solution: scale the errors by the goodness of fit (binned -> unbinned chi2)
    if binned:
        chi2_red_unbinned = gm.predict_reduced_chi2_unbinned_data(chi2_red_binned=chi2 / max(nu, 1), n_param=npar, N_points=n, Nbin=8)
        nu_unb = 8 * n - npar
        cc = np.sqrt(chi2_red_unbinned / ((1 - 2 / (9 * nu_unb)) ** 3))
        F2 = gm.predict_F2_unbinned_data(chi2_red_binned=chi2 / max(nu, 1), n_param=npar, N_points=n, Nbin=8)
    else:
        cc = np.sqrt((chi2 / nu) / ((1 - 2 / (9 * nu)) ** 3))
        F2 = np.sqrt(9 * nu / 2) * ((chi2 / nu) ** (1 / 3) + 2 / (9 * nu) - 1)
    cov = cov * cc ** 2
    sig = np.sqrt(np.clip(np.diag(cov), 0, None))
    lin_sig = sig[k:k + len(mu)]; ter_sig = sig[k + len(mu):]
    ra_off, pmra, dec_off, pmdec, plx = mu[:5]
    out = dict(chi2=chi2, chi2_prior=float(np.sum(res[n:] ** 2)), nu=nu, F2=float(F2), n_par=npar, bias=bias, ast_obs_corrected=data['obs'] - bias, covariance=cov,
               residuals_mas=res[:n] * data['err'])            # data - model (incl. the tertiary shift), mas
    if orbit:
        B, G, A, F = mu[5:9]
        out['theta'] = np.array([ra_off, dec_off, plx, pmra, pmdec, x0[0], x0[2], x0[1], A, B, F, G])
        out['errors'] = np.array([lin_sig[0], lin_sig[2], lin_sig[4], lin_sig[1], lin_sig[3], sig[0], sig[2], sig[1], lin_sig[7], lin_sig[5], lin_sig[8], lin_sig[6]])
        a0, Om, wq, incq = gm.get_Campbell_elements(A, B, F, G)
        # sigma_a0 following Halbwachs et al. (2023), as in gaiamock; covariance of (A, B, F, G) from the full (scaled) covariance
        iA, iB, iF, iG = k + 7, k + 5, k + 8, k + 6
        u = 0.5 * (A ** 2 + B ** 2 + F ** 2 + G ** 2); v = A * G - B * F; rt = np.sqrt(max(u ** 2 - v ** 2, 1e-300))
        grad = np.zeros(len(q0)); grad[iA] = A + (A * u - G * v) / rt; grad[iB] = B + (B * u + F * v) / rt; grad[iF] = F + (F * u + B * v) / rt; grad[iG] = G + (G * u - A * v) / rt
        var = grad @ cov @ grad
        sigma_a0 = float(np.sqrt(var) / (2 * a0)) if var > 0 else float(1000 * a0)
        out.update(a0_mas=float(a0), sigma_a0_mas=sigma_a0, inc_deg=float(np.degrees(incq)), error_scale=float(cc))
    else:
        out['theta'] = np.array([ra_off, dec_off, plx, pmra, pmdec]); out['errors'] = np.array([lin_sig[0], lin_sig[2], lin_sig[4], lin_sig[1], lin_sig[3]])
    if bary_acc:
        nb = 4 if bary_acc == 'jerk' else 2
        out['bary_acc'] = (mu[9 if orbit else 5:][:nb], lin_sig[9 if orbit else 5:][:nb])   # (acc_ra, acc_dec[, jerk_ra, jerk_dec])
    ter_err = dict(zip(np.array(tm.names)[fr], ter_sig))
    if isinstance(tm, _SceneModel):
        nbs = []
        for kk, d in enumerate(tm.unpack(p)['neighbours']):
            e = {n[:-len(f'_{kk}')]: v for n, v in ter_err.items() if n.endswith(f'_{kk}')}
            d['flux_ratio'] = 10 ** d['log10_flux_ratio']; d['flux_ratio_err'] = d['flux_ratio'] * np.log(10) * e.get('log10_flux_ratio', 0.0)
            nbs.append(dict(values=d, errors=e))
        out['neighbours'] = nbs
        out['transit_err_mas'] = data['err'].copy()       # errors incl. the phase spread of the window model
        out['tertiary'] = dict(values=nbs[0]['values'], errors=nbs[0]['errors'], free=list(np.array(tm.names)[fr]), motion=tm.motion)
    else:
        ter = tm.unpack(p)
        ter['flux_ratio'] = 10 ** ter['log10_flux_ratio']; ter['flux_ratio_err'] = ter['flux_ratio'] * np.log(10) * ter_err.get('log10_flux_ratio', 0.0)
        out['tertiary'] = dict(values=ter, errors=ter_err, free=list(np.array(tm.names)[fr]), motion=motion)
    out['init'] = dict(orbit=tuple(x0[:3]) if orbit else None, tertiary={n: v for n, v in zip(tm.names, p)})
    if orbit:
        out['nonlinear'] = np.array(x0[:3])       # (P, phi_p, ecc): the theta_array that gaiamock.plot_residuals expects
    return out


def sample_tertiary_posterior(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, fit, motion='none', bary_acc=False,
                              bias_model='lsf_diffraction', window=18, fit_bias_scale=False, prior_epoch_yr=None, deblend_above=None, no_shift=None,
                              acc_prior=None, coupling=None, n_walkers=32, n_steps=3000, burn=1000, thin=10, error_scale=None, seed=0):
    '''
    emcee posterior of ALL nonlinear parameters, i.e. (P, phi_p, ecc) AND the free tertiary terms (gaiamock's MCMC holds the tertiary fixed),
    for a model fitted with fit_orbital_solution_with_tertiary: pass the same model arguments and its result as fit (it gives the start).
    The linear parameters (offsets, parallax, proper motions, A, B, F, G, accelerations) are marginalized analytically (flat priors, plus
    the Gaussian acc_prior / coupling rows): ln p = -chi2_min / 2 - ln det(A^T A) / 2 + prior terms. For each kept sample one draw of the
    linear parameters from their conditional Gaussian gives a0, so a0 includes all uncertainties. The inner-orbit term in s(t) is
    recomputed from the conditional mean at every step.
    error_scale: multiply ast_err by this factor (default: fit['error_scale'], the goodness-of-fit inflation that the fit's errors use,
                 so the posterior widths compare with the least-squares errors).
    Returns dict(names, samples (n x ndim), a0, period, ecc (n), acceptance, a0_q (16, 50, 84 percentiles), period_q, tau_max (longest emcee
    autocorrelation time, steps), n_per_tau = kept steps / tau_max; aim for >~ 50).
    '''
    import emcee
    cc = fit.get('error_scale', 1.0) if error_scale is None else error_scale
    data = dict(t=np.asarray(t_ast_yr, float), psi=np.asarray(psi, float), pf=np.asarray(plx_factor, float), obs=np.asarray(ast_obs, float),
                err=cc * np.asarray(ast_err, float), deblend_above=deblend_above, no_shift=None if no_shift is None else np.asarray(no_shift, bool),
                acc_prior=acc_prior, coupling=coupling, xy1=(0.0, 0.0))
    tm = _TertiaryModel(tertiary_prior, motion, fit_bias_scale, prior_epoch_yr)
    p = np.array([fit['init']['tertiary'][n] for n in tm.names], float); fr = tm.free
    theta0 = np.concatenate([np.asarray(fit['init']['orbit'], float), p[fr]])

    def solve(theta):
        P, phi_p, ecc = theta[:3]
        pp = p.copy(); pp[fr] = theta[3:]
        X, Y = _orbit_basis(data['t'], P, phi_p, ecc, c_funcs)
        M = _design(data['t'], data['psi'], data['pf'], X, Y, bary_acc); R, tg = _lin_prior(M.shape[1], True, bary_acc, data, tm.unpack(pp), motion)
        xy1 = (0.0, 0.0)
        for _ in range(2):                                  # pass 1 without, pass 2 with the inner-orbit term in s(t)
            b = _tertiary_bias(pp, tm, data, bias_model, window, xy1)
            A = M / data['err'][:, None]; y = (data['obs'] - b) / data['err']
            if R is not None:
                A = np.vstack([A, R]); y = np.concatenate([y, tg])
            AtA = A.T @ A; mu = np.linalg.solve(AtA, A.T @ y)
            xy1 = (mu[5] * X + mu[6] * Y, mu[7] * X + mu[8] * Y)
        r = y - A @ mu
        lnnorm = 0.0 if R is None else float(np.sum(np.log(np.abs(R).max(axis=1))))     # normalization of priors whose sigma depends on theta
        return mu, AtA, float(r @ r + np.sum(tm.prior_resid(pp) ** 2)), lnnorm

    def lnprob(theta):
        if not (theta[0] > 0 and 0 <= theta[2] < 0.99):
            return -np.inf
        try:
            mu, AtA, chi2, lnnorm = solve(theta)
        except np.linalg.LinAlgError:
            return -np.inf
        return -0.5 * chi2 - 0.5 * np.linalg.slogdet(AtA)[1] + lnnorm

    n_lin = len(fit['covariance']) - 3 - int(fr.sum())
    idx = list(range(3)) + list(range(3 + n_lin, 3 + n_lin + int(fr.sum())))
    C = fit['covariance'][np.ix_(idx, idx)]
    rng = np.random.default_rng(seed)
    try:
        Lc = np.linalg.cholesky(C + 1e-12 * np.diag(np.diag(C)))
    except np.linalg.LinAlgError:
        Lc = np.diag(np.sqrt(np.clip(np.diag(C), 1e-12, None)))
    start = theta0 + 0.1 * (Lc @ rng.normal(size=(len(theta0), n_walkers))).T
    start[:, 2] = np.clip(start[:, 2], 0.0, 0.98)
    sampler = emcee.EnsembleSampler(n_walkers, len(theta0), lnprob, vectorize=False)
    np.random.seed(seed)
    sampler.run_mcmc(start, n_steps, progress=False)
    chain = sampler.get_chain(discard=burn, thin=thin, flat=True)
    a0 = np.empty(len(chain))
    for i, th in enumerate(chain):
        mu, AtA, _, _ = solve(th)
        draw = rng.multivariate_normal(mu, np.linalg.inv(AtA))
        B, G, A_, F = draw[5:9]
        a0[i] = gm.get_Campbell_elements(A_, B, F, G)[0]
    q = lambda v: np.percentile(v, [16, 50, 84])
    tau = sampler.get_autocorr_time(discard=burn, quiet=True)          # chain length should be >~ 50 tau
    return dict(names=['period', 'phi_p', 'ecc'] + list(np.array(tm.names)[fr]), samples=chain, a0=a0, period=chain[:, 0], ecc=chain[:, 2],
                acceptance=float(np.mean(sampler.acceptance_fraction)), a0_q=q(a0), period_q=q(chain[:, 0]), tau_max=float(np.max(tau)),
                n_per_tau=float((n_steps - burn) / np.max(tau)))


def fit_tertiary_cascade(t_ast_yr, psi=None, plx_factor=None, ast_obs=None, ast_err=None, c_funcs=None, tertiary_prior=None,
                         models=(('none', False), ('linear', False), ('linear', True), ('quadratic', True), ('quadratic', 'jerk'), ('cubic', 'jerk')),
                         include_no_tertiary=True, background=False, background_margin=10.0, selection='bic', dchi2_threshold=20.0, dbic_max=10.0,
                         drop_blended=False, verbose=False, **kw):
    '''
    Fit models of increasing complexity: first the orbit without a tertiary (include_no_tertiary), then (tertiary motion, bary_acc) pairs;
    each tertiary model is also started from the previous model's solution, and the better fit is kept. Also fits the 5-parameter + tertiary
    model (no orbit) for comparison. Selection:
        selection = 'bic' (default): the orbital model with the lowest chi2 + chi2_prior + n_par * ln(N_obs). chi2_prior includes the
                    priors on the tertiary; a no-tertiary model is charged (f0 / sigma_f)^2 if a flux prior (f0, sigma_f) was given, so a tertiary that is
                    known to be there (e.g. from imaging) is kept even when it is fully blended and the data alone cannot see it.
                    selected_fit['data_prefer_no_tertiary'] flags that case.
        selection = 'dchi2': move to a more complex model only if chi2 drops by more than dchi2_threshold (same spirit as gaiamock's cascade).
    background=True adds 'background ...' models with a free parallax difference (an unbound field star). They are selected only if their BIC is lower
    than the best bound model's by more than background_margin (in tests, dplx * plx_factor can partly mimic the curvature of a bound orbit).
    With coupling=(k, sigma_k) in kw (bound tertiary), models whose inner-binary acceleration/jerk has no matching tertiary curvature/jerk
    ('linear/True', 'quadratic/jerk') are skipped; 'quadratic/True' and 'cubic/jerk' are then coupled and cost no extra parameters.
    DR4 input: fit_tertiary_cascade(dr4_dict, c_funcs, prior, ...) with the dict from epoch_astrometry_from_dr4; its multipeak flags are used as
    no_shift and its binning as binned, unless no_shift (array, or False for none) / binned are given; drop_blended as in the single fit.
    Model-choice systematic (added to selected_fit): 'a0_model_average' and 'sigma_a0_model_average' (BIC weights exp(-dBIC/2) over all orbital
    models; the error includes the spread between models), 'a0_range_within_dbic' and 'models_within_dbic' (models with dBIC < dbic_max).
    Returns (selected_fit, selected_key, dict of all fits). For a far tertiary the simplest model is usually kept; for a close, bound one the
    motion and acceleration terms are needed (see expected_relative_motion).
    '''
    if isinstance(t_ast_yr, dict):
        if c_funcs is None:
            c_funcs, tertiary_prior = psi, plx_factor
        (t_ast_yr, psi, plx_factor, ast_obs, ast_err), ns, b = _dr4_unpack(t_ast_yr, kw.get('no_shift', 'auto'), drop_blended)
        kw['no_shift'] = ns; kw.setdefault('binned', b)
    if kw.get('coupling') is not None:     # bound tertiary: an inner-binary acceleration (jerk) needs the matching tertiary curvature (jerk)
        models = tuple((m, a) for m, a in models if not a or _n_coupled(m, a, kw['coupling']) == (4 if a == 'jerk' else 2))
    fits = {'5par': fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, orbit=False, **kw)}
    best = None; prev = None
    if include_no_tertiary:   # orbit (+ acceleration) without any tertiary light: the tertiary must lower chi2 by more than dchi2_threshold
        notp = dict(dra=(0.0, None), ddec=(0.0, None), flux_ratio=(1e-9, None), log10_bias_scale=(0.0, 0.0))   # scale fixed: it has no effect without light
        fr0 = tertiary_prior.get('flux_ratio')        # a no-tertiary model contradicts a flux prior: charge it (f0 / sigma_f)^2
        pen = (fr0[0] / fr0[1]) ** 2 if (isinstance(fr0, (tuple, list)) and fr0[1] is not None and np.isfinite(fr0[1]) and fr0[1] > 0) else 0.0
        for acc in (False, True, 'jerk'):
            key = 'no tertiary/%s' % acc
            fits[key] = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, notp, bary_acc=acc, **kw)
            fits[key]['chi2_prior'] = pen
            if best is None or fits[best]['chi2'] - fits[key]['chi2'] > dchi2_threshold:
                best = key
    for motion, acc in models:
        key = '%s/%s' % (motion, acc)
        f = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, motion=motion, bary_acc=acc, **kw)
        if prev is not None:      # nested models: also start from the previous model's solution and keep the better fit
            g = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, motion=motion, bary_acc=acc, init=fits[prev]['init'], **kw)
            f = g if g['chi2'] < f['chi2'] else f
        fits[key] = f; prev = key
        if best is None or fits[best]['chi2'] - fits[key]['chi2'] > dchi2_threshold:
            best = key
        if verbose:
            print('%-18s chi2 %8.1f  F2 %6.1f' % (key, fits[key]['chi2'], fits[key]['F2']))
    if background and 'dplx' not in tertiary_prior:   # an unbound field star: parallax difference free (relative parallactic motion), no reflex
        for motion, acc in (('linear', False), ('linear', True), ('quadratic', True)):
            key = 'background %s/%s' % (motion, acc)
            kw_bg = {q: v for q, v in kw.items() if q not in ('coupling', 'acc_prior')}    # an unbound star does not accelerate the binary
            fits[key] = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, dict(tertiary_prior, dplx=(0.0, np.inf)),
                                                           motion=motion, bary_acc=acc, init=fits[prev]['init'] if prev else None, **kw_bg)
    n = len(np.asarray(t_ast_yr)); orb = [k for k in fits if k != '5par']
    bic = {k: fits[k]['chi2'] + fits[k]['chi2_prior'] + fits[k]['n_par'] * np.log(n) for k in orb}
    if selection == 'bic':
        best = min(orb, key=bic.get)
        bound = [k for k in orb if not k.startswith('background')]
        if best.startswith('background') and bic[best] > min(bic[k] for k in bound) - background_margin:
            best = min(bound, key=bic.get)       # a background star must win clearly: over 5.5 yr, dplx * plx_factor can mimic some orbital curvature
    for k in orb:
        fits[k]['bic'] = bic[k]
    # model-choice systematic: BIC-weighted average of a0 over the orbital models (weights exp(-dBIC / 2)), its total error
    # (within-model variance + spread between models), and the a0 range of the models within dbic_max of the best one
    ok = [k for k in orb if np.isfinite(fits[k].get('a0_mas', np.nan)) and np.isfinite(bic[k])]
    db = np.array([bic[k] - bic[best] for k in ok]); wts = np.exp(-0.5 * (db - db.min())); wts /= wts.sum()
    a0s = np.array([fits[k]['a0_mas'] for k in ok]); sgs = np.array([fits[k]['sigma_a0_mas'] for k in ok])
    a0_avg = float(np.sum(wts * a0s)); within = [i for i in range(len(ok)) if db[i] < dbic_max]
    fits[best]['a0_model_average'] = a0_avg
    fits[best]['sigma_a0_model_average'] = float(np.sqrt(np.sum(wts * (sgs ** 2 + (a0s - a0_avg) ** 2))))
    fits[best]['a0_range_within_dbic'] = (float(a0s[within].min()), float(a0s[within].max()))
    fits[best]['models_within_dbic'] = {ok[i]: dict(dbic=float(db[i]), weight=float(wts[i]), a0=float(a0s[i]), sigma_a0=float(sgs[i])) for i in within}
    # diagnostic: would the DATA alone (no prior) prefer an orbit without the tertiary?  (expected when the tertiary is fully blended)
    data_bic = {k: fits[k]['chi2'] + fits[k]['n_par'] * np.log(n) for k in orb}
    fits[best]['data_prefer_no_tertiary'] = min(data_bic, key=data_bic.get).startswith('no tertiary') and not best.startswith('no tertiary')
    return fits[best], best, fits


def _flux_prior_penalty(prior):
    """(f0 / sigma_f)^2 for a neighbour with a flux prior (f0, sigma_f): the cost of a model that leaves a known neighbour out"""
    fr = prior.get('flux_ratio')
    if isinstance(fr, (tuple, list)) and fr[1] is not None and np.isfinite(fr[1]) and fr[1] > 0:
        return (fr[0] / fr[1]) ** 2
    return 0.0


def _bound_parallax_penalty(prior):
    """((0 - m) / s)^2 for a neighbour with a finite 'dplx' prior (m, s) given directly: the prior cost of the bound model (dplx = 0).
    A Gaia 'parallax' prior needs no such term: it is a prior row inside every fit (see _lin_prior)."""
    d = prior.get('dplx')
    if isinstance(d, (tuple, list)) and d[1] is not None and np.isfinite(d[1]) and d[1] > 0:
        return (d[0] / d[1]) ** 2
    return 0.0


def _without_dplx(prior):
    return {k: v for k, v in prior.items() if k != 'dplx'}


def fit_neighbour_cascade(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, neighbour_priors, motions=('none', 'linear'), window=18,
                          background_margin=10.0, dbic_max=10.0, dplx_starts=(0.0, -0.5, -1.0), strategy='forward', verbose=False, **kw):
    '''
    Model choice for several neighbours (window-level model; fit_orbital_solution_with_tertiary with a list of priors). Models, all with the
    inner orbit, selected by BIC = chi2 + chi2_prior + n_par ln(N):
      - 'none': no neighbour light; charged sum (f0 / sigma_f)^2 over the neighbours with a flux prior (as fit_tertiary_cascade).
      - 'k<n>/<motion>': the first n neighbours (in the order given; put the strongest expected pull first, e.g. by select_neighbours'
        max_single_pull), all with the same relative motion model; the neighbours left out pay their flux-prior penalty. Each model also
        starts from the previous nested model's solution and keeps the better fit.
      - unbound neighbours: from the best bound model (or, if that has no motion, the moving model with the same neighbours), each neighbour
        in turn gets a free parallax difference (a field star) and is kept unbound if the BIC is lower than the best model's by more than background_margin. Each unbound trial starts the parallax
        difference at dplx_starts x the fitted parallax (default 0, -1/2, -1: a single start at 0 missed most field stars in step 6) and keeps
        the best fit.
    Gaia parallax of a neighbour: give 'parallax' = (plx_nb, sigma_nb) in its prior dict. It is a Gaussian prior on plx_binary + dplx with
      the binary's parallax fitted jointly (a prior row on the linear parameters, in every model that includes the neighbour: bound models
      have dplx = 0, so the neighbour's parallax also informs the binary's). A 'dplx' = (mean, sigma) prior can be given instead (not both):
      unbound models fit dplx with it; bound models fix dplx = 0 and pay ((0 - mean) / sigma)^2. Without either, dplx is free.
    strategy='backward': start from the most general model (all neighbours, linear motion, free parallax difference for every neighbour;
      starts with all dplx at dplx_starts x the parallax of a no-neighbour fit) and then fix the neighbours one by one to bound (dplx = 0),
      keeping a neighbour bound unless that raises the BIC by more than background_margin. The orbit is then never fitted with an unmodelled
      field star (the forward search lost the period in 5/60 step-6 systems and found 29 % of the field stars).
    Returns (selected_fit, selected_key, dict of all fits); selected_fit gets 'unbound' (indices of unbound neighbours), the BIC-weighted
    'a0_model_average' / 'sigma_a0_model_average' and 'models_within_dbic' as in fit_tertiary_cascade.
    '''
    if strategy == 'backward':
        return _neighbour_cascade_backward(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, neighbour_priors, window, background_margin,
                                           dbic_max, dplx_starts, verbose, **kw)
    n_obs = len(np.asarray(t_ast_yr))
    pens = [_flux_prior_penalty(p) for p in neighbour_priors]
    fits = {}
    fits['none'] = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs,
                                                      dict(dra=(0.0, None), ddec=(0.0, None), flux_ratio=(1e-9, None)), window=window, **kw)
    fits['none']['chi2_prior'] = float(sum(pens))
    pri = [dict(p) for p in neighbour_priors]
    pri_b = [_without_dplx(p) for p in pri]                 # bound: dplx = 0
    pens_b = [_bound_parallax_penalty(p) for p in pri]
    prev = None
    for k in range(1, len(pri) + 1):
        for motion in motions:
            key = 'k%d/%s' % (k, motion)
            f = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, pri_b[:k], motion=motion, window=window, **kw)
            if prev is not None:
                init = dict(orbit=fits[prev]['init']['orbit'], tertiary=fits[prev]['init']['tertiary'])
                g = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, pri_b[:k], motion=motion, window=window,
                                                       init=init, refine_start=False, **kw)
                f = g if g['chi2'] + g['chi2_prior'] < f['chi2'] + f['chi2_prior'] else f
            f['chi2_prior'] += float(sum(pens[k:])) + float(sum(pens_b[:k]))
            fits[key] = f
            prev = key
            if verbose:
                print('%-14s chi2 %8.1f prior %6.1f' % (key, f['chi2'], f['chi2_prior']), flush=True)
    bic = lambda f: f['chi2'] + f['chi2_prior'] + f['n_par'] * np.log(n_obs)
    best = min(fits, key=lambda q: bic(fits[q]))
    unbound = []
    if best != 'none':
        k_best = int(best.split('/')[0][1:])
        motion_u = [m for m in motions if m != 'none']
        # a field star moves relative to the target: the unbound trials start from the model with motion (the best one, or the first moving
        # model with the same neighbours if the best has none); an unbound neighbour is kept if it beats the best model by background_margin
        base = best if best.split('/')[1] != 'none' else ('k%d/%s' % (k_best, motion_u[0]) if motion_u else None)
        if base is not None:
            motion_b = base.split('/')[1]
            for j in range(k_best):
                trial = [dict(p) for p in pri_b[:k_best]]
                for u in unbound + [j]:
                    trial[u]['dplx'] = pri[u].get('dplx', (0.0, np.inf))
                key = base + ' unbound ' + ','.join(str(u) for u in unbound + [j])
                ref = best if unbound else base
                plx = float(fits[ref]['theta'][2])
                f = None
                for dplx0 in dplx_starts:          # a background star has -parallax <= dplx <= 0: start at 0, -parallax / 2 and -parallax
                    init = dict(orbit=fits[ref]['init']['orbit'], tertiary=dict(fits[ref]['init']['tertiary'], **{'dplx_%d' % j: dplx0 * plx}))
                    g = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, trial, motion=motion_b, window=window,
                                                           init=init, refine_start=False, **kw)
                    f = g if f is None or g['chi2'] + g['chi2_prior'] < f['chi2'] + f['chi2_prior'] else f
                f['chi2_prior'] += float(sum(pens[k_best:])) + float(sum(pens_b[i] for i in range(k_best) if i not in unbound + [j]))
                fits[key] = f
                if verbose:
                    print('%-24s chi2 %8.1f prior %6.1f' % (key, f['chi2'], f['chi2_prior']), flush=True)
                if bic(f) < bic(fits[best]) - background_margin:
                    best = key
                    unbound.append(j)
    for q in fits:
        fits[q]['bic'] = bic(fits[q])
    ok = [q for q in fits if np.isfinite(fits[q].get('a0_mas', np.nan))]
    db = np.array([fits[q]['bic'] - fits[best]['bic'] for q in ok]); w = np.exp(-0.5 * (db - db.min())); w /= w.sum()
    a0s = np.array([fits[q]['a0_mas'] for q in ok]); sgs = np.array([fits[q]['sigma_a0_mas'] for q in ok])
    avg = float(np.sum(w * a0s))
    fits[best].update(unbound=unbound, a0_model_average=avg, sigma_a0_model_average=float(np.sqrt(np.sum(w * (sgs ** 2 + (a0s - avg) ** 2)))),
                      models_within_dbic={ok[i]: dict(dbic=float(db[i]), weight=float(w[i]), a0=float(a0s[i])) for i in range(len(ok)) if db[i] < dbic_max})
    return fits[best], best, fits


def _neighbour_cascade_backward(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, neighbour_priors, window, background_margin, dbic_max,
                                dplx_starts, verbose, **kw):
    """fit_neighbour_cascade(strategy='backward'): general model first, then neighbours fixed to bound one by one (see there)."""
    n_obs = len(np.asarray(t_ast_yr))
    bic = lambda f: f['chi2'] + f['chi2_prior'] + f['n_par'] * np.log(n_obs)
    fits = {}
    base0 = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs,
                                               dict(dra=(0.0, None), ddec=(0.0, None), flux_ratio=(1e-9, None)), window=window, **kw)
    plx = float(base0['theta'][2])
    pri = [dict(p) for p in neighbour_priors]
    pens_b = [_bound_parallax_penalty(p) for p in pri]
    general = [dict(p, dplx=p.get('dplx', (0.0, np.inf))) for p in pri]
    best_f = None
    for d0 in dplx_starts:
        if d0 == 0.0:
            f = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, general, motion='linear', window=window, **kw)
        else:                                   # same, all dplx started at d0 x parallax (from the start of the first fit)
            f0 = best_f if best_f is not None else f
            init = dict(orbit=f0['init']['orbit'], tertiary=dict(f0['init']['tertiary'], **{'dplx_%d' % j: d0 * plx for j in range(len(pri))}))
            f = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, general, motion='linear', window=window,
                                                   init=init, refine_start=False, **kw)
        best_f = f if best_f is None or f['chi2'] + f['chi2_prior'] < best_f['chi2'] + best_f['chi2_prior'] else best_f
    key = 'all unbound'
    fits[key] = best_f
    current, cur_pri, unbound = key, general, list(range(len(pri)))
    if verbose:
        print('%-26s BIC %8.1f' % (key, bic(best_f)), flush=True)
    order = np.argsort([abs(best_f['neighbours'][j]['values']['dplx']) / max(best_f['neighbours'][j]['errors'].get('dplx', np.inf), 1e-9) for j in range(len(pri))])
    for j in order:                             # least significant parallax difference first
        trial = [dict(p) for p in cur_pri]
        trial[j].pop('dplx')                    # bound: dplx = 0 (a Gaia parallax prior is charged below)
        init = dict(orbit=fits[current]['init']['orbit'], tertiary={k: v for k, v in fits[current]['init']['tertiary'].items() if k != 'dplx_%d' % j})
        f = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, trial, motion='linear', window=window,
                                               init=init, refine_start=False, **kw)
        bound_now = sorted(set(range(len(pri))) - set(unbound) | {int(j)})
        f['chi2_prior'] += float(sum(pens_b[i] for i in bound_now))
        k2 = 'bound ' + ','.join(str(u) for u in bound_now)
        fits[k2] = f
        if verbose:
            print('%-26s BIC %8.1f' % (k2, bic(f)), flush=True)
        if bic(f) < bic(fits[current]) + background_margin:     # bound unless unbound is clearly better
            current, cur_pri = k2, trial
            unbound.remove(int(j))
    for q in fits:
        fits[q]['bic'] = bic(fits[q])
    ok = [q for q in fits if np.isfinite(fits[q].get('a0_mas', np.nan))]
    db = np.array([fits[q]['bic'] - fits[current]['bic'] for q in ok]); w = np.exp(-0.5 * (db - db.min())); w /= w.sum()
    a0s = np.array([fits[q]['a0_mas'] for q in ok]); sgs = np.array([fits[q]['sigma_a0_mas'] for q in ok])
    avg = float(np.sum(w * a0s))
    fits[current].update(unbound=sorted(unbound), a0_model_average=avg, sigma_a0_model_average=float(np.sqrt(np.sum(w * (sgs ** 2 + (a0s - avg) ** 2)))),
                         models_within_dbic={ok[i]: dict(dbic=float(db[i]), weight=float(w[i]), a0=float(a0s[i])) for i in range(len(ok)) if db[i] < dbic_max})
    return fits[current], current, fits


MODEL_LABELS = {'no tertiary/False': 'no tertiary', 'no tertiary/True': 'no tertiary + acc.', 'no tertiary/jerk': 'no tertiary + acc. + jerk',
                'none/False': 'fixed tertiary', 'linear/False': 'linear', 'linear/True': 'linear + acc.', 'quadratic/True': 'quadratic + acc.',
                'quadratic/jerk': 'quadratic + acc. + jerk', 'cubic/jerk': 'cubic + acc. + jerk', '5par': 'no orbit'}


def model_label(key):
    '''readable name of a fit_tertiary_cascade key "<tertiary motion>/<bary_acc>": the tertiary's motion relative to the binary (fixed, linear,
    quadratic, cubic in time), then "+ acc." (+ "jerk") if the binary's own acceleration (and its change) caused by the tertiary is fitted'''
    bg = key.startswith('background ')
    k = key[len('background '):] if bg else key
    return ('background star: ' if bg else '') + MODEL_LABELS.get(k, k)


def corrected_data(fit, t_ast_yr, psi, plx_factor):
    '''the data with the fitted tertiary shift AND the fitted acceleration (jerk) of the inner binary removed: what gaiamock's own plots
    (plot_residuals, plot_2d_orbit_and_residuals) need, with fit['nonlinear'] = (P, phi_p, ecc)'''
    y = np.array(fit['ast_obs_corrected'], float)
    if 'bary_acc' in fit:
        acc = fit['bary_acc'][0]
        y = y - _design(np.asarray(t_ast_yr, float), np.asarray(psi, float), np.asarray(plx_factor, float), None, None, 'jerk' if len(acc) == 4 else True)[:, 5:] @ acc
    return y


def photocenter_xy(fit, t_ast_yr, c_funcs):
    '''(x1, y1) in mas: the fitted photocenter orbit of the inner binary at times t_ast_yr (x1 = B X + G Y, y1 = A X + F Y, as gaiamock)'''
    A, B, F, G = fit['theta'][8:12]
    X, Y = _orbit_basis(np.asarray(t_ast_yr, float), *fit['nonlinear'], c_funcs)
    return B * X + G * Y, A * X + F * Y


def orbit_residuals(t_ast_yr, psi, plx_factor, ast_obs, ast_err, nonlinear, c_funcs):
    '''data minus gaiamock's best 12-parameter orbit model at fixed nonlinear = (P, phi_p, ecc), in mas (e.g. for the standard
    fit of gaiamock.fit_full_astrometric_cascade: nonlinear = (res[10], res[12], res[14]))'''
    P, phi_p, ecc = nonlinear
    _, mu = gm.get_astrometric_chi2(t_ast_yr, psi, plx_factor, ast_obs, ast_err, P, phi_p, ecc, c_funcs)
    X, Y = _orbit_basis(np.asarray(t_ast_yr, float), P, phi_p, ecc, c_funcs)
    return np.asarray(ast_obs, float) - _design(np.asarray(t_ast_yr, float), np.asarray(psi, float), np.asarray(plx_factor, float), X, Y) @ mu


# ---------------------------------------------------------------------------------------------------------------- physical checks
def expected_relative_motion(rho_mas, parallax_mas, m_inner, m3, baseline_yr=5.5):
    '''
    Order-of-magnitude motion of a bound tertiary over the Gaia baseline (circular orbit, face-on, projected separation = semimajor axis).
    Returns dict: a_au, P_out_yr, v_mas_yr (orbital speed), arc_mas (= v * baseline), curvature_mas (= 0.5 * acceleration * (baseline/2)^2),
    reflex_curvature_mas (the same for the inner binary's pull: x m3 / (m_inner + m3)).
    '''
    a_au = rho_mas / parallax_mas; M = m_inner + m3
    P = np.sqrt(a_au ** 3 / M); v = 2 * np.pi * rho_mas / P; acc = (2 * np.pi / P) ** 2 * rho_mas
    curv = 0.5 * acc * (baseline_yr / 2) ** 2
    return dict(a_au=a_au, P_out_yr=P, v_mas_yr=v, arc_mas=v * baseline_yr, curvature_mas=curv, reflex_curvature_mas=curv * m3 / M)


def bound_check(rho_mas, v_rel_mas_yr, parallax_mas, m_total, acc_rel_mas_yr2=None):
    '''
    Is the fitted relative motion consistent with a bound orbit? (in the spirit of the DR4 nss_resolved_pair ORBVEL test)
    v_esc = sqrt(2 G M / r) with r >= projected separation, so v_rel < v_esc(r_proj) is necessary for a bound orbit.
    If acc_rel is given, also |acc| <= G M / r_proj^2. Returns dict with the ratios.
    '''
    r_au = rho_mas / parallax_mas
    v_esc_kms = 42.1219 * np.sqrt(m_total / r_au)
    v_esc = v_esc_kms * parallax_mas * MAS_PER_YR_PER_KMS_AT_1MAS
    out = dict(v_esc_mas_yr=v_esc, v_ratio=float(np.linalg.norm(v_rel_mas_yr)) / v_esc)
    if acc_rel_mas_yr2 is not None:
        a_max = 4 * np.pi ** 2 * m_total / r_au ** 2 * parallax_mas
        out.update(acc_max_mas_yr2=a_max, acc_ratio=float(np.linalg.norm(acc_rel_mas_yr2)) / a_max)
    out['consistent_with_bound'] = out['v_ratio'] < 1 and out.get('acc_ratio', 0) <= 1
    return out


def physical_acceleration_prior(rho_mas, parallax_mas, m3, m_total, scale=1.0, sigma_k_frac=0.3, couple=False):
    '''
    Physical limits on accelerations for a BOUND tertiary at projected separation rho_mas (the 3D separation r >= rho), as zero-mean Gaussian
    priors with sigma = scale x limit (sky-projected, per coordinate; mas, yr):
        inner photocenter (binary) acceleration  |a| <= G m3 / rho^2           -> fit_tertiary_cascade(..., acc_prior=(sigma_acc, sigma_jerk))
        tertiary relative acceleration           |a_rel| <= G m_total / rho^2  -> tertiary_prior 'accra_rel', 'accdec_rel'
        jerks                                    |j| <= 3 |a| v_esc / rho, v_esc = sqrt(2 G m_total / rho) (bound orbit)
    In Gaia units G M / r^2 = 4 pi^2 M parallax^3 / rho^2 mas/yr^2 (M in Msun, rho and parallax in mas). m3 and m_total in Msun
    (m_total = inner binary + tertiary). Returns dict(fit=dict(acc_prior=...), tertiary=dict(accra_rel=..., ...), limits=dict(...)):
    pass **out['fit'] to fit_tertiary_cascade and merge out['tertiary'] into the tertiary prior. Not valid for a background star.
    couple=True also returns fit['coupling'] = (k, sigma_k_frac * k), k = m_total / m3 (see fit_orbital_solution_with_tertiary).
    '''
    gm_r2 = lambda M: 4 * np.pi ** 2 * M * parallax_mas ** 3 / rho_mas ** 2
    v_esc = np.sqrt(2 * 4 * np.pi ** 2 * m_total / (rho_mas / parallax_mas)) * parallax_mas            # mas/yr
    a_bin, a_rel = gm_r2(m3), gm_r2(m_total)
    j_bin, j_rel = 3 * a_bin * v_esc / rho_mas, 3 * a_rel * v_esc / rho_mas
    tp = dict(accra_rel=(0.0, scale * a_rel), accdec_rel=(0.0, scale * a_rel), jerkra_rel=(0.0, scale * j_rel), jerkdec_rel=(0.0, scale * j_rel))
    fit = dict(acc_prior=(scale * a_bin, scale * j_bin))
    if couple:
        fit['coupling'] = (m_total / m3, sigma_k_frac * m_total / m3)
    return dict(fit=fit, tertiary=tp, limits=dict(acc_binary=a_bin, acc_rel=a_rel, jerk_binary=j_bin,
                                                                                               jerk_rel=j_rel, v_esc=v_esc))


def flux_ratio_from_magnitudes(G_tertiary, G_inner):
    '''F_tertiary / F_inner from G magnitudes (e.g. G_inner = total G minus the tertiary's light, or from a main-sequence model)'''
    return 10 ** (-0.4 * (G_tertiary - G_inner))


_MS = {}
def main_sequence_MG(mass):
    '''absolute G magnitude of a main-sequence star of the given mass (Msun), interpolated in log mass in the Mamajek (2022.04.16) table
    (data/main_sequence_mass_MG.txt; 0.075-5.4 Msun, solar metallicity)'''
    if not _MS:
        z = np.genfromtxt(os.path.join(_HERE, 'data', 'main_sequence_mass_MG.txt'), usecols=(1, 2))
        _MS['m'], _MS['MG'] = z[:, 0], z[:, 1]
    return np.interp(np.log10(mass), np.log10(_MS['m']), _MS['MG'], left=np.nan, right=np.nan)


def main_sequence_flux_ratio(m3, inner_masses):
    '''G-band flux ratio F_tertiary / F_inner if all stars are on the main sequence (inner_masses: masses of the inner binary's stars)'''
    L = lambda m: 10 ** (-0.4 * main_sequence_MG(m))
    return float(L(m3) / np.sum([L(m) for m in np.atleast_1d(inner_masses)]))


# ---------------------------------------------------------------------------------------------------------------- Gaia DR4 epoch astrometry
_J2010_JD, _DR4_REF_JD, _NS_PER_DAY = 2455197.5, 2457936.875, 86400.0e9


def _stack(col, dtype=float, fill=None):
    out = []
    for v in col:
        m = np.ma.asarray(v).astype(dtype)
        out.append(np.asarray(m.filled((np.nan if np.issubdtype(np.dtype(dtype), np.floating) else 0) if fill is None else fill), dtype=dtype))
    return np.vstack(out)


def epoch_astrometry_from_dr4(rows, binned=True, add_excess_noise=False, min_used_by_agis=3, min_good_ccd=6, ccd_outlier_sigma=5.0):
    '''
    Convert Gaia DR4 `epoch_astrometry` rows of ONE source (astropy Table, as from the DataLink product EPOCH_ASTROMETRY) into gaiamock arrays.

    Conventions (DR4 data model; same recipe as the ESA DR4 pre-release example and the gaiamock_fitting project):
      t_ast_yr = (JD_TCB - 2457936.875) / 365.25 with JD_TCB = 2455197.5 + (obs_time_tcb + obs_time_bary_corr) / 86400e9   (DR4 epoch J2017.5)
      psi = scan_pos_angle (deg -> rad); ast_obs = centroid_pos_al (local-plane AL coordinate w, mas, from (ra0, dec0));
      ast_err = centroid_pos_error_al (optionally (+) agis_source_excess_noise); plx_factor = parallax_factor_al (per transit).
    CCDs: only used_by_agis_al; transits need >= min_used_by_agis such CCDs and >= min_good_ccd CCDs with ccd_proc_flags == 0;
    CCDs more than ccd_outlier_sigma from the transit median are dropped.
    binned=True: one inverse-variance weighted value per transit (gaiamock's default convention; fit with binned=True).
    binned=False: one value per CCD (then fit with binned=False).
    Returns dict(t_ast_yr, psi, plx_factor, ast_obs, ast_err, transit_id, multipeak, blended, binned, ra0, dec0, g_mag, n_ccd); the dict can be
    passed directly as the first argument of fit_tertiary_cascade / fit_orbital_solution_with_tertiary (DR4 flags then used automatically).
    '''
    obs = _stack(rows['centroid_pos_al']); err = _stack(rows['centroid_pos_error_al']); psi = np.deg2rad(_stack(rows['scan_pos_angle']))
    used = _stack(rows['used_by_agis_al'], bool, False); tt = _stack(rows['obs_time_tcb']); flags = _stack(rows['ccd_proc_flags'], int, 1)
    bary = np.asarray(rows['obs_time_bary_corr'], float); pf = np.asarray(rows['parallax_factor_al'], float); tid = np.asarray(rows['transit_id'], np.int64)
    mp = np.asarray(rows['multipeak'], bool) if 'multipeak' in rows.colnames else np.zeros(len(rows), bool)
    bl = np.asarray(rows['blended'], bool) if 'blended' in rows.colnames else np.zeros(len(rows), bool)
    if add_excess_noise and 'agis_source_excess_noise' in rows.colnames:
        err = np.sqrt(err ** 2 + float(np.ma.median(rows['agis_source_excess_noise'])) ** 2)
    t_yr = (_J2010_JD + (tt + bary[:, None]) / _NS_PER_DAY - _DR4_REF_JD) / 365.25
    out = {k: [] for k in ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err', 'transit_id', 'multipeak', 'blended', 'n_ccd')}
    for i in range(len(rows)):
        keep = used[i] & np.isfinite(obs[i]) & np.isfinite(err[i]) & (err[i] > 0)
        if keep.sum() < min_used_by_agis or np.sum(flags[i] == 0) < min_good_ccd:
            continue
        med = np.nanmedian(obs[i][keep]); keep &= np.abs(obs[i] - med) / err[i] <= ccd_outlier_sigma
        if keep.sum() < min_used_by_agis:
            continue
        if binned:
            w = 1 / err[i][keep] ** 2
            vals = dict(t_ast_yr=np.mean(t_yr[i][keep]), psi=np.mean(psi[i][keep]), plx_factor=pf[i], ast_obs=np.sum(obs[i][keep] * w) / np.sum(w),
                        ast_err=np.sqrt(1 / np.sum(w)), transit_id=tid[i], multipeak=mp[i], blended=bl[i], n_ccd=int(keep.sum()))
            for k, v in vals.items(): out[k].append(v)
        else:
            n = int(keep.sum())
            for k, v in (('t_ast_yr', t_yr[i][keep]), ('psi', psi[i][keep]), ('plx_factor', np.full(n, pf[i])), ('ast_obs', obs[i][keep]), ('ast_err', err[i][keep]),
                         ('transit_id', np.full(n, tid[i])), ('multipeak', np.full(n, mp[i])), ('blended', np.full(n, bl[i])), ('n_ccd', np.ones(n, int))):
                out[k].extend(list(v))
    res = {k: np.asarray(v) for k, v in out.items()}
    res.update(binned=bool(binned), ra0=float(rows['ra0'][0]), dec0=float(rows['dec0'][0]), g_mag=float(np.ma.median(rows['g_mag'])) if 'g_mag' in rows.colnames else np.nan)
    return res


def prior_from_environment(main, neighbour, sigma_pos_mas=None, sigma_dG=0.05, motion=True):
    '''
    Tertiary prior from Gaia DR4 rows: `main` = the binary (gaia_source row) and `neighbour` = the tertiary (a gaia_source_environment or gaia_source
    row). Both need ra, dec (deg, at ref_epoch), phot_g_mean_mag; optionally ra_error, dec_error (mas), pmra, pmdec, parallax (+ errors).
    Returns a tertiary_prior dict: dra, ddec (tangent-plane offset of the neighbour from the main source, mas, at ref_epoch), flux_ratio from the G
    magnitudes (sigma from sigma_dG mag), and, if motion, relative proper motion and parallax difference with their errors (inflate them: the binary's
    own astrometry is perturbed by its orbit). The main source's G includes the inner binary only if the tertiary is listed separately.
    '''
    g = lambda r, k, default=np.nan: float(r[k]) if (k in getattr(r, 'colnames', r.keys() if hasattr(r, 'keys') else [])) and np.isfinite(r[k]) else default
    ra0, de0 = np.radians(g(main, 'ra')), np.radians(g(main, 'dec')); ra1, de1 = np.radians(g(neighbour, 'ra')), np.radians(g(neighbour, 'dec'))
    cosc = np.sin(de0) * np.sin(de1) + np.cos(de0) * np.cos(de1) * np.cos(ra1 - ra0)
    xi = np.cos(de1) * np.sin(ra1 - ra0) / cosc; eta = (np.cos(de0) * np.sin(de1) - np.sin(de0) * np.cos(de1) * np.cos(ra1 - ra0)) / cosc
    mas = np.degrees(1) * 3.6e6
    sp = sigma_pos_mas if sigma_pos_mas is not None else max(1.0, np.hypot(g(neighbour, 'ra_error', 1.0), g(neighbour, 'dec_error', 1.0)))
    f = 10 ** (-0.4 * (g(neighbour, 'phot_g_mean_mag') - g(main, 'phot_g_mean_mag')))
    prior = dict(dra=(xi * mas, sp), ddec=(eta * mas, sp), flux_ratio=(f, f * 0.4 * np.log(10) * sigma_dG))
    if motion:
        for k, kk in (('pmra_rel', 'pmra'), ('pmdec_rel', 'pmdec'), ('dplx', 'parallax')):
            v = g(neighbour, kk) - g(main, kk)
            if np.isfinite(v):
                prior[k] = (v, np.hypot(g(neighbour, kk + '_error', 1.0), g(main, kk + '_error', 1.0)))
    return prior


def prior_from_residual_image(image, pixel_mas=30.0, box=5, sigma_pos_mas=None):
    '''
    Tertiary position from a DR4 `residual_image` (2D image rebuilt from the windows, central source removed; 102 x 102 pixels of 30 mas;
    first index = increasing declination, second = increasing right ascension; reference pixel 51.5, 51.5 in FITS counting).
    Finds the brightest pixel and takes a flux-weighted centroid in a (2 box + 1)^2 box. Returns dict(dra, ddec) with sigma (default: pixel / 2)
    and the summed flux in the box (in the image's units; convert to a flux ratio with the main source's flux in the same units if known).
    '''
    img = np.asarray(image, float); i, j = np.unravel_index(np.nanargmax(img), img.shape)
    sl = (slice(max(i - box, 0), i + box + 1), slice(max(j - box, 0), j + box + 1)); sub = np.clip(np.nan_to_num(img[sl]), 0, None)
    ii, jj = np.mgrid[sl]; w = sub.sum(); ic, jc = (ii * sub).sum() / w, (jj * sub).sum() / w
    c = (img.shape[0] - 1) / 2.0                     # 0-based centre (50.5 for 102 pixels)
    sp = sigma_pos_mas if sigma_pos_mas is not None else pixel_mas / 2
    return dict(dra=((jc - c) * pixel_mas, sp), ddec=((ic - c) * pixel_mas, sp)), float(w)


# ---------------------------------------------------------------------------------------------------------------- batch runner
def fetch_epoch_astrometry_datalink(source_id, data_release='Gaia DR4'):
    '''EPOCH_ASTROMETRY rows of one source from the Gaia archive DataLink service (astroquery). Needs a public release that has the
    product (DR4: planned 2 December 2026); untested against the live service until then. Returns an astropy Table.'''
    from astroquery.gaia import Gaia
    res = Gaia.load_data(ids=[int(source_id)], data_release=data_release, retrieval_type='EPOCH_ASTROMETRY', format='votable',
                         data_structure='INDIVIDUAL')
    tabs = [t for v in res.values() for t in (v if isinstance(v, list) else [v])]
    return tabs[0].to_table() if hasattr(tabs[0], 'to_table') else tabs[0]


def prerelease_fetcher(path):
    '''fetch function for the local DR4 pre-release file (GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml; 12 sources)'''
    from astropy.table import Table
    tab = Table.read(path)
    def fetch(source_id):
        rows = tab[tab['source_id'] == int(source_id)]
        if len(rows) == 0:
            raise KeyError('source %d not in %s' % (source_id, path))
        return rows
    return fetch


def epoch_astrometry_cached(source_id, cache_dir, fetch):
    '''epoch astrometry rows of one source: read <cache_dir>/epoch_astrometry_<source_id>.vot if present, else fetch(source_id) and write it'''
    from astropy.table import Table
    fn = os.path.join(cache_dir, 'epoch_astrometry_%d.vot' % int(source_id))
    if os.path.exists(fn):
        return Table.read(fn, format='votable')
    rows = fetch(source_id)
    os.makedirs(cache_dir, exist_ok=True)
    rows.write(fn + '.part', format='votable', overwrite=True); os.replace(fn + '.part', fn)
    return Table.read(fn, format='votable')


def run_batch(targets, c_funcs, fetch, cache_dir, out_path, reader_kw=None, fit_kw=None, cascade_kw=None, verbose=True):
    '''
    Fit many sources. targets: list of dicts with 'source_id' and optional 'tertiary_prior' (then fit_tertiary_cascade with the DR4 flags),
    'physical' = dict(m3=..., m_total=...) (adds physical_acceleration_prior with coupling; needs a parallax: the orbit-only fit's), 'label'.
    Without a tertiary prior the source gets an orbit-only fit (gaiamock's 12-parameter model). Rows are cached in cache_dir (fetch = e.g.
    fetch_epoch_astrometry_datalink or prerelease_fetcher(path)). The summary table out_path (ECSV) is rewritten after every source;
    sources already in it are skipped (resume; delete a row to retry it). Errors are recorded per source (status), not raised.
    reader_kw -> epoch_astrometry_from_dr4; fit_kw -> every fit; cascade_kw -> fit_tertiary_cascade only (e.g. models, background).
    Columns: source_id, label, status, n_transits, n_multipeak, model, period_d, ecc, a0_mas, sigma_a0_mas, a0_model_average, sigma_a0_model_average,
    parallax_mas, F2, seconds.
    '''
    import time
    from astropy.table import Table
    names = ['source_id', 'label', 'status', 'n_transits', 'n_multipeak', 'model', 'period_d', 'ecc', 'a0_mas', 'sigma_a0_mas', 'a0_model_average',
             'sigma_a0_model_average', 'parallax_mas', 'F2', 'seconds']
    done = Table.read(out_path, format='ascii.ecsv') if os.path.exists(out_path) else None
    rows = [dict(zip(names, r)) for r in done.iterrows()] if done is not None else []
    seen = {int(r['source_id']) for r in rows}
    notp = dict(dra=(0.0, None), ddec=(0.0, None), flux_ratio=(1e-9, None))
    for tg in targets:
        sid = int(tg['source_id'])
        if sid in seen:
            continue
        t0 = time.time(); row = dict.fromkeys(names, np.nan); row.update(source_id=sid, label=str(tg.get('label', '')), status='ok', model='')
        try:
            d = epoch_astrometry_from_dr4(epoch_astrometry_cached(sid, cache_dir, fetch), **(reader_kw or {}))
        except Exception as e:                       # fetch or read failure: record and go on
            row.update(status='fetch_error: %s' % str(e)[:80], seconds=time.time() - t0); rows.append(row)
            Table(rows=[[r[n] for n in names] for r in rows], names=names).write(out_path, format='ascii.ecsv', overwrite=True)
            continue
        try:
            row.update(n_transits=len(d['t_ast_yr']), n_multipeak=int(np.sum(d['multipeak'])))
            f0 = fit_orbital_solution_with_tertiary(d, c_funcs, notp, **(fit_kw or {}))
            f, key = f0, 'no tertiary'
            if tg.get('tertiary_prior') is not None:
                prior, kw = dict(tg['tertiary_prior']), dict(fit_kw or {})
                if tg.get('physical') is not None:
                    rho = float(np.hypot(prior['dra'][0], prior['ddec'][0]))
                    ph = physical_acceleration_prior(rho, float(f0['theta'][2]), couple=True, **tg['physical'])
                    prior.update(ph['tertiary']); kw.update(ph['fit'])
                f, key, _ = fit_tertiary_cascade(d, c_funcs, prior, **kw, **(cascade_kw or {}))
            row.update(model=key, period_d=float(f['theta'][5]), ecc=float(f['theta'][6]), a0_mas=f['a0_mas'], sigma_a0_mas=f['sigma_a0_mas'],
                       a0_model_average=f.get('a0_model_average', np.nan), sigma_a0_model_average=f.get('sigma_a0_model_average', np.nan),
                       parallax_mas=float(f['theta'][2]), F2=f['F2'])
        except Exception as e:
            row.update(status='fit_error: %s' % str(e)[:80])
        row['seconds'] = time.time() - t0; rows.append(row); seen.add(sid)
        Table(rows=[[r[n] for n in names] for r in rows], names=names).write(out_path, format='ascii.ecsv', overwrite=True)
        if verbose:
            print('%d %-14s %-22s P %9.1f d  a0 %8.3f +- %.3f mas  %.0f s' % (sid, row['label'][:14], row['status'][:22] if row['status'] != 'ok' else row['model'],
                                                                         row['period_d'], row['a0_mas'], row['sigma_a0_mas'], row['seconds']), flush=True)
    return Table(rows=[[r[n] for n in names] for r in rows], names=names)


# ---------------------------------------------------------------------------------------------------------------- pull calibration
def _projected_whitened(src):
    '''whitened data and the projector that removes the 5-parameter (single-star) solution of one source'''
    M = _design(np.asarray(src['t_ast_yr'], float), np.asarray(src['psi'], float), np.asarray(src['plx_factor'], float)) / np.asarray(src['ast_err'], float)[:, None]
    Q, _ = np.linalg.qr(M)
    proj = lambda v: v - Q @ (Q.T @ v)
    return proj, np.asarray(src['ast_obs'], float) / np.asarray(src['ast_err'], float)


def _pull_columns(src, window):
    '''pull templates of one source: Gaussian-LSF and diffraction-LSF shifts on single-peak transits, diffraction-LSF shift on multipeak transits'''
    if window == '2d':
        raise NotImplementedError("fit_pull_calibration needs across-scan offsets for window='2d'; not implemented")
    s, f = np.asarray(src['s'], float), float(src['flux_ratio'])
    mp = np.asarray(src.get('multipeak', np.zeros(len(s), bool)), bool)
    g, d = centroid_bias(s, f, 'lsf_gauss', window), centroid_bias(s, f, 'lsf_diffraction', window)
    return np.column_stack([np.where(mp, 0.0, g), np.where(mp, 0.0, d), np.where(mp, d, 0.0)])


def _nuisance_basis(src):
    '''along-scan effect of a change of the neighbour's relative position (x, y), proper motion (x, y) and parallax difference'''
    t, psi, pf = (np.asarray(src[k], float) for k in ('t_ast_yr', 'psi', 'plx_factor'))
    return np.column_stack([np.sin(psi), np.cos(psi), t * np.sin(psi), t * np.cos(psi), pf])


def _calibration_chi2(q, delta, c, window):
    '''exact chi2 of one calibration source (5 parameters solved for) plus the prior on the neighbour corrections'''
    s = q['s0'] + q['basis'] @ delta[:5]; f = q['f0'] * np.exp(delta[5])
    r = q['y'] - (_pull_columns(dict(s=s, flux_ratio=f, multipeak=q['mp']), window) @ c) / q['err']
    if 'Qx' not in q:
        q['Qx'] = np.linalg.qr(q['X'])[0]
    r = r - q['Qx'] @ (q['Qx'].T @ r)
    return r @ r + np.sum((delta / q['sig']) ** 2)


def fit_pull_calibration(sources, window=18, sigma_nb=(2.0, 0.2, 0.2, 0.05), scale_errors=True, n_iter=40, tol=1e-3, c_fixed=None):
    '''
    Calibrate the pull on many sources that have ONE known neighbour and no orbit (5-parameter single stars), e.g. DR4 sources with a neighbour
    in gaia_source_environment. Each source is a dict with
        t_ast_yr, psi, plx_factor, ast_obs, ast_err   binned transits (as from epoch_astrometry_from_dr4)
        s            along-scan offset of the neighbour from the source at each transit (mas), from the neighbour's catalogue position and motion
        flux_ratio   F_neighbour / F_source, from the catalogue Delta G
        multipeak    (optional) bool per transit, True if the IPD split the window into two peaks
        sigma_nb     (optional) per-source override of sigma_nb
    Model:  ast_obs = 5-parameter motion + [not multipeak] A ((1 - w) pull_gauss + w pull_diffraction)(s, f) + [multipeak] B pull_diffraction(s, f) + noise.
    A = pull amplitude, w = LSF-wing weight (as centroid_bias(model='lsf_mix', scale=A, lsf_wing=w)), B = amplitude of any pull left on multipeak
    transits (0 if the IPD removes the neighbour completely). The pull terms are linear in c = (A (1 - w), A w, B), so all sources give one stacked
    least-squares problem once the per-source parameters are solved for (profiled).
    Per-source parameters: the 5 astrometric parameters, and (unless sigma_nb is None) 6 nuisance corrections to the neighbour's catalogue values,
    with Gaussian priors sigma_nb = (position per coordinate [mas], relative proper motion per coordinate [mas/yr], parallax difference [mas],
    Delta G [mag]). Near the source the pull changes by up to f / (1 + f) mas per mas of s, so catalogue errors of a few mas matter. The nuisance terms
    enter linearized (d pull / ds, d pull / d ln f at the current values) and the fit is iterated (Gauss-Newton) until c converges.
    All sources must share one window size (12 or 18 samples). Use neighbours with flux_ratio <~ 0.9: the pull tables stop at f = 1, and for
    near-equal pairs it is not clear on which star the window is centred (in simulations such pairs stopped the iteration from converging).
    scale_errors: multiply the covariance by chi2 / dof (as gaiamock), so unmodelled noise widens the errors.
    n_iter, tol: at most n_iter iterations; converged when every element of c changes by less than tol times its statistical error and every
                 neighbour correction by less than 10 tol times its prior sigma.
    c_fixed: hold c fixed (e.g. from a calibration on other sources) and fit only the per-source parameters (for held-out tests).
    Returns dict(A, sigma_A, w, sigma_w, rho_Aw, B, sigma_B, c, cov_c, chi2, dof, n_src, n_obs, n_iter, converged, s, flux_ratio, nuisance, nuisance_chi2);
    s and flux_ratio are the per-source neighbour values after the nuisance corrections; nuisance = the corrections (dx, dy [mas], dpmx, dpmy [mas/yr],
    dplx [mas], d ln f) and nuisance_chi2 = sum((correction / prior sigma)^2) per source. A wrong pull shape is partly absorbed by these corrections,
    so a large nuisance_chi2 (typical value >> 1) is a warning sign as well as a large chi2 / dof.
    '''
    nsrc = len(sources)
    pre = []
    for src in sources:
        err = np.asarray(src['ast_err'], float); n = len(err)
        mp = np.asarray(src.get('multipeak', np.zeros(n, bool)), bool)
        sg = src.get('sigma_nb', sigma_nb)
        sig = None if sg is None else np.array([sg[0], sg[0], sg[1], sg[1], sg[2], 0.4 * np.log(10) * sg[3]])
        pre.append(dict(err=err, mp=mp, sig=sig, X=_design(np.asarray(src['t_ast_yr'], float), np.asarray(src['psi'], float),
                                                             np.asarray(src['plx_factor'], float)) / err[:, None],
                        y=np.asarray(src['ast_obs'], float) / err, basis=_nuisance_basis(src), s0=np.asarray(src['s'], float),
                        f0=float(src['flux_ratio']), delta=np.zeros(6)))
    c = np.array([0.0, 1.0, 0.0]) if c_fixed is None else np.asarray(c_fixed, float); any_nuisance = any(q['sig'] is not None for q in pre)
    for it in range(n_iter):
        FtF, Fty = np.zeros((3, 3)), np.zeros(3); yy, n_obs = 0.0, 0; aug = []
        for q in pre:
            s = q['s0'] + q['basis'] @ q['delta'][:5]; f = q['f0'] * np.exp(q['delta'][5])
            T = _pull_columns(dict(s=s, flux_ratio=f, multipeak=q['mp']), window)
            if q['sig'] is None:
                M, Ta, ya = q['X'], T / q['err'][:, None], q['y']
            else:
                h, hf = 0.5, 0.01
                dTs = (_pull_columns(dict(s=s + h, flux_ratio=f, multipeak=q['mp']), window) - _pull_columns(dict(s=s - h, flux_ratio=f, multipeak=q['mp']), window)) / (2 * h)
                dTf = (_pull_columns(dict(s=s, flux_ratio=f * np.exp(hf), multipeak=q['mp']), window)
                       - _pull_columns(dict(s=s, flux_ratio=f * np.exp(-hf), multipeak=q['mp']), window)) / (2 * hf)
                N = np.column_stack([(dTs @ c)[:, None] * q['basis'], dTf @ c]) / q['err'][:, None]
                M = np.vstack([np.hstack([q['X'], N]), np.hstack([np.zeros((6, 5)), np.diag(1 / q['sig'])])])
                Ta = np.vstack([T / q['err'][:, None], np.zeros((6, 3))])
                ya = np.concatenate([q['y'] + N @ q['delta'], np.zeros(6)])        # linearized about the current delta; solve for the full delta
            Q, _ = np.linalg.qr(M)
            proj = lambda v: v - Q @ (Q.T @ v)
            F = np.column_stack([proj(col) for col in Ta.T]); yp = proj(ya)
            FtF += F.T @ F; Fty += F.T @ yp; yy += yp @ yp; n_obs += len(q['y']); aug.append((M, Ta, ya))
        used = np.diag(FtF) > 0                              # e.g. no multipeak transits at all -> B is not constrained
        c_new = np.zeros(3); cov_u = np.linalg.inv(FtF[np.ix_(used, used)]); c_new[used] = cov_u @ Fty[used]
        if c_fixed is not None:
            c_new = np.asarray(c_fixed, float)
        chi2 = yy - 2 * Fty[used] @ c_new[used] + c_new[used] @ FtF[np.ix_(used, used)] @ c_new[used]
        moved = 0.0
        for q, (M, Ta, ya) in zip(pre, aug):                 # update the neighbour corrections for the new c (step halving if the exact chi2 rises)
            if q['sig'] is not None:
                old = q['delta'].copy()
                sol, *_ = np.linalg.lstsq(M, ya - Ta @ c_new, rcond=None)
                step, j_old = sol[5:] - q['delta'], _calibration_chi2(q, q['delta'], c_new, window)
                for _ in range(6):
                    if _calibration_chi2(q, q['delta'] + step, c_new, window) <= j_old:
                        q['delta'] = q['delta'] + step
                        break
                    step = 0.5 * step
                moved = max(moved, np.max(np.abs(q['delta'] - old) / q['sig']))
        done = (c_fixed is not None or it > 0) and moved < 10 * tol and np.all(np.abs(c_new - c)[used] < tol * np.sqrt(np.diag(cov_u) * max(chi2, 1.0) / max(n_obs - 5 * nsrc, 1)))
        c = c_new
        if done or not any_nuisance:
            break
    dof = n_obs - 5 * nsrc - int(used.sum())
    if scale_errors:
        cov_u = cov_u * chi2 / dof
    cov = np.full((3, 3), np.nan); cov[np.ix_(used, used)] = cov_u
    A = c[0] + c[1]; w = c[1] / A
    J = np.array([[1.0, 1.0], [-c[1] / A ** 2, c[0] / A ** 2]])              # d(A, w) / d(c0, c1)
    cAw = J @ cov[:2, :2] @ J.T
    return dict(A=A, sigma_A=np.sqrt(cAw[0, 0]), w=w, sigma_w=np.sqrt(cAw[1, 1]), rho_Aw=cAw[0, 1] / np.sqrt(cAw[0, 0] * cAw[1, 1]),
                B=c[2], sigma_B=np.sqrt(cov[2, 2]), c=c, cov_c=cov, chi2=chi2, dof=dof, n_src=nsrc, n_obs=n_obs, n_iter=it + 1, converged=bool(done or not any_nuisance),
                s=[q['s0'] + q['basis'] @ q['delta'][:5] for q in pre], flux_ratio=[q['f0'] * np.exp(q['delta'][5]) for q in pre],
                nuisance=np.array([q['delta'] for q in pre]),
                nuisance_chi2=np.array([np.nan if q['sig'] is None else float(np.sum((q['delta'] / q['sig']) ** 2)) for q in pre]))


def measured_pull_curve(sources, nodes_mas, normalize=True):
    '''
    Model-free pull curve from many single stars with one known neighbour (same inputs as fit_pull_calibration; only single-peak transits used).
    The pull is written as sign(s) * sum_k c_k T_k(|s|) * f / (1 + f), with T_k linear-interpolation ("tent") functions on nodes_mas, and the c_k are
    fitted together with every source's 5 parameters. c_k is the pull at |s| = node k per unit f / (1 + f) (mas); for small f it does not depend on f.
    normalize=False drops the f / (1 + f) factor. Returns (c, sigma_c, chi2 / dof) with sigma scaled by chi2 / dof; nodes without data are NaN.
    The neighbour's s and f are taken as exact (e.g. pass the corrected values from fit_pull_calibration); their errors are not propagated.
    Use narrow bins of f and f <~ 0.4: for brighter neighbours the pull near its peak is not proportional to f / (1 + f), and the curve misfits
    high-S/N data (in simulations chi2 / dof >> 1 for f > 0.5). Check the returned chi2 / dof.
    '''
    nodes = np.asarray(nodes_mas, float); K = len(nodes)
    FtF, Fty = np.zeros((K, K)), np.zeros(K); yy, n_obs = 0.0, 0
    for src in sources:
        proj, y = _projected_whitened(src)
        s, f = np.asarray(src['s'], float), float(src['flux_ratio'])
        mp = np.asarray(src.get('multipeak', np.zeros(len(s), bool)), bool)
        T = np.column_stack([np.interp(np.abs(s), nodes, np.eye(K)[k], left=0.0 if k else 1.0, right=0.0) for k in range(K)])
        F = np.where(mp[:, None], 0.0, T * np.sign(s)[:, None] * (f / (1 + f) if normalize else 1.0)) / np.asarray(src['ast_err'], float)[:, None]
        F = np.column_stack([proj(col) for col in F.T]); yp = proj(y)
        FtF += F.T @ F; Fty += F.T @ yp; yy += yp @ yp; n_obs += len(y)
    used = np.diag(FtF) > 1e-9 * np.max(np.diag(FtF))
    c, sig = np.full(K, np.nan), np.full(K, np.nan)
    cov = np.linalg.pinv(FtF[np.ix_(used, used)], rcond=1e-12, hermitian=True); c[used] = cov @ Fty[used]
    chi2 = yy - Fty[used] @ c[used]; dof = n_obs - 5 * len(sources) - int(used.sum())
    sig[used] = np.sqrt(np.diag(cov) * max(chi2 / dof, 1e-300))
    return c, sig, chi2 / dof


def fit_deblend_threshold(s_mas, multipeak, delta_g=None, d0=250.0, h0=20.0):
    '''
    Separation at which the IPD starts to split a window into two peaks, from the DR4 multipeak flags of many transits:
    P(multipeak | s) = 1 / (1 + exp(-(|s| - d) / h)), fitted by maximum likelihood (Bernoulli).
    delta_g (optional, one value per transit): then d = d0 + d_slope * Delta G (fainter neighbours are split off at larger separations).
    Returns dict(d, sigma_d, h, sigma_h, n) or, with delta_g, dict(d0, sigma_d0, d_slope, sigma_d_slope, h, sigma_h, cov, n); cov is for (d0, d_slope, ln h).
    '''
    from scipy.optimize import minimize
    x, k = np.abs(np.asarray(s_mas, float)), np.asarray(multipeak, bool)
    g = None if delta_g is None else np.asarray(delta_g, float)
    def nll(p):
        d = p[0] if g is None else p[0] + p[2] * g
        z = (x - d) / np.exp(p[1])
        return np.sum(np.logaddexp(0.0, -z) * k + np.logaddexp(0.0, z) * ~k)
    p0 = [d0, np.log(h0)] + ([] if g is None else [0.0])
    r = minimize(nll, p0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-7, maxiter=20000, maxfev=20000))
    npar = len(p0); eps = np.array([0.5, 0.01, 0.2])[:npar]; H = np.zeros((npar, npar))       # numerical Hessian of the negative log likelihood
    for i in range(npar):
        for j in range(npar):
            ei, ej = np.eye(npar)[i] * eps[i], np.eye(npar)[j] * eps[j]
            H[i, j] = (nll(r.x + ei + ej) - nll(r.x + ei - ej) - nll(r.x - ei + ej) + nll(r.x - ei - ej)) / (4 * eps[i] * eps[j])
    cov = np.linalg.inv(H); h = np.exp(r.x[1])
    if g is None:
        return dict(d=r.x[0], sigma_d=np.sqrt(cov[0, 0]), h=h, sigma_h=h * np.sqrt(cov[1, 1]), n=len(x))
    order = [0, 2, 1]
    return dict(d0=r.x[0], sigma_d0=np.sqrt(cov[0, 0]), d_slope=r.x[2], sigma_d_slope=np.sqrt(cov[2, 2]), h=h, sigma_h=h * np.sqrt(cov[1, 1]),
                cov=cov[np.ix_(order, order)], n=len(x))


# ---------------------------------------------------------------------------------------------------------------- 1D window (teaching / table building)
GAIA_AL_PIXEL_MAS = 58.933


def lsf_cumulative(kind='diffraction'):
    """Cumulative along-scan LSF on a 1 mas grid: 'gauss' (sigma 38 mas) or 'diffraction' (band-averaged sinc^2 of a 1.45 m aperture, 450-850 nm,
    smoothed by 20 mas). Both are ASSUMED shapes (not the calibrated Gaia LSF). Returns (x_mas, cdf)."""
    from scipy.ndimage import gaussian_filter1d
    x = np.arange(-4000.0, 4000.01, 1.0)
    if kind == 'gauss':
        p = np.exp(-0.5 * (x / 38.0) ** 2)
    else:
        p = np.zeros_like(x)
        for lam in np.linspace(450e-9, 850e-9, 9):
            p += np.sinc(1.45 * x / 206264806.0 / lam) ** 2
        p = gaussian_filter1d(p, 20.0)
    c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]))]); return x, c / c[-1]


def window_samples(s_mas, flux_ratio, n_samples=18, kind='diffraction', phase=0.0):
    """Noise-free 1D window (fraction of the binary's flux per sample) with the binary at 0 and a second star at s_mas. Returns (centres_mas, samples)."""
    x, c = lsf_cumulative(kind); centres = (np.arange(n_samples) - (n_samples - 1) / 2) * GAIA_AL_PIXEL_MAS + phase
    prof = lambda pos: np.interp(centres - pos + GAIA_AL_PIXEL_MAS / 2, x, c) - np.interp(centres - pos - GAIA_AL_PIXEL_MAS / 2, x, c)
    return centres, prof(0.0) + flux_ratio * prof(s_mas)


def one_star_centroid(s_mas, flux_ratio, n_samples=18, kind='diffraction', phase=0.0):
    """Position and flux of a one-star LSF fit to window_samples (as the IPD does for a single-peak window). Returns (position_mas, flux)."""
    from scipy.optimize import least_squares as _ls
    x, c = lsf_cumulative(kind); centres, d = window_samples(s_mas, flux_ratio, n_samples, kind, phase)
    prof = lambda pos: np.interp(centres - pos + GAIA_AL_PIXEL_MAS / 2, x, c) - np.interp(centres - pos - GAIA_AL_PIXEL_MAS / 2, x, c)
    w = 1 / np.sqrt(np.maximum(d, 1e-6))
    r = _ls(lambda q: w * (q[1] * prof(q[0]) - d), x0=[flux_ratio / (1 + flux_ratio) * s_mas if abs(s_mas) < 60 else 0.0, 1 + flux_ratio], method='lm')
    return float(r.x[0]), float(r.x[1])


def toy_2d_reconstruction(psi, x, y, flux, known=None, half_mas=600.0, pix_mas=30.0, n_samples=18, kind='diffraction', counts=2e4, ac_half_mas=1000.0,
                          n_iter=30, seed=0):
    """
    Toy Gaia 2D image from 1D scans (a teaching tool, NOT the DPAC reconstruction). Each scan angle psi (rad, one per transit) gives one 1D window
    along the scan: the sky within +-ac_half_mas across the scan is summed, convolved with the assumed LSF and sampled in n_samples bins of
    GAIA_AL_PIXEL_MAS, with a random sub-sample offset per transit and photon noise (counts = photons for unit flux). Sources: x = Delta alpha*,
    y = Delta delta (mas), flux (relative). The image (pixels of pix_mas over +-half_mas) is solved from all windows at once by multi-frame
    Richardson-Lucy (n_iter iterations; positive). known = (x, y, flux) of sources whose light is taken as known and subtracted from each
    window before the reconstruction, e.g. the binary: a residual image of the rest. Returns (image, half_mas). Its resolution depends on the scan angles: sharp along the scan
    directions that Gaia used often, blurred across them.
    """
    xc, cc = lsf_cumulative(kind); rng = np.random.default_rng(seed)
    g = np.arange(-half_mas, half_mas + pix_mas / 2, pix_mas); X, Y = np.meshgrid(g, g); Xf, Yf = X.ravel(), Y.ravel()
    binned = lambda u, c: np.interp(c - u + GAIA_AL_PIXEL_MAS / 2, xc, cc) - np.interp(c - u - GAIA_AL_PIXEL_MAS / 2, xc, cc)
    A, D, Bk = [], [], []
    for ps in np.atleast_1d(psi):
        sp, cp = np.sin(ps), np.cos(ps)
        c = (np.arange(n_samples) - (n_samples - 1) / 2) * GAIA_AL_PIXEL_MAS + rng.uniform(-0.5, 0.5) * GAIA_AL_PIXEL_MAS
        def frame(xs, ys, fs):
            xs, ys, fs = np.atleast_1d(xs), np.atleast_1d(ys), np.atleast_1d(fs)
            ok = np.abs(-xs * cp + ys * sp) < ac_half_mas
            return sum((f_ * binned(u_, c) for u_, f_ in zip((xs * sp + ys * cp)[ok], fs[ok])), np.zeros(n_samples))
        model = frame(x, y, flux) + (frame(*known) if known is not None else 0.0)
        d = np.maximum(model + np.sqrt(np.maximum(model, 0) / counts) * rng.normal(size=n_samples), 0.0)
        a = binned((Xf * sp + Yf * cp)[None, :], c[:, None]) * (np.abs(-Xf * cp + Yf * sp) < ac_half_mas)[None, :]
        A.append(a); D.append(d); Bk.append(frame(*known) if known is not None else np.zeros(n_samples))
    A, D, Bk = np.vstack(A), np.concatenate(D), np.concatenate(Bk)
    if known is not None:      # residual windows: subtract the known light first, then reconstruct the rest (holding it fixed inside
        D, Bk = np.maximum(D - Bk, 0.0), np.zeros_like(Bk)   # Richardson-Lucy instead makes the faint source converge much more slowly)
    I = np.full(A.shape[1], max(D.sum() - Bk.sum(), 1e-6) / A.sum(axis=0).sum() * A.shape[0] / n_samples / len(np.atleast_1d(psi)) + 1e-9)
    norm = np.maximum(A.sum(axis=0), 1e-12)
    for _ in range(n_iter):
        I *= (A.T @ (D / np.maximum(A @ I + Bk, 1e-12))) / norm
    return I.reshape(X.shape), half_mas


# ---------------------------------------------------------------------------------------------------------------- physically consistent triples
def simulate_triple(d_pc, a_out_au, m1=1.0, m2=0.6, m3=0.8, P_in=400.0, e_in=0.3, e_out=0.3, seed=0, data_release='dr4', c_funcs=None,
                    pos_sigma=5.0, flux_frac_sigma=0.2, bias_model='lsf_diffraction', orientation=None, ra=None, dec=None, pmra=5.0, pmdec=-8.0, flux_ratio=None):
    """
    A hierarchical triple with all stars on the main sequence (main_sequence_MG), simulated with predict_astrometry_triple.
    Inner binary m1 + m2 (period P_in in days, eccentricity e_in); tertiary m3 on a Keplerian orbit of semimajor axis a_out_au around it; distance d_pc.
    Derived: parallax, G of the inner binary, flux ratio f = L3 / (L1 + L2), photocenter orbit a0 = a_in * parallax * |q/(1+q) - L2/(L1+L2)|,
    outer period, and the reflex of the inner binary (mass fraction m3 / M_tot). Orientations, phases and sky position are random (seeded) unless given:
    orientation = dict(inner=dict(Tp, omega, inc, w), outer=dict(Tp_frac, omega, inc, w)).
    flux_ratio: set f = F3 / F_inner directly (the masses still set the orbits); None = main-sequence value.
    Returns dict(data=(t, psi, plx_factor, ast_obs, ast_err), truth=..., prior=..., sim=..., inner=..., outer=...). The prior is the true offset at the
    reference epoch +- pos_sigma (with a random error of that size) and the true flux ratio +- flux_frac_sigma (with a random error of that size).
    """
    c_funcs = c_funcs or gm.read_in_C_functions()
    rng = np.random.default_rng(seed); np.random.seed(seed)
    plx = 1000.0 / d_pc; L = lambda m: 10 ** (-0.4 * main_sequence_MG(m))
    L1, L2, L3 = L(m1), L(m2), L(m3); G_in = -2.5 * np.log10(L1 + L2) + 5 * np.log10(d_pc / 10)
    f = L3 / (L1 + L2) if flux_ratio is None else float(flux_ratio); q = m2 / m1; a_in = ((m1 + m2) * (P_in / 365.25) ** 2) ** (1 / 3)
    a0 = a_in * plx * abs(q / (1 + q) - L2 / (L1 + L2)); Mt = m1 + m2 + m3; P_out = np.sqrt(a_out_au ** 3 / Mt) * 365.25
    ra = rng.uniform(0, 360) if ra is None else ra; dec = np.degrees(np.arcsin(rng.uniform(-1, 1))) if dec is None else dec
    if orientation is None:
        inner = dict(Tp=rng.uniform(0, P_in), omega=rng.uniform(0, np.pi), inc=np.arccos(rng.uniform(-1, 1)), w=rng.uniform(0, 2 * np.pi))
        o = dict(Tp_frac=rng.uniform(0, 1), omega=rng.uniform(0, np.pi), inc=np.arccos(rng.uniform(-1, 1)), w=rng.uniform(0, 2 * np.pi))
    else:
        inner, o = orientation['inner'], orientation['outer']
    outer = dict(period=P_out, Tp=o['Tp_frac'] * P_out, ecc=e_out, omega=o['omega'], inc=o['inc'], w=o['w'], a_rel_mas=a_out_au * plx, mass_fraction=m3 / Mt)
    t, psi, pf, obs, err, tr = predict_astrometry_triple(ra, dec, plx, pmra, pmdec, P_in, inner['Tp'], e_in, inner['omega'], inner['inc'], inner['w'], a0, G_in,
                                                         data_release, c_funcs, tertiary=dict(flux_ratio=f, orbit=outer), bias_model=bias_model, return_truth=True)
    rel = lambda tt: np.array(keplerian_relative_orbit(np.atleast_1d(tt), outer['period'], outer['Tp'], outer['ecc'], outer['omega'], outer['inc'], outer['w'],
                                                       outer['a_rel_mas'], c_funcs)).ravel()
    x0, y0 = rel(0.0); h = 1e-3; v = (rel(h) - rel(-h)) / (2 * h)
    prior = dict(dra=(x0 + pos_sigma * rng.normal(), pos_sigma), ddec=(y0 + pos_sigma * rng.normal(), pos_sigma),
                 flux_ratio=(f * (1 + flux_frac_sigma * rng.normal()), flux_frac_sigma * f))
    truth = dict(plx=plx, G_inner=G_in, f=f, a0=a0, P_in=P_in, e_in=e_in, P_out_yr=P_out / 365.25, a_rel_mas=a_out_au * plx, rho_now=float(np.hypot(x0, y0)),
                 x0=x0, y0=y0, v_rel=v, m_inner=m1 + m2, m3=m3, d_pc=d_pc, a_out_au=a_out_au, window=tr['window'], ra=ra, dec=dec, pmra=pmra, pmdec=pmdec)
    return dict(data=(t, psi, pf, obs, err), truth=truth, prior=prior, sim=tr, inner=inner, outer=outer)


def simulate_dr4_epoch_rows(system, deblend_above=250.0, seed=0, c_funcs=None, source_id=42):
    """
    Write a simulate_triple system as Gaia DR4 `epoch_astrometry` rows (astropy Table): 10 CCDs per transit (SM unused, AF1-9), per-CCD noise
    al_uncertainty_per_ccd_interp(G), obs_time_tcb in ns since J2010.0 (TCB), scan_pos_angle in deg. Transits with |s| > deblend_above are marked
    multipeak = True and carry NO centroid shift (the IPD fits the two peaks separately; ASSUMED threshold). Returns (rows, truth_dict).
    """
    from astropy.table import Table
    c_funcs = c_funcs or gm.read_in_C_functions(); T = system['truth']; I = system['inner']; rng = np.random.default_rng(seed); np.random.seed(seed)
    t, psi, pf, model, _, tr = predict_astrometry_triple(T['ra'], T['dec'], T['plx'], T['pmra'], T['pmdec'], T['P_in'], I['Tp'], T['e_in'], I['omega'], I['inc'],
                                                         I['w'], T['a0'], T['G_inner'], 'dr4', c_funcs, tertiary=dict(flux_ratio=T['f'], orbit=system['outer']),
                                                         return_truth=True, noise=False)
    mp = np.abs(tr['s']) > deblend_above; model = model - np.where(mp, tr['bias'], 0.0)
    sig = gm.al_uncertainty_per_ccd_interp(G=T['G_inner']); n = len(t)
    rows = Table()
    rows['source_id'] = np.full(n, source_id, np.int64); rows['transit_id'] = np.arange(n, dtype=np.int64); rows['ra0'] = T['ra']; rows['dec0'] = T['dec']
    tns = ((t * 365.25 + _DR4_REF_JD) - _J2010_JD) * _NS_PER_DAY
    rows['obs_time_tcb'] = tns[:, None] + (np.arange(10)[None, :] - 4.5) * 4.4e9; rows['obs_time_bary_corr'] = np.zeros(n)
    rows['scan_pos_angle'] = np.repeat(np.degrees(psi)[:, None], 10, axis=1); rows['parallax_factor_al'] = pf
    rows['centroid_pos_al'] = model[:, None] + sig * rng.normal(size=(n, 10)); rows['centroid_pos_error_al'] = np.full((n, 10), sig)
    used = np.ones((n, 10), bool); used[:, 0] = False; rows['used_by_agis_al'] = used; rows['ccd_proc_flags'] = np.zeros((n, 10), int)
    rows['multipeak'] = mp; rows['blended'] = np.zeros(n, bool); rows['g_mag'] = T['G_inner']; rows['agis_source_excess_noise'] = 0.0
    return rows, dict(tr, multipeak=mp)


# ---------------------------------------------------------------------------------------------------------------- teaching figures
def _elbadry_rc():
    import matplotlib as mpl
    return mpl.rc_context({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'], 'mathtext.fontset': 'cm',
                           'axes.labelsize': 17, 'xtick.labelsize': 15, 'ytick.labelsize': 15, 'legend.fontsize': 15, 'axes.titlesize': 17,
                           'xtick.direction': 'in', 'ytick.direction': 'in', 'xtick.top': True, 'ytick.right': True, 'xtick.minor.visible': False,
                           'ytick.minor.visible': False, 'legend.frameon': False, 'axes.linewidth': 1.2})


def plot_scan_angle_bias(sep_mas=250.0, pa_deg=225.0, flux_ratio=0.2, q=0.667, psi_marks=(0.0, 135.0, 270.0), u=90.0, show_lsf_fit=False, n_samples=18):
    '''
    Fig. 21 of El-Badry et al. (2024): how a marginally resolved pair biases the 1D centroid. Rows: (1) the pair on the sky (blue: brighter star, red:
    fainter star, marker size ~ flux^(1/3)) with the scan direction (arrow; psi from north through east); (2) the flux summed across the scan (Gaussian of
    width u, as in Equation 1); (3) the centroid shift delta_eta against psi from Equation 1 (gaiamock.al_bias_binary), with the best-fit sinusoid
    (cyan), which the fit absorbs as a position offset; (4) the residual after that sinusoid, which looks like an orbit.
    Positions are relative to the pair's centre of mass (q = m2/m1). For a tertiary whose orbit is slow, use q = 0 (origin = the binary).
    show_lsf_fit adds the shift from this module's one-star LSF fit (centroid_bias, 'lsf_diffraction') in orange. Returns the figure.
    '''
    import matplotlib.pyplot as plt
    th = np.radians(pa_deg); sx, sy = sep_mas * np.sin(th), sep_mas * np.cos(th); kb, kr = q / (1 + q), 1.0 / (1 + q)
    blue, red = (-kb * sx, -kb * sy), (kr * sx, kr * sy)
    lim = next(L for L in (0.1, 0.25, 0.5, 1.0, 2.0) if max(np.hypot(*blue), np.hypot(*red)) / 1000 <= 0.8 * L)
    X = np.linspace(-600, 600, 1201); prof = lambda c: np.exp(-0.5 * ((X - c) / u) ** 2)
    psi_g = np.linspace(-45, 315, 361); d_eta = sep_mas * np.cos(np.radians(psi_g - pa_deg))
    eq1 = np.array([gm.al_bias_binary(delta_eta=v, q=q, f=flux_ratio, u=u) for v in d_eta])
    M = np.column_stack([np.sin(np.radians(psi_g)), np.cos(np.radians(psi_g))]); sinus = M @ np.linalg.lstsq(M, eq1, rcond=None)[0]
    with _elbadry_rc():
        fig = plt.figure(figsize=(10.5, 12.0)); gs = fig.add_gridspec(4, 3, height_ratios=[1, 1, 1, 1], hspace=0.45, wspace=0.45, top=0.96, bottom=0.06)
        for k, psi in enumerate(psi_marks):
            a = fig.add_subplot(gs[0, k]); a.set_xlim(lim, -lim); a.set_ylim(-lim, lim); a.set_aspect('equal')
            a.set_xticks([lim, 0, -lim]); a.set_yticks([-lim, -lim / 2, 0, lim / 2, lim])
            a.plot(blue[0] / 1000, blue[1] / 1000, 'o', color='blue', ms=15, mew=0); a.plot(red[0] / 1000, red[1] / 1000, 'o', color='red', ms=max(5, 15 * flux_ratio ** (1 / 3)), mew=0)
            uv = np.array([np.sin(np.radians(psi)), np.cos(np.radians(psi))]) * 0.8 * lim
            a.annotate('', xy=tuple(uv), xytext=tuple(-uv), arrowprops=dict(arrowstyle='-|>', color='k', lw=2.5, mutation_scale=22, shrinkA=0, shrinkB=0))
            a.set_title(rf'$\psi={psi:.0f}\,\rm deg$'); a.set_xlabel(r'$\Delta\alpha^*\ [\rm arcsec]$')
            if k == 0: a.set_ylabel(r'$\Delta\delta\ [\rm arcsec]$')
            eb = blue[0] * np.sin(np.radians(psi)) + blue[1] * np.cos(np.radians(psi)); er = red[0] * np.sin(np.radians(psi)) + red[1] * np.cos(np.radians(psi))
            b = fig.add_subplot(gs[1, k]); b.plot(X, prof(eb), '--', color='blue', lw=1); b.plot(X, flux_ratio * prof(er), '--', color='red', lw=1)
            b.plot(X, prof(eb) + flux_ratio * prof(er), 'k-', lw=2); b.set_xlim(-600, 600); b.set_xticks([-500, 0, 500]); b.set_xlabel(r'$\rm AL\ displacement\ [mas]$')
            if k == 0: b.set_ylabel(r'$\rm 1D\ flux$')
        sub = gs[2:, :].subgridspec(2, 1, hspace=0.0); c = fig.add_subplot(sub[0]); d = fig.add_subplot(sub[1], sharex=c)
        c.plot(psi_g, eq1, 'k-', lw=2, label=r'$\rm Equation\ 1$'); c.plot(psi_g, sinus, '--', color='c', lw=2, label=r'$\rm position\ bias$')
        d.plot(psi_g, eq1 - sinus, 'k:', lw=2)
        if show_lsf_fit:
            lf = centroid_bias(d_eta, flux_ratio, window=n_samples) - kb * d_eta; s2 = M @ np.linalg.lstsq(M, lf, rcond=None)[0]
            c.plot(psi_g, lf, '-', color='darkorange', lw=1.8, label=r'$\rm one$-$\rm star\ LSF\ fit$'); d.plot(psi_g, lf - s2, ':', color='darkorange', lw=2)
        for psi in psi_marks:
            i = int(np.argmin(np.abs(psi_g - psi))); c.plot(psi_g[i], eq1[i], 'o', color='red', ms=8, mew=0, zorder=5)
        c.legend(loc='upper right'); c.set_ylabel(r'$\delta\eta\ [\rm mas]$'); d.set_ylabel(r'$\rm residual\ [mas]$'); d.set_xlabel(r'$\psi\ [\rm deg]$')
        c.set_xlim(-45, 300); plt.setp(c.get_xticklabels(), visible=False); lo, hi = c.get_ylim(); c.set_ylim(lo, hi + 0.35 * (hi - lo))
    return fig


def plot_projection_demo(sep_mas, pa_deg, flux_ratio, s_targets=(20.0, 80.0, None), n_samples=18):
    '''
    Teaching figure: three scans of the same binary + tertiary. Each sky panel: the scan direction through the binary (black star), the tertiary (purple)
    dropped onto it (dotted), which gives its along-scan separation s, and the pull of the binary's centroid along the scan (black arrow, magnified by the
    factor printed in the panel). The scans are chosen to give s = s_targets (None = the full separation, i.e. a resolved scan).
    Last panel: the pull against s (centroid_bias) with the three scans marked. Returns the figure.
    '''
    import matplotlib.pyplot as plt
    cols = ('#1B6F7A', '#E87D20', '#3C5A99'); th = np.radians(pa_deg); x3, y3 = sep_mas * np.sin(th), sep_mas * np.cos(th); L = 1.55 * sep_mas
    psis = [pa_deg + np.degrees(np.arccos(np.clip((sep_mas if st is None else st) / sep_mas, -1, 1))) + (0 if st is not None else 0.01) for st in s_targets]
    pulls = [float(centroid_bias([x3 * np.sin(np.radians(p)) + y3 * np.cos(np.radians(p))], flux_ratio, window=n_samples)[0]) for p in psis]
    mag = 0.55 * L / max(abs(v) for v in pulls)
    with _elbadry_rc():
        fig, ax = plt.subplots(1, 4, figsize=(17, 4.9), gridspec_kw=dict(wspace=0.35)); ax[3].set_box_aspect(1)   # four square panels of one size
        S = np.linspace(-1.2 * sep_mas, 1.2 * sep_mas, 801); ax[3].plot(S, centroid_bias(S, flux_ratio, window=n_samples), 'k-', lw=1.8)
        for a, psi, c, pull in zip(ax[:3], psis, cols, pulls):
            u = np.array([np.sin(np.radians(psi)), np.cos(np.radians(psi))]); s = x3 * u[0] + y3 * u[1]
            a.annotate('', xy=tuple(0.97 * L * u), xytext=tuple(-0.97 * L * u), arrowprops=dict(arrowstyle='-|>', color=c, lw=2, mutation_scale=20, shrinkA=0, shrinkB=0))
            a.plot([x3, s * u[0]], [y3, s * u[1]], ':', color='k', lw=1.3); a.plot(s * u[0], s * u[1], 's', color=c, ms=7, zorder=4) if abs(abs(s) - sep_mas) > 0.05 * sep_mas else None   # hidden under the tertiary otherwise
            a.plot(x3, y3, 'o', color='#8E4A9E', ms=13, zorder=5); a.plot(0, 0, '*', color='k', ms=15, zorder=6)
            a.set_xlim(L, -L); a.set_ylim(-L, L); a.set_aspect('equal'); a.set_xticks([]); a.set_yticks([])
            a.set_title(f'$s$ = {s:.0f} mas\npull = {pull:.1f} mas', fontsize=15)
            ax[3].plot(s, pull, 'o', color=c, ms=12, zorder=5)
            off = 0.2 * L * np.array([-u[1], u[0]]) * (1 if (x3 * -u[1] + y3 * u[0]) < 0 else -1)      # beside the scan line, on the side away from the tertiary
            if abs(mag * pull) < 0.12 * L:          # too short to show a direction; the title gives the value
                continue
            a.plot([0, off[0]], [0, off[1]], '-', color='0.6', lw=0.8)
            a.annotate('', xy=tuple(off + mag * pull * u), xytext=tuple(off), arrowprops=dict(arrowstyle="-|>", color="k", lw=3, mutation_scale=16, shrinkA=0, shrinkB=0), zorder=7)

        ax[0].set_ylabel('north $\\uparrow$', fontsize=15); ax[0].set_xlabel('$\\leftarrow$ east', fontsize=15)
        ax[1].set_xlabel(f'pull arrows magnified {mag:.0f}$\\times$', fontsize=13)
        ax[3].axhline(0, color='0.6', lw=0.8); ax[3].set_xlabel(r'$s\ [\rm mas]$'); ax[3].set_ylabel(r'$\rm pull\ [mas]$')
        ax[3].set_xticks([-200, 0, 200]); ax[3].set_title(f'$f$ = {flux_ratio:.2f}', fontsize=15)
    return fig

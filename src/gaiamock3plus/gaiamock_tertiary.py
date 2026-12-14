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

    s(t) = along-scan separation of the tertiary from the inner photocenter = (x3(t) - x1(t)) sin(psi) + (y3(t) - y1(t)) cos(psi)
           [+ dplx * plx_factor for a background star],
    where (x3, y3) = tertiary offset (dra*, ddec) from the inner photocenter, with optional polynomial (linear / quadratic / cubic) or
    Keplerian relative motion, and (x1, y1) = the photocenter orbit (B X + G Y, A X + F Y). Including (x1, y1) gives the dilution of the
    orbit when the tertiary is blended. Options add a jerk of the inner photocenter (bary_acc='jerk') or replace its acceleration by the
    reflex motion on a Keplerian outer orbit (motion='keplerian').

centroid_bias:
    'lsf_diffraction' (default) / 'lsf_gauss': lookup table (data/tertiary_centroid_bias.npz) of the shift of a single-source LSF fit to a
        noise-free 1D window that contains the tertiary (as the IPD does for single-peak windows). Built by tertiary_validation/make_bias_table.py with an
        ASSUMED LSF (band-averaged sinc^2 of a 1.45 m aperture plus 20 mas smear, or a Gaussian of sigma 38 mas). The table is not
        calibrated on real Gaia data. The two LSFs agree within |s| < 250 mas; at larger |s| the result depends on the LSF wings.
    'lsf_mix': (1 - lsf_wing) * 'lsf_gauss' + lsf_wing * 'lsf_diffraction'; the LSF-wing weight can be fitted.
    wc1dr4_bias_model(nu_eff or DR4 dict): table (data/tertiary_centroid_bias_wc1dr4.npz, tertiary_validation/make_bias_table_wc1dr4.py) built
        with the same recipe from the MEASURED Gaia DR4 WC1 per-sample profile (frozen table of the gaiamock_samples fitter, SHA-256 9ff8d865...;
        11 isolated training stars). Per field of view (from transit_id) and colour; support: ungated 18-sample WC1, 1.3086 <= nu_eff <= 1.6108.
        Both stars at the star's colour. Compared with 'lsf_diffraction' it gives a similar pull inside ~100 mas and a 1.5-5x larger pull at
        200-500 mas (broader measured wings), and FoV 2 is asymmetric in s.
    'lindegren': gaiamock.al_bias_binary with q = 0 (centroid at the peak of the combined profile, Lindegren et al. 2022, u = 90 mas).
    A free amplitude (fit_bias_scale = True) can absorb an error in the bias normalization.

Coordinates: (x, y) = (Delta ra*, Delta dec) in mas; t in years from the Gaia reference epoch (gaiamock convention); psi in radians.
flux_ratio = F_tertiary / F_inner (G band), 0.002 <= flux_ratio <= 1 for the lookup tables (the window is assumed centred on the binary).
Periods and Tp are in days (years if the name ends in _yr), proper motions in mas/yr, accelerations in mas/yr^2, jerks in mas/yr^3,
masses in Msun.

Main public functions, by topic:
    pull model        centroid_bias, along_scan_separation, tertiary_offset
    outer orbit       keplerian_propagate, keplerian_elements_from_state, keplerian_relative_orbit
    simulation        predict_astrometry_triple, add_tertiary_to_epoch_astrometry, simulate_triple, simulate_dr4_epoch_rows
    fitting           fit_orbital_solution_with_tertiary, sample_tertiary_posterior (emcee), fit_keplerian_outer_orbit
                      (starts from keplerian_starts and keplerian_circular_starts)
    cascade           fit_tertiary_cascade (model selection by BIC), model_label
    fit products      corrected_data, photocenter_xy, orbit_residuals
    priors, checks    keplerian_prior, physical_acceleration_prior, prior_from_environment, prior_from_residual_image,
                      flux_ratio_from_magnitudes, main_sequence_MG, main_sequence_flux_ratio, expected_relative_motion, bound_check
    DR4 input         epoch_astrometry_from_dr4, fetch_epoch_astrometry_datalink, prerelease_fetcher, epoch_astrometry_cached, run_batch
    pull calibration  fit_pull_calibration, measured_pull_curve, fit_deblend_threshold
    1D window (toys)  lsf_cumulative, window_samples, one_star_centroid, toy_2d_reconstruction
    plots             plot_scan_angle_bias, plot_projection_demo, plot_tertiary_scene, plot_signal_components, plot_cascade_orbits,
                      plot_posterior_orbits, plot_posterior_corner
'''
import os
import numpy as np
from gaiamock3plus import gaiamock as gm
from scipy.optimize import least_squares
from scipy.special import erfc

_HERE = os.path.dirname(os.path.abspath(__file__))
_TABLE = {}
MAS_PER_YR_PER_KMS_AT_1MAS = 1 / 4.740470446          # v [mas/yr] = v [km/s] * parallax [mas] / 4.74047


# ---------------------------------------------------------------------------------------------------------------- centroid bias
def _bias_table():
    '''the centroid-shift lookup tables of data/tertiary_centroid_bias.npz (loaded once)'''
    if not _TABLE:
        z = np.load(os.path.join(_HERE, 'data', 'tertiary_centroid_bias.npz'))
        _TABLE.update({k: z[k] for k in z.files if k != 'note'})
    return _TABLE


WC1DR4_TABLE = 'tertiary_centroid_bias_wc1dr4.npz'


_TABLE_WC1 = {}


def _wc1dr4_table():
    if not _TABLE_WC1:
        z = np.load(os.path.join(_HERE, 'data', WC1DR4_TABLE))
        _TABLE_WC1.update({'wc1dr4_18': z['wc1dr4_18'], 'wc1dr4_nu': z['nu'], 'wc1dr4_s': z['s_mas'], 'wc1dr4_f': z['flux_ratio']})
    return _TABLE_WC1


def wc1dr4_bias_model(nu_eff, fov=None, drop_blended=False):
    '''
    Bias model for the pull table built from the MEASURED Gaia DR4 WC1 image profile (bias_model argument of the fitters).
    nu_eff: the star's effective wavenumber (1/micron), or a DR4 dict from epoch_astrometry_from_dr4 (then nu_eff and the per-transit field
            of view are taken from it; drop_blended must match the fitter's). fov: per-observation field of view (1 = preceding, 2 = following)
            or None (mean of the two FoV tables).
    Support (from the frozen profile table): ungated 18-sample WC1 windows and 1.3086 <= nu_eff <= 1.6108; outside it centroid_bias raises.
    Both stars are assumed to have the same colour. Returns dict(kind='lsf_wc1dr4', nu_eff=..., fov=...).
    '''
    if isinstance(nu_eff, dict):
        d = nu_eff
        keep = np.ones(len(d['t_ast_yr']), bool)
        if drop_blended:
            keep &= ~np.asarray(d.get('blended', np.zeros(len(keep), bool)), bool)
        fov = None if d.get('fov') is None else np.asarray(d['fov'])[keep]
        nu_eff = d.get('nu_eff')
    if nu_eff is None or not np.isfinite(nu_eff):
        raise ValueError('the DR4 WC1 pull table needs a measured nu_eff')
    return dict(kind='lsf_wc1dr4', nu_eff=float(nu_eff), fov=None if fov is None else np.asarray(fov, int))


def _centroid_bias_wc1dr4(s, f, model, window):
    if window != 18:
        raise ValueError('the DR4 WC1 pull table exists only for 18-sample windows')
    T = _wc1dr4_table()
    nu, S, F, tab = T['wc1dr4_nu'], T['wc1dr4_s'], T['wc1dr4_f'], T['wc1dr4_18']
    v = float(model['nu_eff'])
    if not nu[0] <= v <= nu[-1]:
        raise ValueError('nu_eff %.4f is outside the DR4 WC1 profile support %.4f-%.4f' % (v, nu[0], nu[-1]))
    i = min(int(np.searchsorted(nu, v, side='right')) - 1, len(nu) - 2)
    w = (v - nu[i]) / (nu[i + 1] - nu[i])
    fc = np.clip(f, F[0], F[-1])
    j = np.clip(np.searchsorted(F, fc) - 1, 0, len(F) - 2)
    wf = (np.log(fc) - np.log(F[j])) / (np.log(F[j + 1]) - np.log(F[j]))
    cols = []
    for k in (0, 1):                                 # FoV 1, FoV 2: linear in nu between the colour nodes, log-linear in f
        t2 = (1 - w) * tab[k, i] + w * tab[k, i + 1]
        cols.append(np.interp(s, S, (1 - wf) * t2[:, j] + wf * t2[:, j + 1], left=0.0, right=0.0))
    fov = model.get('fov')
    if fov is None:
        out = 0.5 * (cols[0] + cols[1])
    else:
        fov = np.broadcast_to(np.asarray(fov), s.shape)
        if not np.all((fov == 1) | (fov == 2)):
            raise ValueError('fov must be 1 or 2')
        out = np.where(fov == 1, cols[0], cols[1])
    if f < F[0]:
        out = out * f / F[0]
    return out


# Across-scan window transmission calibrated on REAL DR4 data (2 Dec 2026, first look): 1453 catalogued pairs within 100 pc
# (dG >= 1, 0.1-2.5", no NSS row), single-peak unblended transits, catalogue position, relative proper motion and flux ratio fixed.
# Fitted on 704 pairs, tested on 749 others with no free pull parameter: chi2 per transit 1.87 (no pull), 57.6 (table without the
# cut), 1.47 (table x transmission). Script: gaiamock3+/work/calibration_20261202/scripts/t2c_validate.py.
DR4_AC_WINDOW = dict(u0_mas=1000.0, w_mas=400.0, A0_diffraction=0.379, A0_wc1dr4=0.706)


def across_scan_separation(psi, x, y):
    '''projection of a sky offset (x = Delta ra*, y = Delta dec; mas) on the across-scan direction (perpendicular to along_scan_separation)'''
    return x * np.cos(psi) - y * np.sin(psi)


def ac_window_bias_model(base='lsf_diffraction', A0=None, u0_mas=None, w_mas=None):
    '''
    Bias model with an across-scan window cut: centroid_bias(s, f, base) times A0 * 0.5 * erfc((|u| - u0) / (sqrt(2) w)), where u is the
    neighbour's across-scan offset (centroid_bias(..., ac_mas=u)). A neighbour more than ~1" across the scan lies outside the window and
    pulls little. base: any bias model accepted by centroid_bias (e.g. 'lsf_diffraction' or wc1dr4_bias_model(...)). Missing A0, u0_mas,
    w_mas take the DR4 calibration DR4_AC_WINDOW (A0 by table: A0_wc1dr4 for a WC1 dict, else A0_diffraction).
    Returns dict(kind='ac_window', base=..., A0=..., u0_mas=..., w_mas=...).
    '''
    is_wc1 = isinstance(base, dict) and base.get('kind') == 'lsf_wc1dr4'
    return dict(kind='ac_window', base=base,
                A0=float(A0 if A0 is not None else DR4_AC_WINDOW['A0_wc1dr4' if is_wc1 else 'A0_diffraction']),
                u0_mas=float(u0_mas if u0_mas is not None else DR4_AC_WINDOW['u0_mas']),
                w_mas=float(w_mas if w_mas is not None else DR4_AC_WINDOW['w_mas']))


def dr4_calibrated_bias_model(d, drop_blended=False):
    '''
    DR4-calibrated pull model for one source (DR4 dict from epoch_astrometry_from_dr4): the measured WC1 profile table where supported
    (13 <= G < 16 and nu_eff inside the profile support), else the diffraction table, each with the across-scan window cut (DR4_AC_WINDOW).
    Calibration status: first look on real DR4 pairs; G < 13 uses the 1D diffraction table for 2D/gated windows, with a fitted amplitude only.
    '''
    nu, g = d.get('nu_eff'), d.get('g_mag', np.nan)
    if g is not None and np.isfinite(g) and 13.0 <= g < 16.0 and nu is not None and np.isfinite(nu) and 1.30864 <= nu <= 1.61082:
        return ac_window_bias_model(wc1dr4_bias_model(d, drop_blended=drop_blended))
    return ac_window_bias_model('lsf_diffraction')


def centroid_bias(s_mas, flux_ratio, model='lsf_diffraction', window=18, scale=1.0, deblend_above=None, lsf_wing=1.0, ac_mas=None):
    '''
    Along-scan shift (mas) of the measured centroid caused by a fainter star at projected along-scan separation s_mas (vectorized).
    flux_ratio = F_tertiary / F_inner. window = 12 or 18 samples (gaiamock: 18 for G <= 16, else 12). scale multiplies the result.
    model: 'lsf_diffraction' (default), 'lsf_gauss' (lookup tables), 'lsf_mix' ((1 - lsf_wing) * gauss + lsf_wing * diffraction; the LSF-wing
           weight is unknown until calibrated on DR4 data and can be fitted) or 'lindegren' (gaiamock.al_bias_binary with q = 0),
           or a dict from wc1dr4_bias_model (table from the measured DR4 WC1 profile; needs the star's nu_eff, optional per-observation FoV),
           or a dict from ac_window_bias_model / dr4_calibrated_bias_model (any of these times an across-scan window cut; needs ac_mas).
    deblend_above: if set (mas), the shift is zero for |s| > deblend_above (windows in which the IPD fits the two peaks separately; DR4 'multipeak').
    The tables are interpolated linearly in s and in log flux_ratio; the shift is zero for |s| > 2500 mas (the table edge), flux_ratio > 1
    uses the f = 1 column, and below f = 0.002 the shift scales in proportion to f.
    ac_mas: across-scan offset of the neighbour (mas, same shape as s); needed by an ac_window_bias_model, ignored by the other models.
    '''
    s = np.atleast_1d(np.asarray(s_mas, dtype=float))
    f = float(flux_ratio)
    if f <= 0:
        return np.zeros_like(s)
    if isinstance(model, dict) and model.get('kind') == 'ac_window':
        if ac_mas is None:
            raise ValueError('an ac_window bias model needs the across-scan offset ac_mas')
        u = np.abs(np.broadcast_to(np.asarray(ac_mas, dtype=float), s.shape))
        trans = model['A0'] * 0.5 * erfc((u - model['u0_mas']) / (np.sqrt(2.0) * model['w_mas']))
        return trans * centroid_bias(s, f, model['base'], window, scale, deblend_above, lsf_wing)
    if isinstance(model, dict):
        if model.get('kind') != 'lsf_wc1dr4':
            raise ValueError('unknown bias model dict')
        out = scale * _centroid_bias_wc1dr4(s, f, model, window)
        return out if deblend_above is None else np.where(np.abs(s) > deblend_above, 0.0, out)
    if model == 'lindegren':
        out = scale * np.array([gm.al_bias_binary(x, q=0.0, f=f) for x in s])
        return out if deblend_above is None else np.where(np.abs(s) > deblend_above, 0.0, out)
    if model == 'lsf_wc1dr4':
        raise ValueError("use bias_model=wc1dr4_bias_model(nu_eff or DR4 dict): the DR4 WC1 table needs the star's colour")
    if model == 'lsf_mix':        # (1 - wing) * Gaussian-LSF table + wing * diffraction-LSF table: the wing weight can be fitted ('lsf_wing')
        return ((1 - lsf_wing) * centroid_bias(s, f, 'lsf_gauss', window, scale, deblend_above)
                + lsf_wing * centroid_bias(s, f, 'lsf_diffraction', window, scale, deblend_above))
    if window not in (12, 18):
        raise ValueError('window must be 12 or 18 along-scan samples (gaiamock: 18 for G <= 16, else 12)')
    if model not in ('lsf_diffraction', 'lsf_gauss'):
        raise ValueError("model must be 'lsf_diffraction', 'lsf_gauss', 'lsf_mix' or 'lindegren'")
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
    '''Projection (mas) of a sky offset (x = Delta ra*, y = Delta dec; mas) on the along-scan direction at scan angle psi (rad), in gaiamock's convention.'''
    return x * np.sin(psi) + y * np.cos(psi)


def tertiary_offset(t_ast_yr, dra, ddec, pmra_rel=0.0, pmdec_rel=0.0, accra_rel=0.0, accdec_rel=0.0, jerkra_rel=0.0, jerkdec_rel=0.0):
    '''
    Tertiary position (x, y; mas) relative to the inner photocenter at times t_ast_yr (years), for polynomial relative motion.
    dra, ddec in mas; pm*_rel in mas/yr; acc*_rel in mas/yr^2; jerk*_rel in mas/yr^3.
    '''
    t = np.asarray(t_ast_yr, dtype=float)
    return (dra + pmra_rel * t + 0.5 * accra_rel * t ** 2 + jerkra_rel * t ** 3 / 6,
            ddec + pmdec_rel * t + 0.5 * accdec_rel * t ** 2 + jerkdec_rel * t ** 3 / 6)


# ---------------------------------------------------------------------------------------------------------------- Keplerian outer orbit
def keplerian_propagate(t_ast_yr, x0, y0, z0, vx0, vy0, vz0, gm):
    '''
    Propagate a bound two-body orbit from its state at t = 0 and return the sky position at times t_ast_yr.

    Sky position (x = Delta ra*, y = Delta dec; mas) at times t_ast_yr (years from the reference epoch) of a body on a bound two-body orbit, from
    its position (x0, y0, z0; mas, z along the line of sight) and velocity (vx0, vy0, vz0; mas/yr) at t = 0 relative to the other body, and
    gm = G M_total in mas^3/yr^2 (= 4 pi^2 M[Msun] parallax[mas]^3). Lagrange f and g functions (no singularity at e = 0); Kepler's
    equation solved by Newton steps safeguarded with bisection (the root lies within +- e of the mean anomaly), so it converges for any e < 1.
    Returns (x, y), or NaN arrays if the state is not bound.
    '''
    t = np.atleast_1d(np.asarray(t_ast_yr, float))
    r0v = np.array([x0, y0, z0], float); v0v = np.array([vx0, vy0, vz0], float)
    r0 = np.sqrt(r0v @ r0v); alpha = 2.0 / r0 - (v0v @ v0v) / gm            # 1 / a
    if not (gm > 0 and r0 > 0 and alpha > 0):
        return np.full(t.size, np.nan), np.full(t.size, np.nan)
    a = 1.0 / alpha; n = np.sqrt(gm / a ** 3)
    ec, es = 1.0 - r0 / a, (r0v @ v0v) / np.sqrt(gm * a)                     # e cos E0, e sin E0
    e = np.hypot(ec, es); E0 = np.arctan2(es, ec)
    M = E0 - es + n * t                                                       # mean anomaly at t (M0 = E0 - e sin E0)
    lo, hi = M - e, M + e; E = M + 0.85 * e * np.sign(np.sin(M))
    for _ in range(100):
        fval = E - e * np.sin(E) - M
        if np.max(np.abs(fval)) < 1e-13:
            break
        lo = np.where(fval < 0, E, lo); hi = np.where(fval > 0, E, hi)
        En = E - fval / (1.0 - e * np.cos(E))
        E = np.where((En > lo) & (En < hi), En, 0.5 * (lo + hi))
    dE = E - E0
    f = 1.0 - (a / r0) * (1.0 - np.cos(dE)); g = t - (dE - np.sin(dE)) / n
    return f * x0 + g * vx0, f * y0 + g * vy0


def keplerian_elements_from_state(x0, y0, z0, vx0, vy0, vz0, gm):
    '''Orbital elements of the relative orbit from the state at t = 0 (units as keplerian_propagate): dict(a_mas, ecc, period_yr, inc_deg, bound).'''
    r = np.array([x0, y0, z0], float); v = np.array([vx0, vy0, vz0], float); rn = np.sqrt(r @ r)
    alpha = 2.0 / rn - (v @ v) / gm; h = np.cross(r, v)
    e_vec = np.cross(v, h) / gm - r / rn
    out = dict(ecc=float(np.sqrt(e_vec @ e_vec)), inc_deg=float(np.degrees(np.arccos(np.clip(h[2] / np.sqrt(h @ h), -1, 1)))), bound=bool(alpha > 0))
    out.update(a_mas=float(1 / alpha) if alpha > 0 else np.inf, period_yr=float(2 * np.pi * np.sqrt((1 / alpha) ** 3 / gm)) if alpha > 0 else np.inf)
    return out


def keplerian_prior(rho_mas, parallax_mas, m_total, m3, sigma_mass_frac=0.3):
    '''
    Priors for motion='keplerian' (a BOUND tertiary) from its projected separation rho_mas (mas), the parallax (mas) and the masses (Msun).

    Gives log10 G M_total in mas^3/yr^2 from the masses and parallax (sigma from sigma_mass_frac),
    the line-of-sight offset z_rel ~ N(0, rho) and velocity vz_rel ~ N(0, v_circ(rho)) (isotropic-orbit scales), and the reflex mass fraction
    m3 / M_total (sigma from sigma_mass_frac). m_total = inner binary + tertiary. Merge the returned dict into the tertiary prior.
    '''
    gm = 4 * np.pi ** 2 * m_total * parallax_mas ** 3
    return dict(log10_gm=(np.log10(gm), sigma_mass_frac / np.log(10)), z_rel=(0.0, rho_mas), vz_rel=(0.0, np.sqrt(gm / rho_mas)),
                mass_fraction=(m3 / m_total, sigma_mass_frac * m3 / m_total))


def keplerian_relative_orbit(t_ast_yr, period, Tp, ecc, omega, inc, w, a_rel_mas, c_funcs):
    '''
    Sky position (x = Delta ra*, y = Delta dec; mas) on a Keplerian orbit of semimajor axis a_rel_mas (mas) at times t_ast_yr (years).
    Used for the tertiary's orbit relative to the inner binary and for the inner photocenter orbit (a_rel_mas = a0). period, Tp in days;
    angles in radians; same Thiele-Innes conventions as gaiamock.predict_astrometry_binary_in_terms_of_a0.
    '''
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
    Simulate Gaia epoch astrometry of a binary plus a tertiary (like gaiamock.predict_astrometry_binary_in_terms_of_a0, plus a tertiary).

    ra, dec in deg; parallax in mas; pmra, pmdec in mas/yr; period, Tp in days; omega, inc, w in radians; a0_mas in mas.
    phot_g_mean_mag is the G magnitude of the INNER binary
    (it sets the epoch errors; the tertiary adds little light at these flux ratios). parallax, pmra, pmdec refer to the triple's barycenter.
    As in gaiamock, about 10% of the scans are dropped at random, and for G < 13 an extra noise term is added (its sigma is drawn
    uniformly in 0-0.04 mas).
    window: 12 or 18 samples (default: 18 for G <= 16, else 12).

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
    u = across_scan_separation(psi, xr - x1, yr - y1)                                             # across-scan offset (used by ac_window models)
    bias = centroid_bias(s, tertiary['flux_ratio'], model=bias_model, window=window, scale=bias_scale, ac_mas=u)
    return xr, yr, xb, yb, s, bias


def add_tertiary_to_epoch_astrometry(t_ast_yr, psi, plx_factor, ast_obs, tertiary, c_funcs, photocenter_xy=(0.0, 0.0), bias_model='lsf_diffraction',
                                     window=18, bias_scale=1.0):
    '''
    Inject a tertiary into existing epoch astrometry (t_ast_yr in years, psi in rad, ast_obs in mas).

    For example real DR4 data of a source without a tertiary: adds the tertiary's centroid shift and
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
def _orbit_basis(t_ast_yr, P, phi_p, ecc, c_funcs):
    EE = gm.solve_kepler_eqn_on_array(M=2 * np.pi * t_ast_yr * 365.25 / P - phi_p, ecc=ecc, c_funcs=c_funcs)
    return np.cos(EE) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(EE)


def _design(t, psi, plx_factor, X=None, Y=None, acc=False, extra=None):
    '''design matrix; columns follow gaiamock's mu ordering (ra_off, pmra, dec_off, pmdec, parallax, B, G, A, F) [+ acc_ra, acc_dec]
    [+ extra column, e.g. the binary's reflex on a Keplerian outer orbit]'''
    sp, cp = np.sin(psi), np.cos(psi)
    cols = [sp, t * sp, cp, t * cp, plx_factor]
    if X is not None:
        cols += [X * sp, Y * sp, X * cp, Y * cp]
    if acc:                                          # acceleration of the inner photocenter (as gaiamock's 7-parameter model)
        cols += [0.5 * t ** 2 * sp, 0.5 * t ** 2 * cp]
    if acc == 'jerk':                                # plus jerk (as gaiamock's 9-parameter model and the DR4 Jerk solutions)
        cols += [t ** 3 / 6 * sp, t ** 3 / 6 * cp]
    if extra is not None:
        cols += [extra]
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
    if motion == 'keplerian' and data.get('reflex_prior') is not None:   # reflex coefficient = -m3 / M_total (last column)
        mu0, smu = data['reflex_prior']
        Rr = np.zeros((1, n_lin)); Rr[0, -1] = 1.0 / smu
        rows.append(Rr); tg.append(np.array([-mu0 / smu]))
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
_KEPLER_NAMES = ['pmra_rel', 'pmdec_rel', 'z_rel', 'vz_rel', 'log10_gm']     # motion='keplerian': state at t = 0 (with dra, ddec) and log10 G M_total


def _tertiary_path(t, d, motion):
    '''tertiary position relative to the inner binary (mas) at times t for the unpacked parameters d: polynomial motion, or a Keplerian orbit
    (motion='keplerian'; an unbound state falls back to straight-line motion, and _TertiaryModel.prior_resid adds a penalty)'''
    if motion == 'keplerian':
        x, y = keplerian_propagate(t, d['dra'], d['ddec'], d['z_rel'], d['pmra_rel'], d['pmdec_rel'], d['vz_rel'], 10 ** d['log10_gm'])
        if np.all(np.isfinite(x)):
            return x, y
        t = np.asarray(t, float)
        return d['dra'] + d['pmra_rel'] * t, d['ddec'] + d['pmdec_rel'] * t
    return tertiary_offset(t, *[d[q] for q in ['dra', 'ddec'] + _MOTION_NAMES])


class _TertiaryModel:
    '''bookkeeping for the tertiary parameters: [dra, ddec, log10 flux_ratio] + motion terms + [log10 bias_scale]'''
    def __init__(self, prior, motion, fit_bias_scale, prior_epoch_yr):
        self.motion, self.fit_scale, self.t_prior = motion, fit_bias_scale, prior_epoch_yr
        mnames = _KEPLER_NAMES if motion == 'keplerian' else _MOTION_NAMES[:_MOTION_NPAR[motion]]
        if motion == 'keplerian' and 'log10_gm' not in prior:
            raise ValueError("motion='keplerian' needs a prior 'log10_gm' (G M_total in mas^3/yr^2); see keplerian_prior")
        self.names = ['dra', 'ddec', 'log10_flux_ratio'] + mnames + (['log10_bias_scale'] if fit_bias_scale else []) \
                     + (['dplx'] if 'dplx' in prior else []) + (['lsf_wing'] if 'lsf_wing' in prior else [])
        def get(k, default):
            v = prior.get(k, default)
            return (float(v[0]), None if v[1] is None else float(v[1])) if isinstance(v, (tuple, list)) else (float(v), None)
        p = {'dra': get('dra', None), 'ddec': get('ddec', None)}
        fr = get('flux_ratio', None)
        p['log10_flux_ratio'] = (np.log10(fr[0]), None if fr[1] is None else (np.inf if not np.isfinite(fr[1]) else fr[1] / (fr[0] * np.log(10))))
        for k in _MOTION_NAMES:
            p[k] = get(k, (0.0, np.inf))
        if motion == 'keplerian':
            p['log10_gm'] = get('log10_gm', None)
            rho = float(np.hypot(p['dra'][0], p['ddec'][0]))
            p['z_rel'] = get('z_rel', (0.0, max(rho, 1.0)))
            p['vz_rel'] = get('vz_rel', (0.0, np.sqrt(10 ** p['log10_gm'][0] / max(rho, 1.0))))
        p['log10_bias_scale'] = get('log10_bias_scale', (0.0, np.inf))
        p['dplx'] = get('dplx', (0.0, None))
        p['lsf_wing'] = get('lsf_wing', (1.0, None))
        self.prior = [p[n] for n in self.names]
        self.free = np.array([s is None or s > 0 for (_, s) in self.prior]) & np.array([s is not None for (_, s) in self.prior])
        self.p0 = np.array([m for (m, _) in self.prior])

    def unpack(self, p):
        d = dict(zip(self.names, p)); d.setdefault('log10_bias_scale', 0.0); d.setdefault('dplx', 0.0); d.setdefault('lsf_wing', 1.0)
        for k in _MOTION_NAMES + ['z_rel', 'vz_rel']: d.setdefault(k, 0.0)
        return d

    def prior_resid(self, p):
        '''Gaussian priors as pseudo-residuals; position priors apply at the prior epoch (imaging epoch) through the motion model'''
        d = self.unpack(p); r = []
        for i, (n, (m, s)) in enumerate(zip(self.names, self.prior)):
            if s is None or not np.isfinite(s) or not self.free[i]:
                continue
            v = p[i]
            if n in ('dra', 'ddec') and self.t_prior is not None:
                x, y = _tertiary_path(np.atleast_1d(self.t_prior), d, self.motion); v = float(x[0] if n == 'dra' else y[0])
            r.append((v - m) / s)
        if self.motion == 'keplerian':                # bound orbit: penalty if the state at t = 0 is unbound (1/a <= 0)
            rv = np.array([d['dra'], d['ddec'], d['z_rel']]); vv = np.array([d['pmra_rel'], d['pmdec_rel'], d['vz_rel']])
            alpha = 2.0 / max(np.sqrt(rv @ rv), 1e-9) - (vv @ vv) / 10 ** d['log10_gm']
            r.append(0.0 if alpha > 0 else 1e3 * (1.0 - alpha * np.sqrt(rv @ rv)))
        return np.array(r)


def _tertiary_bias(p, tm, data, bias_model, window, xy1=(0.0, 0.0)):
    d = tm.unpack(p)
    xr, yr = _tertiary_path(data['t'], d, tm.motion)
    s = along_scan_separation(data['psi'], xr - xy1[0], yr - xy1[1]) + d['dplx'] * data['pf']      # dplx: parallax difference (background star)
    u = across_scan_separation(data['psi'], xr - xy1[0], yr - xy1[1])                              # across-scan offset (used by ac_window models)
    b = centroid_bias(s, 10 ** d['log10_flux_ratio'], model=bias_model, window=window, scale=10 ** d['log10_bias_scale'], deblend_above=data.get('deblend_above'),
                      lsf_wing=d['lsf_wing'], ac_mas=u)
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
            n_lin = 9 + (0 if not acc else 4 if acc == 'jerk' else 2) + (1 if tm.motion == 'keplerian' else 0)
            R, _ = _lin_prior(n_lin, orbit, acc, data, tm.unpack(p), tm.motion)
            return np.full(len(t) + (0 if R is None else len(R)) + len(tm.prior_resid(p)), 1e6)
        X, Y = _orbit_basis(t, P, phi_p, ecc, c_funcs)
    else:
        X = Y = None
    bias = _tertiary_bias(p, tm, data, bias_model, window, data.get('xy1', (0.0, 0.0)) if orbit else (0.0, 0.0))
    M = _design(t, psi, pf, X, Y, acc, _reflex_column(p, tm, data))
    mu, r = _linear_solve(M, obs - bias, err, *_lin_prior(M.shape[1], orbit, acc, data, tm.unpack(p), tm.motion))
    res = np.concatenate([r, tm.prior_resid(p)])
    if return_all:
        xy1 = (mu[5] * X + mu[6] * Y, mu[7] * X + mu[8] * Y) if orbit else (0.0, 0.0)
        i0 = 9 if orbit else 5
        return res, mu, bias, p, xy1, M[:, i0:] @ mu[i0:]          # last: acceleration / reflex term of the inner photocenter
    return res


def _reflex_column(p, tm, data):
    '''motion='keplerian': along-scan projection of the tertiary's relative orbit; its coefficient is -m3 / M_total (the binary's reflex)'''
    if tm.motion != 'keplerian':
        return None
    xr, yr = _tertiary_path(data['t'], tm.unpack(p), tm.motion)
    return along_scan_separation(data['psi'], xr, yr)


_NO_TERTIARY = dict(dra=(0.0, None), ddec=(0.0, None), flux_ratio=(1e-9, None))     # prior of an orbit fit without any neighbor light


def _check_epoch_arrays(t_ast_yr, psi, plx_factor, ast_obs, ast_err):
    '''raise a clear ValueError for malformed epoch arrays instead of failing deep inside the fit'''
    arrays = [np.asarray(a, float) for a in (t_ast_yr, psi, plx_factor, ast_obs, ast_err)]
    names = ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err')
    for name, a in zip(names, arrays):
        if a.ndim != 1 or not np.all(np.isfinite(a)):
            raise ValueError(f'{name} must be a finite one-dimensional array')
    if len({len(a) for a in arrays}) != 1 or len(arrays[0]) == 0:
        raise ValueError('t_ast_yr, psi, plx_factor, ast_obs and ast_err must have the same nonzero length')
    if np.any(arrays[4] <= 0):
        raise ValueError('ast_err must be positive (mas)')


def _check_tertiary_prior(prior):
    '''raise a clear ValueError for an incomplete neighbor prior; tertiary_prior=None means no neighbor'''
    missing = [k for k in ('dra', 'ddec', 'flux_ratio') if k not in prior]
    if missing:
        raise ValueError('tertiary_prior needs ' + ', '.join(missing) + ' as (value, sigma); use tertiary_prior=None for a binary without a neighbor')
    fr = prior['flux_ratio']
    value = fr[0] if isinstance(fr, (tuple, list)) else fr
    if not np.isfinite(value) or value <= 0:
        raise ValueError('flux_ratio must be > 0 (F_neighbor / F_binary); use tertiary_prior=None for a binary without a neighbor')


def _window_for(d, window):
    '''window samples: the caller's value, else from the DR4 dict's G magnitude (12 for G > 16, else 18, as gaiamock), else 18'''
    if window is not None:
        return window
    g = d.get('g_mag', np.nan) if isinstance(d, dict) else np.nan
    return 12 if (g is not None and np.isfinite(g) and g > 16) else 18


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
                                       bias_model='lsf_diffraction', window=None, fit_bias_scale=False, prior_epoch_yr=None, orbit=True,
                                       L=np.array([10, 0, 0]), U=np.array([1e4, 2 * np.pi, 0.99]), optimizer='periodogram_multistart',
                                       n_iter=4, binned=None, init=None, deblend_above=None, no_shift='auto', acc_prior=None, coupling=None, refine_start=True,
                                       drop_blended=False, verbose=False):
    '''
    Fit gaiamock-style epoch astrometry with a photocenter orbit (orbit=True; 12 parameters as in gaiamock) or a single-star model
    (orbit=False; 5 parameters), plus a marginally resolved tertiary whose light biases the along-scan centroid.
    Array input as gaiamock: t_ast_yr (years from the reference epoch), psi (rad), plx_factor, ast_obs and ast_err (mas).
    DR4 input: pass the dict from epoch_astrometry_from_dr4 as the first argument, e.g. fit_orbital_solution_with_tertiary(dr4, c_funcs, prior);
    then binned follows the dict and no_shift='auto' uses its multipeak flags (override with an array, or no_shift=False for no flags);
    drop_blended=True removes 'blended' transits (default: keep them; they are the windows that contain the neighbour).

    tertiary_prior: None = no neighbor (a plain orbit fit, as gaiamock's 12-parameter model); otherwise a
                    dict of (value, sigma) pairs. sigma = None fixes a parameter; sigma = np.inf leaves it free (flat prior):
        'dra', 'ddec'    tertiary offset from the inner photocenter (mas), at prior_epoch_yr (years from the Gaia reference epoch;
                         None = the reference epoch), e.g. from a Gaia 2D reconstruction or high-resolution imaging
        'flux_ratio'     F_tertiary / F_inner in G (sigma in the same units); e.g. from a measured Delta G or a main-sequence assumption
        optional motion priors 'pmra_rel', 'pmdec_rel' (mas/yr), 'accra_rel', 'accdec_rel' (mas/yr^2), 'jerkra_rel', 'jerkdec_rel'
                         (mas/yr^3); default free
        optional 'dplx' = parallax of the tertiary minus that of the binary (mas). Leave it out for a bound star (= 0). Give e.g. (0, np.inf)
                         to fit it: a background star has dplx ~ -parallax, so the fit tells a bound star from a background one.
    deblend_above: zero the centroid shift for |s| > deblend_above mas (two-peak windows that the IPD separates)
    no_shift: boolean array (one per observation); True = no centroid shift for that observation, e.g. DR4 transits with multipeak = True
              (pass epoch_astrometry_from_dr4(...)['multipeak']). Optional prior key 'lsf_wing' = (value, sigma) fits the LSF-wing weight of
              bias_model='lsf_mix'.
    motion: 'none' | 'linear' | 'quadratic' | 'cubic'   relative motion of the tertiary as a polynomial in time (see expected_relative_motion)
            'keplerian'   a bound Keplerian outer orbit: the tertiary's state at the reference epoch (dra, ddec, z_rel; pmra_rel, pmdec_rel,
                          vz_rel) and log10 G M_total (mas^3/yr^2, prior required) define its orbit; the binary's reflex is the same orbit times
                          -m3/M_total (one linear parameter; optional prior 'mass_fraction' = (m3/M_total, sigma)). Use when the outer period is not
                          >> the time span (polynomials fail below ~15-50 yr). bary_acc is ignored. Priors: keplerian_prior.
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
    window: 12 or 18 samples (gaiamock: 18 for G <= 16, else 12); None = from the DR4 dict's G magnitude, else 18. binned: True = one value per transit (default; errors are scaled to
            the unbinned goodness of fit as in gaiamock), False = one value per CCD. L, U: bounds on (P [days], phi_p [rad], ecc) for the
            period search; optimizer is passed to gaiamock.fit_orbital_solution_nonlinear; n_iter = number of (a)/(b) cycles below.

    Algorithm: alternate (a) gaiamock's global (P, phi_p, ecc) search on the data with the current tertiary pull removed and (b) a fit of
    the tertiary parameters at fixed (P, phi_p, ecc); then (c) a joint least-squares polish of all nonlinear parameters. The linear
    parameters are solved at every search step. For a neighbour affecting the orbit, a final bounded fit evaluates the
    stellar separation and centroid shift at each trial orbit. Uncertainties from the Jacobian of all
    parameters (linear + nonlinear), scaled by the goodness of fit as in gaiamock.get_uncertainties_at_best_fit_binary_solution
    (with its binned-to-unbinned rescaling when binned=True).

    Returns a dict:
        'theta'          gaiamock order (ra_off, dec_off, parallax, pmra, pmdec, period, ecc, phi_p, A, B, F, G); orbit=False: first 5.
                         Usable with gaiamock.plot_residuals on 'ast_obs_corrected' (with bary_acc or motion='keplerian': on corrected_data).
        'errors'         1-sigma uncertainties of theta;  'a0_mas', 'sigma_a0_mas', 'inc_deg', 'error_scale', 'nonlinear' = (P, phi_p, ecc)
                         (orbit=True); 'period_at_bound' (P within 1 % of the search limits L, U: not a measurement) and
                         'partial_orbit' (P longer than the data span: P, e and a0 strongly degenerate)
        'tertiary'       fitted tertiary parameters and errors;  'bary_acc' (if fitted)
        'chi2', 'chi2_prior', 'nu', 'n_par', 'F2', 'covariance', 'residuals_mas' (data - model, mas),
        'ast_obs_corrected' (= ast_obs - fitted tertiary pull), 'bias', 'init' (start for a later fit)
        motion='keplerian' also: 'mass_fraction' (value, error), 'reflex_term' (mas), 'outer_orbit' (keplerian_elements_from_state)
    '''
    if isinstance(t_ast_yr, dict):                       # DR4 dict: positional (dict, c_funcs, prior) shift by four places
        if c_funcs is None:
            c_funcs, tertiary_prior = psi, plx_factor
        window = _window_for(t_ast_yr, window)
        (t_ast_yr, psi, plx_factor, ast_obs, ast_err), no_shift, b = _dr4_unpack(t_ast_yr, no_shift, drop_blended)
        binned = b if binned is None else binned
    elif isinstance(no_shift, str) or no_shift is False:
        no_shift = None
    binned = True if binned is None else binned
    window = 18 if window is None else window
    _check_epoch_arrays(t_ast_yr, psi, plx_factor, ast_obs, ast_err)
    if tertiary_prior is None:
        tertiary_prior = _NO_TERTIARY
    _check_tertiary_prior(tertiary_prior)
    if motion == 'keplerian':
        bary_acc = False                                  # the reflex on the Keplerian outer orbit replaces the polynomial acceleration
    if refine_start is True and orbit and init is None:   # start both from the prior and from the refined tertiary; keep the better fit
        args = dict(t_ast_yr=t_ast_yr, psi=psi, plx_factor=plx_factor, ast_obs=ast_obs, ast_err=ast_err, c_funcs=c_funcs, tertiary_prior=tertiary_prior,
                    motion=motion, bary_acc=bary_acc, bias_model=bias_model, window=window, fit_bias_scale=fit_bias_scale, prior_epoch_yr=prior_epoch_yr,
                    orbit=orbit, L=L, U=U, optimizer=optimizer, n_iter=n_iter, binned=binned, init=init, deblend_above=deblend_above, no_shift=no_shift,
                    acc_prior=acc_prior, coupling=coupling, verbose=verbose)
        fa = fit_orbital_solution_with_tertiary(refine_start=False, **args)
        fb = fit_orbital_solution_with_tertiary(refine_start='only', **args)
        return fb if fb['chi2'] + fb['chi2_prior'] < fa['chi2'] + fa['chi2_prior'] else fa
    data = dict(t=np.asarray(t_ast_yr, float), psi=np.asarray(psi, float), pf=np.asarray(plx_factor, float), obs=np.asarray(ast_obs, float), err=np.asarray(ast_err, float),
                deblend_above=deblend_above, no_shift=None if no_shift is None else np.asarray(no_shift, bool), acc_prior=acc_prior, coupling=coupling,
                reflex_prior=tertiary_prior.get('mass_fraction') if motion == 'keplerian' else None)
    tm = _TertiaryModel(tertiary_prior, motion, fit_bias_scale, prior_epoch_yr)
    p = tm.p0.copy(); fr = tm.free; nl = np.array([]); data['xy1'] = (0.0, 0.0)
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
        sub = fr & np.isin(tm.names, ['dra', 'ddec', 'log10_flux_ratio', 'pmra_rel', 'pmdec_rel'])
        if sub.any():
            def fun0(q):
                pp = p.copy(); pp[sub] = q
                return _model_resid(pp[fr], tm, pp, data, c_funcs, bias_model, window, False, bary_acc)
            p[sub] = least_squares(fun0, p[sub], method='trf', x_scale='jac', diff_step=1e-3).x
    chi2_of = lambda nlq: float(np.sum(_model_resid(np.concatenate([nlq, p[fr]]), tm, p, data, c_funcs, bias_model, window, orbit, bary_acc) ** 2))
    acc_term = np.zeros(len(data['t']))
    if orbit and (bary_acc or motion == 'keplerian'):   # starting acceleration (jerk) or reflex of the inner photocenter from a fit without an orbit
        acc_term = _model_resid(p[fr], tm, p, data, c_funcs, bias_model, window, False, bary_acc, return_all=True)[5]
    for it in range(n_iter if orbit else 1):
        if orbit:   # (a) global orbit search (gaiamock's C optimizer has no acceleration terms) on the data with the current tertiary pull
                    #     and the current acceleration/jerk of the inner photocenter removed
            bias = _tertiary_bias(p, tm, data, bias_model, window, data['xy1'])
            cand = np.array(gm.fit_orbital_solution_nonlinear(data['t'], data['psi'], data['pf'], data['obs'] - bias - acc_term, data['err'], c_funcs, L=L, U=U, optimizer=optimizer), float)
            if len(nl) == 0 or chi2_of(cand) < chi2_of(nl):    # keep the better of the new global solution and the current one
                nl = cand
            _, _, _, _, data['xy1'], extra = _model_resid(np.concatenate([nl, p[fr]]), tm, p, data, c_funcs, bias_model, window, orbit, bary_acc,
                                                              return_all=True)
            if bary_acc or motion == 'keplerian':
                acc_term = extra
        if fr.any():  # (b) tertiary parameters at fixed orbit
            fun = lambda q: _model_resid(np.concatenate([nl, q]), tm, p, data, c_funcs, bias_model, window, orbit, bary_acc)
            p[fr] = least_squares(fun, p[fr], method='trf', x_scale='jac', diff_step=1e-3).x
        if verbose:
            print('iteration', it, 'orbit', np.round(nl, 4), 'tertiary', dict(zip(np.array(tm.names)[fr], np.round(p[fr], 3))))
    # (c) joint polish of all nonlinear parameters (inner-orbit term refreshed between the two passes)
    x0 = np.concatenate([nl, p[fr]])
    lo = np.concatenate([[L[0], -np.inf, L[2]] if orbit else [], np.full(fr.sum(), -np.inf)]); hi = np.concatenate([[U[0], np.inf, min(U[2], 0.99)] if orbit else [], np.full(fr.sum(), np.inf)])
    for _ in range(2):
        fun = lambda q: _model_resid(q, tm, p, data, c_funcs, bias_model, window, orbit, bary_acc)
        # With a fixed neighbor and no orbit, only linear parameters remain.
        if x0.size:
            x0 = least_squares(fun, np.clip(x0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), method='trf', x_scale='jac', diff_step=1e-5).x
        if orbit:
            data['xy1'] = _model_resid(x0, tm, p, data, c_funcs, bias_model, window, orbit, bary_acc, return_all=True)[4]
    _, mu, _, p, _, _ = _model_resid(x0, tm, p, data, c_funcs, bias_model, window, orbit, bary_acc, return_all=True)
    n_lin = len(mu)

    def full_resid(q, return_bias=False):
        nlq, linq, terq = q[:k], q[k:k + n_lin], q[k + n_lin:]
        pp = p.copy(); pp[fr] = terq
        X, Y = _orbit_basis(data['t'], *nlq, c_funcs) if orbit else (None, None)
        xy1 = (linq[5] * X + linq[6] * Y, linq[7] * X + linq[8] * Y) if orbit else (0.0, 0.0)
        b = _tertiary_bias(pp, tm, data, bias_model, window, xy1)
        Mq = _design(data['t'], data['psi'], data['pf'], X, Y, bary_acc, _reflex_column(pp, tm, data))
        R, tg = _lin_prior(Mq.shape[1], orbit, bary_acc, data, tm.unpack(pp), motion)
        residual = np.concatenate([(data['obs'] - b - Mq @ linq) / data['err'], [] if R is None else tg - R @ linq, tm.prior_resid(pp)])
        return (residual, b) if return_bias else residual

    q0 = np.concatenate([x0[:k], mu, p[fr]])
    has_blended_visits = data['no_shift'] is None or not data['no_shift'].all()
    if orbit and tertiary_prior is not _NO_TERTIARY and has_blended_visits:
        # The four sky-orbit coefficients also enter the light shift. They
        # cease to be linear once the trial photocentre moves with the orbit.
        lower = np.concatenate([lo[:k], np.full(n_lin, -np.inf), lo[k:]])
        upper = np.concatenate([hi[:k], np.full(n_lin, np.inf), hi[k:]])
        final = least_squares(full_resid, q0, bounds=(lower, upper), x_scale='jac')
        if not final.success:
            raise RuntimeError('Coupled orbit and centroid fit did not converge: ' + final.message)
        q0 = final.x
        x0 = np.concatenate([q0[:k], q0[k + n_lin:]])
        mu = q0[k:k + n_lin]
        p[fr] = q0[k + n_lin:]
    res, bias = full_resid(q0, return_bias=True)
    n = len(data['t']); chi2 = float(np.sum(res[:n] ** 2)); npar = n_lin + len(x0) - _n_coupled(motion, bary_acc, coupling); nu = n - npar
    J = np.zeros((len(res), len(q0)))
    for i in range(len(q0)):
        h = 1e-7 * q0[0] if (orbit and i == 0) else 1e-6 * max(1.0, abs(q0[i]))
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
        if nu < 1:                                        # no degrees of freedom: no goodness-of-fit scaling, F2 undefined
            cc, F2 = 1.0, np.nan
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
    if motion == 'keplerian':                         # reflex coefficient -> mass fraction; outer orbital elements from the state at t = 0
        out['mass_fraction'] = (float(-mu[-1]), float(lin_sig[-1]))
        out['reflex_term'] = _reflex_column(p, tm, data) * mu[-1]           # the binary's fitted reflex along the scan (mas)
        dk = tm.unpack(p)
        out['outer_orbit'] = keplerian_elements_from_state(dk['dra'], dk['ddec'], dk['z_rel'], dk['pmra_rel'], dk['pmdec_rel'], dk['vz_rel'], 10 ** dk['log10_gm'])
    ter = tm.unpack(p); ter_err = dict(zip(np.array(tm.names)[fr], ter_sig))
    ter['flux_ratio'] = 10 ** ter['log10_flux_ratio']; ter['flux_ratio_err'] = ter['flux_ratio'] * np.log(10) * ter_err.get('log10_flux_ratio', 0.0)
    out['tertiary'] = dict(values=ter, errors=ter_err, free=list(np.array(tm.names)[fr]), motion=motion)
    out['init'] = dict(orbit=tuple(x0[:3]) if orbit else None, tertiary={n: v for n, v in zip(tm.names, p)})
    if orbit:
        out['nonlinear'] = np.array(x0[:3])       # (P, phi_p, ecc): the theta_array that gaiamock.plot_residuals expects
        # warnings for a reported orbit: a period at the search limit is not a measurement; a period longer than the data span
        # (a partial orbit) leaves P, e and a0 strongly degenerate, so passing quality cuts does not make the orbit reliable
        out['period_at_bound'] = bool(x0[0] < 1.01 * L[0] or x0[0] > 0.99 * U[0])
        out['partial_orbit'] = bool(x0[0] / 365.25 > np.ptp(data['t']))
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
    Array input only (no DR4 dict): pass no_shift as a boolean array (e.g. the DR4 dict's 'multipeak') or None. The fit must have an orbit.
    motion='keplerian' is supported (the binary's reflex column and its mass-fraction prior are part of the marginalized linear model).
    Returns dict(names, samples (n x ndim), a0, period, ecc (n), thiele_innes (n x 4: A, B, F, G drawn per sample, for posterior orbits),
    motion, acceptance, a0_q (16, 50, 84 percentiles), period_q, tau_max (longest emcee autocorrelation time, steps), n_per_tau = kept steps /
    tau_max; aim for >~ 50); for motion='keplerian' also mass_fraction, outer_period_yr, outer_ecc, outer_a_mas (n each), tertiary_names and
    tertiary_fixed (all tertiary values at the fit, for plot_posterior_orbits).
    '''
    import emcee
    if motion == 'keplerian':
        bary_acc = False
    cc = fit.get('error_scale', 1.0) if error_scale is None else error_scale
    data = dict(t=np.asarray(t_ast_yr, float), psi=np.asarray(psi, float), pf=np.asarray(plx_factor, float), obs=np.asarray(ast_obs, float),
                err=cc * np.asarray(ast_err, float), deblend_above=deblend_above, no_shift=None if no_shift is None or no_shift is False else np.asarray(no_shift, bool),
                acc_prior=acc_prior, coupling=coupling, xy1=(0.0, 0.0), reflex_prior=tertiary_prior.get('mass_fraction') if motion == 'keplerian' else None)
    tm = _TertiaryModel(tertiary_prior, motion, fit_bias_scale, prior_epoch_yr)
    p = np.array([fit['init']['tertiary'][n] for n in tm.names], float); fr = tm.free
    theta0 = np.concatenate([np.asarray(fit['init']['orbit'], float), p[fr]])

    def solve(theta):
        P, phi_p, ecc = theta[:3]
        pp = p.copy(); pp[fr] = theta[3:]
        X, Y = _orbit_basis(data['t'], P, phi_p, ecc, c_funcs)
        M = _design(data['t'], data['psi'], data['pf'], X, Y, bary_acc, _reflex_column(pp, tm, data))
        R, tg = _lin_prior(M.shape[1], True, bary_acc, data, tm.unpack(pp), motion)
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
    a0 = np.empty(len(chain)); abfg = np.empty((len(chain), 4)); mass_fraction = np.full(len(chain), np.nan); outer = []
    names = ['period', 'phi_p', 'ecc'] + list(np.array(tm.names)[fr])
    for i, th in enumerate(chain):
        mu, AtA, _, _ = solve(th)
        draw = rng.multivariate_normal(mu, np.linalg.inv(AtA))
        B, G, A_, F = draw[5:9]
        a0[i] = gm.get_Campbell_elements(A_, B, F, G)[0]; abfg[i] = (A_, B, F, G)
        if motion == 'keplerian':
            mass_fraction[i] = -draw[-1]
            pp = p.copy(); pp[fr] = th[3:]; dk = tm.unpack(pp)
            outer.append(keplerian_elements_from_state(dk['dra'], dk['ddec'], dk['z_rel'], dk['pmra_rel'], dk['pmdec_rel'], dk['vz_rel'], 10 ** dk['log10_gm']))
    q = lambda v: np.percentile(v, [16, 50, 84])
    tau = sampler.get_autocorr_time(discard=burn, quiet=True)          # chain length should be >~ 50 tau
    out = dict(names=names, samples=chain, a0=a0, period=chain[:, 0], ecc=chain[:, 2], thiele_innes=abfg, motion=motion,
               acceptance=float(np.mean(sampler.acceptance_fraction)), a0_q=q(a0), period_q=q(chain[:, 0]), tau_max=float(np.max(tau)),
               n_per_tau=float((n_steps - burn) / np.max(tau)))
    if motion == 'keplerian':
        out.update(mass_fraction=mass_fraction, outer_period_yr=np.array([o['period_yr'] for o in outer]), outer_ecc=np.array([o['ecc'] for o in outer]),
                   outer_a_mas=np.array([o['a_mas'] for o in outer]), tertiary_names=list(tm.names), tertiary_fixed=dict(zip(tm.names, p)))
    return out


def keplerian_starts(values, gm, n_grid=(0.5, 1.0, 2.0)):
    '''
    Starting states for motion='keplerian' from a polynomial fit's tertiary values (dra, ddec, pmra_rel, pmdec_rel and, if fitted, accra_rel,
    accdec_rel, jerkra_rel, jerkdec_rel) and G M_total (mas^3/yr^2). For a = -G M r / r^3 the sky acceleration gives the 3D distance
    r = (G M rho / |a_sky|)^(1/3), so z = +-sqrt(r^2 - rho^2); the sky jerk gives r.v, so vz = (r.v - x vx - y vy) / z. Both signs of z are returned
    (they give the same sky path to first order), plus z = +-n * rho with vz = 0 as fallbacks. Returns a list of tertiary init dicts.
    '''
    x, y = values['dra'], values['ddec']; vx, vy = values.get('pmra_rel', 0.0), values.get('pmdec_rel', 0.0)
    rho = max(np.hypot(x, y), 1e-3); base = {k: values[k] for k in ('dra', 'ddec', 'log10_flux_ratio') if k in values}
    base.update(pmra_rel=vx, pmdec_rel=vy, log10_gm=np.log10(gm))
    starts = []
    ax, ay = values.get('accra_rel', 0.0), values.get('accdec_rel', 0.0)
    a_sky = np.hypot(ax, ay)
    if a_sky > 0:
        r = max((gm * rho / a_sky) ** (1 / 3), 1.001 * rho); z = np.sqrt(r ** 2 - rho ** 2)
        jx, jy = values.get('jerkra_rel', 0.0), values.get('jerkdec_rel', 0.0)
        rv = ((jx + gm * vx / r ** 3) * x + (jy + gm * vy / r ** 3) * y) * r ** 5 / (3 * gm * rho ** 2) if (jx or jy) else x * vx + y * vy
        vz = (rv - x * vx - y * vy) / z if z > 1e-3 * rho else 0.0
        starts += [dict(base, z_rel=z, vz_rel=vz), dict(base, z_rel=-z, vz_rel=-vz)]
    for k in n_grid:
        starts += [dict(base, z_rel=k * rho, vz_rel=0.0), dict(base, z_rel=-k * rho, vz_rel=0.0)]
    return starts


def keplerian_circular_starts(dra, ddec, gm, base=None, z_fracs=(-2.5, -1.0, -0.3, 0.3, 1.0, 2.5), n_dir=12):
    '''Starting states for motion='keplerian' on circular orbits through the sky position (dra, ddec; mas), for gm = G M_total in mas^3/yr^2.
    Line-of-sight offsets z = z_fracs * rho and n_dir velocity
    directions perpendicular to the radius, at the circular speed sqrt(G M / r). For outer periods comparable to or shorter than the time span,
    where a polynomial fit is no useful start. base: extra entries (e.g. log10_flux_ratio) copied into every start. Returns a list of dicts.'''
    rho = max(np.hypot(dra, ddec), 1e-3); out = []
    for zf in z_fracs:
        r = np.array([dra, ddec, zf * rho]); rn = np.sqrt(r @ r); rh = r / rn
        u = np.cross(rh, [0.0, 0.0, 1.0]); u /= np.sqrt(u @ u); w = np.cross(rh, u); vc = np.sqrt(gm / rn)
        for th in np.linspace(0, 2 * np.pi, n_dir, endpoint=False):
            v = vc * (np.cos(th) * u + np.sin(th) * w)
            out.append(dict(base or {}, dra=dra, ddec=ddec, z_rel=r[2], pmra_rel=v[0], pmdec_rel=v[1], vz_rel=v[2], log10_gm=np.log10(gm)))
    return out


def fit_keplerian_outer_orbit(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, start_fit, n_full=3, **kw):
    '''
    Fit motion='keplerian' from several starting states: keplerian_starts (from a polynomial fit start_fit, ideally one with the tertiary's
    acceleration and jerk, e.g. the cascade's 'cubic/jerk') and keplerian_circular_starts (circular orbits through the prior position, for outer
    periods comparable to the time span). Each start is screened by a short fit of the tertiary terms at start_fit's inner orbit; full fits run
    from the n_full best. tertiary_prior must contain
    'log10_gm' (see keplerian_prior). Arrays as in fit_orbital_solution_with_tertiary; kw is passed to it.
    Returns the fit with the lowest chi2 + chi2_prior (key 'n_starts' added).
    '''
    gm = 10 ** tertiary_prior['log10_gm'][0]; vals = start_fit['tertiary']['values']
    starts = keplerian_starts(vals, gm) + keplerian_circular_starts(tertiary_prior['dra'][0], tertiary_prior['ddec'][0], gm,
                                                                    base=dict(log10_flux_ratio=vals['log10_flux_ratio']))
    # screen: fit only the tertiary terms at the start fit's inner orbit (cheap), then run the full fit from the n_full best starts
    scores = [_screen_keplerian_start(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, start_fit['init']['orbit'], st, **kw) for st in starts]
    best = None
    for i in np.argsort([sc for sc, _ in scores])[:n_full]:
        f = fit_orbital_solution_with_tertiary(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, motion='keplerian',
                                               init=dict(orbit=start_fit['init']['orbit'], tertiary=scores[i][1]), **kw)
        if best is None or f['chi2'] + f['chi2_prior'] < best['chi2'] + best['chi2_prior']:
            best = f
    best['n_starts'] = len(starts)
    return best


def _screen_keplerian_start(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, orbit, start, bias_model='lsf_diffraction', window=18,
                            fit_bias_scale=False, prior_epoch_yr=None, deblend_above=None, no_shift=None, max_nfev=150, **ignored):
    '''chi2 + chi2_prior after a short least-squares fit of the Keplerian tertiary terms at a FIXED inner orbit; returns (score, fitted start)'''
    data = dict(t=np.asarray(t_ast_yr, float), psi=np.asarray(psi, float), pf=np.asarray(plx_factor, float), obs=np.asarray(ast_obs, float),
                err=np.asarray(ast_err, float), deblend_above=deblend_above, no_shift=None if no_shift is None or no_shift is False else np.asarray(no_shift, bool),
                xy1=(0.0, 0.0), reflex_prior=tertiary_prior.get('mass_fraction'))
    tm = _TertiaryModel(tertiary_prior, 'keplerian', fit_bias_scale, prior_epoch_yr); p = tm.p0.copy(); fr = tm.free
    for i, nme in enumerate(tm.names):
        if fr[i] and nme in start:
            p[i] = start[nme]
    nl = np.asarray(orbit, float)
    fun = lambda q: _model_resid(np.concatenate([nl, q]), tm, p, data, c_funcs, bias_model, window, True, False)
    q = least_squares(fun, p[fr], method='trf', x_scale='jac', diff_step=1e-3, max_nfev=max_nfev).x
    p[fr] = q
    return float(np.sum(fun(q) ** 2)), {n: v for n, v in zip(tm.names, p)}


def fit_tertiary_cascade(t_ast_yr, psi=None, plx_factor=None, ast_obs=None, ast_err=None, c_funcs=None, tertiary_prior=None,
                         models=(('none', False), ('linear', False), ('linear', True), ('quadratic', True), ('quadratic', 'jerk'), ('cubic', 'jerk')),
                         include_no_tertiary=True, background=False, background_margin=10.0, selection='bic', dchi2_threshold=20.0, dbic_max=10.0,
                         drop_blended=False, verbose=False, **kw):
    '''
    Fit a sequence of orbit + tertiary models and select one (by BIC by default).
    tertiary_prior=None: no neighbor; only the orbit models without neighbor light are fitted (orbit, + acceleration, + jerk).

    Arrays as in fit_orbital_solution_with_tertiary; kw (e.g. window, bias_model, acc_prior, coupling, refine_start) is passed to every fit
    (the Keplerian and background models leave out acc_prior and coupling).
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
    With 'log10_gm' in tertiary_prior (see keplerian_prior), a 'keplerian/False' model (Keplerian outer orbit, fit_keplerian_outer_orbit) is added,
    started from the best polynomial model with the tertiary's acceleration; it is selected by BIC like the others.
    With coupling=(k, sigma_k) in kw (bound tertiary), models whose inner-binary acceleration/jerk has no matching tertiary curvature/jerk
    ('linear/True', 'quadratic/jerk') are skipped; 'quadratic/True' and 'cubic/jerk' are then coupled and cost no extra parameters.
    DR4 input: fit_tertiary_cascade(dr4_dict, c_funcs, prior, ...) with the dict from epoch_astrometry_from_dr4; its multipeak flags are used as
    no_shift and its binning as binned, unless no_shift (array, or False for none) / binned are given; drop_blended as in the single fit.
    Model-choice systematic (added to selected_fit): 'a0_model_average' and 'sigma_a0_model_average' (BIC weights exp(-dBIC/2) over all orbital
    models; the error includes the spread between models), 'a0_range_within_dbic' and 'models_within_dbic' (models with dBIC < dbic_max).
    Every orbital fit gets a 'bic' entry. Returns (selected_fit, selected_key, dict of all fits). For a far tertiary the simplest model is usually kept; for a close, bound one the
    motion and acceleration terms are needed (see expected_relative_motion).
    '''
    if isinstance(t_ast_yr, dict):
        if c_funcs is None:
            c_funcs, tertiary_prior = psi, plx_factor
        kw['window'] = _window_for(t_ast_yr, kw.get('window'))
        (t_ast_yr, psi, plx_factor, ast_obs, ast_err), ns, b = _dr4_unpack(t_ast_yr, kw.get('no_shift', 'auto'), drop_blended)
        kw['no_shift'] = ns; kw.setdefault('binned', b)
    if tertiary_prior is None:             # no neighbor: only the orbit models without neighbor light (gaiamock's models)
        tertiary_prior, models, include_no_tertiary, background = _NO_TERTIARY, (), True, False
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
    if 'log10_gm' in tertiary_prior:                # bound tertiary with a mass prior: Keplerian outer orbit, started from the acceleration models
        starts = [k for k in fits if k.split('/')[0] in ('quadratic', 'cubic') and k.split('/')[1] in ('True', 'jerk')]
        if starts:
            src = min(starts, key=lambda k: fits[k]['chi2'] + fits[k]['chi2_prior'])
            kw_k = {q: v for q, v in kw.items() if q not in ('coupling', 'acc_prior')}
            fits['keplerian/False'] = fit_keplerian_outer_orbit(t_ast_yr, psi, plx_factor, ast_obs, ast_err, c_funcs, tertiary_prior, fits[src], **kw_k)
            if verbose:
                print('%-18s chi2 %8.1f  F2 %6.1f (started from %s)' % ('keplerian/False', fits['keplerian/False']['chi2'], fits['keplerian/False']['F2'], src))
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


MODEL_LABELS = {'no tertiary/False': 'no tertiary', 'no tertiary/True': 'no tertiary + acc.', 'no tertiary/jerk': 'no tertiary + acc. + jerk',
                'none/False': 'fixed tertiary', 'linear/False': 'linear', 'linear/True': 'linear + acc.', 'quadratic/True': 'quadratic + acc.',
                'quadratic/jerk': 'quadratic + acc. + jerk', 'cubic/jerk': 'cubic + acc. + jerk', '5par': 'no orbit',
                'keplerian/False': 'Keplerian outer orbit'}


def model_label(key):
    '''Readable name of a fit_tertiary_cascade key "<tertiary motion>/<bary_acc>": the tertiary's motion relative to the binary (fixed, linear,
    quadratic, cubic in time), then "+ acc." (+ "jerk") if the binary's own acceleration (and its change) caused by the tertiary is fitted.'''
    bg = key.startswith('background ')
    k = key[len('background '):] if bg else key
    return ('background star: ' if bg else '') + MODEL_LABELS.get(k, k)


def corrected_data(fit, t_ast_yr, psi, plx_factor):
    '''Along-scan data (mas) with the fitted tertiary shift AND the fitted acceleration (jerk) or Keplerian reflex of the inner binary removed.
    This is what gaiamock's own plots (plot_residuals, plot_2d_orbit_and_residuals) need, with fit['nonlinear'] = (P, phi_p, ecc).
    t_ast_yr (years), psi (rad) and plx_factor must be the arrays of the fit.'''
    y = np.array(fit['ast_obs_corrected'], float)
    if 'reflex_term' in fit:                          # motion='keplerian': the binary's reflex on the outer orbit
        y = y - fit['reflex_term']
    if 'bary_acc' in fit:
        acc = fit['bary_acc'][0]
        y = y - _design(np.asarray(t_ast_yr, float), np.asarray(psi, float), np.asarray(plx_factor, float), None, None, 'jerk' if len(acc) == 4 else True)[:, 5:] @ acc
    return y


def photocenter_xy(fit, t_ast_yr, c_funcs):
    '''Fitted photocenter orbit (x1, y1; mas) of the inner binary at times t_ast_yr (years); x1 = B X + G Y, y1 = A X + F Y, as gaiamock.'''
    A, B, F, G = fit['theta'][8:12]
    X, Y = _orbit_basis(np.asarray(t_ast_yr, float), *fit['nonlinear'], c_funcs)
    return B * X + G * Y, A * X + F * Y


def orbit_residuals(t_ast_yr, psi, plx_factor, ast_obs, ast_err, nonlinear, c_funcs):
    '''Data minus gaiamock's best 12-parameter orbit model at fixed nonlinear = (P [days], phi_p [rad], ecc), in mas.
    For the standard fit of gaiamock.fit_full_astrometric_cascade: nonlinear = (res[10], res[12], res[14]).'''
    P, phi_p, ecc = nonlinear
    _, mu = gm.get_astrometric_chi2(t_ast_yr, psi, plx_factor, ast_obs, ast_err, P, phi_p, ecc, c_funcs)
    X, Y = _orbit_basis(np.asarray(t_ast_yr, float), P, phi_p, ecc, c_funcs)
    return np.asarray(ast_obs, float) - _design(np.asarray(t_ast_yr, float), np.asarray(psi, float), np.asarray(plx_factor, float), X, Y) @ mu


# ---------------------------------------------------------------------------------------------------------------- physical checks
def dr3_orbit_cuts(period_d, a0_mas, sigma_a0_mas, parallax_mas, sigma_parallax_mas, sigma_ecc, F2):
    '''True if an orbit passes the DR3-like quality cuts used in gaiamock's cascade: F2 < 25, a0/sigma > max(5, 158/sqrt(P [d])),
    parallax/sigma > 20000/P, sigma_e < 0.079 ln P - 0.244.'''
    return bool(F2 < 25 and a0_mas / sigma_a0_mas > max(5.0, 158 / np.sqrt(period_d)) and parallax_mas / sigma_parallax_mas > 20000 / period_d
                and sigma_ecc < 0.079 * np.log(period_d) - 0.244)


def neighbor_check(t_ast_yr, psi=None, plx_factor=None, ast_err=None, neighbor=None, c_funcs=None, parallax_mas=None, window=None, no_shift=None,
                   n_noise=10, seed=0, binned=True):
    '''
    How strongly can a known neighbor fake or corrupt an orbit in a neighbor-blind fit?  For vetting a DR4 orbit candidate.
    Uses the source's own epochs: arrays (t_ast_yr, psi, plx_factor, ast_err) or the dict from epoch_astrometry_from_dr4 as the first
    argument (then neighbor_check(dr4, neighbor, c_funcs, parallax_mas=...); its multipeak flags and G magnitude are used).
    parallax_mas: the source's parallax (required: the DR3-like cuts need parallax / sigma, and a fake orbit with no parallax always fails them).
    neighbor: dict with 'dra', 'ddec' (mas), 'flux_ratio' and optional 'pmra_rel', 'pmdec_rel' (mas/yr), 'dplx' (mas); values or (value, sigma)
    pairs (only the values are used), e.g. from prior_from_environment.
    Computes the neighbor's pull at each transit (assumed pull model) and runs gaiamock's standard cascade on n_noise realizations of noise,
    parallax and that pull (no orbit): the fraction that yields an orbit passing the DR3-like cuts is the chance that this neighbor alone produces an
    accepted orbit. Returns dict(pull_rms_mas, pull_max_mas, pull_rms_over_error, fake_orbit_fraction, fake_orbits = [(P [d], a0 [mas]), ...],
    n_noise). An observed orbit whose P and a0 resemble the fake ones needs the neighbor in its fit (fit_tertiary_cascade).
    '''
    if isinstance(t_ast_yr, dict):
        d = t_ast_yr
        if c_funcs is None:
            neighbor, c_funcs = psi, plx_factor
        window = _window_for(d, window)
        (t_ast_yr, psi, plx_factor, _, ast_err), ns, binned = _dr4_unpack(d)
        no_shift = ns if no_shift is None else no_shift
    window = 18 if window is None else window
    _check_epoch_arrays(t_ast_yr, psi, plx_factor, np.zeros(len(np.atleast_1d(t_ast_yr))), ast_err)
    missing = [k for k in ('dra', 'ddec', 'flux_ratio') if k not in (neighbor or {})]
    if missing:
        raise ValueError('neighbor needs ' + ', '.join(missing))
    if parallax_mas is None:
        raise ValueError('neighbor_check needs the source parallax_mas (the DR3-like cuts use parallax / sigma)')
    value = lambda k, default=0.0: float(neighbor[k][0] if isinstance(neighbor.get(k), (tuple, list)) else neighbor.get(k, default))
    x, y = tertiary_offset(t_ast_yr, value('dra'), value('ddec'), value('pmra_rel'), value('pmdec_rel'))
    s = along_scan_separation(psi, x, y) + value('dplx') * plx_factor
    pull = centroid_bias(s, value('flux_ratio'), window=window)
    if no_shift is not None:
        pull = np.where(np.asarray(no_shift, bool), 0.0, pull)
    rng = np.random.default_rng(seed); fakes = []
    for _ in range(n_noise):
        obs = parallax_mas * plx_factor + pull + ast_err * rng.normal(size=len(pull))
        r = gm.fit_full_astrometric_cascade(t_ast_yr, psi, plx_factor, obs, ast_err, c_funcs, binned=binned)
        if len(r) == 23 and r[10] > 0 and dr3_orbit_cuts(r[10], r[17], r[18], r[0], r[1], r[15], r[21]):
            fakes.append((float(r[10]), float(r[17])))
    return dict(pull_rms_mas=float(np.sqrt(np.mean(pull ** 2))), pull_max_mas=float(np.max(np.abs(pull))),
                pull_rms_over_error=float(np.sqrt(np.mean(pull ** 2)) / np.median(ast_err)), fake_orbit_fraction=len(fakes) / max(n_noise, 1),
                fake_orbits=fakes, n_noise=n_noise)


def expected_relative_motion(rho_mas, parallax_mas, m_inner, m3, baseline_yr=5.5):
    '''
    Order-of-magnitude motion of a bound tertiary over the Gaia baseline (circular orbit, face-on, projected separation = semimajor axis).
    rho_mas and parallax_mas in mas, m_inner and m3 in Msun, baseline_yr in years.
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
    rho_mas and parallax_mas in mas, m_total in Msun; v_rel_mas_yr (mas/yr) and acc_rel_mas_yr2 (mas/yr^2) are vectors (ra*, dec) or magnitudes.
    v_esc = sqrt(2 G M / r) with r >= projected separation, so v_rel < v_esc(r_proj) is necessary for a bound orbit.
    If acc_rel is given, also |acc| <= G M / r_proj^2. Returns dict with the limits, the ratios and consistent_with_bound.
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
    return dict(fit=fit, tertiary=tp, limits=dict(acc_binary=a_bin, acc_rel=a_rel, jerk_binary=j_bin, jerk_rel=j_rel, v_esc=v_esc))


def flux_ratio_from_magnitudes(G_tertiary, G_inner):
    '''Flux ratio F_tertiary / F_inner from G magnitudes (e.g. G_inner = total G minus the tertiary's light, or from a main-sequence model).'''
    return 10 ** (-0.4 * (G_tertiary - G_inner))


_MS = {}
def _main_sequence_table():
    if not _MS:
        z = np.genfromtxt(os.path.join(_HERE, 'data', 'main_sequence_mass_MG.txt'), usecols=(1, 2))
        _MS['m'], _MS['MG'] = z[:, 0], z[:, 1]
    return _MS['m'], _MS['MG']


def main_sequence_MG(mass):
    """Absolute Gaia G of a solar-metallicity dwarf. No extrapolation."""
    table_mass, magnitude = _main_sequence_table()
    return np.interp(np.log10(mass), np.log10(table_mass), magnitude, left=np.nan, right=np.nan)


def main_sequence_flux_ratio(m3, inner_masses):
    '''G-band flux ratio F_tertiary / F_inner if all stars are on the main sequence (m3 and inner_masses, the inner binary's stars, in Msun).'''
    L = lambda m: 10 ** (-0.4 * main_sequence_MG(m))
    return float(L(m3) / np.sum([L(m) for m in np.atleast_1d(inner_masses)]))


# ---------------------------------------------------------------------------------------------------------------- Gaia DR4 epoch astrometry
_J2010_JD, _DR4_REF_JD, _NS_PER_DAY = 2455197.5, 2457936.875, 86400.0e9


def _stack(col, dtype=float, fill=None):
    '''stack a column of per-CCD arrays (one row per transit) into a 2D array; masked values become fill (default NaN for floats, else 0)'''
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
    Returns dict(t_ast_yr, psi, plx_factor, ast_obs, ast_err, transit_id, multipeak, blended, binned, ra0, dec0, g_mag, n_ccd, fov, nu_eff);
    fov = field of view from transit_id (1 preceding, 2 following, 0 reserved bits); nu_eff = median nu_eff_used_in_astrometry. The dict can be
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
    fov_bits = (tid >> 15) & 0x03                     # field of view from transit_id (DR4 data model): 0 = preceding (FoV 1), 1 = following (FoV 2)
    fov = np.where(fov_bits <= 1, 1 + fov_bits, 0)
    out = {k: [] for k in ('t_ast_yr', 'psi', 'plx_factor', 'ast_obs', 'ast_err', 'transit_id', 'multipeak', 'blended', 'n_ccd', 'fov')}
    for i in range(len(rows)):
        keep = used[i] & np.isfinite(obs[i]) & np.isfinite(err[i]) & (err[i] > 0)
        if keep.sum() < min_used_by_agis or np.sum(flags[i] == 0) < min_good_ccd:
            continue
        med = np.nanmedian(obs[i][keep]); keep &= np.abs(obs[i] - med) / err[i] <= ccd_outlier_sigma
        if keep.sum() < min_used_by_agis:
            continue
        if binned:
            w = 1 / err[i][keep] ** 2
            psi_mean = np.mod(np.arctan2(np.mean(np.sin(psi[i][keep])), np.mean(np.cos(psi[i][keep]))), 2 * np.pi)   # circular mean (0/360 deg safe)
            vals = dict(t_ast_yr=np.mean(t_yr[i][keep]), psi=psi_mean, plx_factor=pf[i], ast_obs=np.sum(obs[i][keep] * w) / np.sum(w),
                        ast_err=np.sqrt(1 / np.sum(w)), transit_id=tid[i], multipeak=mp[i], blended=bl[i], n_ccd=int(keep.sum()), fov=fov[i])
            for k, v in vals.items(): out[k].append(v)
        else:
            n = int(keep.sum())
            for k, v in (('t_ast_yr', t_yr[i][keep]), ('psi', psi[i][keep]), ('plx_factor', np.full(n, pf[i])), ('ast_obs', obs[i][keep]), ('ast_err', err[i][keep]),
                         ('transit_id', np.full(n, tid[i])), ('multipeak', np.full(n, mp[i])), ('blended', np.full(n, bl[i])), ('n_ccd', np.ones(n, int)),
                         ('fov', np.full(n, fov[i]))):
                out[k].extend(list(v))
    res = {k: np.asarray(v) for k, v in out.items()}
    res.update(binned=bool(binned), ra0=float(rows['ra0'][0]), dec0=float(rows['dec0'][0]), g_mag=float(np.ma.median(rows['g_mag'])) if 'g_mag' in rows.colnames else np.nan,
               nu_eff=float(np.ma.median(rows['nu_eff_used_in_astrometry'])) if 'nu_eff_used_in_astrometry' in rows.colnames else np.nan)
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
    '''Fetch the EPOCH_ASTROMETRY rows of one source from the Gaia archive DataLink service (astroquery). Needs a public release that has the
    product (DR4: planned 2 December 2026); untested against the live service until then. Returns an astropy Table.'''
    if data_release != 'Gaia DR4':
        raise ValueError('this epoch-astrometry reader supports Gaia DR4 native products')
    from gaiamock3plus.dr4_epoch_image import fetch_epoch_product
    return fetch_epoch_product(source_id, 'EPOCH_ASTROMETRY')


def prerelease_fetcher(path):
    '''Return a fetch(source_id) function that reads one source's rows from the local DR4 pre-release file
    (GAIA_DR4_PRERELEASE_EPOCH_ASTROMETRY_RAW.xml; 12 sources), for run_batch.'''
    from astropy.table import Table
    tab = Table.read(path)
    def fetch(source_id):
        rows = tab[tab['source_id'] == int(source_id)]
        if len(rows) == 0:
            raise KeyError('source %d not in %s' % (source_id, path))
        return rows
    return fetch


def epoch_astrometry_cached(source_id, cache_dir, fetch):
    '''Epoch astrometry rows of one source: read <cache_dir>/epoch_astrometry_<source_id>.vot if present, else fetch(source_id) and write it.'''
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
    Fit many sources from DR4 epoch astrometry and write one summary row per source (resumable).

    targets: list of dicts with 'source_id' and optional 'tertiary_prior' (then fit_tertiary_cascade with the DR4 flags),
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
    P(multipeak | s) = 1 / (1 + exp(-(|s| - d) / h)), fitted by maximum likelihood (Bernoulli). s_mas, d and h in mas.
    delta_g (optional, one value per transit, mag): then d = d0 + d_slope * Delta G (fainter neighbours are split off at larger separations).
    d0, h0: starting values (mas).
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


def locate_from_multipeak_rho(psi, multipeak, s0_prior=(153.0, 15.0), rho_grid=None, theta_step_deg=1.0, s0_n=5, smax_grid=(350.0, 530.0, 1e5),
                              tmax_grid=(700.0, 1060.0, 1e5), w_grid=(15.0, 40.0), eps_grid=(0.02, 0.08), t0_grid=None):
    '''
    Separation AND position angle of a neighbour from the DR4 per-transit multi-peak flags, in physical units (mas):
        P(multipeak) = eps + (1 - 2 eps) * sig((|s| - s0) / w) * sig((s_max - |s|) / w) * sig((t_max - |t|) / w),
        s = rho cos(psi - theta) (along scan), t = rho sin(psi - theta) (across scan).
    t0_grid: for 2D windows (G < 13) the IPD also separates peaks across the scan. Then the split term is sig((sqrt((s/s0)^2 + (t/t0)^2) - 1) s0 / w)
    with t0 (mas) fitted on t0_grid. None = along-scan split only (1D WC1 windows, 13 <= G < 16).
    s0 = the IPD split threshold, with a Gaussian prior s0_prior (mas). The default 153 +- 15 mas is the mean of 6 DR4 LMC-field pairs at
    260-490 mas, G = 14-15.6, Delta G = 0.03-2.9 (first look, WC1 18-sample windows; not checked for bright 2D windows).
    s_max, t_max: half-sizes of the window along and across the scan (grids include 'no limit' = 1e5). theta modulo 180 deg.
    Returns dict(rho_mas, sigma_rho_mas (profile, Delta lnL = 0.5, half width), theta_deg, sigma_theta_deg, s0, s_max, t_max, w, eps, lnL, lnL_null, dlnL,
    n, n_multipeak, rho_grid, profile_rho, theta_grid, profile_theta).
    '''
    psi = np.asarray(psi, float); k = np.asarray(multipeak, bool)
    n, nk = len(k), int(k.sum())
    th = np.radians(np.arange(0.0, 180.0, theta_step_deg))
    rho = np.geomspace(60.0, 3000.0, 80) if rho_grid is None else np.asarray(rho_grid, float)
    cc = np.cos(psi[None, :] - th[:, None]); ss = np.sin(psi[None, :] - th[:, None])
    S = np.abs(rho[None, :, None] * cc[:, None, :]); T = np.abs(rho[None, :, None] * ss[:, None, :])       # (theta, rho, n)
    sig = lambda z: 0.5 * (1 + np.tanh(0.5 * z))
    s0s = s0_prior[0] + s0_prior[1] * np.linspace(-2, 2, s0_n)
    prof = np.full((len(th), len(rho)), -np.inf); best = dict(lnL=-np.inf)
    for w in w_grid:
        for s0 in s0s:
            lp = -0.5 * ((s0 - s0_prior[0]) / s0_prior[1]) ** 2
            for t0 in (t0_grid if t0_grid is not None else [None]):
              lo = sig((S - s0) / w) if t0 is None else sig((np.sqrt((S / s0) ** 2 + (T / t0) ** 2) - 1.0) * s0 / w)
              for smax in smax_grid:
                  g1 = lo * sig((smax - S) / w)
                  for tmax in tmax_grid:
                      g = g1 * sig((tmax - T) / w)
                      for eps in eps_grid:
                          pr = eps + (1 - 2 * eps) * g
                          L = np.sum(np.where(k, np.log(pr), np.log1p(-pr)), axis=2) + lp
                          prof = np.maximum(prof, L)
                          i, j = np.unravel_index(int(np.argmax(L)), L.shape)
                          if L[i, j] > best['lnL']:
                              best = dict(lnL=float(L[i, j]), theta_deg=float(np.degrees(th[i])), rho_mas=float(rho[j]), s0=float(s0), s_max=float(smax),
                                          t_max=float(tmax), w=float(w), eps=float(eps), t0=None if t0 is None else float(t0))
    q = nk / n if 0 < nk < n else 0.5
    lnL0 = float(nk * np.log(q) + (n - nk) * np.log1p(-q))
    pt, pr_ = prof.max(axis=1), prof.max(axis=0)
    okt = pt >= pt.max() - 0.5
    a = np.sort(np.degrees(th[okt])); gaps = np.diff(np.concatenate([a, [a[0] + 180.0]]))
    okr = pr_ >= pr_.max() - 0.5
    best.update(sigma_theta_deg=float((180.0 - gaps.max()) / 2 + theta_step_deg / 2), rho_lo=float(rho[okr].min()), rho_hi=float(rho[okr].max()),
                sigma_rho_mas=float((rho[okr].max() - rho[okr].min()) / 2), lnL_null=lnL0, dlnL=best['lnL'] - lnL0, n=n, n_multipeak=nk,
                rho_grid=rho, profile_rho=pr_, theta_grid=np.degrees(th), profile_theta=pt)
    return best


# ---------------------------------------------------------------------------------------------------------------- 1D window (teaching / table building)
GAIA_AL_PIXEL_MAS = 58.933                            # along-scan size of one window sample (CCD pixel), mas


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
    """Noise-free 1D window (fraction of the binary's flux per sample) with the binary at 0 and a second star at s_mas (mas).
    n_samples samples of GAIA_AL_PIXEL_MAS, shifted by phase (mas). Returns (centres_mas, samples)."""
    x, c = lsf_cumulative(kind); centres = (np.arange(n_samples) - (n_samples - 1) / 2) * GAIA_AL_PIXEL_MAS + phase
    prof = lambda pos: np.interp(centres - pos + GAIA_AL_PIXEL_MAS / 2, x, c) - np.interp(centres - pos - GAIA_AL_PIXEL_MAS / 2, x, c)
    return centres, prof(0.0) + flux_ratio * prof(s_mas)


def one_star_centroid(s_mas, flux_ratio, n_samples=18, kind='diffraction', phase=0.0):
    """Position and flux of a one-star LSF fit to window_samples (as the IPD does for a single-peak window). Returns (position_mas, flux)."""
    x, c = lsf_cumulative(kind); centres, d = window_samples(s_mas, flux_ratio, n_samples, kind, phase)
    prof = lambda pos: np.interp(centres - pos + GAIA_AL_PIXEL_MAS / 2, x, c) - np.interp(centres - pos - GAIA_AL_PIXEL_MAS / 2, x, c)
    w = 1 / np.sqrt(np.maximum(d, 1e-6))
    r = least_squares(lambda q: w * (q[1] * prof(q[0]) - d), x0=[flux_ratio / (1 + flux_ratio) * s_mas if abs(s_mas) < 60 else 0.0, 1 + flux_ratio], method='lm')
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
    Simulate a hierarchical triple with all stars on the main sequence (main_sequence_MG), with predict_astrometry_triple.
    Inner binary m1 + m2 (Msun; period P_in in days, eccentricity e_in); tertiary m3 (Msun) on a Keplerian orbit of semimajor axis a_out_au (au)
    around it; distance d_pc (pc). ra, dec in deg, pmra, pmdec in mas/yr, pos_sigma in mas.
    Derived: parallax, G of the inner binary, flux ratio f = L3 / (L1 + L2), photocenter orbit a0 = a_in * parallax * |q/(1+q) - L2/(L1+L2)|,
    outer period, and the reflex of the inner binary (mass fraction m3 / M_tot). Orientations, phases and sky position are random (seeded) unless given:
    orientation = dict(inner=dict(Tp, omega, inc, w), outer=dict(Tp_frac, omega, inc, w)).
    flux_ratio: set f = F3 / F_inner directly (the masses still set the orbits); None = main-sequence value.
    Returns dict(data=(t, psi, plx_factor, ast_obs, ast_err), truth=..., prior=..., sim=..., inner=..., outer=...). The prior is the true offset at the
    reference epoch +- pos_sigma (with a random error of that size) and the true flux ratio +- flux_frac_sigma * f (with a random error of that
    size).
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
    Turn a simulate_triple system into Gaia DR4 `epoch_astrometry` rows (astropy Table): 10 CCDs per transit (SM unused, AF1-9), per-CCD noise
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
    '''matplotlib rc_context (sans-serif, inward ticks) used by the teaching figures'''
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
    sep_mas and u in mas; pa_deg and psi_marks in deg; flux_ratio = F2 / F1.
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
    sep_mas and s_targets in mas; pa_deg (position angle of the tertiary, east of north) in deg; flux_ratio = F_tertiary / F_inner.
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
            a.plot([x3, s * u[0]], [y3, s * u[1]], ':', color='k', lw=1.3)
            if abs(abs(s) - sep_mas) > 0.05 * sep_mas:           # otherwise hidden under the tertiary
                a.plot(s * u[0], s * u[1], 's', color=c, ms=7, zorder=4)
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


# ---------------------------------------------------------------------------------------------------------------- example plots (fits and posteriors)
_C_FIT, _C_TRUE, _C_TER = '#1B6F7A', '#E87D20', '#8E4A9E'          # fitted, true / reference, tertiary


def _photocenter_track(t_yr, period, phi_p, ecc, A, B, F, G, c_funcs):
    '''photocentre orbit (x = Delta ra*, y = Delta dec; mas) at times t_yr from (P, phi_p, ecc) and Thiele-Innes A, B, F, G (gaiamock convention)'''
    X, Y = _orbit_basis(np.asarray(t_yr, float), period, phi_p, ecc, c_funcs)
    return B * X + G * Y, A * X + F * Y


def plot_tertiary_scene(t_ast_yr, outer, c_funcs, parallax, name='binary', ax=None):
    '''
    Plot the tertiary's orbit around the inner binary and its positions at the Gaia transit times t_ast_yr (years).
    outer = dict as in predict_astrometry_triple / add_tertiary_to_epoch_astrometry: period, Tp (days),
    ecc, omega, inc, w (rad), a_rel_mas (mas). parallax (mas) sets the au scale in the title. Returns ax.
    '''
    import matplotlib.pyplot as plt
    if ax is None:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
    full = np.linspace(0, outer['period'] / 365.25, 800)
    kw = [outer[k] for k in ('period', 'Tp', 'ecc', 'omega', 'inc', 'w', 'a_rel_mas')]
    ax.plot(*keplerian_relative_orbit(full, *kw, c_funcs), color='0.8', lw=1.5, label="tertiary's orbit (%.0f yr)" % (outer['period'] / 365.25))
    ax.plot(*keplerian_relative_orbit(np.asarray(t_ast_yr, float), *kw, c_funcs), 'o', color=_C_TER, ms=3, label='tertiary at the Gaia transits')
    ax.plot(0, 0, marker='*', ms=15, color=_C_TRUE, ls='', label=name)
    ax.set_xlim(ax.get_xlim()[::-1]); ax.set_aspect('equal', adjustable='datalim')
    ax.set_xlabel(r'$\Delta\alpha^*$ [mas]'); ax.set_ylabel(r'$\Delta\delta$ [mas]')
    ax.set_title('1 au = %.1f mas' % parallax, fontsize=13)
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), fontsize=11, frameon=False)
    return ax


def plot_signal_components(t_ast_yr, psi, plx_factor, ast_obs, ast_err, components):
    '''
    What Gaia sees: the along-scan data after a single-star (5-parameter) fit, and below it each signal component (dict label -> (along-scan
    values in mas, colour)) after the same 5-parameter projection, i.e. the part that a single-star solution cannot absorb.
    Arrays as gaiamock: t_ast_yr (years), psi (rad), plx_factor, ast_obs and ast_err (mas). Returns the figure.
    '''
    import matplotlib.pyplot as plt
    t, psi, pf, err = (np.asarray(v, float) for v in (t_ast_yr, psi, plx_factor, ast_err))
    design = _design(t, psi, pf) / err[:, None]

    def unabsorbed(v):
        coef, *_ = np.linalg.lstsq(design, np.asarray(v, float) / err, rcond=None)
        return np.asarray(v, float) - (design @ coef) * err
    rows = [('data after a single-star (5-parameter) fit', unabsorbed(ast_obs), 'k')] + [(k, unabsorbed(v), c) for k, (v, c) in components.items()]
    fig, axes = plt.subplots(len(rows), 1, figsize=(9, 1.9 * len(rows)), sharex=True)
    fig.subplots_adjust(hspace=0)
    for ax, (label, v, color) in zip(axes, rows):
        ax.errorbar(t, v, err, fmt='o', color=color, ms=3, lw=0.8)
        ax.axhline(0, color='0.6', lw=0.8)
        ax.text(0.01, 0.84, label, transform=ax.transAxes, fontsize=12)
        ax.text(0.99, 0.84, 'rms %.2f mas' % np.std(v), transform=ax.transAxes, fontsize=12, ha='right')
        lim = np.max(np.abs(v) + err); ax.set_ylim(-1.15 * lim, 1.6 * lim); ax.set_ylabel('[mas]')
    axes[-1].set_xlabel('$t$ [yr]')
    return fig


def plot_cascade_orbits(t_ast_yr, psi, plx_factor, ast_obs, ast_err, fits, c_funcs, keys=('linear/False', 'cubic/jerk', 'keplerian/False'),
                        standard=None, reference=None, reference_label='orbit before the injection'):
    '''
    The cascade in gaiamock's 2D orbit plots (plot_2d_orbit_and_residuals), one panel per model, left to right with arrows: optionally the
    standard gaiamock fit (standard = output of gaiamock.fit_full_astrometric_cascade), then fits[k] for k in keys (data corrected for each
    model's tertiary terms). reference: a fit dict whose photocentre orbit is drawn dashed in every panel (e.g. the fit before an injection).
    fits: the dict of all fits from fit_tertiary_cascade (with 'bic'). Returns the figure.
    '''
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import FancyArrowPatch
    t, psi, pf, y, err = (np.asarray(v, float) for v in (t_ast_yr, psi, plx_factor, ast_obs, ast_err))
    best = min(f['bic'] for f in fits.values() if 'bic' in f)
    panels = []
    if standard is not None and len(standard) > 20 and standard[10] > 0:
        panels.append(('standard gaiamock fit', y, (standard[10], standard[12], standard[14]), 'P = %.0f d, $a_0$ = %.2f mas' % (standard[10], standard[17])))
    for k in keys:
        f = fits[k]
        panels.append((model_label(k), corrected_data(f, t, psi, pf), tuple(f['nonlinear']),
                       'P = %.0f d, $a_0$ = %.2f mas\n$\\Delta$BIC = %.0f' % (f['theta'][5], f['a0_mas'], f['bic'] - best)))
    n = len(panels); width = 0.72 / n; gap = 0.25 / max(n - 1, 1); fig = plt.figure(figsize=(4.5 * n, 6.2)); height = width * 4.5 * n / 6.2
    axes = [fig.add_axes([0.03 + i * (width + gap), 0.22, width, height]) for i in range(n)]
    ref_xy = photocenter_xy(reference, np.linspace(0, reference['theta'][5] / 365.25, 600), c_funcs) if reference is not None else None
    for ax, (name, yy, (P, phi_p, ecc), sub) in zip(axes, panels):
        chi2, mu = gm.get_astrometric_chi2(t, psi, pf, yy, err, P, phi_p, ecc, c_funcs)
        gm.plot_2d_orbit_and_residuals(t, psi, pf, yy, err, period=P, ecc=ecc, Tp=phi_p * P / (2 * np.pi), delta_ra=mu[0], delta_dec=mu[2], parallax=mu[4],
                                       pmra=mu[1], pmdec=mu[3], A=mu[7], B=mu[5], F=mu[8], G=mu[6], data_release='dr4', c_funcs=c_funcs, ax=ax)
        if ref_xy is not None:
            ax.plot(*ref_xy, '--', color=_C_TRUE, lw=1.5)
        ax.set_title('%s\n%s' % (name, sub), fontsize=12); ax.set_aspect('equal', adjustable='datalim'); ax.tick_params(labelsize=11)
    for ax in axes[1:]:
        ax.set_ylabel('')
    for i in range(n - 1):
        x0 = 0.03 + i * (width + gap) + width + 0.008; x1 = 0.03 + (i + 1) * (width + gap) - 0.03
        fig.add_artist(FancyArrowPatch((x0, 0.22 + height / 2), (x1, 0.22 + height / 2), transform=fig.transFigure, arrowstyle='-|>', mutation_scale=22, lw=2, color='0.3'))
    handles = [Line2D([], [], color='b', lw=1.2, label='fitted orbit'), Line2D([], [], marker='o', color='k', ls='-', ms=5, lw=1, label=r'one transit ($\pm 1\sigma$ along the scan)')]
    if ref_xy is not None:
        handles.insert(1, Line2D([], [], color=_C_TRUE, ls='--', lw=1.5, label=reference_label))
    fig.legend(handles=handles, loc='lower center', ncol=len(handles), fontsize=12, frameon=False, bbox_to_anchor=(0.5, -0.02))
    return fig


def plot_posterior_orbits(post, c_funcs, reference=None, outer_truth=None, n_draws=60, seed=0):
    '''
    Posterior orbits from sample_tertiary_posterior(..., motion='keplerian'): n_draws random samples drawn as thin lines. Left: the binary's
    photocentre orbit (reference = fit dict drawn dashed, e.g. before an injection). Right: the tertiary's orbit around the binary
    (outer_truth = orbit dict drawn thick grey, as in add_tertiary_to_epoch_astrometry). Shows directly how well each orbit is constrained.
    Returns the figure.
    '''
    import matplotlib.pyplot as plt
    rng = np.random.default_rng(seed); idx = rng.choice(len(post['samples']), size=min(n_draws, len(post['samples'])), replace=False)
    names = post['names']; fixed = post['tertiary_fixed']
    fig, ax = plt.subplots(1, 2, figsize=(12, 5.6), gridspec_kw=dict(wspace=0.3))
    for i in idx:
        th = post['samples'][i]; P, phi_p, ecc = th[:3]
        tin = np.linspace(0, P / 365.25, 300)
        ax[0].plot(*_photocenter_track(tin, P, phi_p, ecc, *post['thiele_innes'][i], c_funcs), color=_C_FIT, lw=0.6, alpha=0.35)
        d = dict(fixed); d.update(dict(zip(names[3:], th[3:])))
        Po = post['outer_period_yr'][i]
        if np.isfinite(Po):
            tt = np.linspace(-Po / 2, Po / 2, 500)
            ax[1].plot(*keplerian_propagate(tt, d['dra'], d['ddec'], d['z_rel'], d['pmra_rel'], d['pmdec_rel'], d['vz_rel'], 10 ** d['log10_gm']),
                       color=_C_FIT, lw=0.6, alpha=0.35)
    if reference is not None:
        ax[0].plot(*photocenter_xy(reference, np.linspace(0, reference['theta'][5] / 365.25, 600), c_funcs), '--', color=_C_TRUE, lw=2, label='before the injection')
    if outer_truth is not None:
        o = outer_truth
        ax[1].plot(*keplerian_relative_orbit(np.linspace(0, o['period'] / 365.25, 800), o['period'], o['Tp'], o['ecc'], o['omega'], o['inc'], o['w'],
                                             o['a_rel_mas'], c_funcs), color='0.6', lw=3, zorder=0, label='injected orbit')
    ax[1].plot(0, 0, marker='*', ms=14, color=_C_TRUE, ls='')
    if outer_truth is not None:
        lim = 1.6 * outer_truth['a_rel_mas'] * (1 + outer_truth['ecc'])
    else:
        lim = 2.5 * np.nanmedian(post['outer_a_mas'])
    ax[1].set_xlim(lim, -lim); ax[1].set_ylim(-lim, lim)                       # poorly constrained draws can be much larger: keep the observed scale
    ax[0].plot([], [], color=_C_FIT, lw=1, label='posterior draws'); ax[1].plot([], [], color=_C_FIT, lw=1, label='posterior draws')
    ax[0].set_title("the binary's own orbit", fontsize=13); ax[1].set_title("the tertiary's orbit", fontsize=13)
    ax[0].set_xlim(ax[0].get_xlim()[::-1]); ax[0].set_aspect('equal', adjustable='datalim'); ax[1].set_aspect('equal', adjustable='box')
    for a in ax:
        a.set_xlabel(r'$\Delta\alpha^*$ [mas]')
        a.legend(loc='upper center', bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=11, frameon=False)
    ax[0].set_ylabel(r'$\Delta\delta$ [mas]')
    return fig


def plot_posterior_corner(post, truths=None):
    '''Corner plot of the inner period (days), eccentricity, a0 (mas) and (motion='keplerian') the outer period (yr), outer eccentricity and
    m3 / M_total, from sample_tertiary_posterior. truths: dict with any of the keys 'period', 'ecc', 'a0', 'outer_period_yr', 'outer_ecc',
    'mass_fraction'. Returns the corner figure.'''
    import corner
    cols = [('period', post['period'], r'$P$ [d]'), ('ecc', post['ecc'], r'$e$'), ('a0', post['a0'], r'$a_0$ [mas]')]
    if post.get('motion') == 'keplerian':
        cols += [('outer_period_yr', post['outer_period_yr'], r'$P_{\rm out}$ [yr]'), ('outer_ecc', post['outer_ecc'], r'$e_{\rm out}$'),
                 ('mass_fraction', post['mass_fraction'], r'$m_3/M_{\rm tot}$')]
    x = np.column_stack([c[1] for c in cols]); ok = np.all(np.isfinite(x), axis=1)
    tv = None if truths is None else [truths.get(c[0], None) for c in cols]
    return corner.corner(x[ok], labels=[c[2] for c in cols], truths=tv, truth_color=_C_TRUE, color=_C_FIT, quantiles=[0.16, 0.5, 0.84],
                         show_titles=True, title_fmt='.4g', title_kwargs=dict(fontsize=11), label_kwargs=dict(fontsize=13))

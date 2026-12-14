'''
gaiamock_window: a window-level forward model of Gaia's along-scan (AL) centroid when other sources fall in the window.

For one transit, the model builds the noise-free window samples of all sources in the scene (the target plus its neighbours) and fits them
with a one-star line spread function (LSF) model with free position and flux, the way the image parameter determination (IPD) centroids a
single-peak window. The AL centroid shift is the fitted position minus the target position. This is the model behind the pull tables
data/tertiary_centroid_bias.npz (tertiary_validation/make_bias_table.py), but it takes any scene, so it is also the base for several
neighbours (roadmap item 8), 2D windows and colour-dependent LSFs (item 6). See docs/PLAN_ITEMS_6_8.md (outside the repo).

Steps 1-3 (this version): any number of neighbours (their pulls do not add: the window is fitted as a whole); a selection rule for which
neighbours matter (select_neighbours); the AC direction through an ASSUMED separable PSF (AL LSF x AC profile): 1D windows count the light
inside their 12-pixel AC extent, 2D windows (G < 13) are fitted in AL and AC (window_centroid_2d); window sizes per window class and CCD,
including the shorter AF1 windows (window_spec, transit_centroid); colour-dependent LSF and AC profile per source (nu_eff, photon_weights;
the fit uses the target's colour). Not modelled yet: window truncation, masking of secondary sources, the real G passband.

Conventions (as gaiamock / gaiamock_tertiary): offsets (x, y) = (Delta ra*, Delta dec) in mas from the target; scan angle psi in radians;
AL offset s = x sin(psi) + y cos(psi). flux_ratio = F_source / F_target (G band). Window samples are in units of the target's total flux.

Window and LSF model (ASSUMED parts are marked):
  - AL pixel = sample size in AF 1D windows: 58.933 mas (gaiamock_tertiary.GAIA_AL_PIXEL_MAS). AF windows have no AL binning.
  - The window is centred on the target, with a sub-pixel phase of the sample grid. The pull tables average 8 phases in [-pixel/2, pixel/2)
    (TABLE_PHASES_MAS). ASSUMED: on board the window is placed on the detected image, not on the target.
  - LSF: 'diffraction' (band-averaged sinc^2 of a 1.45 m aperture, 450-850 nm, smoothed by 20 mas) or 'gauss' (sigma 38 mas). Both are
    ASSUMED shapes; the calibrated Gaia LSF (Rowell et al. 2021) is not published.
  - Fit: free position and flux, background fixed at 0, Poisson weights 1 / max(d, 1e-6) of the noise-free data d. Start position = flux-weighted
    mean AL offset of the sources within 60 mas of the target (the target included), start flux = total flux of the scene. This is the
    rule of tertiary_validation/bias_calibration.py, generalised from one neighbour to several.

Verified Gaia window facts (recorded for steps 2-4; work/06_window_model/WINDOW_FACTS.md, outside the repo, has the full list with status):
  DM = Gaia DR4 preliminary catalogue data model (Gaia DPAC CU9, issue D rev. 0, 2026-05-20, DRAFT; in the ESA zip
  gaia-dr4-prerelease-draft-data-model_2026-06-26.zip). R21 = Rowell et al. 2021, A&A 649, A11. P16 = Gaia Collaboration, Prusti et al.
  2016, A&A 595, A1. F16 = Fabricius et al. 2016, A&A 595, A3. L21 = Lindegren et al. 2021, A&A 649, A2.
  - Apertures 1.45 m AL x 0.50 m AC (P16 Sect. 3.3.1). Pixel: 58.9 mas AL x 176.8 mas AC (10 x 30 micron; P16 Sect. 3.3.2). AF samples are
    one pixel AL (no AL binning; R21 Table 1).
  - Window classes (onboard G; R21 Table 1, DM g_class pp. 194, 201): WC0 G < 13: 2D AF windows (DR4 splits WC0a G < 11.5, WC0b 11.5-13);
    WC1 13 < G < 16: 1D; WC2 G > 16: 1D.
  - AL x AC samples (binned pixels) per CCD (R21 Table 1; DM af19_samples pp. 207-208): AF2-9: WC0 18 x 12 (1 x 1), WC1 18 x 1 (1 x 12),
    WC2 12 x 1 (1 x 12). AF1: WC0 18 x 6 (1 x 2), WC1 12 x 1, WC2 6 x 1 (AF1 is trimmed on board to the samples nearest the image; DM p. 201).
    SM: G < 13 40 x 6 (2 x 2), G > 13 20 x 3 (4 x 4).
  - AC size of a nominal 1D AF2-9 window: 12 pixels (DM shape_af p. 202).
  - Gating only for G <~ 12.5 (WC0); gates 4, 7-12 and 0; exposure 0.016 s (gate 4) to 4.42 s (no gate) (R21 Sect. 2.2; DM gates p. 194).
  - Close pairs: the brighter source gets a normal window, the fainter a truncated one (F16 Sect. 2). Truncation affects only 1D AF2-9
    windows, never SM, AF1 or 2D windows (DM pp. 202, 204). EDR3 astrometry did not use truncated windows (L21 Sect. 5.3).
  - DR4 multipeak: the transit has more than one light source within its CCD windows (DM p. 192). blended: another source is matched to
    the same peak (DM p. 193). The criterion for a second peak is not published (DM, L21, DR3 documentation); it is not modelled here.
'''
import numpy as np

GAIA_AL_PIXEL_MAS = 58.933
TABLE_PHASES_MAS = np.linspace(-GAIA_AL_PIXEL_MAS / 2, GAIA_AL_PIXEL_MAS / 2, 8, endpoint=False)
START_BLEND_MAS = 60.0          # sources closer than this to the target set the start position of the fit (bias_calibration.py rule)
LSF_KINDS = ('diffraction', 'gauss')
AL_APERTURE_M, AC_APERTURE_M = 1.45, 0.50  # telescope apertures AL x AC (Prusti et al. 2016, Sect. 3.3.1)

_LSF = {}
_DENSITY = {}


# ---------------------------------------------------------------------------------------------------------------- LSF
G_BAND_NM = (330.0, 1050.0)      # G band extent (Prusti et al. 2016, Sect. 3.3.6, citing Carrasco et al. 2016)
NU_EFF_DEFAULT = 1.43             # default effective wavenumber (1/micron) without a reliable colour (Lindegren et al. 2021, Sect. 2.3)
_LAMBDA_NM = np.linspace(G_BAND_NM[0], G_BAND_NM[1], 37)
_NU_REF = float(np.mean(1e3 / np.linspace(450.0, 850.0, 9)))   # nu_eff of the colourless (step-1) LSF: flat weights at 450-850 nm


def _split_lsf(lsf):
    """LSF specification: 'diffraction' / 'gauss' (colourless, step-1 LSF), (kind, nu_eff) with nu_eff in 1/micron (None = colourless), or
    (kind, nu_eff, interp) with interp = 'linear' (default; reproduces the pull tables) or 'cubic' (C1 Hermite interpolation of the cumulative
    profile with the tabulated density as derivative: no kinks, so no spurious local minima in the fit). Returns (kind, nu_eff or None, interp)."""
    if isinstance(lsf, str):
        kind, nu, interp = lsf, None, 'linear'
    else:
        kind, nu = lsf[0], None if lsf[1] is None else float(lsf[1])
        interp = lsf[2] if len(lsf) > 2 else 'linear'
    if kind not in LSF_KINDS:
        raise ValueError('lsf must be one of %s, or (kind, nu_eff[, interp])' % (LSF_KINDS,))
    if interp not in ('linear', 'cubic'):
        raise ValueError("interp must be 'linear' or 'cubic'")
    return kind, nu, interp


def photon_weights(nu_eff):
    """Photon weights on _LAMBDA_NM (the G band, 330-1050 nm, flat passband ASSUMED) of a blackbody whose photon-weighted mean inverse
    wavelength <1/lambda> (= nu_eff, Lindegren et al. 2021, Sect. 2.3) equals nu_eff (1/micron). Returns (weights summing to 1, T in K)."""
    from scipy.optimize import brentq
    lam_m = _LAMBDA_NM * 1e-9

    def weights(t):
        w = lam_m ** -4 / np.expm1(min(0.0143877688 / (lam_m.min() * t), 700.0) * lam_m.min() / lam_m)   # photons per wavelength ~ lambda B_lambda
        return w / w.sum()
    nu_of_t = lambda t: float(np.sum(weights(t) * 1e3 / _LAMBDA_NM))
    lo, hi = nu_of_t(1500.0), nu_of_t(1e5)
    if not lo <= nu_eff <= hi:
        raise ValueError('nu_eff must be in [%.3f, %.3f] 1/micron for blackbodies of 1500-100000 K in this band' % (lo, hi))
    t = brentq(lambda tt: nu_of_t(tt) - nu_eff, 1500.0, 1e5, xtol=1e-6)
    return weights(t), t


def _band_profile(x, kind, nu, aperture_m, sigma_ref_mas):
    """Profile on grid x (mas) for colour nu (None = colourless step-1 recipe): diffraction = weighted sinc^2 of the aperture, smoothed later;
    gauss = Gaussian of width sigma_ref_mas x _NU_REF / nu."""
    if kind == 'gauss':
        sigma = sigma_ref_mas if nu is None else sigma_ref_mas * _NU_REF / nu
        return np.exp(-0.5 * (x / sigma) ** 2)
    if nu is None:
        lams, w = np.linspace(450e-9, 850e-9, 9), np.ones(9)
    else:
        w, _ = photon_weights(nu)
        lams = _LAMBDA_NM * 1e-9
    p = np.zeros_like(x)
    for lam, wk in zip(lams, w):
        p += wk * np.sinc(aperture_m * x / 206264806.0 / lam) ** 2
    return p


def lsf_cumulative(kind='diffraction', nu_eff=None):
    """Cumulative AL LSF on a 1 mas grid from -4000 to 4000 mas (cached). Returns (x_mas, cdf), cdf[0] = 0, cdf[-1] = 1.
    kind: 'diffraction' or 'gauss', or a tuple (kind, nu_eff). Both shapes are ASSUMED (not the calibrated Gaia LSF, Rowell et al. 2021).
    nu_eff = None (default): the colourless step-1 LSF, identical to gaiamock_tertiary.lsf_cumulative: band-averaged sinc^2 of a 1.45 m
      aperture at 9 equally weighted wavelengths 450-850 nm, smoothed by 20 mas; or a Gaussian of sigma 38 mas.
    nu_eff (1/micron): diffraction = sinc^2 weighted by the photons of a blackbody with that nu_eff in a flat 330-1050 nm G band
      (photon_weights), smoothed by 20 mas; gauss = sigma 38 mas x nu_ref / nu_eff (nu_ref = 1.60 / micron, the colourless LSF's nu_eff)."""
    if not isinstance(kind, str):
        kind, nu_eff = kind[0], kind[1]
    kind, nu, _ = _split_lsf((kind, nu_eff))
    key = (kind, None if nu is None else round(nu, 6))
    if key not in _LSF:
        from scipy.ndimage import gaussian_filter1d
        x = np.arange(-4000.0, 4000.01, 1.0)
        p = _band_profile(x, kind, nu, AL_APERTURE_M, 38.0)
        if kind == 'diffraction':
            p = gaussian_filter1d(p, 20.0)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]))])
        _LSF[key] = (x, c / c[-1])
        _DENSITY[('al',) + key] = p / c[-1] / (x[1] - x[0])
    return _LSF[key]


def _interp_and_slope(u, x, c):
    """Linear interpolation of a tabulated cumulative profile (x, c) on a uniform grid at u, and its derivative: the slope of the grid segment
    x_k < u <= x_k+1 (0 outside the grid). On a grid knot the slope of the segment below u is used. In the fit u = centre - position, so this
    is the derivative for a small increase of the position, the same one-sided derivative that scipy's forward-difference Jacobian sees
    (this matters for exact table reproduction: with phase 0 a sample edge can fall exactly on a knot)."""
    dx = x[1] - x[0]
    k = np.clip(np.ceil((u - x[0]) / dx).astype(int) - 1, 0, len(x) - 2)
    slope = np.where((u > x[0]) & (u <= x[-1]), (c[k + 1] - c[k]) / dx, 0.0)
    return np.interp(u, x, c), slope


def _hermite_and_slope(u, x, c, dens):
    """C1 cubic Hermite interpolation of a cumulative profile (x, c) on a uniform grid, with node derivatives dens; and its derivative.
    0 / 1 and slope 0 outside the grid."""
    dx = x[1] - x[0]
    k = np.clip(np.floor((u - x[0]) / dx).astype(int), 0, len(x) - 2)
    t = np.clip((u - x[k]) / dx, 0.0, 1.0)
    t2, t3 = t * t, t * t * t
    val = (2 * t3 - 3 * t2 + 1) * c[k] + (t3 - 2 * t2 + t) * dx * dens[k] + (-2 * t3 + 3 * t2) * c[k + 1] + (t3 - t2) * dx * dens[k + 1]
    der = ((6 * t2 - 6 * t) * c[k] + (3 * t2 - 4 * t + 1) * dx * dens[k] + (-6 * t2 + 6 * t) * c[k + 1] + (3 * t2 - 2 * t) * dx * dens[k + 1]) / dx
    inside = (u > x[0]) & (u < x[-1])
    return np.where(inside, val, np.where(u >= x[-1], 1.0, 0.0)), np.where(inside, der, 0.0)


def _cdf_and_density(u, kind):
    """Cumulative AL LSF at u and its derivative, interpolated as the LSF specification says (_split_lsf: 'linear' or 'cubic')."""
    k, nu, interp = _split_lsf(kind)
    x, c = lsf_cumulative(k, nu)
    if interp == 'linear':
        return _interp_and_slope(u, x, c)
    return _hermite_and_slope(u, x, c, _DENSITY[('al', k, None if nu is None else round(nu, 6))])


# ---------------------------------------------------------------------------------------------------------------- window samples
def sample_centres(n_samples, phase_mas=0.0):
    """AL centres (mas) of the samples of a window of n_samples centred on the target, shifted by phase_mas.
    phase_mas broadcasts: the result has shape np.shape(phase_mas) + (n_samples,)."""
    return (np.arange(n_samples) - (n_samples - 1) / 2) * GAIA_AL_PIXEL_MAS + np.asarray(phase_mas, dtype=float)[..., None]


def pixel_profile(centres, position_mas, kind='diffraction', derivative=False):
    """Fraction of a unit point source at AL position position_mas that falls in each sample (width one AL pixel) centred at centres.
    position_mas broadcasts against centres[..., 0]. With derivative=True also returns d(profile)/d(position)."""
    pos = np.asarray(position_mas, dtype=float)[..., None]
    if _split_lsf(kind)[2] == 'cubic':      # contiguous samples share their edges: evaluate the n + 1 edges once (2x fewer evaluations)
        return _profile_from_edges(centres - pos, GAIA_AL_PIXEL_MAS, lambda u: _cdf_and_density(u, kind), derivative)
    c_hi, l_hi = _cdf_and_density(centres - pos + GAIA_AL_PIXEL_MAS / 2, kind)
    c_lo, l_lo = _cdf_and_density(centres - pos - GAIA_AL_PIXEL_MAS / 2, kind)
    if derivative:
        return c_hi - c_lo, l_lo - l_hi
    return c_hi - c_lo


def _profile_from_edges(u_centre, width, cdf, derivative):
    """Sample fractions from the cumulative profile at the n + 1 edges of n contiguous samples (u_centre: centre - position, (..., n)).
    The upper edge of sample i is the lower edge of sample i + 1 (equal up to rounding). Used for the cubic LSF (fitting settings) only, so
    the linear-LSF results (table reproduction) stay bit-identical."""
    edges = np.concatenate([u_centre - width / 2, u_centre[..., -1:] + width / 2], -1)
    c, l = cdf(edges)
    if derivative:
        return c[..., 1:] - c[..., :-1], l[..., :-1] - l[..., 1:]
    return c[..., 1:] - c[..., :-1]


def scene_window(s_mas, flux_ratio, n_samples=18, lsf='diffraction', phase_mas=0.0, neighbour_lsf=None):
    """Noise-free 1D window samples (units of the target's total flux) of the target at 0 plus neighbours at AL offsets s_mas.
    s_mas, flux_ratio: arrays (..., n_neighbours) (broadcast together); phase_mas broadcasts against s_mas[..., 0].
    lsf: the target's LSF; neighbour_lsf: one LSF per neighbour (e.g. its own colour, ('diffraction', nu_eff)), None = lsf for all.
    Returns (centres, samples), both of shape (...) + (n_samples,)."""
    s, f = np.broadcast_arrays(np.atleast_1d(np.asarray(s_mas, dtype=float)), np.asarray(flux_ratio, dtype=float))
    phase = np.broadcast_to(np.asarray(phase_mas, dtype=float), s.shape[:-1])
    centres = sample_centres(n_samples, phase)
    samples = pixel_profile(centres, 0.0, lsf)
    lsfs = _neighbour_lsfs(lsf, neighbour_lsf, s.shape[-1])
    for k in range(s.shape[-1]):
        samples = samples + f[..., k, None] * pixel_profile(centres, s[..., k], lsfs[k])
    return centres, samples


def _neighbour_lsfs(lsf, neighbour_lsf, n):
    """List of n LSFs, one per neighbour: neighbour_lsf (a list of n) or lsf repeated."""
    if neighbour_lsf is None:
        return [lsf] * n
    if len(neighbour_lsf) != n:
        raise ValueError('neighbour_lsf needs one entry per neighbour (%d)' % n)
    return list(neighbour_lsf)


# ---------------------------------------------------------------------------------------------------------------- one-star fit (IPD-like)
def fit_one_star(centres, samples, start_mas, start_flux, lsf='diffraction', max_iter=100, tol_mas=1e-9, tol_flux=1e-12):
    """Weighted least-squares fit of flux * pixel_profile(centres, position) to the window samples, vectorized over windows.
    Weights 1 / max(samples, 1e-6) (Poisson weights of noise-free data, background fixed at 0). Levenberg-Marquardt with exact derivatives of
    the interpolated LSF, from (start_mas, start_flux). centres, samples: (..., n_samples). Returns (position_mas, flux), each of shape (...)."""
    shape = samples.shape[:-1]
    n = samples.shape[-1]
    y = samples.reshape(-1, n)
    c = np.broadcast_to(centres, samples.shape).reshape(-1, n)
    w = 1.0 / np.maximum(y, 1e-6)
    p = np.array(np.broadcast_to(start_mas, shape), dtype=float).ravel()
    a = np.array(np.broadcast_to(start_flux, shape), dtype=float).ravel()
    lam = np.full(p.shape, 1e-3)
    cost = np.sum(w * (a[:, None] * pixel_profile(c, p, lsf) - y) ** 2, axis=-1)
    todo = np.arange(len(p))                                        # windows not yet converged
    for _ in range(max_iter):
        if len(todo) == 0:
            break
        ct, yt, wt, pt, at, lt = c[todo], y[todo], w[todo], p[todo], a[todo], lam[todo]
        m, dm = pixel_profile(ct, pt, lsf, derivative=True)
        r = yt - at[:, None] * m
        jp = at[:, None] * dm                                       # Jacobian of the model wrt (position, flux) = (jp, m)
        hpp, hpa, haa = np.sum(wt * jp * jp, -1), np.sum(wt * jp * m, -1), np.sum(wt * m * m, -1)
        gp, ga = np.sum(wt * jp * r, -1), np.sum(wt * m * r, -1)
        det0 = hpp * haa - hpa ** 2
        safe = np.where(det0 > 0, det0, 1.0)
        gauss_newton_p = np.where(det0 > 0, (haa * gp - hpa * ga) / safe, np.inf)
        gauss_newton_a = np.where(det0 > 0, (hpp * ga - hpa * gp) / safe, np.inf)
        dpp, daa = hpp * (1 + lt), haa * (1 + lt)                   # Marquardt damping of the diagonal
        det = dpp * daa - hpa ** 2
        det = np.where(det > 0, det, np.inf)
        p_new = pt + (daa * gp - hpa * ga) / det
        a_new = at + (dpp * ga - hpa * gp) / det
        cost_new = np.sum(wt * (a_new[:, None] * pixel_profile(ct, p_new, lsf) - yt) ** 2, axis=-1)
        better = cost_new <= cost[todo]
        p[todo], a[todo] = np.where(better, p_new, pt), np.where(better, a_new, at)
        cost[todo] = np.where(better, cost_new, cost[todo])
        lam[todo] = np.where(better, lt * 0.1, lt * 10.0)
        # converged: the undamped (Gauss-Newton) steps are below tol_mas in position and tol_flux (relative) in flux
        done = ((np.abs(gauss_newton_p) < tol_mas) & (np.abs(gauss_newton_a) < tol_flux * np.abs(at))) | (lam[todo] > 1e12)
        todo = todo[~done]
    return p.reshape(shape), a.reshape(shape)


def symmetric_phases(n):
    """n sub-pixel phases (mas) symmetric about 0, (2k + 1 - n) / (2n) pixel: with a symmetric LSF the mean pull is exactly antisymmetric in s."""
    return (2 * np.arange(n) + 1 - n) / (2.0 * n) * GAIA_AL_PIXEL_MAS


def _start_weights(s, f, blend_mas, start, ac=None, blend_ac_mas=None):
    """Weights of the neighbours in the start position: 'table' = f for |s| < blend_mas (and |ac| < blend_ac_mas), else 0 (the rule of the
    pull tables; discontinuous at the cut); 'smooth' = f exp(-(s / blend_mas)^2 / 2) (x the same in ac), continuous in the offsets."""
    if start == 'table':
        near = np.abs(s) < blend_mas
        if ac is not None:
            near &= np.abs(ac) < blend_ac_mas
        return np.where(near, f, 0.0)
    if start == 'smooth':
        w = f * np.exp(-0.5 * (s / blend_mas) ** 2)
        return w if ac is None else w * np.exp(-0.5 * (ac / blend_ac_mas) ** 2)
    raise ValueError("start must be 'table' or 'smooth'")


def start_position(s_mas, flux_ratio, blend_mas=START_BLEND_MAS, start='table'):
    """Start position of the fit: weighted mean AL offset of the target (at 0, weight 1) and the neighbours (_start_weights).
    'table': for one neighbour f s / (1 + f) if |s| < blend_mas, else 0 (tertiary_validation/bias_calibration.py; reproduces the tables).
    'smooth': Gaussian weights, so the fit result is a continuous function of the offsets (for fitting; step 5)."""
    s, f = np.broadcast_arrays(np.atleast_1d(np.asarray(s_mas, dtype=float)), np.asarray(flux_ratio, dtype=float))
    w = _start_weights(s, f, blend_mas, start)
    return np.sum(w * s, -1) / (1.0 + np.sum(w, -1))


def window_centroid_al(s_mas, flux_ratio, n_samples=18, lsf='diffraction', phase_mas=None, neighbour_lsf=None, start='table',
                       mean_phases=TABLE_PHASES_MAS, phase_std=False, tol_mas=1e-9):
    """
    AL centroid shift (mas) of a one-star fit to a 1D window centred on the target that also contains neighbours (vectorized over transits).
    s_mas: AL offsets of the neighbours from the target, shape (..., n_neighbours) (a scalar or 1D array is one neighbour per transit if
           flux_ratio is a scalar; pass shape (n_transits, n_neighbours) for several neighbours).
    flux_ratio: F_neighbour / F_target, broadcast against s_mas. n_samples: AL samples in the window (18 for 13 < G < 16, 12 for G > 16, AF2-9).
    lsf: 'diffraction' or 'gauss' (ASSUMED shapes), or (kind, nu_eff): the target's LSF, which is also the LSF of the fit (the IPD uses
         the LSF of the target's colour). neighbour_lsf: one LSF per neighbour (their colours), None = lsf.
    phase_mas: sub-pixel phase of the sample grid (broadcast against the transits); None = mean over mean_phases (default: the 8 phases
         of the pull tables; symmetric_phases(n) gives fewer, symmetric phases).
    start: 'table' (start rule of the pull tables, default) or 'smooth' (continuous in the offsets; for fitting).
    phase_std: with phase_mas None, also return the standard deviation of the shift over the phases (a real transit has one unknown phase;
         for near-equal pairs about 1-2 pixels apart the one-star fit switches between two solutions with the phase, so this spread can be
         many mas and belongs in the error budget of that transit).
    tol_mas: convergence of the fit (1e-9 reproduces the tables; 1e-6 is ~4 times faster and changes the shift by ~1e-6 mas).
    Returns (shift_mas, flux) [+ shift_std_mas]: fitted position minus target position, and fitted flux (units of the target flux), each of shape (...).
    With one neighbour and phase_mas=None this reproduces data/tertiary_centroid_bias.npz (tests/test_window.py).
    """
    s, f = _neighbour_arrays(s_mas, flux_ratio)
    if phase_mas is not None:
        return _fit_scene(s, f, n_samples, lsf, phase_mas, neighbour_lsf, start, tol_mas)
    phases = np.asarray(mean_phases, dtype=float)                    # one window per (transit, phase), then the mean over phases
    s_ph = np.broadcast_to(s[..., None, :], s.shape[:-1] + (len(phases), s.shape[-1]))
    f_ph = np.broadcast_to(f[..., None, :], s_ph.shape)
    shift, flux = _fit_scene(s_ph, f_ph, n_samples, lsf, phases, neighbour_lsf, start, tol_mas)
    if phase_std:
        return shift.mean(-1), flux.mean(-1), shift.std(-1)
    return shift.mean(-1), flux.mean(-1)


def _fit_scene(s, f, n_samples, lsf, phase_mas, neighbour_lsf=None, start='table', tol_mas=1e-9):
    """One-star fit (with the target's LSF) to the noise-free window of each scene; s, f of shape (..., n_neighbours)."""
    centres, samples = scene_window(s, f, n_samples, lsf, phase_mas, neighbour_lsf)
    return fit_one_star(centres, samples, start_position(s, f, start=start), 1.0 + np.sum(f, -1), lsf, tol_mas=tol_mas, tol_flux=tol_mas * 1e-3)


def _neighbour_arrays(s_mas, flux_ratio):
    """Broadcast AL offsets and flux ratios to (..., n_neighbours). Scalar or 1D offsets mean one neighbour per transit; then flux_ratio is a
    scalar or has one value per transit. Offsets with 2 or more dimensions have the neighbours on the last axis."""
    s = np.asarray(s_mas, dtype=float)
    f = np.asarray(flux_ratio, dtype=float)
    if s.ndim <= 1:
        s = s.reshape(-1, 1)
        if f.ndim == 1:
            f = f.reshape(-1, 1)
        elif f.ndim > 1:
            raise ValueError('with one neighbour per transit (1D s_mas), flux_ratio must be a scalar or 1D')
    if f.ndim > s.ndim:
        raise ValueError('flux_ratio has more dimensions than s_mas')
    s, f = np.broadcast_arrays(s, f)
    return s, f


# ---------------------------------------------------------------------------------------------------------------- AC profile, window classes
AC_PIXEL_MAS = 176.8                        # AC pixel (Prusti et al. 2016, Sect. 3.3.2)
AC_WINDOW_HALF_MAS = 6 * AC_PIXEL_MAS       # half of the 12-pixel AC extent of AF windows (DR4 draft data model shape_af p. 202; Rowell+2021 Table 1)
START_BLEND_AC_MAS = 180.0                  # 2D fit start: sources within START_BLEND_MAS AL and this AC (about one AC pixel). ASSUMED rule.
_AC = {}


def ac_cumulative(kind='diffraction', nu_eff=None):
    """Cumulative AC profile (the PSF integrated along scan) on a 2 mas grid from -20000 to 20000 mas (cached). Returns (x_mas, cdf).
    ASSUMED: the PSF is separable, PSF(al, ac) = LSF_AL(al) x profile_AC(ac), as for one wavelength through a rectangular pupil.
    Same recipes as lsf_cumulative with the 0.50 m AC aperture: 'diffraction' = band-averaged sinc^2 smoothed by 20 mas; 'gauss' =
    sigma 38 mas x 1.45 / 0.50 = 110.2 mas (x nu_ref / nu_eff with a colour). kind may be a tuple (kind, nu_eff).
    The real AC PSF of Gaia is not published."""
    if not isinstance(kind, str):
        kind, nu_eff = kind[0], kind[1]
    kind, nu, _ = _split_lsf((kind, nu_eff))
    key = (kind, None if nu is None else round(nu, 6))
    if key not in _AC:
        from scipy.ndimage import gaussian_filter1d
        x = np.arange(-20000.0, 20000.01, 2.0)
        p = _band_profile(x, kind, nu, AC_APERTURE_M, 38.0 * AL_APERTURE_M / AC_APERTURE_M)
        if kind == 'diffraction':
            p = gaussian_filter1d(p, 20.0 / 2.0)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]))])
        _AC[key] = (x, c / c[-1])
        _DENSITY[('ac',) + key] = p / c[-1] / (x[1] - x[0])
    return _AC[key]


def ac_profile(centres_mas, position_mas, width_mas, kind='diffraction', derivative=False):
    """Fraction of a unit source at AC position position_mas in AC samples of width width_mas centred at centres_mas (as pixel_profile)."""
    k, nu, interp = _split_lsf(kind)
    x, c = ac_cumulative(k, nu)
    if interp == 'linear':
        cdf = lambda u: _interp_and_slope(u, x, c)
    else:
        dens = _DENSITY[('ac', k, None if nu is None else round(nu, 6))]
        cdf = lambda u: _hermite_and_slope(u, x, c, dens)
    pos = np.asarray(position_mas, dtype=float)[..., None]
    if interp == 'cubic':
        return _profile_from_edges(centres_mas - pos, width_mas, cdf, derivative)
    c_hi, l_hi = cdf(centres_mas - pos + width_mas / 2)
    c_lo, l_lo = cdf(centres_mas - pos - width_mas / 2)
    if derivative:
        return c_hi - c_lo, l_lo - l_hi
    return c_hi - c_lo


def relative_ac_flux(ac_mas, kind='diffraction', half_mas=AC_WINDOW_HALF_MAS):
    """Fraction of a source's light inside the AC extent of a window centred (AC) on the target, relative to the target's own fraction.
    1 at ac_mas = 0. Multiplies the flux ratio of a neighbour in a 1D (AC-binned) window."""
    x, c = ac_cumulative(kind)
    frac = lambda z: np.interp(half_mas - z, x, c) - np.interp(-half_mas - z, x, c)
    return frac(np.asarray(ac_mas, dtype=float)) / frac(0.0)


def window_spec(g_class, ccd='AF2-9'):
    """Window geometry of an AF CCD for a DR4 window class (g_class 0, 1: G < 13; 2: 13 < G < 16; 3: G > 16; onboard G).
    Returns dict(n_al, n_ac, ac_bin, two_d): AL samples, AC samples, AC pixels per sample. Rowell et al. 2021, Table 1; DR4 draft data model
    pp. 201, 207-208. AF1 1D windows are trimmed on board to the samples nearest the image; here they are centred on the target."""
    table = {('AF2-9', 0): (18, 12, 1, True), ('AF2-9', 1): (18, 12, 1, True), ('AF2-9', 2): (18, 1, 12, False), ('AF2-9', 3): (12, 1, 12, False),
             ('AF1', 0): (18, 6, 2, True), ('AF1', 1): (18, 6, 2, True), ('AF1', 2): (12, 1, 12, False), ('AF1', 3): (6, 1, 12, False)}
    if (ccd, g_class) not in table:
        raise ValueError("ccd must be 'AF1' or 'AF2-9' and g_class 0-3")
    n_al, n_ac, ac_bin, two_d = table[(ccd, g_class)]
    return dict(n_al=n_al, n_ac=n_ac, ac_bin=ac_bin, two_d=two_d)


# ---------------------------------------------------------------------------------------------------------------- 2D windows (G < 13)
def ac_sample_centres(n_ac, ac_bin=1, phase_mas=0.0):
    """AC centres (mas) of n_ac samples of ac_bin pixels each, centred on the target, shifted by phase_mas (broadcasts as sample_centres)."""
    return (np.arange(n_ac) - (n_ac - 1) / 2) * ac_bin * AC_PIXEL_MAS + np.asarray(phase_mas, dtype=float)[..., None]


def scene_window_2d(s_mas, ac_mas, flux_ratio, n_al=18, n_ac=12, ac_bin=1, lsf='diffraction', phase_mas=0.0, ac_phase_mas=0.0, neighbour_lsf=None):
    """Noise-free 2D window (units of the target's flux) of the target at (0, 0) plus neighbours at AL offsets s_mas and AC offsets ac_mas
    (each (..., n_neighbours)); lsf for the target, neighbour_lsf one per neighbour (None = lsf). Returns (al_centres (..., n_al), ac_centres (..., n_ac), samples (..., n_al, n_ac))."""
    s, z, f = np.broadcast_arrays(np.atleast_1d(np.asarray(s_mas, dtype=float)), np.asarray(ac_mas, dtype=float), np.asarray(flux_ratio, dtype=float))
    shape = s.shape[:-1]
    c_al = sample_centres(n_al, np.broadcast_to(np.asarray(phase_mas, dtype=float), shape))
    c_ac = ac_sample_centres(n_ac, ac_bin, np.broadcast_to(np.asarray(ac_phase_mas, dtype=float), shape))
    width = ac_bin * AC_PIXEL_MAS
    samples = pixel_profile(c_al, 0.0, lsf)[..., :, None] * ac_profile(c_ac, 0.0, width, lsf)[..., None, :]
    lsfs = _neighbour_lsfs(lsf, neighbour_lsf, s.shape[-1])
    for k in range(s.shape[-1]):
        samples = samples + f[..., k, None, None] * pixel_profile(c_al, s[..., k], lsfs[k])[..., :, None] * ac_profile(c_ac, z[..., k], width, lsfs[k])[..., None, :]
    return c_al, c_ac, samples


def fit_one_star_2d(al_centres, ac_centres, samples, start_al, start_ac, start_flux, ac_width_mas, lsf='diffraction', max_iter=100,
                    tol_mas=1e-9, tol_flux=1e-12):
    """2D version of fit_one_star: free AL position, AC position and flux of flux * LSF_AL(al) x profile_AC(ac), Poisson weights,
    background 0, Levenberg-Marquardt vectorized over windows. Returns (al_mas, ac_mas, flux), each of shape samples.shape[:-2]."""
    shape = samples.shape[:-2]
    n_al, n_ac = samples.shape[-2:]
    y = samples.reshape(-1, n_al, n_ac)
    ca = np.broadcast_to(al_centres, shape + (n_al,)).reshape(-1, n_al)
    cc = np.broadcast_to(ac_centres, shape + (n_ac,)).reshape(-1, n_ac)
    w = 1.0 / np.maximum(y, 1e-6)
    x = np.stack([np.broadcast_to(start_al, shape).ravel(), np.broadcast_to(start_ac, shape).ravel(),
                  np.broadcast_to(start_flux, shape).ravel()], -1).astype(float)

    def model(cat, cct, xt, derivative=False):
        ma, da = pixel_profile(cat, xt[:, 0], lsf, derivative=True)
        mc, dc = ac_profile(cct, xt[:, 1], ac_width_mas, lsf, derivative=True)
        m = ma[:, :, None] * mc[:, None, :]
        if not derivative:
            return xt[:, 2, None, None] * m
        jac = np.stack([xt[:, 2, None, None] * da[:, :, None] * mc[:, None, :], xt[:, 2, None, None] * ma[:, :, None] * dc[:, None, :], m], -1)
        return xt[:, 2, None, None] * m, jac

    cost = np.sum(w * (model(ca, cc, x) - y) ** 2, axis=(1, 2))
    lam = np.full(len(x), 1e-3)
    todo = np.arange(len(x))
    for _ in range(max_iter):
        if len(todo) == 0:
            break
        cat, cct, yt, wt, xt, lt = ca[todo], cc[todo], y[todo], w[todo], x[todo], lam[todo]
        mod, jac = model(cat, cct, xt, derivative=True)
        jf = jac.reshape(len(todo), -1, 3)
        wf = wt.reshape(len(todo), -1, 1)
        wj = wf * jf
        h = np.matmul(wj.transpose(0, 2, 1), jf)
        g = np.matmul(wj.transpose(0, 2, 1), (yt - mod).reshape(len(todo), -1, 1))[..., 0]
        diag = np.einsum('nii->ni', h)
        ok = np.linalg.det(h) > 0
        gauss_newton = np.full((len(todo), 3), np.inf)
        gauss_newton[ok] = np.linalg.solve(h[ok], g[ok][..., None])[..., 0]
        hd = h + (lt[:, None] * diag)[:, :, None] * np.eye(3)
        step = np.zeros((len(todo), 3))
        okd = np.linalg.det(hd) > 0
        step[okd] = np.linalg.solve(hd[okd], g[okd][..., None])[..., 0]
        x_new = xt + step
        cost_new = np.sum(wt * (model(cat, cct, x_new) - yt) ** 2, axis=(1, 2))
        better = (cost_new <= cost[todo]) & okd
        x[todo] = np.where(better[:, None], x_new, xt)
        cost[todo] = np.where(better, cost_new, cost[todo])
        lam[todo] = np.where(better, lt * 0.1, lt * 10.0)
        done = ((np.abs(gauss_newton[:, 0]) < tol_mas) & (np.abs(gauss_newton[:, 1]) < tol_mas)
                & (np.abs(gauss_newton[:, 2]) < tol_flux * np.abs(xt[:, 2]))) | (lam[todo] > 1e12)
        todo = todo[~done]
    return x[:, 0].reshape(shape), x[:, 1].reshape(shape), x[:, 2].reshape(shape)


def window_centroid_2d(s_mas, ac_mas, flux_ratio, n_al=18, n_ac=12, ac_bin=1, lsf='diffraction', phase_mas=None, ac_phase_mas=0.0, neighbour_lsf=None,
                       start='table', mean_phases=TABLE_PHASES_MAS, phase_std=False, tol_mas=1e-9):
    """
    AL and AC centroid shifts (mas) and flux of a one-star 2D fit to a 2D window centred on the target that also contains neighbours.
    s_mas, ac_mas, flux_ratio: (..., n_neighbours) (1D or scalar offsets = one neighbour per transit, as window_centroid_al).
    Window: n_al AL samples x n_ac AC samples of ac_bin pixels (window_spec). phase_mas: AL sub-pixel phase (None = mean over TABLE_PHASES_MAS);
    ac_phase_mas: AC sub-pixel phase (default 0: the target at the centre of the AC window). lsf / neighbour_lsf as window_centroid_al.
    Returns (shift_al, shift_ac, flux).
    Start: weighted mean position of the target and the neighbours (_start_weights with START_BLEND_MAS AL, START_BLEND_AC_MAS AC);
    start = 'table' (hard cut) or 'smooth'. mean_phases: the AL phases averaged when phase_mas is None; phase_std: also return the spread of
    the AL shift over them (as window_centroid_al).
    """
    s, f = _neighbour_arrays(s_mas, flux_ratio)
    z, _ = _neighbour_arrays(ac_mas, flux_ratio)
    if phase_mas is None:
        phases = np.asarray(mean_phases, dtype=float)
        ext = lambda a: np.broadcast_to(a[..., None, :], a.shape[:-1] + (len(phases), a.shape[-1]))
        out = window_centroid_2d(ext(s), ext(z), ext(f), n_al, n_ac, ac_bin, lsf, phases, ac_phase_mas, neighbour_lsf, start, tol_mas=tol_mas)
        means = tuple(o.mean(-1) for o in out)
        return means + (out[0].std(-1),) if phase_std else means
    c_al, c_ac, samples = scene_window_2d(s, z, f, n_al, n_ac, ac_bin, lsf, phase_mas, ac_phase_mas, neighbour_lsf)
    w = _start_weights(s, f, START_BLEND_MAS, start, z, START_BLEND_AC_MAS)
    weight = 1.0 + np.sum(w, -1)
    p0 = np.sum(w * s, -1) / weight
    q0 = np.sum(w * z, -1) / weight
    return fit_one_star_2d(c_al, c_ac, samples, p0, q0, 1.0 + np.sum(f, -1), ac_bin * AC_PIXEL_MAS, lsf, tol_mas=tol_mas, tol_flux=tol_mas * 1e-3)


# ---------------------------------------------------------------------------------------------------------------- scenes on the sky
def along_scan_offsets(psi, dra_mas, ddec_mas):
    """AL offsets s = x sin(psi) + y cos(psi) (gaiamock convention) of neighbours at (dra*, ddec) (mas) for scan angles psi (radians).
    psi: (n_transits,); dra_mas, ddec_mas: (n_neighbours,) fixed offsets or (n_transits, n_neighbours). Returns (n_transits, n_neighbours)."""
    psi = np.asarray(psi, dtype=float)[:, None]
    return np.asarray(dra_mas, dtype=float) * np.sin(psi) + np.asarray(ddec_mas, dtype=float) * np.cos(psi)


def across_scan_offsets(psi, dra_mas, ddec_mas):
    """AC offsets -x cos(psi) + y sin(psi) (mas), the direction perpendicular to along_scan_offsets (as gaia_dr4_image_lab.scene_profiles).
    Shapes as along_scan_offsets."""
    psi = np.asarray(psi, dtype=float)[:, None]
    return -np.asarray(dra_mas, dtype=float) * np.cos(psi) + np.asarray(ddec_mas, dtype=float) * np.sin(psi)


def scene_lsfs(scene, lsf='diffraction'):
    """(target LSF, neighbour LSFs) for a scene. With 'nu_eff' (neighbours, 1/micron) and/or 'target_nu_eff' in the scene, each source gets
    the colour LSF (kind, nu_eff); a missing colour is NU_EFF_DEFAULT (1.43). Without either key all sources use the colourless lsf."""
    n = len(np.atleast_1d(scene['flux_ratio']))
    if 'nu_eff' not in scene and 'target_nu_eff' not in scene:
        return lsf, [lsf] * n
    kind, _, interp = _split_lsf(lsf)
    nus = np.broadcast_to(np.asarray(scene.get('nu_eff', NU_EFF_DEFAULT), dtype=float), (n,))
    return (kind, float(scene.get('target_nu_eff', NU_EFF_DEFAULT)), interp), [(kind, float(nu), interp) for nu in nus]


def _relative_ac_flux_per_neighbour(ac, lsfs):
    """relative_ac_flux of each neighbour (last axis of ac) with its own LSF colour."""
    return np.stack([relative_ac_flux(ac[..., k], lsfs[k]) for k in range(ac.shape[-1])], -1)


def window_centroid(scene, psi, n_samples=18, lsf='diffraction', phase_mas=None, start='table', mean_phases=TABLE_PHASES_MAS, phase_std=False):
    """
    AL centroid shift (mas) and fitted flux per transit for a scene around the target, in a 1D (AC-binned, 12 AC pixels) window.
    scene: dict with 'dra', 'ddec' (offsets from the target in mas; shape (n_neighbours,) or (n_transits, n_neighbours) if they move) and
           'flux_ratio' (n_neighbours,). psi: scan angles (radians), shape (n_transits,). Other arguments as window_centroid_al.
    AC: each neighbour's flux is scaled by the fraction of its light inside the AC extent of the window (relative_ac_flux, ASSUMED AC profile).
    Colour: optional scene keys 'nu_eff' (per neighbour) and 'target_nu_eff' (scene_lsfs); the fit uses the target's colour LSF.
    For fitting use lsf=(kind, None, 'cubic') and start='smooth' (a smooth function of the parameters; step 5a) and phase_std=True.
    """
    target_lsf, lsfs = scene_lsfs(scene, lsf)
    s = along_scan_offsets(psi, scene['dra'], scene['ddec'])
    ac = across_scan_offsets(psi, scene['dra'], scene['ddec'])
    f = np.broadcast_to(scene['flux_ratio'], s.shape) * _relative_ac_flux_per_neighbour(ac, lsfs)
    return window_centroid_al(s, f, n_samples, target_lsf, phase_mas, lsfs, start, mean_phases, phase_std)


def transit_shift(s_mas, ac_mas, flux_ratio, window=18, lsf='diffraction', start='table', mean_phases=TABLE_PHASES_MAS, neighbour_lsf=None,
                  phase_std=False, n_af29=8, n_ac_phases=4, tol_mas=1e-9):
    """
    AL shift (mas) per transit for neighbours at AL offsets s_mas and AC offsets ac_mas (both (n_transits, n_neighbours), relative to the
    target) with flux ratios flux_ratio (n_neighbours,) or the same shape, as the fitter needs it (gaiamock_tertiary, several neighbours).
    window 12 or 18: one 1D AF2-9 window (AC-binned; each neighbour's flux x relative_ac_flux), as the 1D pull tables;
    window '2d': mean of AF1 (18 x 6 samples of 2 pixels) and n_af29 AF2-9 (18 x 12) 2D windows, as the 2D pull table.
    Mean over mean_phases (AL) and, for '2d', over n_ac_phases symmetric AC sub-pixel phases (as the 2D table). phase_std: also return the
    spread over the phases (for '2d': over all AL x AC phase pairs, rms over the CCD windows; see the code comment).
    """
    s = np.atleast_2d(np.asarray(s_mas, dtype=float))
    ac = np.atleast_2d(np.asarray(ac_mas, dtype=float))
    f = np.broadcast_to(np.asarray(flux_ratio, dtype=float), s.shape)
    lsfs = _neighbour_lsfs(lsf, neighbour_lsf, s.shape[-1])
    if window in (12, 18):
        f_ac = f * _relative_ac_flux_per_neighbour(ac, lsfs)
        out = window_centroid_al(s, f_ac, window, lsf, None, neighbour_lsf, start, mean_phases, phase_std, tol_mas)
        return (out[0], out[2]) if phase_std else out[0]
    if window != '2d':
        raise ValueError("window must be 12, 18 or '2d'")
    shift, spread = 0.0, 0.0
    for ccd, weight in (('AF1', 1.0), ('AF2-9', float(n_af29))):
        spec = window_spec(0, ccd)
        width = spec['ac_bin'] * AC_PIXEL_MAS
        means, variances = [], []
        for ac_phase in (2 * np.arange(n_ac_phases) + 1 - n_ac_phases) / (2.0 * n_ac_phases) * width:
            r = window_centroid_2d(s, ac, f, spec['n_al'], spec['n_ac'], spec['ac_bin'], lsf, None, ac_phase, neighbour_lsf, start, mean_phases, phase_std,
                                   tol_mas)
            means.append(r[0])
            variances.append(r[3] ** 2 if phase_std else 0.0)
        means = np.array(means)
        shift = shift + weight * means.mean(0)
        if phase_std:          # variance over all (AL, AC) phase pairs: mean AL variance plus the variance between the AC-phase means
            spread = spread + weight * (np.mean(variances, 0) + means.var(0))
    norm = 1 + n_af29
    # spread: rms over the 1 + n_af29 CCD windows, so that spread / sqrt(1 + n_af29) is the spread of the transit mean for independent CCD
    # phases. (A first version used the CCD-weighted mean of the spreads: wrong where AF1, binned 2 pixels across scan, scatters far more than
    # AF2-9 (up to 17 times in a test scene); the transit variance was then too small by up to a factor ~4 and chi2_red was ~1.4.)
    return (shift / norm, np.sqrt(spread / norm)) if phase_std else shift / norm


def transit_centroid(scene, psi, g_class, lsf='diffraction', phase_mas=None, n_af29=8, start='table', mean_phases=TABLE_PHASES_MAS):
    """
    AL centroid shift (mas) per transit, averaged over the AF CCDs of the transit: AF1 and n_af29 CCDs AF2-9 (8; 7 in CCD row 4, where
    AF9 is absent), each with the window of window_spec(g_class, ccd): 2D fits for g_class 0, 1 (G < 13), 1D windows otherwise.
    Equal weight per CCD (ASSUMED; the real per-CCD weights depend on the IPD errors). Same phase in every CCD (ASSUMED). Colours as
    window_centroid.
    Returns dict(shift_mas, af1_mas, af29_mas).
    """
    target_lsf, lsfs = scene_lsfs(scene, lsf)
    s = along_scan_offsets(psi, scene['dra'], scene['ddec'])
    ac = across_scan_offsets(psi, scene['dra'], scene['ddec'])
    f = np.broadcast_to(np.asarray(scene['flux_ratio'], dtype=float), s.shape)
    out = {}
    for ccd in ('AF1', 'AF2-9'):
        spec = window_spec(g_class, ccd)
        if spec['two_d']:
            out[ccd] = window_centroid_2d(s, ac, f, spec['n_al'], spec['n_ac'], spec['ac_bin'], target_lsf, phase_mas, neighbour_lsf=lsfs,
                                          start=start, mean_phases=mean_phases)[0]
        else:
            out[ccd] = window_centroid_al(s, f * _relative_ac_flux_per_neighbour(ac, lsfs), spec['n_al'], target_lsf, phase_mas, lsfs, start,
                                          mean_phases)[0]
    shift = (out['AF1'] + n_af29 * out['AF2-9']) / (1 + n_af29)
    return dict(shift_mas=shift, af1_mas=out['AF1'], af29_mas=out['AF2-9'])


# ---------------------------------------------------------------------------------------------------------------- which neighbours matter
_S_GRID = np.unique(np.concatenate([np.arange(0, 400, 2.0), np.arange(400, 1200, 5.0), np.arange(1200, 4600.1, 20.0)]))


def max_single_pull(rho_mas, flux_ratio, n_samples=18, lsf='diffraction'):
    """
    Largest |AL pull| (mas) that one neighbour at separation rho_mas can cause in a 1D window over all scan angles. At scan angle psi the AL
    offset is s = rho cos(psi - PA) and the AC offset sqrt(rho^2 - s^2); the neighbour's flux is scaled by relative_ac_flux of that AC
    offset. Evaluated at the |s| of _S_GRID below rho (2 mas steps below 400 mas) and at |s| = rho, both signs. Scalar inputs.
    """
    rho = float(rho_mas)
    if flux_ratio <= 0:
        return 0.0
    s = np.append(_S_GRID[_S_GRID < rho], rho)
    f = flux_ratio * relative_ac_flux(np.sqrt(np.maximum(rho ** 2 - s ** 2, 0.0)), lsf)
    p, _ = window_centroid_al(np.concatenate([s, -s]), np.concatenate([f, f]), n_samples, lsf)
    return float(np.max(np.abs(p)))


def select_neighbours(dra_mas, ddec_mas, flux_ratio, n_samples=18, lsf='diffraction', tol_mas=0.01, n_psi_check=180):
    """
    Which neighbours of a target must be in the window model, for fixed offsets (dra*, ddec) in mas, arrays of shape (n_neighbours,).
    1. Bound: drop the neighbours whose largest single-neighbour pull (max_single_pull: AL window fit, AC profile, faintness) is < tol_mas.
    2. Check: pulls do not add. Next to a near-equal blend the fit is ill-conditioned, and a neighbour that alone pulls < 0.01 mas can move
       it by ~10 times more (step-2 test scene: 0.007 -> 0.077 mas). So the scene with and without the dropped neighbours is compared at
       n_psi_check scan angles in [0, pi) (window_centroid, 8-phase mean), and dropped neighbours are added back, largest bound first,
       until the shift changes by < tol_mas at every checked angle. Not a guarantee between the checked angles.
    1D windows only (n_samples AL samples); for 2D windows (G < 13) the 1D bound is used as an approximation.
    Returns (keep: bool array, max_pull_mas: array of the single-neighbour bounds).
    ASSUMED: the window is centred on the target and the target is the brightest source (flux_ratio <= 1).
    """
    dra = np.atleast_1d(np.asarray(dra_mas, dtype=float))
    ddec = np.atleast_1d(np.asarray(ddec_mas, dtype=float))
    rho = np.hypot(dra, ddec)
    f = np.array(np.broadcast_to(np.asarray(flux_ratio, dtype=float), rho.shape))
    pull = np.array([max_single_pull(r, fk, n_samples, lsf) for r, fk in zip(rho, f)])
    keep = pull >= tol_mas
    if keep.all() or n_psi_check == 0:
        return keep, pull
    psi = np.linspace(0, np.pi, n_psi_check, endpoint=False)
    full, _ = window_centroid(dict(dra=dra, ddec=ddec, flux_ratio=f), psi, n_samples, lsf)
    for k in np.argsort(-np.where(keep, -np.inf, pull)):           # dropped neighbours, largest bound first
        kept, _ = window_centroid(dict(dra=dra, ddec=ddec, flux_ratio=f * keep), psi, n_samples, lsf)
        if np.max(np.abs(full - kept)) < tol_mas or keep[k]:
            break
        keep[k] = True
    return keep, pull

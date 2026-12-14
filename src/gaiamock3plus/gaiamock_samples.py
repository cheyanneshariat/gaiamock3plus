'''
Sample-level fits: fit the CCD window samples of every transit (as DR4's epoch_image will give) instead of the centroids.  PROTOTYPE.

The model of one window (1D, along scan) is

    counts(x) = N * [ P(x - u_b) + f * P(x - u_n) ] + B

with x the along-scan sky coordinate of each sample (mas, relative to the source's reference position), P the pixel-integrated line spread
function (LSF) of a unit-flux point source, u_b the along-scan position of the binary's photocenter and u_n that of the neighbor:

    u_b = (ra + pmra t + x1) sin(psi) + (dec + pmdec t + y1) cos(psi) + plx * plx_factor
    u_n = (ra + pmra t + xr) sin(psi) + (dec + pmdec t + yr) cos(psi) + (plx + dplx) * plx_factor

(x1, y1) is the photocenter orbit (gaiamock's Thiele-Innes form), (xr, yr) the neighbor's offset with linear relative motion (as
gaiamock_tertiary.tertiary_offset). N = counts of the binary per CCD, f = neighbor / binary flux, B = background per sample.

ASSUMED (SIMULATION ONLY until DR4): the LSF shape (band-averaged diffraction of a 1.45 m aperture smeared by 20 mas, as
tertiary_validation/bias_calibration.py), no colour dependence, 1D windows of 18 samples of 58.933 mas, 8 CCDs per transit, each window
centred on the binary with a random error, Poisson + read noise, and counts chosen so that a single star's centroid error per CCD equals
gaiamock's per-CCD error at that G (gaiamock.al_uncertainty_per_ccd_interp; this puts gaiamock's calibration floor into the photon noise).

2D windows (window='2d'; real AF2-9 windows of stars with G < 13 are 18 AL x 12 AC pixels): every sample also has an across-scan (AC)
coordinate z, and the model of one window is

    counts(z, x) = N * [ Q(z - v_b) P(x - u_b) + f * Q(z - v_n) P(x - u_n) ] + B

with Q the pixel-integrated AC profile and v_b, v_n the AC positions: the same sky positions projected on the AC direction (across_scan_
separation) plus parallax * parallax_factor_ac. ASSUMED: a separable PSF, PSF(x, z) = LSF_AL(x) * profile_AC(z) (exact for one wavelength
through a rectangular pupil; Gaia's calibrated PSF is not separable, and Rowell et al. 2026 note that the 1D LSF is not the PSF integrated
across scan), the AC profile of an ideal 0.50 m aperture (diffraction only, no aberrations), exact AC coordinates of the samples (no AC
attitude or calibration errors), no gating and no saturation.
'''
import os
import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_tertiary as gt
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
from gaiamock3plus.sample_fit.dr4_ac_aperture import has_apertures, sample_area

PIX = 58.933                       # along-scan sample size (mas)
N_SAMPLES, N_CCD = 18, 8           # samples per window (G <= 16), CCDs per transit used
READ_NOISE = 4.5                   # e- per sample (ASSUMED)
MAX_MODES = 8                      # parameter slots for the shape modes of a fitter LSF model (lsf_model), per FOV
_LSF = {}


def lsf_cdf(dx=0.1):
    '''cumulative LSF on a grid of dx mas (band-averaged sinc^2 of a 1.45 m aperture, 450-850 nm, smeared by a 20 mas Gaussian)'''
    if dx not in _LSF:
        x = np.arange(-4000.0, 4000.0 + dx / 2, dx)
        mas = 206264806.0
        p = sum(np.sinc(1.45 * x / mas / lam) ** 2 for lam in np.linspace(450e-9, 850e-9, 9))
        p = gaussian_filter1d(p, 20.0 / dx)
        c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * dx)])
        _LSF[dx] = (x, c / c[-1])
    return _LSF[dx]


def pixel_profile(x, u, scale=1.0):
    '''fraction of a unit point source at along-scan position u (mas) that falls in samples centred at x (mas); broadcast.
    scale stretches the LSF width (1 = nominal), for tests of a wrong LSF and for a fitted LSF width.'''
    grid, cdf = lsf_cdf()
    return np.interp((x - u + PIX / 2) / scale, grid, cdf, left=0.0, right=1.0) - np.interp((x - u - PIX / 2) / scale, grid, cdf, left=0.0, right=1.0)


# ---------------------------------------------------------------------------------------------------------------- colour LSF and shape basis
# A colour-dependent LSF and a basis of shape variations, in the spirit of Gaia's own LSF model (a mean profile plus basis components
# with colour-dependent weights, Rowell et al. 2021, 2026). ASSUMED throughout: the optics are an ideal 1.45 m along-scan aperture with a
# wavefront error of low-order Legendre terms, a flat 330-1050 nm G band, blackbody photon weights (as gaiamock_window.photon_weights), a
# Gaussian blur (charge diffusion and similar) and a top-hat blur (residual image motion during the TDI exposure). Gaia's calibrated
# LSF is not public; these choices give a plausible family of shapes, not Gaia's LSF.
APERTURE_AL_M = 1.45
LAMBDA_NM = np.linspace(330.0, 1050.0, 25)
NU_GRID = np.round(np.arange(1.10, 1.9001, 0.05), 3)          # effective wavenumbers (1/micron) of the tabulated colour LSFs
NU_DEFAULT = 1.43                                              # Gaia's default nu_eff without a reliable colour (Lindegren et al. 2021)
_GRID01 = np.arange(-4000.0, 4000.0 + 0.05, 0.1)               # fine grid (mas) of the cumulative profiles
_GRID1 = np.arange(-4000.0, 4000.0 + 0.5, 1.0)                 # optics grid (mas)
_COLOUR, _BASIS = {}, {}


def photon_weights(nu_eff):
    '''photon weights on LAMBDA_NM (flat G band) of the blackbody whose photon-weighted mean 1/lambda equals nu_eff (1/micron)'''
    from scipy.optimize import brentq
    lam = LAMBDA_NM * 1e-9

    def weights(temp):
        w = lam ** -4 / np.expm1(np.minimum(0.0143877688 / (lam * temp), 700.0))     # photons per wavelength ~ lambda B_lambda
        return w / w.sum()
    nu_of = lambda temp: float(np.sum(weights(temp) * 1e3 / LAMBDA_NM))
    return weights(brentq(lambda temp: nu_of(temp) - nu_eff, 1500.0, 1e5, xtol=1e-6))


def lsf_density(nu_eff=NU_DEFAULT, aberration_nm=(0.0, 0.0, 0.0), smear_mas=20.0, tdi_mas=0.0, gauss_sigma_mas=None):
    '''
    Along-scan LSF density (unit area) on the 0.1-mas grid _GRID01. Diffraction by the along-scan aperture with the wavefront error
    W(xi) = sum_n aberration_nm[n] P_(n+2)(xi) (Legendre polynomials over the aperture, xi in [-1, 1]: defocus-, coma- and spherical-like),
    photon-weighted over the G band for colour nu_eff, convolved with a Gaussian of sigma smear_mas and a top-hat of width tdi_mas.
    gauss_sigma_mas: instead a Gaussian of that sigma at nu_eff = 1.43 (scaled by 1.43 / nu_eff), a shape outside the diffraction family.
    '''
    from scipy.ndimage import gaussian_filter1d, uniform_filter1d
    from numpy.polynomial import legendre
    if gauss_sigma_mas is not None:
        p = np.exp(-0.5 * (_GRID1 / (gauss_sigma_mas * NU_DEFAULT / nu_eff)) ** 2)
    else:
        n_pupil, n_fft = 256, 2 ** 15                       # aperture samples (no aliasing within +-4 arcsec down to 330 nm), FFT length
        xi = (np.arange(n_pupil) - (n_pupil - 1) / 2) * 2.0 / n_pupil
        wavefront = legendre.legval(xi, np.concatenate([[0.0, 0.0], aberration_nm]))
        freq = np.fft.fftshift(np.fft.fftfreq(n_fft, d=APERTURE_AL_M / n_pupil))      # cycles per metre across the aperture
        p = np.zeros_like(_GRID1)
        for lam_nm, w in zip(LAMBDA_NM, photon_weights(nu_eff)):
            field = np.zeros(n_fft, complex)
            field[:n_pupil] = np.exp(2j * np.pi * wavefront / lam_nm)
            intensity = np.abs(np.fft.fftshift(np.fft.fft(field))) ** 2
            theta_mas = freq * lam_nm * 1e-9 * 206264806.0
            q = np.interp(_GRID1, theta_mas, intensity)
            p += w * q / q.sum()                                                      # each wavelength: unit area, then photon weight
        p = gaussian_filter1d(p, smear_mas)
        if tdi_mas >= 1.0:
            p = uniform_filter1d(p, int(round(tdi_mas)))
    d = np.interp(_GRID01, _GRID1, p)
    return d / (d.sum() * 0.1)


def _cdf(density):
    c = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * 0.1)])
    return c / c[-1] if c[-1] > 0 else c


def colour_cdf(nu_eff):
    '''cumulative nominal LSF for colour nu_eff: linear interpolation between tabulated colours (NU_GRID), clamped to its range as Gaia'''
    nu = float(np.clip(nu_eff, NU_GRID[0], NU_GRID[-1]))
    i = min(int(np.searchsorted(NU_GRID, nu, side='right')) - 1, len(NU_GRID) - 2)
    w = (nu - NU_GRID[i]) / (NU_GRID[i + 1] - NU_GRID[i])
    for j in (i, i + 1):
        if NU_GRID[j] not in _COLOUR:
            _COLOUR[NU_GRID[j]] = _cdf(lsf_density(NU_GRID[j]))
    return (1 - w) * _COLOUR[NU_GRID[i]] + w * _COLOUR[NU_GRID[i + 1]]


def lsf_basis(n_modes=4, n_train=80, seed=0, aberration_max_nm=60.0, smear_range=(12.0, 30.0), tdi_max_mas=25.0):
    '''
    Shape basis: the leading principal components of a family of plausible LSFs (random aberrations up to +-aberration_max_nm per term,
    blur in smear_range, top-hat up to tdi_max_mas; nu_eff = 1.43) minus the nominal LSF, with the component that only shifts the profile
    removed (the source positions carry the shift). Each mode is scaled to the family's spread, so its amplitude has a unit Gaussian prior.
    Returns dict(cdf = (n_modes, len(_GRID01)) cumulative modes, density, explained = variance fractions, training settings).
    '''
    key = (n_modes, n_train, seed, aberration_max_nm, smear_range, tdi_max_mas)
    if key not in _BASIS:
        rng = np.random.default_rng(seed)
        nominal = lsf_density(NU_DEFAULT)
        slope = np.gradient(nominal, 0.1)
        dev = []
        for _ in range(n_train):
            d = lsf_density(NU_DEFAULT, aberration_nm=rng.uniform(-aberration_max_nm, aberration_max_nm, 3), smear_mas=rng.uniform(*smear_range),
                            tdi_mas=rng.uniform(0.0, tdi_max_mas)) - nominal
            dev.append(d - (d @ slope) / (slope @ slope) * slope)
        dev = np.array(dev)
        _, sv, vt = np.linalg.svd(dev, full_matrices=False)
        modes = vt[:n_modes] * (sv[:n_modes, None] / np.sqrt(n_train))
        cdfs = np.array([np.concatenate([[0.0], np.cumsum(0.5 * (m[1:] + m[:-1]) * 0.1)]) for m in modes])
        _BASIS[key] = dict(cdf=cdfs, density=modes, explained=sv[:n_modes] ** 2 / np.sum(sv ** 2), settings=key)
    return _BASIS[key]


def colour_profile(x, u, nu_eff, coeffs=None, cdf=None):
    '''fraction of a unit point source at u (mas) in the samples centred at x (mas) for the colour LSF nu_eff, plus basis modes with
    amplitudes coeffs (None = nominal). cdf: an explicit cumulative LSF on _GRID01 instead (e.g. a mock truth).'''
    c = colour_cdf(nu_eff) if cdf is None else cdf
    if coeffs is not None and np.any(coeffs):
        c = c + np.tensordot(np.asarray(coeffs, float), lsf_basis(len(coeffs))['cdf'], 1)
    return np.interp(x - u + PIX / 2, _GRID01, c, left=c[0], right=c[-1]) - np.interp(x - u - PIX / 2, _GRID01, c, left=c[0], right=c[-1])


# ---------------------------------------------------------------------------------------------------------------- Gaia EDR3 LSF (digitized)
# Gaia's calibrated along-scan LSF as published in Rowell et al. 2021 (A&A 649, A11; arXiv:2012.02069): Fig. 11 (AF2-9 CCDs, window
# class WC1, both FOVs, nu_eff = 1.24 ... 1.72 /micron) and Fig. 2 (mean LSF H0 and basis components H1-H3), digitized from the raster
# figures by sample_fit/digitize_gaia_lsf.py into data/gaia_edr3_lsf_digitized.csv and data/gaia_edr3_lsf_basis_digitized.csv (method,
# offsets and error estimates in the file headers). CONVENTION: Gaia's L(u) already includes the pixel integration -- it is the flux
# fraction in one sample for a source at offset u (pix) from the sample centre -- so it is used as the per-sample flux directly
# (gaia_profile), NOT integrated again over the 58.933 mas sample as colour_profile / pixel_profile do with their densities.
# ASSUMED: Lorentzian wings C / (u^2 + g^2) beyond the digitized range (|u| > ~9 pix; fitted to 4.5 <= |u| <= edge on each side and
# scaled to join the digitized value at the edge); the total over the +-4000 mas grid is normalised to 1, as for the module's other LSFs
# (the tails beyond +-68 pix, ~0.5% of the flux, are dropped); linear interpolation in nu_eff between the five tabulated colours,
# clamped to 1.24-1.72 (Gaia's calibration range, Rowell et al. 2021 Table 2); the sign of u is taken to be the same as the module's x
# (sample minus source along scan; not verified against Gaia's AL pixel direction); FOV1 = preceding field of view.
# NOT included: dependence on AC position, CCD, time, AC rate, gate and window class (the 2D windows of G < 13 are WC0; WC1 is used for
# them as an approximation), and anything after EDR3.
GAIA_NU = (1.24, 1.36, 1.48, 1.60, 1.72)
_GAIA = {}
_DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')


def _read_csv(name):
    path = os.path.join(_DATA_DIR, name)
    with open(path) as f:
        lines = [l for l in f if not l.startswith('#')]
    names = lines[0].strip().split(',')
    arr = np.array([[float(v) for v in l.split(',')] for l in lines[1:]])
    return {n: arr[:, i] for i, n in enumerate(names)}


def _lorentz_tail(u, y, umin=4.5):
    '''fit C / (u^2 + g^2) on each side (umin <= |u| <= edge); returns [(C, g)] for the left and the right side'''
    from scipy.optimize import curve_fit
    out = []
    for side in (-1, 1):
        m = side * u >= umin
        p, _ = curve_fit(lambda uu, C, g: C / (uu ** 2 + g ** 2), u[m], y[m], p0=(0.2, 2.0), bounds=([0.0, 0.0], [10.0, 20.0]))
        out.append(tuple(p))
    return out


def gaia_lsf_tables():
    '''
    The digitized tables and the extended, normalised per-pixel LSFs on _GRID01 (cached). Returns dict(u = table grid (pix),
    table = {(fov, nu): L}, tails = {(fov, nu): [(C, g) left, (C, g) right]}, dens = {(fov, nu): L(_GRID01 / PIX)} normalised so
    that sum(dens) * 0.1 / PIX = 1, basis_u, basis = {'H0'.. 'H3': table}).
    '''
    if 'dens' not in _GAIA:
        t = _read_csv('gaia_edr3_lsf_digitized.csv')
        u = t['u_pix']
        ug = _GRID01 / PIX
        table, tails, dens = {}, {}, {}
        for fov in (1, 2):
            for nu in GAIA_NU:
                y = t['L_fov%d_nu%.2f' % (fov, nu)]
                (Cl, gl), (Cr, gr) = _lorentz_tail(u, y)
                left = Cl / (ug ** 2 + gl ** 2) * y[0] / (Cl / (u[0] ** 2 + gl ** 2))          # scaled to join the table at its ends
                right = Cr / (ug ** 2 + gr ** 2) * y[-1] / (Cr / (u[-1] ** 2 + gr ** 2))
                d = np.where(ug < u[0], left, np.where(ug > u[-1], right, np.interp(ug, u, y)))
                table[(fov, nu)], tails[(fov, nu)] = y, [(Cl, gl), (Cr, gr)]
                dens[(fov, nu)] = d / (d.sum() * 0.1 / PIX)
        b = _read_csv('gaia_edr3_lsf_basis_digitized.csv')
        _GAIA.update(u=u, table=table, tails=tails, dens=dens, basis_u=b['u_pix'], basis={n: b[n] for n in ('H0', 'H1', 'H2', 'H3')})
    return _GAIA


def gaia_lsf_density(nu_eff, fov):
    '''Gaia EDR3 LSF L(u) (pix^-1, pixel-integrated) on _GRID01 (u = _GRID01 / PIX) for colour nu_eff and FOV 1 or 2: linear
    interpolation between the tabulated colours, clamped to 1.24-1.72. Normalised: sum * 0.1 / PIX = 1.'''
    g = gaia_lsf_tables()['dens']
    nu = float(np.clip(nu_eff, GAIA_NU[0], GAIA_NU[-1]))
    i = min(int(np.searchsorted(GAIA_NU, nu, side='right')) - 1, len(GAIA_NU) - 2)
    w = (nu - GAIA_NU[i]) / (GAIA_NU[i + 1] - GAIA_NU[i])
    return (1 - w) * g[(int(fov), GAIA_NU[i])] + w * g[(int(fov), GAIA_NU[i + 1])]


def gaia_lsf(u_pix, nu_eff, fov):
    '''Gaia EDR3 LSF L(u) (pix^-1) at along-scan offsets u_pix (sample centre minus source, pix); see gaia_lsf_density'''
    return np.interp(np.asarray(u_pix, float) * PIX, _GRID01, gaia_lsf_density(nu_eff, fov), left=0.0, right=0.0)


def gaia_lsf_cdf(nu_eff, fov):
    '''cumulative of the Gaia EDR3 LSF over u on _GRID01: C(x) = int_{-4000 mas}^{x} L(x' / PIX) dx' / PIX, from 0 to 1. NOTE: the
    per-sample flux is L = PIX * dC/dx at x - u (gaia_profile), NOT C(x - u + PIX/2) - C(x - u - PIX/2), because L is already
    pixel-integrated.'''
    return _cdf(gaia_lsf_density(nu_eff, fov) / PIX)


def gaia_profile(x, u, nu_eff, fov):
    '''
    Fraction of a unit point source at along-scan position u (mas) in the samples centred at x (mas) for Gaia's EDR3 LSF: L((x - u) / PIX).
    fov: 1 or 2, or an array broadcastable with x - u (e.g. per transit, shape (n_transits, 1, 1)). Broadcast like colour_profile.
    '''
    dx = np.asarray(x, float) - np.asarray(u, float)
    fov = np.asarray(fov)
    p1 = np.interp(dx, _GRID01, gaia_lsf_density(nu_eff, 1), left=0.0, right=0.0) if np.any(fov == 1) else 0.0
    p2 = np.interp(dx, _GRID01, gaia_lsf_density(nu_eff, 2), left=0.0, right=0.0) if np.any(fov == 2) else 0.0
    if not np.all((fov == 1) | (fov == 2)):
        raise ValueError('fov must be 1 or 2')
    return np.where(fov == 1, p1, p2)


def gaia_lsf_basis():
    '''
    Gaia's mean LSF H0 and basis components H1-H3 (Rowell et al. 2021 Fig. 2; simulation-based, for both telescopes) as an optional
    alternative shape basis: dict(u = table grid (pix), table (4, n) pix^-1, density (4, len(_GRID01)) = H_n(_GRID01 / PIX), zero
    outside the digitized range |u| < ~10 pix (no tails assumed), cdf (4, len(_GRID01)) = cumulative over u (H0: ~0.98 at the end, the
    flux beyond 10 pix is not in the table; H1-H3: ~0 at the end)). Per-sample values: density at x - u (as gaia_profile; already
    pixel-integrated), e.g. gaia_basis_profile.
    '''
    g = gaia_lsf_tables()
    if 'basis_dens' not in g:
        ub = g['basis_u']
        dens = np.array([np.interp(_GRID01 / PIX, ub, g['basis'][n], left=0.0, right=0.0) for n in ('H0', 'H1', 'H2', 'H3')])
        cdf = np.array([np.concatenate([[0.0], np.cumsum(0.5 * (m[1:] + m[:-1]) * 0.1 / PIX)]) for m in dens])
        g['basis_dens'], g['basis_cdf'] = dens, cdf
    return dict(u=g['basis_u'], table=np.array([g['basis'][n] for n in ('H0', 'H1', 'H2', 'H3')]), density=g['basis_dens'],
                cdf=g['basis_cdf'])


def gaia_basis_profile(x, u, coeffs=(0.0, 0.0, 0.0)):
    '''per-sample flux of a unit source for Gaia's LSF model L = H0 + sum_n h_n H_n (n = 1..3; Rowell et al. 2021 Eq. 1 with u0 = 0)'''
    b = gaia_lsf_basis()['density']
    dens = b[0] + np.tensordot(np.asarray(coeffs, float), b[1:1 + len(coeffs)], 1)
    return np.interp(np.asarray(x, float) - np.asarray(u, float), _GRID01, dens, left=0.0, right=0.0)


def fov_from_times(t_yr):
    '''
    Field of view (1 = preceding, 2 = following) of each transit from the transit times (years; any zero point). Gaia sees a source
    in the preceding FOV and 106.5 min later in the following FOV (basic angle 106.5 deg, spin 60 arcsec/s); the next preceding-FOV
    transit is 253.5 min after a following-FOV one. gaiamock's scan times show exactly these gaps (106.6 and 253.6 min). A transit
    with neither gap to a neighbour is ambiguous: such transits get 1, 2, 1, 2, ... in time order (ASSUMED). Returns an int array.
    '''
    t = np.asarray(t_yr, float)
    order = np.argsort(t)
    gap = np.diff(t[order]) * 365.25 * 1440.0                  # minutes
    fov = np.zeros(len(t), int)
    pf = (gap > 100.0) & (gap < 113.0)                         # preceding -> following
    fp = (gap > 245.0) & (gap < 262.0)                         # following -> next preceding
    f = np.zeros(len(t), int)
    f[:-1][pf] = 1
    f[1:][pf] = 2
    f[:-1][fp & (f[:-1] == 0)] = 2
    f[1:][fp & (f[1:] == 0)] = 1
    unknown = np.nonzero(f == 0)[0]
    f[unknown] = 1 + (np.arange(len(unknown)) % 2)
    fov[order] = f
    return fov


# ---------------------------------------------------------------------------------------------------------------- fitter LSF models
# d['lsf_model'] = lsf_model(...) chooses the LSF that the fitter uses (model_counts, window_centroids, deblended_centroids, the neighbor
# search); without it the fitter uses the colour LSF (d['nu']) or the reference LSF as before. fit_samples(fit_lsf_shape=True) then fits
# the model's shape coefficients (Gaussian prior of width prior_sigma, centred on 0) and LSF origin(s). Kinds:
#   'colour'     the module's colour LSF (colour_profile) + the first n_modes modes of lsf_basis (densities, integrated over the sample)
#   'gaia_edr3'  Gaia's digitized EDR3 LSF of each transit's FOV (gaia_profile; the true LSF of lsf_truth=dict(gaia_edr3=True)); no modes
#   'gaia_h'     Gaia's simulated mean LSF H0 + h_n H_n, n = 1..n_modes <= 3 (Rowell et al. 2021 Fig. 2; per-sample values), H0 with
#                Lorentzian wings beyond the digitized |u| < 9.96 pix (as gaia_lsf_tables) and unit sum; no colour dependence
#   'table'      a per-sample basis dict from gaia_like_basis: nominal(nu_eff) interpolated between its training colours + its modes
# fov_shift: a separate LSF origin for FOV2 transits (lsf_shift2); fov_shape: separate shape coefficients for FOV2 (lsf_b*). Both need
# d['fov'] (simulate_windows returns it with Gaia's LSF as the truth; fov_from_times gives it for gaiamock scans).
_HBASIS = {}


def lsf_model(kind='colour', n_modes=None, fov_shift=False, fov_shape=False, basis=None, prior_sigma=1.0):
    '''fitter LSF model for d['lsf_model'] (see above). n_modes None: 4 ('colour'), 3 ('gaia_h'), all of basis ('table'), 0 ('gaia_edr3')'''
    if kind not in ('colour', 'gaia_edr3', 'gaia_h', 'table'):
        raise ValueError("kind must be 'colour', 'gaia_edr3', 'gaia_h' or 'table'")
    if n_modes is None:
        n_modes = dict(colour=N_MODES, gaia_edr3=0, gaia_h=3, table=0 if basis is None else len(basis['modes']))[kind]
    if kind == 'table' and basis is None:
        raise ValueError("kind 'table' needs basis (gaia_like_basis)")
    if kind == 'gaia_edr3' and n_modes:
        raise ValueError("kind 'gaia_edr3' has no shape modes")
    if n_modes > (3 if kind == 'gaia_h' else MAX_MODES) or (kind == 'table' and n_modes > len(basis['modes'])):
        raise ValueError('too many modes for this kind')
    m = dict(kind=kind, n_modes=int(n_modes), fov_shift=bool(fov_shift), fov_shape=bool(fov_shape), prior_sigma=float(prior_sigma))
    if kind == 'gaia_h':
        m.update(gaia_h_basis())
    elif kind == 'table':
        m.update(nu=np.asarray(basis['nu'], float), nominal=np.asarray(basis['nominal'], float), modes=np.asarray(basis['modes'][:n_modes]))
        m['strict_colour_support'] = bool(basis.get('strict_colour_support', False))
        if 'nominal_fov' in basis:
            m['nominal_fov'] = np.asarray(basis['nominal_fov'], float)
            if m['nominal_fov'].shape != (2,) + m['nominal'].shape:
                raise ValueError('nominal_fov must have shape (2, colours, profile grid)')
            m['fov_shift'] = True  # make FoV labels mandatory, even with fixed origins
        for key in ('nominal', 'nominal_fov'):
            if key in m and (not np.all(np.isfinite(m[key])) or np.any(m[key] < 0)):
                raise ValueError('nominal LSF profiles must be finite and nonnegative')
        if m['nominal'].shape != (len(m['nu']), len(_GRID01)) or np.any(np.diff(m['nu']) <= 0):
            raise ValueError('nominal must use the internal LSF grid and increasing training colours')
    return m


def gaia_h_basis():
    '''Gaia's H0 (with Lorentzian wings beyond the digitized range, unit sum) and H1-H3 as per-sample densities on _GRID01 for lsf_model'''
    if 'nominal' not in _HBASIS:
        g = gaia_lsf_tables()
        b = gaia_lsf_basis()
        u, h0 = g['basis_u'], g['basis']['H0']
        ug = _GRID01 / PIX
        (Cl, gl), (Cr, gr) = _lorentz_tail(u, h0)
        left = Cl / (ug ** 2 + gl ** 2) * h0[0] / (Cl / (u[0] ** 2 + gl ** 2))
        right = Cr / (ug ** 2 + gr ** 2) * h0[-1] / (Cr / (u[-1] ** 2 + gr ** 2))
        dens = np.where(ug < u[0], left, np.where(ug > u[-1], right, np.interp(ug, u, h0)))
        _HBASIS.update(nu=np.array([NU_DEFAULT]), nominal=(dens / (dens.sum() * 0.1 / PIX))[None], modes=b['density'][1:])
    return dict(_HBASIS)


def _model_uses_fov(m):
    return m['kind'] == 'gaia_edr3' or m['fov_shift'] or m['fov_shape']


def _shape_names(d):
    '''names of the fitted shape coefficients for d (the default colour fit: lsf_a1..lsf_a4)'''
    m = d.get('lsf_model')
    if m is None:
        return ['lsf_a%d' % (k + 1) for k in range(N_MODES)]
    out = ['lsf_a%d' % (k + 1) for k in range(m['n_modes'])]
    return out + (['lsf_b%d' % (k + 1) for k in range(m['n_modes'])] if m['fov_shape'] else [])


def _shift_names(d):
    m = d.get('lsf_model')
    return ['lsf_shift'] + (['lsf_shift2'] if m is not None and m['fov_shift'] else [])


def _table_nominal(m, nu, fov=1):
    '''nominal per-sample density of a 'table' or 'gaia_h' model at colour nu: linear in nu between the training colours, clamped'''
    grid = m['nu']
    if m.get('strict_colour_support', False) and not grid[0] <= nu <= grid[-1]:
        raise ValueError('target colour is outside the empirical calibration support')
    nominal = m['nominal_fov'][fov - 1] if 'nominal_fov' in m else m['nominal']
    if len(grid) == 1:
        return nominal[0]
    v = float(np.clip(nu, grid[0], grid[-1]))
    i = min(int(np.searchsorted(grid, v, side='right')) - 1, len(grid) - 2)
    w = (v - grid[i]) / (grid[i + 1] - grid[i])
    return (1 - w) * nominal[i] + w * nominal[i + 1]


def _model_profile_fov(m, x, u, nu, p, fov):
    '''per-sample profile of the lsf_model m for FOV fov (1 or 2) and parameters p (None = nominal shape, origin 0)'''
    nm = m['n_modes']
    shift, c = 0.0, None
    if p is not None:
        shift = p[NAMES.index('lsf_shift2' if (fov == 2 and m['fov_shift']) else 'lsf_shift')]
        if nm:
            i0 = NAMES.index('lsf_b1' if (fov == 2 and m['fov_shape']) else 'lsf_a1')
            c = p[i0:i0 + nm]
    if m['kind'] == 'colour':
        return colour_profile(x, u + shift, nu, c)
    dx = np.asarray(x, float) - (np.asarray(u, float) + shift)
    if m['kind'] == 'gaia_edr3':
        return np.interp(dx, _GRID01, gaia_lsf_density(nu, fov), left=0.0, right=0.0)
    dens = _table_nominal(m, nu, fov)
    if c is not None and np.any(c):
        dens = dens + np.tensordot(np.asarray(c, float), m['modes'][:nm], 1)
    return np.interp(dx, _GRID01, dens, left=0.0, right=0.0)


def _model_profile(d, m, x, u, star, p, fov):
    if m.get('required_window_class') == 'wc1' and d.get('nu') is None:
        raise ValueError('the DR4 WC1 response requires a measured colour for each component')
    nu = NU_DEFAULT if d.get('nu') is None else d['nu'][star]
    if not _model_uses_fov(m):
        return _model_profile_fov(m, x, u, nu, p, 1)
    if fov is None:
        if d.get('fov') is None:
            raise ValueError("this lsf_model needs d['fov'] (fov_from_times)")
        fov = np.asarray(d['fov']).reshape((-1,) + (1,) * (np.ndim(x) - 1))
    if np.ndim(fov) == 0:
        return _model_profile_fov(m, x, u, nu, p, int(fov))
    return np.where(fov == 1, _model_profile_fov(m, x, u, nu, p, 1), _model_profile_fov(m, x, u, nu, p, 2))


def gaia_like_basis(fovs=(1, 2), nus=GAIA_NU, n_modes=MAX_MODES, n_train=600, n_nominal=200, seed=0, stretch=(0.92, 1.12),
                    blur_mas=(0.0, 9.0), odd_scale=(0.85, 1.15), colour_interp=True):
    '''
    Shape basis from a family of Gaia-like LSFs (SIMULATION; for lsf_model('table', basis=...)). Each member is one of the digitized
    EDR3 curves (FOV in fovs, colour in nus, or with colour_interp a colour drawn uniformly between min(nus) and max(nus), linear between
    the two nearest training colours of that FOV), stretched in u by a factor drawn in stretch (L(u / s) / s; at nu_eff 1.43 the default
    0.92-1.12 gives FWHM 1.65-2.0 pix, the AF2-9 range of Rowell et al. 2021 Fig. 12), blurred by a Gaussian of sigma drawn in blur_mas
    (focus changes with time; ASSUMED range) and with its odd part (the asymmetry) scaled by a factor drawn in odd_scale (ASSUMED).
    These are per-sample LSFs (Gaia's L(u) is already integrated over the sample), so the stretch and blur act on L, not on the optical
    LSF: an approximation. nominal(nu_i) = the mean of n_nominal members at each training colour nu_i (all FOVs in fovs); members are
    compared with the nominal interpolated to their colour, the component that only shifts the profile is removed (the fitted origin
    carries the shift), and the leading principal components, scaled to the family's spread (unit Gaussian prior per coefficient), are
    the modes. Only the training colours and FOVs are used, so held-out colours or a held-out FOV test the basis honestly.
    Returns dict(nu, nominal (len(nus), len(_GRID01)), modes (n_modes, len(_GRID01)), explained (variance fraction of each of the first
    15 components), settings).
    '''
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(seed)
    nus = np.array(sorted(nus), float)
    x = _GRID1                                                      # 1-mas grid, symmetric about 0
    base = {(f, nu): np.interp(x, _GRID01, gaia_lsf_density(nu, f)) for f in fovs for nu in nus}

    def curve(f, nu):
        if len(nus) == 1:
            return base[(f, nus[0])]
        i = min(int(np.searchsorted(nus, nu, side='right')) - 1, len(nus) - 2)
        w = (nu - nus[i]) / (nus[i + 1] - nus[i])
        return (1 - w) * base[(f, nus[i])] + w * base[(f, nus[i + 1])]

    def member(f, nu):
        s = rng.uniform(*stretch)
        L = np.interp(x / s, x, curve(f, nu), left=0.0, right=0.0) / s
        sig = rng.uniform(*blur_mas)
        if sig > 0.05:
            L = gaussian_filter1d(L, sig)
        a = rng.uniform(*odd_scale)
        even, odd = 0.5 * (L + L[::-1]), 0.5 * (L - L[::-1])
        L = even + a * odd
        return L / (L.sum() / PIX)

    nominal = np.array([np.mean([member(fovs[k % len(fovs)], nu) for k in range(n_nominal)], 0) for nu in nus])

    def nominal_at(nu):
        if len(nus) == 1:
            return nominal[0]
        i = min(int(np.searchsorted(nus, nu, side='right')) - 1, len(nus) - 2)
        w = (nu - nus[i]) / (nus[i + 1] - nus[i])
        return (1 - w) * nominal[i] + w * nominal[i + 1]
    dev = []
    for k in range(n_train):
        f = fovs[k % len(fovs)]
        nu = rng.uniform(nus[0], nus[-1]) if colour_interp else nus[rng.integers(len(nus))]
        nom = nominal_at(nu)
        dv = member(f, nu) - nom
        slope = np.gradient(nom)
        dev.append(dv - (dv @ slope) / (slope @ slope) * slope)
    dev = np.array(dev)
    _, sv, vt = np.linalg.svd(dev, full_matrices=False)
    modes = vt[:n_modes] * (sv[:n_modes, None] / np.sqrt(n_train))
    to01 = lambda a: np.array([np.interp(_GRID01, x, r) for r in a])
    return dict(nu=nus, nominal=to01(nominal), modes=to01(modes), explained=sv[:15] ** 2 / np.sum(sv ** 2),
                settings=dict(fovs=tuple(fovs), nus=tuple(float(v) for v in nus), n_modes=n_modes, n_train=n_train, seed=seed, stretch=stretch,
                              blur_mas=blur_mas, odd_scale=odd_scale, colour_interp=colour_interp))


# ---------------------------------------------------------------------------------------------------------------- 2D windows: AC profile
# Window geometry (Rowell et al. 2021, Table 1; DR4 draft data model pp. 201, 207-208; work/06_window_model/WINDOW_FACTS.md): AF2-9 windows
# of G < 13 (onboard G, window classes WC0a/WC0b) have 18 AL x 12 AC samples of one pixel; the AC pixel is 176.8 mas (30 micron; Prusti et
# al. 2016, Sect. 3.3.2); the AC aperture is 0.50 m against 1.45 m AL (Prusti et al. 2016, Sect. 3.3.1). AF1 (18 x 6 samples of 1 x 2
# pixels) is not modelled: all N_CCD windows are AF2-9 windows.
AC_PIX = 176.8                                     # AC pixel = AC sample size of a 2D AF2-9 window (mas)
N_AC = 12                                          # AC samples of a 2D AF2-9 window
APERTURE_AC_M = 0.50
G_2D = 13.0                                        # 2D windows for G below this (onboard G; the exact boundary is not published)
_GRID_AC = np.arange(-20000.0, 20000.0 + 0.5, 1.0)  # grid (mas) of the cumulative AC profiles
_AC = {}


def across_scan_separation(psi, x, y):
    '''
    Projection (mas) of a sky offset (x = Delta ra*, y = Delta dec; mas) on the across-scan direction at scan angle psi (rad): the local-
    plane AC coordinate z = -x cos(psi) + y sin(psi), i.e. the along-scan direction (sin psi, cos psi) turned by +90 deg (from east to north).
    The convention of gaiamock_window.across_scan_offsets and gaia_dr4_image_lab; it is also DR4's: parallax factors computed with it
    (parallax_factor_ac) match the DR4 pre-release parallax_factor_ac (mean +0.71 = cos 45 deg, the solar aspect angle) to rms 0.0006-0.0012
    for all 12 pre-release sources (911 transits), against rms 1.42-1.43 for the opposite sign (sample_fit/windows_2d_test.py acsign).
    '''
    return -x * np.cos(psi) + y * np.sin(psi)


def parallax_factor_ac(t_ast_yr, psi, ra_deg, dec_deg, plx_factor_al=None):
    '''
    AC parallax factor per transit for gaiamock's scans (its scanning-law tables give only the AL factor): the parallax displacement for the
    Earth's barycentric position (astropy's built-in ephemeris) at the DR4 times (t_ast_yr from J2017.5) projected on the AC direction. With
    plx_factor_al, the result is scaled by the ratio that matches the AL factors (Gaia at L2 is ~1 % further from the Sun than the Earth).
    Matches the DR4 pre-release parallax_factor_ac to rms 0.0006-0.0012 (across_scan_separation).
    '''
    from astropy.time import Time
    from astropy.coordinates import get_body_barycentric
    t, psi = np.asarray(t_ast_yr, float), np.asarray(psi, float)
    e = get_body_barycentric('earth', Time(t * 365.25 + 2457936.875, format='jd', scale='tcb'), ephemeris='builtin').xyz.to('AU').value
    a, dl = np.radians(ra_deg), np.radians(dec_deg)
    fa = e[0] * np.sin(a) - e[1] * np.cos(a)                                                 # parallax displacement per mas of parallax
    fd = e[0] * np.cos(a) * np.sin(dl) + e[1] * np.sin(a) * np.sin(dl) - e[2] * np.cos(dl)
    scale = 1.0
    if plx_factor_al is not None:
        al = gt.along_scan_separation(psi, fa, fd)
        scale = float(np.sum(al * plx_factor_al) / np.sum(al * al))
    return scale * across_scan_separation(psi, fa, fd)


def ac_density(nu_eff=None, smear_mas=20.0):
    '''
    AC profile density (the PSF integrated along scan; unit area on _GRID_AC) of the ideal 0.50 m AC aperture, the AC analogue of the AL LSFs:
    nu_eff = None: band-averaged sinc^2 at 9 equally weighted wavelengths 450-850 nm (the recipe of lsf_cdf); nu_eff (1/micron): each
    wavelength's sinc^2 at unit area, weighted by photon_weights(nu_eff) (the recipe of lsf_density without aberrations). Both are smoothed
    by a Gaussian of smear_mas (the AL value; charge diffusion has the same angular size in both directions because the plate scale is the
    same). ASSUMED: no AC aberrations, no AC image motion; the real AC PSF of Gaia is not published.
    '''
    from scipy.ndimage import gaussian_filter1d
    if nu_eff is None:
        p = sum(np.sinc(APERTURE_AC_M * _GRID_AC / 206264806.0 / lam) ** 2 for lam in np.linspace(450e-9, 850e-9, 9))
    else:
        p = np.zeros_like(_GRID_AC)
        for lam_nm, w in zip(LAMBDA_NM, photon_weights(nu_eff)):
            q = np.sinc(APERTURE_AC_M * _GRID_AC / 206264806.0 / (lam_nm * 1e-9)) ** 2
            p += w * q / q.sum()
    if smear_mas > 0:
        p = gaussian_filter1d(p, smear_mas / (_GRID_AC[1] - _GRID_AC[0]))
    return p / (p.sum() * (_GRID_AC[1] - _GRID_AC[0]))


def ac_cdf(nu_eff=None):
    '''cumulative AC profile on _GRID_AC (cached): the reference (nu_eff None) or the colour profile, interpolated linearly between the
    tabulated colours NU_GRID and clamped to their range (as colour_cdf)'''
    def tab(nu):
        if nu not in _AC:
            dens = ac_density(nu)
            c = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * (_GRID_AC[1] - _GRID_AC[0]))])
            _AC[nu] = c / c[-1]
        return _AC[nu]
    if nu_eff is None:
        return tab(None)
    nu = float(np.clip(nu_eff, NU_GRID[0], NU_GRID[-1]))
    i = min(int(np.searchsorted(NU_GRID, nu, side='right')) - 1, len(NU_GRID) - 2)
    w = (nu - NU_GRID[i]) / (NU_GRID[i + 1] - NU_GRID[i])
    return (1 - w) * tab(NU_GRID[i]) + w * tab(NU_GRID[i + 1])


def ac_profile(z, v, nu_eff=None):
    '''fraction of a unit point source at AC position v (mas) that falls in the AC pixels centred at z (mas); broadcast'''
    c = ac_cdf(nu_eff)
    return np.interp(z - v + AC_PIX / 2, _GRID_AC, c, left=0.0, right=1.0) - np.interp(z - v - AC_PIX / 2, _GRID_AC, c, left=0.0, right=1.0)


def _ac_profile(d, z, v, star):
    '''AC profile of the binary (star 0) or the neighbor (star 1) for d: the reference profile unless d has colours (no fitted AC shape)'''
    return ac_profile(z, v, None if d.get('nu') is None else d['nu'][star])


def _is_2d(d):
    return d.get('window', '1d') == '2d'


def _window_flux(d, a):
    '''sum of a (counts-like array of d) over the samples of each window: the last axis (1D) or the last two (2D)'''
    return a.sum((-2, -1)) if _is_2d(d) else a.sum(-1)


def _profile(d, x, u, star, p=None, which='model', fov=None):
    '''window profile of the binary (star 0) or the neighbor (star 1) for d: the fitter's lsf_model if d has one (fov: 1 or 2 for an x
    without a transit axis; None = d['fov'] per transit along the first axis of x), else the reference LSF (with width scale) unless d
    has colours'''
    if d.get('dr4_line_response') is not None:
        from gaiamock3plus.sample_fit.dr4_line_response import line_profile
        return line_profile(d, x, u, star, fov=fov)
    if d.get('lsf_model') is not None:
        return _model_profile(d, d['lsf_model'], x, u, star, p, fov)
    shift = 0.0 if p is None else p[NAMES.index('lsf_shift')]
    if d.get('nu') is None:
        return pixel_profile(x, u + shift, 1.0 if p is None else 10 ** p[NAMES.index('log10_lsf_scale')])
    coeffs = None if p is None else p[NAMES.index('lsf_a1'):NAMES.index('lsf_a1') + N_MODES]
    return colour_profile(x, u + shift, d['nu'][star], coeffs)


def _sample_count(n_samples, window):
    n_samples = N_SAMPLES if n_samples is None else n_samples
    if window not in ('1d', '2d'):
        raise ValueError("window must be '1d' or '2d'")
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)) or n_samples not in (12, 18):
        raise ValueError('n_samples must be 12 or 18 AL samples')
    if window == '2d' and n_samples != N_SAMPLES:
        raise ValueError('2D simulation supports 18 AL samples only')
    return int(n_samples)


def counts_for_g(g_mag, background=0.0, window='1d', n_samples=18):
    '''counts per CCD for which a single star's centroid error (Cramer-Rao bound, Poisson + read noise) equals gaiamock's per-CCD error.
    background: per sample. window='2d': the AL error of the star centred in a 2D window (N_AC x N_SAMPLES samples of one pixel); for a
    centred symmetric profile the AL position is uncorrelated with the AC position and the flux, so the position-only bound is the full one.
    n_samples selects 12 or 18 AL samples for 1D. The finite centered reference profile sets each photon budget independently.
    The counts maintain the centroid-error target; they are not a measured detector count rate.'''
    n_samples = _sample_count(n_samples, window)
    target = float(gm.al_uncertainty_per_ccd_interp(g_mag))
    x = (np.arange(n_samples) - (n_samples - 1) / 2) * PIX
    h = 0.01
    dP = (pixel_profile(x, h) - pixel_profile(x, -h)) / (2 * h)
    P = pixel_profile(x, 0.0)
    if window == '2d':
        q = ac_profile((np.arange(N_AC) - (N_AC - 1) / 2) * AC_PIX, 0.0)
        P, dP = q[:, None] * P[None, :], q[:, None] * dP[None, :]
    sigma = lambda N: 1 / np.sqrt(np.sum((N * dP) ** 2 / (N * P + background + READ_NOISE ** 2)))
    lo, hi = 1.0, 1e12
    for _ in range(200):                                  # bisection in log N (sigma decreases with N)
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if sigma(mid) > target else (lo, mid)
    return float(np.sqrt(lo * hi))


def _kepler_E(M, e):
    E = M + e * np.sin(M)
    for _ in range(40):
        E = E - (E - e * np.sin(E) - M) / (1 - e * np.cos(E))
    return E


def relative_orbit_offset(t, P_yr, tp_yr, ecc, A, B, F, G):
    """Keplerian relative orbit (east, north) in mas at times t [yr]; Thiele-Innes constants in mas."""
    M = np.mod(2 * np.pi * (np.asarray(t, float) - tp_yr) / P_yr, 2 * np.pi)
    E = _kepler_E(M, ecc)
    X, Y = np.cos(E) - ecc, np.sqrt(1 - ecc ** 2) * np.sin(E)
    return B * X + G * Y, A * X + F * Y


def relative_orbit_starts(t, east, north, n=6, periods_yr=None, eccs=(0.0, 0.2, 0.4, 0.6, 0.8), n_phase=12):
    """Starting relative orbits for neighbor_motion='keplerian' from a track of relative positions (e.g. static fits in short time
    windows; resolve their 180 deg ambiguity by continuity first). For each (P, e, Tp) on a grid the Thiele-Innes constants follow by linear
    least squares. Returns up to n distinct dicts of rel_* start values, best first, each with its track residual 'track_rss'."""
    t, east, north = (np.asarray(v, float) for v in (t, east, north))
    span = max(np.ptp(t), 0.1)
    periods_yr = np.geomspace(0.5 * span, 30 * span, 28) if periods_yr is None else np.asarray(periods_yr, float)
    out = []
    for P in periods_yr:
        for e in eccs:
            for ph in np.arange(n_phase) / n_phase:
                tp = ph * P
                X, Y = (lambda E: (np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)))(_kepler_E(np.mod(2 * np.pi * (t - tp) / P, 2 * np.pi), e))
                D = np.c_[X, Y]
                (Bc, Gc) = np.linalg.lstsq(D, east, rcond=None)[0]
                (Ac, Fc) = np.linalg.lstsq(D, north, rcond=None)[0]
                rss = float(np.sum((D @ [Bc, Gc] - east) ** 2 + (D @ [Ac, Fc] - north) ** 2))
                out.append(dict(rel_P_yr=float(P), rel_tp_yr=float(tp), rel_ecc=float(e), rel_A=float(Ac), rel_B=float(Bc), rel_F=float(Fc),
                                rel_G=float(Gc), track_rss=rss))
    out.sort(key=lambda v: v['track_rss'])
    keep = []
    for v in out:
        if all(abs(np.log(v['rel_P_yr'] / k['rel_P_yr'])) > 0.15 or abs(v['rel_ecc'] - k['rel_ecc']) > 0.25 for k in keep):
            keep.append(v)
        if len(keep) == n:
            break
    return keep


def relative_position_at(fit, t):
    """Separation [mas] and position angle [deg, east of north] of the neighbor relative to the binary at times t [yr, the fit's time
    axis] from a fit_samples result. Keplerian fits evaluate the fitted orbit; linear fits the linear relative path. Use only inside
    the data interval unless the orbit is validated."""
    p = fit['p']
    nb = _neighbor_from_parameters(p)
    east, north = _neighbor_offset(np.atleast_1d(np.asarray(t, float)), nb)
    return np.hypot(east, north), np.degrees(np.arctan2(east, north)) % 360


def _is_keplerian(nb):
    return nb is not None and nb.get('rel_P_yr', 0.0) > 0


def _relative_offset(t, nb):
    return relative_orbit_offset(t, *(nb[k] for k in REL_NAMES[:7]))


def _quadratic_reflex(t, nb):
    """Outer reflex of the inner orbit center: Taylor curvature (quadratic) or -q R(t) (keplerian). Constant/linear reflex enter its
    baseline in the quadratic case."""
    if nb is None:
        return 0.0, 0.0
    if _is_keplerian(nb):
        xr, yr = _relative_offset(t, nb)
        return -nb['rel_q'] * xr, -nb['rel_q'] * yr
    factor = -0.5 * nb.get('outer_mu', 0.0) * np.asarray(t) ** 2
    return factor * nb.get('a_rel_ra', 0.0), factor * nb.get('a_rel_dec', 0.0)


def _neighbor_from_parameters(p):
    nb = dict(dra=p[12], ddec=p[13], pmra_rel=p[14], pmdec_rel=p[15])
    for key in ('dplx', 'a_rel_ra', 'a_rel_dec', 'outer_mu') + tuple(REL_NAMES):
        index = NAMES.index(key)
        nb[key] = p[index] if len(p) > index else 0.0
    return nb


def _neighbor_offset(t, nb):
    """Neighbor offset from the barycentre line minus the binary reflex: R(t) (keplerian) or the linear/quadratic tertiary offset."""
    if _is_keplerian(nb):
        return _relative_offset(t, nb)
    return gt.tertiary_offset(t, nb['dra'], nb['ddec'], nb.get('pmra_rel', 0.0), nb.get('pmdec_rel', 0.0),
                              nb.get('a_rel_ra', 0.0), nb.get('a_rel_dec', 0.0))


def _positions(t, psi, pf, astro, x1, y1, nb):
    """AL positions in mas; coupled quadratic outer curvature is optional."""
    ra, dec, plx, pmra, pmdec = astro
    base_x, base_y = ra + pmra * t, dec + pmdec * t
    xb, yb = _quadratic_reflex(t, nb)
    u_b = gt.along_scan_separation(psi, base_x + x1 + xb, base_y + y1 + yb) + plx * pf
    if nb is None:
        return u_b, None
    xr, yr = _neighbor_offset(t, nb)
    u_n = gt.along_scan_separation(psi, base_x + xr + xb, base_y + yr + yb) + (plx + nb.get('dplx', 0.0)) * pf
    return u_b, u_n


def _ac_positions(t, psi, pf_ac, astro, x1, y1, nb):
    """AC positions, with the same physical curvature and differential parallax as AL."""
    ra, dec, plx, pmra, pmdec = astro
    base_x, base_y = ra + pmra * t, dec + pmdec * t
    xb, yb = _quadratic_reflex(t, nb)
    v_b = across_scan_separation(psi, base_x + x1 + xb, base_y + y1 + yb) + plx * pf_ac
    if nb is None:
        return v_b, None
    xr, yr = _neighbor_offset(t, nb)
    v_n = across_scan_separation(psi, base_x + xr + xb, base_y + yr + yb) + (plx + nb.get('dplx', 0.0)) * pf_ac
    return v_b, v_n


def _gaia_truth(lsf_truth):
    return lsf_truth is not None and bool(lsf_truth.get('gaia_edr3', False))


def _true_al_profile(x, t, colours, lsf_truth):
    '''true AL profile prof(u, star) of simulate_windows when colours or lsf_truth are set, and the per-transit FOV (None unless Gaia's
    LSF is the truth)'''
    if _gaia_truth(lsf_truth):
        nus = (NU_DEFAULT, NU_DEFAULT) if colours is None else colours
        fov = lsf_truth.get('fov')
        fov = fov_from_times(t) if fov is None else np.broadcast_to(np.asarray(fov, int), np.shape(t))
        f = fov.reshape((-1,) + (1,) * (np.ndim(x) - 1))
        return (lambda u, star: gaia_profile(x, u, nus[star], f)), fov
    truth = [None if lsf_truth is None else _cdf(lsf_density(nu, **lsf_truth)) for nu in colours]
    return (lambda u, star: colour_profile(x, u, colours[star], cdf=truth[star])), None


def simulate_windows(t, psi, pf, astro, photocenter_xy, neighbor, g_mag, rng, background=20.0, centring_mas=20.0, lsf_scale=1.0,
                     colours=None, lsf_truth=None, window='1d', pf_ac=None, centring_ac_mas=60.0, n_samples=None,
                     *, dr4_response=None, detector=None, source_electrons=None):
    '''
    Mock window samples for one source. astro = (ra, dec, plx, pmra, pmdec) in mas, mas/yr; photocenter_xy = (x1, y1) per transit;
    neighbor = dict(dra, ddec, flux_ratio, pmra_rel, pmdec_rel, dplx) or None. Optional a_rel_ra/a_rel_dec [mas/yr^2] and
    outer_mu=m3/M_total add coupled relative acceleration and negative inner reflex. Each CCD window is centred on the binary's position with a
    Gaussian error of centring_mas (random sub-sample phase). lsf_scale: true LSF width / nominal (to simulate a wrong LSF).
    colours = (nu_eff of the binary, nu_eff of the neighbor) in 1/micron: use the colour LSF of each star (None = the colourless reference
    LSF). lsf_truth: with colours, a dict of lsf_density settings for the TRUE LSF (aberration_nm, smear_mas, tdi_mas or gauss_sigma_mas;
    None = the nominal colour LSF). lsf_truth=dict(gaia_edr3=True, fov=None): the TRUE AL LSF is Gaia's digitized EDR3 LSF
    (gaia_profile) for each star's colour (colours, or NU_DEFAULT for both if colours is None) and each transit's field of view: fov =
    1 or 2 per transit, or None = fov_from_times(t); lsf_scale is then ignored and d['fov'] is returned. The fitter's own LSF is
    unchanged (d['nu'] = colours as before), so this is a test of a wrong LSF model. The fitter assumes d['nu'] = colours; set d['nu']
    to other values to test wrong colours.
    dr4_response: an optional measured BrightWindowPSF or LineWindowLSF from sample_fit.dr4_psf.
    detector supplies the observing configuration; source_electrons overrides the source count scale.
    The empirical response is also attached to the returned data for model_counts and centroid fitting.
    Returns dict(x, counts, sigma, t, psi, plx_factor, n_counts, background, nu, n_samples).
    n_samples=None preserves the 18-sample default. Explicit 12-sample windows are supported for 1D only.
    The finite reference window's centered CRB sets the photon budget. Changing the sample count does not choose a new LSF calibration.
    x and counts have shape (n_transits, N_CCD, n_samples).
    window='2d': 2D windows of N_AC x N_SAMPLES one-pixel samples (G < 13; the caller decides, see G_2D). pf_ac: AC parallax factor per
    transit (required; parallax_factor_ac for gaiamock scans, DR4's parallax_factor_ac for real geometry). The AC window centre has a
    Gaussian error of centring_ac_mas (default 60 mas = 0.34 AC pixel, the AL fraction; ASSUMED). background is per 1D sample (12 AC
    pixels); a 2D sample (one pixel) gets background / N_AC. lsf_scale and lsf_truth change only the AL LSF; the AC profile is the nominal
    one of each star's colour. Then x (AL centres) has shape (n_transits, N_CCD, N_SAMPLES), z (AC centres) (n_transits, N_CCD, N_AC) and
    counts, sigma (n_transits, N_CCD, N_AC, N_SAMPLES); d also has plx_factor_ac and window = '2d'.
    '''
    t, psi, pf = (np.asarray(a, float) for a in (t, psi, pf))
    if dr4_response is not None:
        from gaiamock3plus.sample_fit.dr4_psf import simulate
        if window != dr4_response.window or (n_samples is not None and n_samples != dr4_response.n_samples):
            raise ValueError('Window dimensions must match the empirical DR4 response')
        if lsf_truth is not None or lsf_scale != 1.0:
            raise ValueError('Choose one simulation response')
        return simulate(dr4_response, detector, t, psi, pf, astro, photocenter_xy, neighbor, g_mag, rng,
                        background, centring_mas, colours, pf_ac, centring_ac_mas, source_electrons)
    if detector is not None or source_electrons is not None:
        raise ValueError('detector and source_electrons require dr4_response')
    n_samples = _sample_count(n_samples, window)
    if window == '2d':
        return _simulate_windows_2d(t, psi, pf, np.asarray(pf_ac, float), astro, photocenter_xy, neighbor, g_mag, rng, background / N_AC,
                                    centring_mas, centring_ac_mas, lsf_scale, colours, lsf_truth)
    u_b, u_n = _positions(t, psi, pf, astro, *photocenter_xy, neighbor)
    N = counts_for_g(g_mag, background, n_samples=n_samples)
    centre = u_b[:, None] + centring_mas * rng.normal(size=(len(t), N_CCD))
    x = centre[..., None] + (np.arange(n_samples) - (n_samples - 1) / 2) * PIX
    fov = None
    if colours is None and not _gaia_truth(lsf_truth):
        prof = lambda u, star: pixel_profile(x, u, lsf_scale)
    else:
        prof, fov = _true_al_profile(x, t, colours, lsf_truth)
    model = N * prof(u_b[:, None, None], 0) + background
    if neighbor is not None:
        model = model + N * neighbor['flux_ratio'] * prof(u_n[:, None, None], 1)
    counts = rng.poisson(model) + READ_NOISE * rng.normal(size=model.shape)
    d = dict(x=x, counts=counts, sigma=np.sqrt(np.maximum(model, 1.0) + READ_NOISE ** 2), t=t, psi=psi, plx_factor=pf,
             n_counts=N, n_samples=n_samples, photon_budget_model='finite_reference_profile_CRB_matched_to_gaiamock',
             background=background, g_mag=g_mag, nu=None if colours is None else tuple(colours),
             nu_true=None if colours is None else tuple(colours), lsf_truth=lsf_truth)
    if fov is not None:
        d['fov'] = fov
    return d


def _simulate_windows_2d(t, psi, pf, pf_ac, astro, photocenter_xy, neighbor, g_mag, rng, bkg, centring_mas, centring_ac_mas, lsf_scale,
                         colours, lsf_truth):
    '''2D windows for simulate_windows (bkg per one-pixel sample)'''
    u_b, u_n = _positions(t, psi, pf, astro, *photocenter_xy, neighbor)
    v_b, v_n = _ac_positions(t, psi, pf_ac, astro, *photocenter_xy, neighbor)
    N = counts_for_g(g_mag, bkg, window='2d')
    shape = (len(t), N_CCD)
    x = (u_b[:, None] + centring_mas * rng.normal(size=shape))[..., None] + (np.arange(N_SAMPLES) - (N_SAMPLES - 1) / 2) * PIX
    z = (v_b[:, None] + centring_ac_mas * rng.normal(size=shape))[..., None] + (np.arange(N_AC) - (N_AC - 1) / 2) * AC_PIX
    fov = None
    if colours is None and not _gaia_truth(lsf_truth):
        prof = lambda u, v, star: ac_profile(z, v[:, None, None])[..., :, None] * pixel_profile(x, u[:, None, None], lsf_scale)[..., None, :]
    else:
        al_prof, fov = _true_al_profile(x, t, colours, lsf_truth)
        prof = lambda u, v, star: (ac_profile(z, v[:, None, None], None if colours is None else colours[star])[..., :, None]
                                   * al_prof(u[:, None, None], star)[..., None, :])
    model = N * prof(u_b, v_b, 0) + bkg
    if neighbor is not None:
        model = model + N * neighbor['flux_ratio'] * prof(u_n, v_n, 1)
    counts = rng.poisson(model) + READ_NOISE * rng.normal(size=model.shape)
    d = dict(x=x, z=z, counts=counts, sigma=np.sqrt(np.maximum(model, 1.0) + READ_NOISE ** 2), t=t, psi=psi, plx_factor=pf,
             plx_factor_ac=pf_ac, window='2d', n_counts=N, n_samples=N_SAMPLES,
             photon_budget_model='finite_reference_profile_CRB_matched_to_gaiamock', background=bkg, g_mag=g_mag, nu=None if colours is None else tuple(colours),
             nu_true=None if colours is None else tuple(colours), lsf_truth=lsf_truth)
    if fov is not None:
        d['fov'] = fov
    return d


def _one_star_2d(d, y, s, p=None, n_iter=30):
    '''
    One-star fit (AL position, AC position, flux; background already subtracted from y) to every 2D window, as Gaia's IPD of a 2D window:
    Gauss-Newton vectorized over all windows, steps limited to one pixel. Profiles of the binary (star 0) with the LSF settings of p
    (None = reference). Returns (al, ac, flux, var_al): var_al is the Cramer-Rao variance of the AL position (AC and flux marginalized).
    '''
    x, z = d['x'], d['z']
    a, c = x.mean(-1), z.mean(-1)
    flux = np.maximum(y.sum((-2, -1)), 1.0)
    h = 0.01
    lim = np.array([PIX, AC_PIX, np.inf])
    for _ in range(n_iter):
        if d.get('dr4_response') is not None:
            m = _profile_2d(d, a, c, 0, p)
            da = (_profile_2d(d, a+h, c, 0, p)-_profile_2d(d, a-h, c, 0, p))/(2*h)
            dc = (_profile_2d(d, a, c+h, 0, p)-_profile_2d(d, a, c-h, 0, p))/(2*h)
            jac = np.stack((flux[...,None,None]*da, flux[...,None,None]*dc, m), axis=-1)
        else:
            pa = _profile(d, x, a[..., None], 0, p)
            da = (_profile(d, x, a[..., None] + h, 0, p) - _profile(d, x, a[..., None] - h, 0, p)) / (2 * h)
            qc = _ac_profile(d, z, c[..., None], 0)
            dc = (_ac_profile(d, z, c[..., None] + h, 0) - _ac_profile(d, z, c[..., None] - h, 0)) / (2 * h)
            m = qc[..., :, None] * pa[..., None, :]
            jac = np.stack([flux[..., None, None] * qc[..., :, None] * da[..., None, :], flux[..., None, None] * dc[..., :, None] * pa[..., None, :], m], -1)
        jac = jac / s[..., None]
        r = (y - flux[..., None, None] * m) / s
        hess = np.einsum('...jki,...jkl->...il', jac, jac)
        step = np.linalg.solve(hess, np.einsum('...jki,...jk->...i', jac, r)[..., None])[..., 0]
        step = np.clip(step, -lim, lim)
        a, c, flux = a + step[..., 0], c + step[..., 1], flux + step[..., 2]
    return a, c, flux, np.linalg.inv(hess)[..., 0, 0]


def window_centroids(d):
    '''
    One-star fit (position and flux; background known) to every window, as Gaia's image processing does: the centroid route.
    Returns per-transit arrays (t, psi, plx_factor, ast_obs, ast_err) with the CCDs of a transit combined by inverse variance.
    2D windows: free AL position, AC position and flux (_one_star_2d); only the AL positions are returned.
    '''
    if has_apertures(d):
        raise ValueError('Use fit_samples for native AC apertures, which require a pixel likelihood')
    if _is_2d(d):
        pos, _, _, var = _one_star_2d(d, d['counts'] - d['background'], d['sigma'])
        w = 1 / var
        return d['t'], d['psi'], d['plx_factor'], (pos * w).sum(-1) / w.sum(-1), 1 / np.sqrt(w.sum(-1))
    x, y, s = d['x'], d['counts'] - d['background'], d['sigma']
    pos = x[..., x.shape[-1] // 2].copy()
    flux = np.maximum(y.sum(-1), 1.0)
    for _ in range(30):                                     # Gauss-Newton, vectorized over all windows
        h = 0.01
        P = _profile(d, x, pos[..., None], 0)
        dP = (_profile(d, x, pos[..., None] + h, 0) - _profile(d, x, pos[..., None] - h, 0)) / (2 * h)
        r = (y - flux[..., None] * P) / s
        Ja, Jb = flux[..., None] * dP / s, P / s
        a11, a12, a22 = (Ja * Ja).sum(-1), (Ja * Jb).sum(-1), (Jb * Jb).sum(-1)
        b1, b2 = (Ja * r).sum(-1), (Jb * r).sum(-1)
        det = a11 * a22 - a12 ** 2
        pos = pos + (a22 * b1 - a12 * b2) / det
        flux = flux + (a11 * b2 - a12 * b1) / det
    err = np.sqrt(a22 / det)                                 # Cramer-Rao error of the position
    w = 1 / err ** 2
    obs = (pos * w).sum(-1) / w.sum(-1)
    return d['t'], d['psi'], d['plx_factor'], obs, 1 / np.sqrt(w.sum(-1))


N_MODES = 4                                                  # LSF shape modes (lsf_basis) in the parameter vector
NAMES = ['ra', 'dec', 'plx', 'pmra', 'pmdec', 'P', 'phi_p', 'ecc', 'A', 'B', 'F', 'G', 'dra', 'ddec', 'pmra_rel', 'pmdec_rel', 'log10_f',
         'log10_N', 'background', 'log10_lsf_scale', 'lsf_shift'] + ['lsf_a%d' % (k + 1) for k in range(MAX_MODES)] + \
        ['lsf_shift2'] + ['lsf_b%d' % (k + 1) for k in range(MAX_MODES)] + ['dplx', 'a_rel_ra', 'a_rel_dec', 'outer_mu'] + \
        ['rel_P_yr', 'rel_tp_yr', 'rel_ecc', 'rel_A', 'rel_B', 'rel_F', 'rel_G', 'rel_q']
SCALE = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 1.0, 0.01, 0.01, 0.1, 0.1, 0.1, 0.1, 1.0, 1.0, 0.1, 0.1, 0.01, 0.01, 1.0, 0.001, 0.1] + [0.1] * MAX_MODES
                 + [0.1] + [0.1] * MAX_MODES + [0.1, 0.01, 0.01, 0.1] + [0.1, 0.05, 0.01, 1.0, 1.0, 1.0, 1.0, 0.01])
REL_NAMES = ['rel_P_yr', 'rel_tp_yr', 'rel_ecc', 'rel_A', 'rel_B', 'rel_F', 'rel_G', 'rel_q']
# rel_*: Keplerian relative orbit of the neighbor about the binary (neighbor_motion='keplerian'). R(t) = neighbor - binary, Thiele-Innes
# constants rel_A..rel_G in mas, period in yr, periastron epoch in yr on the same time axis as d['t'], rel_q = m_neighbor / (m_binary +
# m_neighbor). Positions: binary = L(t) - q R(t), neighbor = L(t) + (1 - q) R(t), L = barycentre (ra, dec, plx, pmra, pmdec).
# lsf_a1..lsf_a4 are the modes of the default colour fit (N_MODES); lsf_a5..a8 are used only by an lsf_model with more modes. lsf_shift2 and
# lsf_b1..b8: the LSF origin and shape coefficients of FOV2 transits for an lsf_model with fov_shift / fov_shape (lsf_shift, lsf_a* then
# belong to FOV1). dplx and the quadratic outer-arc terms are appended; their opt-in controls are independent of LSF shape fitting.
# lsf_shift (mas): a constant along-scan offset of the LSF origin in every window (the same for both stars). An asymmetric LSF moves its
# centre; the source positions cannot absorb a constant along-scan offset because the scan direction changes (Gaia calibrates this
# origin, Rowell et al. 2026).


def model_counts(p, d, c_funcs):
    '''model counts of every sample for the parameter vector p (order NAMES)'''
    ra, dec, plx, pmra, pmdec, P, phi, ecc, A, B, F, G, dra, ddec, pmra_rel, pmdec_rel, lf, lN, bkg = p[:19]
    X, Y = gt._orbit_basis(d['t'], P, phi, ecc, c_funcs)
    nb = _neighbor_from_parameters(p)
    u_b, u_n = _positions(d['t'], d['psi'], d['plx_factor'], (ra, dec, plx, pmra, pmdec), B * X + G * Y, A * X + F * Y, nb)
    aperture = has_apertures(d)
    if _is_2d(d):
        if aperture:
            raise ValueError('Native DR4 AC apertures apply to 1D windows')
        v_b, v_n = _ac_positions(d['t'], d['psi'], d['plx_factor_ac'], (ra, dec, plx, pmra, pmdec), B * X + G * Y, A * X + F * Y, nb)
        return (10 ** lN) * _exposure_multiplier(d) * (_profile_2d(d, u_b, v_b, 0, p) + 10 ** lf * _profile_2d(d, u_n, v_n, 1, p)) + bkg
    primary = _profile(d, d['x'], u_b[:, None, None], 0, p)
    neighbor = _profile(d, d['x'], u_n[:, None, None], 1, p)
    if aperture:
        from gaiamock3plus.sample_fit.dr4_ac_aperture import component_throughput
        if d.get('dr4_line_response') is None or d.get('dr4_ac_response') is None:
            raise ValueError('Attach detector line and AC responses for native apertures')
        v_b, v_n = _ac_positions(d['t'], d['psi'], d['plx_factor_ac'], (ra, dec, plx, pmra, pmdec),
                                 B * X + G * Y, A * X + F * Y, nb)
        primary *= component_throughput(d, u_b, v_b, 0)
        neighbor *= component_throughput(d, u_n, v_n, 1)
    return (10 ** lN) * _exposure_multiplier(d) * (primary + 10 ** lf * neighbor) + bkg * sample_area(d)


def _exposure_multiplier(d):
    scale = d.get('dr4_exposure_scale')
    if scale is None:
        return 1.0
    return np.asarray(scale)[(...,) + (None,) * (2 if _is_2d(d) else 1)]


def _profile_2d(d, u, v, star, p=None):
    '''2D window profile (n_transits, N_CCD, N_AC, N_SAMPLES) of a star at AL positions u and AC positions v (one per transit): the
    empirical joint response if supplied, otherwise the separable AC profile x AL LSF.'''
    if d.get('dr4_response') is not None:
        from gaiamock3plus.sample_fit.dr4_psf import window_profile_2d
        return window_profile_2d(d, u, v, star)
    return _ac_profile(d, d['z'], v[:, None, None], star)[..., :, None] * _profile(d, d['x'], u[:, None, None], star, p)[..., None, :]


def _validate_windows(d):
    """Homogeneous samples; one epoch may contain a single native CCD window."""
    kind = d.get('window', '1d')
    if kind not in ('1d', '2d'):
        raise ValueError("window must be '1d' or '2d'")
    counts = np.asarray(d['counts'], float)
    if counts.ndim != (4 if kind == '2d' else 3) or min(counts.shape) < 1:
        raise ValueError('counts shape must be (epochs, CCDs, [AC samples,] AL samples)')
    if 'n_samples' in d and d['n_samples'] != counts.shape[-1]:
        raise ValueError('n_samples metadata must match the counts AL sample axis')
    for key in ('counts', 'sigma'):
        value = np.asarray(d[key], float)
        if value.shape != counts.shape or not np.all(np.isfinite(value)):
            raise ValueError(key + ' must be finite and have the counts shape')
    if np.any(np.asarray(d['sigma']) <= 0):
        raise ValueError('sigma must be positive')
    for key, shape in [('x', counts.shape[:2] + (counts.shape[-1],))] + ([('z', counts.shape[:3])] if kind == '2d' else []):
        value = np.asarray(d[key], float)
        if value.shape != shape or not np.all(np.isfinite(value)) or np.any(np.diff(value, axis=-1) <= 0):
            raise ValueError(key + ' must have finite increasing sample coordinates and the matching shape')
    if 'pixel_al_coordinates' in d or 'pixel_ac_coordinates' in d:
        from gaiamock3plus.sample_fit.dr4_psf import check_native_pixel_grid
        check_native_pixel_grid(d)
    if has_apertures(d):
        from gaiamock3plus.sample_fit.dr4_ac_aperture import validate_apertures
        validate_apertures(d)
    for key in ('t', 'psi', 'plx_factor') + (('plx_factor_ac',) if kind == '2d' or has_apertures(d) else ()):
        value = np.asarray(d[key], float)
        if value.shape != (len(counts),) or not np.all(np.isfinite(value)):
            raise ValueError(key + ' must be finite with one value per epoch')
    if 'background' in d:
        try:
            value = np.broadcast_to(np.asarray(d['background'], float), counts.shape)
        except ValueError as exc:
            raise ValueError('background must broadcast to counts') from exc
        if not np.all(np.isfinite(value)):
            raise ValueError('background must be finite')
    m = d.get('lsf_model')
    if m is not None and m.get('required_window_class') == 'wc1':
        if (kind != '1d' or counts.shape[-1] != 18 or not d.get('native_epoch_image')
                or d.get('metadata', {}).get('window_class') != 'wc1'):
            raise ValueError('the DR4 colour response requires native ungated 18-sample WC1 windows')
    if m is not None and _model_uses_fov(m):
        fov = np.asarray(d.get('fov'))
        if fov.shape != (len(counts),) or not np.all(np.isin(fov, (1, 2))):
            raise ValueError('this LSF needs FoV 1 or 2 for every epoch')


def _window_expand(d, value):
    return np.asarray(value).reshape(np.shape(d['counts'])[:2] + (1,) * (np.ndim(d['counts']) - 2))


def _profile_window_photometry(p, d, c_funcs):
    """Linear weighted N_w and B_w at fixed positions, relative flux and LSF.

    Coefficients are unconstrained electron estimates. Negative coefficients and
    singular designs are flagged. The optimizer never carries these nuisance columns.
    """
    pp = np.array(p, copy=True)
    pp[17:19] = 0.0
    profile = model_counts(pp, d, c_funcs)
    shape = profile.shape[:2]
    q = profile.reshape(shape + (-1,))
    y = np.asarray(d['counts']).reshape(q.shape)
    w = 1 / np.asarray(d['sigma']).reshape(q.shape) ** 2
    area = sample_area(d)
    sky = 1.0
    if has_apertures(d):
        sky = area.reshape(q.shape)
        w = np.where(sky > 0, w, 0.0)
    s0, s1, s2 = (w * sky * sky).sum(-1), (w * q * sky).sum(-1), (w * q * q).sum(-1)
    norms = np.stack([np.sqrt(s2), np.sqrt(s0)], -1)
    safe = np.where(norms > 0, norms, 1.0)
    normal = np.zeros(shape + (2, 2))
    normal[..., 0, 0], normal[..., 1, 1] = norms[..., 0] > 0, 1.0
    normal[..., 0, 1] = normal[..., 1, 0] = s1 / (safe[..., 0] * safe[..., 1])
    eig = np.linalg.eigvalsh(normal)
    rank = (eig > np.maximum(eig[..., -1:], 1.0) * 1e-10).sum(-1)
    inv = np.linalg.pinv(normal, rcond=1e-10)
    rhs = np.stack([(w * q * y).sum(-1), (w * sky * y).sum(-1)], -1) / safe
    beta = np.einsum('...ij,...j->...i', inv, rhs) / safe
    cov = inv / (safe[..., :, None] * safe[..., None, :])
    model = _window_expand(d, beta[..., 0]) * profile + _window_expand(d, beta[..., 1]) * area
    return dict(counts=beta[..., 0], background=beta[..., 1], conditional_covariance=cov, rank=rank,
                condition=np.where(eig[..., 0] > 0, eig[..., 1] / np.maximum(eig[..., 0], 1e-300), np.inf),
                model=model, nonpositive_counts=beta[..., 0] <= 0, negative_background=beta[..., 1] < 0)


def fitted_counts(fit, d, c_funcs):
    """Model samples including the fit's independent window flux/background."""
    if not fit.get('window_photometry', False):
        return model_counts(fit['p'], d, c_funcs)
    pp = np.array(fit['p'], copy=True)
    pp[17:19] = 0.0
    return (_window_expand(d, fit['window_counts']) * model_counts(pp, d, c_funcs)
            + _window_expand(d, fit['window_background']) * sample_area(d))


def _scaled_covariance(jac, rcond=1e-10):
    """Column-normalized SVD makes the rank diagnostic independent of parameter units."""
    jac = np.asarray(jac, float)
    norm = np.linalg.norm(jac, axis=0)
    scale = np.divide(1.0, norm, out=np.ones_like(norm), where=norm > 0)
    _, singular, vt = np.linalg.svd(jac * scale, full_matrices=False)
    good = singular > rcond * (singular[0] if len(singular) else 1.0)
    cov = (vt[good].T / singular[good] ** 2) @ vt[good] if np.any(good) else np.zeros((jac.shape[1],) * 2)
    cov *= scale[:, None] * scale[None, :]
    identified = norm > 0
    if np.any(~good):
        identified &= np.sum(vt[~good] ** 2, axis=0) < 1e-8
    if jac.shape[0] < jac.shape[1]:
        identified[:] = False
    return cov, dict(rank=int(good.sum()), n_parameters=jac.shape[1], rcond=rcond, singular_values=singular,
                     condition=float(singular[0] / singular[-1]) if len(singular) and singular[-1] > 0 else np.inf,
                     identifiable=identified)


def _fit_samples_only(d, values):
    if has_apertures(d):
        return np.asarray(values)[sample_area(d) > 0]
    return np.asarray(values).ravel()


def sample_residual(p, d, c_funcs, prior=None, window_photometry=False):
    """Whitened sample residual and explicit Gaussian-prior rows.

    Supply the augmented priors reported by fit['prior'] to reproduce the exact
    fit objective. Profiling re-solves each window's linear photometry at p.
    """
    model = _profile_window_photometry(p, d, c_funcs)['model'] if window_photometry else model_counts(p, d, c_funcs)
    residual = _fit_samples_only(d, (np.asarray(d['counts']) - model) / np.asarray(d['sigma']))
    prior = prior or {}
    return np.concatenate([residual, [(p[NAMES.index(k)] - v[0]) / v[1] for k, v in prior.items()]])


def fit_samples(d, start, c_funcs, prior=None, fit_lsf=False, fit_lsf_shape=False, orbit=True, bounds_ecc=(0.0, 0.99), period_bounds=(1.0, np.inf),
                neighbor=True, fit_dplx=False, window_photometry=False, max_nfev=2000,
                neighbor_motion='linear', outer_mass_fraction=None, rel_period_bounds_yr=(0.3, 200.0), rel_ecc_max=0.95):
    """Fit a point photocenter and one linear neighbor with fixed independent errors.

    dplx stays zero unless fit_dplx=True. Priors are (mean, positive sigma).
    neighbor_motion='quadratic' adds relative acceleration [mas/yr^2] and coupled
    inner reflex, with external outer_mass_fraction=(m3/M_total, sigma), bounded
    to (0,1). This is a long-arc Taylor approximation; its validity needs an
    independent exact-orbit comparison for the intended target and uncertainty.
    neighbor_motion='keplerian' replaces the neighbor's offset and linear motion
    by a Keplerian relative orbit (REL_NAMES; start must give rel_P_yr > 0 and the
    other rel_* values, e.g. from relative_orbit_starts). The binary moves by
    -q R(t) and the neighbor by (1 - q) R(t) about the barycentre.
    window_photometry profiles independent N_w and B_w for each CCD window.
    Native DR4 AC apertures scale the sky term by collected area and exclude
    eliminated samples from the likelihood. See docs/dr4_native_apertures.md.
    Default shared flux/background and the existing parameter indices are retained.
    Offsets refer to the inner orbit center at t=0. A luminous inner binary is
    represented by a point at its photocenter; measurable image extent needs validation.
    """
    _validate_windows(d)
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError('max_nfev must be a positive integer')
    if fit_lsf and (d.get('nu') is not None or d.get('lsf_model') is not None):
        raise ValueError('fit_lsf is active only for the reference colourless LSF; use fit_lsf_shape for this profile')
    prior = dict(prior or {})
    if neighbor_motion not in ('linear', 'quadratic', 'keplerian'):
        raise ValueError("neighbor_motion must be 'linear', 'quadratic' or 'keplerian'")
    quadratic = neighbor_motion == 'quadratic'
    keplerian = neighbor_motion == 'keplerian'
    if keplerian:
        if not neighbor:
            raise ValueError('a keplerian relative orbit requires a neighbor')
        if not start.get('rel_P_yr', 0.0) > 0 or not 0 <= start.get('rel_ecc', 0.0) < 1:
            raise ValueError('keplerian motion needs start rel_P_yr > 0 and 0 <= rel_ecc < 1 (see relative_orbit_starts)')
        if any(start.get(k, 0.0) != 0 for k in ('dra', 'ddec', 'pmra_rel', 'pmdec_rel', 'a_rel_ra', 'a_rel_dec', 'outer_mu')):
            raise ValueError('keplerian motion: the relative orbit replaces dra, ddec and the relative motion; leave them at zero')
        if outer_mass_fraction is not None:
            raise ValueError('outer_mass_fraction belongs to quadratic motion; give a rel_q prior for keplerian motion')
    elif any(start.get(k, 0.0) != 0 for k in REL_NAMES) or any(k in prior for k in REL_NAMES):
        raise ValueError('rel_* parameters require neighbor_motion=keplerian')
    if quadratic:
        if not neighbor:
            raise ValueError('quadratic outer curvature requires a neighbor')
        if (not isinstance(outer_mass_fraction, (tuple, list, np.ndarray)) or len(outer_mass_fraction) != 2
                or not np.all(np.isfinite(outer_mass_fraction)) or not 0 < outer_mass_fraction[0] < 1
                or outer_mass_fraction[1] <= 0):
            raise ValueError('quadratic motion needs external outer_mass_fraction=(mean in (0,1), finite positive sigma)')
        if 'outer_mu' in prior:
            raise ValueError('supply the outer_mu prior once through outer_mass_fraction')
        prior['outer_mu'] = tuple(outer_mass_fraction)
    elif not keplerian and (outer_mass_fraction is not None or any(start.get(k, 0.0) != 0 for k in ('a_rel_ra', 'a_rel_dec', 'outer_mu'))):
        raise ValueError('supplied outer curvature or mass fraction requires neighbor_motion=quadratic')
    if not fit_dplx and (start.get('dplx', 0.0) != 0.0 or 'dplx' in prior):
        raise ValueError('a supplied differential parallax requires fit_dplx=True; default fixes dplx=0')
    if not neighbor:
        if fit_dplx:
            raise ValueError('fit_dplx requires a neighbor')
        prior = {k: v for k, v in prior.items() if k not in NAMES[12:17]}
    if fit_lsf_shape:
        if d.get('dr4_line_response') is not None:
            raise ValueError('The detector line profiles have fixed calibrated shapes')
        if d.get('dr4_response') is not None:
            raise ValueError('The empirical 2D response uses a fixed calibrated shape')
        if d.get('nu') is None and d.get('lsf_model') is None:
            raise ValueError('fit_lsf_shape needs colour LSFs or an lsf_model')
        sig = 1.0 if d.get('lsf_model') is None else d['lsf_model']['prior_sigma']
        prior.update({k: (0.0, sig) for k in _shape_names(d) if k not in prior})
    for key, value in prior.items():
        if (key not in NAMES or not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2
                or not np.isscalar(value[0]) or not np.isscalar(value[1]) or not np.isfinite(value[0]) or not value[1] > 0):
            raise ValueError('prior entries must use known names and (finite mean, positive sigma)')
    keys = list(prior)
    idx = [NAMES.index(k) for k in keys]
    pv, ps = np.array([prior[k][0] for k in keys]), np.array([prior[k][1] for k in keys])
    y, s = (_fit_samples_only(d, d[key]) for key in ('counts', 'sigma'))
    full = np.array([start.get(k, 0.0) for k in NAMES], float)
    if not np.all(np.isfinite(np.delete(full, 16))) or (not np.isfinite(full[16]) and not (not neighbor and full[16] == -np.inf)):
        raise ValueError('start values must be finite, except the fixed no-neighbor log flux')
    free = np.ones(len(NAMES), bool)
    free[NAMES.index('log10_lsf_scale')] = fit_lsf
    free[NAMES.index('lsf_shift'):] = False
    free[NAMES.index('dplx')] = fit_dplx
    if quadratic:
        free[[NAMES.index(k) for k in ('a_rel_ra', 'a_rel_dec', 'outer_mu')]] = True
        if not 0 < full[NAMES.index('outer_mu')] < 1:
            full[NAMES.index('outer_mu')] = outer_mass_fraction[0]
    if keplerian:
        free[12:16] = False
        free[[NAMES.index(k) for k in REL_NAMES]] = True
        qi = NAMES.index('rel_q')
        if not 0 < full[qi] < 1:
            full[qi] = 0.4
    if fit_lsf_shape:
        free[[NAMES.index(k) for k in _shift_names(d) + _shape_names(d)]] = True
    if not orbit:
        full[8:12], full[5] = 0.0, 1000.0
        free[5:12] = False
    if not neighbor:
        full[12:16], full[16] = 0.0, -np.inf
        free[12:17] = False
    if window_photometry:
        if any(k in prior for k in ('log10_N', 'background')):
            raise ValueError('global photometry priors cannot accompany independent window photometry')
        free[17:19] = False
    if any(not free[i] for i in idx):
        raise ValueError('prior supplied for an inactive parameter')

    def unpack(q):
        p = full.copy()
        p[free] = q
        return p

    def resid(q):
        p = unpack(q)
        model = _profile_window_photometry(p, d, c_funcs)['model'] if window_photometry else model_counts(p, d, c_funcs)
        r = (y - _fit_samples_only(d, model)) / s
        return np.concatenate([r, (p[idx] - pv) / ps]) if keys else r

    lo, hi = np.full(len(NAMES), -np.inf), np.full(len(NAMES), np.inf)
    lo[7], hi[7], lo[5], hi[5] = *bounds_ecc, *period_bounds
    if quadratic:
        lo[NAMES.index('outer_mu')], hi[NAMES.index('outer_mu')] = 0.0, 1.0
    if keplerian:
        for k, (a, b) in dict(rel_P_yr=rel_period_bounds_yr, rel_ecc=(0.0, rel_ecc_max), rel_q=(0.0, 1.0)).items():
            lo[NAMES.index(k)], hi[NAMES.index(k)] = a, b
    if not (0 <= bounds_ecc[0] < bounds_ecc[1] < 1) or not (0 < period_bounds[0] < period_bounds[1]):
        raise ValueError('require 0 <= eccentricity lower < upper < 1 and 0 < period lower < upper')
    q0 = np.clip(full, lo + 1e-9, hi - 1e-9)[free]
    sol = least_squares(resid, q0, bounds=(lo[free], hi[free]), x_scale=SCALE[free], method='trf', diff_step=1e-6, max_nfev=max_nfev)
    local_cov, diagnostic = _scaled_covariance(sol.jac)
    cov = np.full((len(NAMES), len(NAMES)), np.nan)
    public_cov = local_cov.copy()
    public_cov[~diagnostic['identifiable'], :] = np.nan
    public_cov[:, ~diagnostic['identifiable']] = np.nan
    cov[np.ix_(free, free)] = public_cov
    err = np.sqrt(np.maximum(np.diag(cov), 0))
    p, n = unpack(sol.x), y.size
    active = {NAMES[i]: int(v) for i, v in zip(np.flatnonzero(free), sol.active_mask) if v}
    period_at_bound = bool(orbit and (p[5] < 1.01 * period_bounds[0] or p[5] > 0.99 * period_bounds[1]))
    partial = bool(orbit and p[5] / 365.25 > np.ptp(d['t']))
    flags = ['quadratic_outer_arc_requires_validation'] if quadratic else []
    if keplerian:
        flags.append('keplerian_relative_orbit_elements_unvalidated')
    if diagnostic['rank'] < int(free.sum()):
        flags.append('rank_deficient')
    elif diagnostic['condition'] > 1e8:
        flags.append('ill_conditioned')
    if active:
        flags.append('active_parameter_bound')
        err[[NAMES.index(k) for k in active]] = np.nan
    if period_at_bound:
        flags.append('period_at_bound')
    if partial:
        flags.append('partial_orbit')
    if d.get('transit_id') is not None:
        flags.append('shared_transit_covariance_unmodelled')
    photo = _profile_window_photometry(p, d, c_funcs) if window_photometry else None
    n_profiled = 2 * np.prod(np.shape(d['counts'])[:2]) if window_photometry else 0
    out = dict(p=p, errors=err, names=NAMES, chi2=float(np.sum(sol.fun[:n] ** 2)), chi2_prior=float(np.sum(sol.fun[n:] ** 2)), n=n, n_samples=int(np.shape(d['counts'])[-1]),
               n_free=int(free.sum() + n_profiled), n_optimized=int(free.sum()), n_profiled=int(n_profiled),
               flux_ratio=float(10 ** p[16]), sigma_flux_ratio=float(10 ** p[16] * np.log(10) * err[16]) if neighbor else np.nan,
               covariance=cov, covariance_diagnostics=diagnostic, free_indices=np.flatnonzero(free), prior=prior, free_parameters=[k for k, use in zip(NAMES, free) if use],
               success=bool(sol.success and np.all(np.isfinite(sol.fun))), status='converged' if sol.success else 'optimizer_failed',
               optimizer_status=int(sol.status), message=str(sol.message),
               nfev=int(sol.nfev), optimality=float(sol.optimality), active_bounds=active, flags=flags,
               period_at_bound=period_at_bound, partial_orbit=partial, orbit=bool(orbit), fit_dplx=bool(fit_dplx),
               window_photometry=bool(window_photometry), noise_model='independent_fixed_sigma',
               model_counts=photo['model'] if photo is not None else model_counts(p, d, c_funcs),
               approximation='point_photocenter_one_' + neighbor_motion + '_neighbor', neighbor_motion=neighbor_motion)
    if quadratic:
        ai = [NAMES.index(k) for k in ('a_rel_ra', 'a_rel_dec')]
        mi = NAMES.index('outer_mu')
        out.update(outer_mass_fraction=(float(p[mi]), float(err[mi])), relative_acceleration_mas_yr2=p[ai].copy(),
                   relative_acceleration_errors_mas_yr2=err[ai].copy(), outer_arc_reference_epoch_yr=0.0,
                   outer_motion_validity='quadratic_outer_arc_requires_validation')
    if keplerian:
        ri = [NAMES.index(k) for k in REL_NAMES]
        out.update(relative_orbit=dict(zip(REL_NAMES, map(float, p[ri]))), relative_orbit_errors=dict(zip(REL_NAMES, map(float, err[ri]))),
                   relative_orbit_validity='positions inside the data interval only; elements unvalidated')
    if photo is not None:
        # Conditional linear error plus propagation through the nonlinear solution.
        dbeta = np.empty(photo['counts'].shape + (2, len(sol.x)))
        for j in range(len(sol.x)):
            h = 1e-5 * max(abs(sol.x[j]), SCALE[free][j], 1e-3)
            step = np.zeros(len(sol.x))
            step[j] = h
            plus = _profile_window_photometry(unpack(sol.x + step), d, c_funcs)
            minus = _profile_window_photometry(unpack(sol.x - step), d, c_funcs)
            dbeta[..., 0, j] = (plus['counts'] - minus['counts']) / (2 * h)
            dbeta[..., 1, j] = (plus['background'] - minus['background']) / (2 * h)
        marginal = photo['conditional_covariance'] + np.einsum('...ai,ij,...bj->...ab', dbeta, local_cov, dbeta)
        phot_err = np.sqrt(np.maximum(np.diagonal(marginal, axis1=-2, axis2=-1), 0))
        if diagnostic['rank'] < len(sol.x):
            phot_err[:] = np.nan
            marginal[:] = np.nan
        phot_err[photo['rank'] < 2] = np.nan
        marginal[photo['rank'] < 2] = np.nan
        out.update(window_counts=photo['counts'], window_background=photo['background'], window_counts_error=phot_err[..., 0],
                   window_background_error=phot_err[..., 1], window_photometry_covariance=marginal,
                   window_photometry_rank=photo['rank'], window_photometry_condition=photo['condition'],
                   window_photometry_conditional_covariance=photo['conditional_covariance'])
        for test, flag in [(photo['rank'] < 2, 'window_photometry_rank_deficient'),
                           (photo['nonpositive_counts'], 'nonpositive_window_source_counts'),
                           (photo['negative_background'], 'negative_window_background')]:
            if np.any(test):
                flags.append(flag)
        # Representative entries for old callers. Use fitted_counts for the model.
        p[17] = np.log10(max(float(np.median(photo['counts'])), 1e-300))
        p[18] = float(np.median(photo['background']))
    if orbit:
        A, B, F, G = p[8:12]
        a0 = gm.get_Campbell_elements(A, B, F, G)[0]
        u, v = 0.5 * (A ** 2 + B ** 2 + F ** 2 + G ** 2), A * G - B * F
        rt = np.sqrt(max(u ** 2 - v ** 2, 1e-300))
        grad = np.zeros(len(p))
        grad[8] = A + (A * u - G * v) / rt
        grad[9] = B + (B * u + F * v) / rt
        grad[10] = F + (F * u + B * v) / rt
        grad[11] = G + (G * u - A * v) / rt
        variance = grad[free] @ local_cov @ grad[free]
        identified = np.all(diagnostic['identifiable'][np.isin(np.flatnonzero(free), np.arange(5, 12))])
        sa0 = float(np.sqrt(max(variance, 0)) / (2 * a0)) if a0 > 0 and variance > 0 and identified and not active and not period_at_bound else np.nan
        out.update(a0_mas=float(a0), sigma_a0_mas=sa0)
    # A nominal goodness-of-fit diagnostic for the stated independent-error
    # likelihood. Priors and unmodelled correlations affect its calibration.
    dof = out['n'] - out['n_free']
    out['nominal_degrees_of_freedom'] = int(dof)
    out['chi2_per_dof'] = float(out['chi2'] / dof) if dof > 0 else np.nan
    out['residual_f2'] = float(np.sqrt(9 * dof / 2) *
                               ((out['chi2'] / dof) ** (1 / 3) + 2 / (9 * dof) - 1)) if dof > 0 else np.nan
    if dof <= 0:
        flags.append('insufficient_degrees_of_freedom')
    elif out['residual_f2'] > 5:
        flags.append('excess_sample_residuals')
    if _is_2d(d):
        flags.append('experimental_2d_psf')
    if has_apertures(d):
        flags.append('experimental_dr4_ac_apertures')
        if any(d.get('dr4_ac_colour_clipped', ())):
            flags.append('dr4_ac_colour_clipped_to_calibration')
    out['scientific_status'] = ('model_inadequate' if 'excess_sample_residuals' in flags else
                                'outside_validated_image_scope' if _is_2d(d) else
                                'requires_review' if flags else 'within_declared_model')
    out['uncertainty_status'] = 'local_gaussian' if not flags and out['success'] else 'requires_review'
    return out


def start_from_centroid_fit(fit, d, neighbor_motion='linear'):
    '''starting point for fit_samples from a gaiamock_tertiary fit (fit_orbital_solution_with_tertiary or fit_tertiary_cascade) to the
    window centroids of d'''
    th, ter = fit['theta'], fit['tertiary']['values']
    ra, dec, plx, pmra, pmdec = th[:5]
    P, ecc, phi = th[5], th[6], th[7]
    A, B, F, G = th[8:12]
    bkg = d['background']
    N = float(np.median(_window_flux(d, d['counts'] - bkg))) / (1 + ter['flux_ratio'])
    return dict(ra=ra, dec=dec, plx=plx, pmra=pmra, pmdec=pmdec, P=P, phi_p=phi, ecc=ecc, A=A, B=B, F=F, G=G, dra=ter['dra'], ddec=ter['ddec'],
                pmra_rel=ter.get('pmra_rel', 0.0), pmdec_rel=ter.get('pmdec_rel', 0.0), log10_f=np.log10(ter['flux_ratio']), log10_N=np.log10(N),
                background=float(np.median(bkg)), log10_lsf_scale=0.0, dplx=ter.get('dplx', 0.0),
                a_rel_ra=ter.get('accra_rel', 0.0) if neighbor_motion == 'quadratic' else 0.0,
                a_rel_dec=ter.get('accdec_rel', 0.0) if neighbor_motion == 'quadratic' else 0.0,
                outer_mu=float(fit.get('mass_fraction', (0.0,))[0]) if neighbor_motion == 'quadratic' else 0.0)


# ---------------------------------------------------------------------------------------------------------------- period search
def deblended_centroids(d, p, c_funcs=None, window_photometry=False, remove_outer_reflex=False):
    """
    Binary position in every window with the neighbor's light modelled and held fixed (its position, flux ratio and the LSF from the
    parameter vector p): a one-star fit for the binary on top of the neighbor's profile. Returns per-transit arrays (t, psi, plx_factor,
    ast_obs, ast_err), CCDs combined by inverse variance: positions without the neighbor's pull, for gaiamock's period search.
    2D windows: the neighbor's 2D profile is subtracted and the binary fitted in AL, AC and flux (_one_star_2d); AL positions returned.
    Default positions include the binary's fitted outer reflex. remove_outer_reflex=True subtracts its AL projection, as required by the
    native inner-orbit search. This optional correction uses the current p and never changes the fitted image likelihood.
    """
    if has_apertures(d):
        raise ValueError('Use fit_samples for native AC apertures, which require a pixel likelihood')
    x, s = d['x'], d['sigma']
    nb = _neighbor_from_parameters(p)
    _, u_n = _positions(d['t'], d['psi'], d['plx_factor'], p[:5], 0.0, 0.0, nb)
    N, f, bkg = 10 ** p[17], 10 ** p[16], p[18]
    reflex_al = gt.along_scan_separation(d['psi'], *_quadratic_reflex(d['t'], nb)) if remove_outer_reflex else 0.0
    if window_photometry:
        photo = _profile_window_photometry(p, d, c_funcs)
        N, bkg = _window_expand(d, photo['counts']), _window_expand(d, photo['background'])
    N = N * _exposure_multiplier(d)
    if _is_2d(d):
        _, v_n = _ac_positions(d['t'], d['psi'], d['plx_factor_ac'], p[:5], 0.0, 0.0, nb)
        pos, _, _, var = _one_star_2d(d, d['counts'] - bkg - N * f * _profile_2d(d, u_n, v_n, 1, p), s, p)
        w = 1 / var
        return d['t'], d['psi'], d['plx_factor'], (pos * w).sum(-1) / w.sum(-1) - reflex_al, 1 / np.sqrt(w.sum(-1))
    y = d['counts'] - bkg - N * f * _profile(d, x, u_n[:, None, None], 1, p)
    pos = x[..., x.shape[-1] // 2].copy()
    flux = np.maximum(y.sum(-1), 1.0)
    for _ in range(30):                                     # Gauss-Newton in (position, flux), vectorized over all windows
        h = 0.01
        P = _profile(d, x, pos[..., None], 0, p)
        dP = (_profile(d, x, pos[..., None] + h, 0, p) - _profile(d, x, pos[..., None] - h, 0, p)) / (2 * h)
        r = (y - flux[..., None] * P) / s
        Ja, Jb = flux[..., None] * dP / s, P / s
        a11, a12, a22 = (Ja * Ja).sum(-1), (Ja * Jb).sum(-1), (Jb * Jb).sum(-1)
        b1, b2 = (Ja * r).sum(-1), (Jb * r).sum(-1)
        det = a11 * a22 - a12 ** 2
        pos = pos + (a22 * b1 - a12 * b2) / det
        flux = flux + (a11 * b2 - a12 * b1) / det
    w = det / a22                                            # 1 / variance of the position (Cramer-Rao)
    return d['t'], d['psi'], d['plx_factor'], (pos * w).sum(-1) / w.sum(-1) - reflex_al, 1 / np.sqrt(w.sum(-1))


def _linear_5p(t, psi, pf, obs, err):
    M = np.vstack([np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), pf]).T / err[:, None]
    c = np.linalg.lstsq(M, obs / err, rcond=None)[0]
    return dict(ra=c[0], pmra=c[1], dec=c[2], pmdec=c[3], plx=c[4])


def _period_candidates(t, psi, pf, obs, err, c_funcs, L, U, n_candidates):
    """(P, phi_p, ecc) candidates: gaiamock's own optimizer, and the deepest minima of a circular-orbit chi2 periodogram, each polished by
    gaiamock's optimizer within +-10 % of its period"""
    cands = [tuple(gm.fit_orbital_solution_nonlinear(t, psi, pf, obs, err, c_funcs, L=np.array([L, 0, 0]), U=np.array([U, 2 * np.pi, 0.99])))]
    grid = np.exp(np.linspace(np.log(L), np.log(U), 3000))
    chi2 = np.array([gm.get_astrometric_chi2(t, psi, pf, obs, err, P, 0.0, 0.0, c_funcs)[0] for P in grid])
    mins = [i for i in range(1, len(grid) - 1) if chi2[i] <= chi2[i - 1] and chi2[i] <= chi2[i + 1]]
    for i in sorted(mins, key=lambda i: chi2[i]):
        if len(cands) >= n_candidates + 1:
            break
        if all(abs(grid[i] / c[0] - 1) > 0.05 for c in cands):
            lo, hi = max(L, 0.9 * grid[i]), min(U, 1.1 * grid[i])
            cands.append(tuple(gm.fit_orbital_solution_nonlinear(t, psi, pf, obs, err, c_funcs, L=np.array([lo, 0, 0]), U=np.array([hi, 2 * np.pi, 0.99]))))
    return cands


def search_samples(d, c_funcs, prior=None, n_candidates=3, fit_lsf_shape=False, period_range=(10.0, 1e4), n_rounds=2, verbose=False,
                   neighbor_search=None, fit_lsf=False, fit_dplx=False, window_photometry=False, max_nfev=2000,
                   neighbor_motion='linear', outer_mass_fraction=None):
    """
    Orbit fit of the window samples without a centroid-fit start. (1) Neighbor first: sample fit with no orbit (the binary as a single
    moving star) from a linear 5-parameter start on the window centroids and the neighbor prior. (2) Deblended centroids: the binary's
    position in each window with the neighbor modelled. (3) Period candidates on these positions: gaiamock's optimizer and the deepest
    circular-periodogram minima. (4) Full sample fit from each candidate; the best (data + prior chi2) is kept. Steps 2-4 repeat with the
    neighbor of the best fit (n_rounds). prior: as fit_samples, must give the neighbor's dra, ddec (and preferably log10_f).
    prior=None: no position prior. find_neighbor (options in the dict neighbor_search) looks for a neighbor in the windows first; a detected
    neighbor is only the starting point (no prior), and if its mirror position is about as good both are tried and the better final fit
    (data chi2) is kept. Without a detection the fit has no neighbor (flux ratio fixed at 0).
    fit_lsf: also fit the LSF width (reference LSF) in every fit, including find_neighbor's.
    fit_dplx opts into a differential parallax; window_photometry profiles N/B per CCD window and currently requires a supplied prior.
    max_nfev bounds each sample optimizer. A failed search returns best=None and retains every failed attempt in the diagnostics.
    Returns (best fit, dict(no_orbit fit, candidates = [(P_start, fit)], delta_chi2 = chi2(no orbit) - chi2(best), delta_bic
    [, neighbor_search = find_neighbor result when prior=None])).
    """
    _validate_windows(d)
    if n_candidates < 0 or n_rounds < 1 or not 0 < period_range[0] < period_range[1] or not np.isfinite(period_range[1]):
        raise ValueError('search requires n_candidates >= 0, n_rounds >= 1 and finite positive increasing period_range')
    kw = dict(n_candidates=n_candidates, fit_lsf_shape=fit_lsf_shape, period_range=period_range, n_rounds=n_rounds,
              verbose=verbose, fit_lsf=fit_lsf, fit_dplx=fit_dplx, window_photometry=window_photometry, max_nfev=max_nfev,
              neighbor_motion=neighbor_motion, outer_mass_fraction=outer_mass_fraction)
    if prior is not None:
        prior = dict(prior)
        start = dict(dra=prior['dra'][0], ddec=prior['ddec'][0], log10_f=prior.get('log10_f', (np.log10(0.1), 1.0))[0])
        start.update({k: prior[k][0] for k in ('pmra_rel', 'pmdec_rel', 'dplx', 'a_rel_ra', 'a_rel_dec') if k in prior})
        return _search(d, c_funcs, prior, start, **kw)
    if neighbor_motion != 'linear':
        raise NotImplementedError('quadratic outer-motion search currently requires an external neighbor prior')
    if window_photometry:
        raise NotImplementedError('independent window photometry currently requires an external neighbor prior for period search')
    ns = find_neighbor(d, c_funcs, **dict(dict(fit_lsf_shape=fit_lsf_shape, fit_lsf=fit_lsf, max_nfev=max_nfev), **(neighbor_search or {})))
    if ns.get('status') == 'single_star_fit_failed':
        return None, dict(status='neighbor_search_failed', neighbor_search=ns, candidates=[], delta_chi2=np.nan, delta_bic=np.nan)
    if not ns['detected']:
        starts = [None]
    else:
        starts = [ns['best']] + ([ns['mirror']] if ns['ambiguous'] else [])
    runs = []
    for c in starts:
        if verbose:
            print('neighbor start:', None if c is None else 'dra %.1f ddec %.1f f %.3f' % (c['dra'], c['ddec'], c['flux_ratio']))
        st = None if c is None else dict(dra=c['dra'], ddec=c['ddec'], pmra_rel=c['pmra_rel'], pmdec_rel=c['pmdec_rel'], log10_f=np.log10(c['flux_ratio']))
        runs.append(_search(d, c_funcs, {}, st, **kw))
    valid = [r for r in runs if r[0] is not None and r[0]['success']]
    best, info = min(valid, key=lambda r: r[0]['chi2']) if valid else runs[0]
    info['neighbor_run_outcomes'] = [r[1] for r in runs if r[1] is not info]
    info['neighbor_search'] = ns
    if best is not None:
        best['neighbor_detection_status'] = ns['status']
        best['neighbor_secure'] = ns['secure']
        best['flags'].append('neighbor_discovery_requires_calibration')
        best['uncertainty_status'] = 'requires_review'
    info['neighbor_starts'] = [None if c is None else (c['dra'], c['ddec']) for c in starts]
    return best, info


def _failed_sample_attempt(start, message):
    """Serializable failed-candidate metadata; no numerical result is manufactured."""
    return dict(success=False, status='numerical_failure', optimizer_status=-99, message=str(message), nfev=None,
                p=np.array([start.get(k, np.nan) for k in NAMES]), chi2=np.inf, chi2_prior=np.inf,
                a0_mas=np.nan, sigma_a0_mas=np.nan, flags=['numerical_failure'])


def _search(d, c_funcs, prior, nb_start, n_candidates=3, fit_lsf_shape=False, period_range=(10.0, 1e4), n_rounds=2, verbose=False,
            fit_lsf=False, fit_dplx=False, window_photometry=False, max_nfev=2000, neighbor_motion='linear', outer_mass_fraction=None):
    """Prior/neighbor-start branch. No valid optimum returns (None, diagnostics)."""
    has_nb = nb_start is not None
    t, psi, pf, obs, err = window_centroids(d)
    start = _linear_5p(t, psi, pf, obs, err)
    f0 = 10 ** nb_start['log10_f'] if has_nb else 0.0
    source_counts = float(np.median(_window_flux(d, d['counts'] - d['background']))) / (1 + f0)
    if source_counts <= 0 or not np.isfinite(source_counts):
        raise ValueError('positive finite initial source counts are required')
    start.update(log10_N=float(np.log10(source_counts)), background=float(np.median(d['background'])))
    if has_nb:
        start.update(nb_start)
    options = dict(prior=prior, fit_lsf=fit_lsf, fit_lsf_shape=fit_lsf_shape, neighbor=has_nb,
                   fit_dplx=bool(fit_dplx and has_nb), window_photometry=window_photometry, max_nfev=max_nfev,
                   neighbor_motion=neighbor_motion, outer_mass_fraction=outer_mass_fraction)
    try:
        flat = fit_samples(d, start, c_funcs, orbit=False, **options)
    except (FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
        flat = _failed_sample_attempt(start, exc)
    if not flat['success']:
        return None, dict(no_orbit=flat, candidates=[], status='no_orbit_fit_failed', delta_chi2=np.nan, delta_bic=np.nan)
    ref, best, tried = flat['p'], None, []
    for rnd in range(n_rounds):
        tt, ps, pff, ob, er = deblended_centroids(d, ref, c_funcs, window_photometry, neighbor_motion == 'quadratic')
        try:
            candidates = _period_candidates(tt, ps, pff, ob, er, c_funcs, *period_range, n_candidates)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
            tried.append(((np.nan, np.nan, np.nan), _failed_sample_attempt(dict(zip(NAMES, ref)), exc)))
            break
        for P, phi, ecc in candidates:
            if any(abs(P / q[0] - 1) < 0.01 and abs(ecc - q[2]) < 0.05 for q, _ in tried):
                continue
            st = dict(zip(NAMES, ref))
            try:
                _, mu = gm.get_astrometric_chi2(tt, ps, pff, ob, er, P, phi, ecc, c_funcs)
                st.update(ra=mu[0], pmra=mu[1], dec=mu[2], pmdec=mu[3], plx=mu[4], P=P, phi_p=phi, ecc=min(ecc, 0.95),
                          A=mu[7], B=mu[5], F=mu[8], G=mu[6])
                fit = fit_samples(d, st, c_funcs, period_bounds=period_range, **options)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError, RuntimeError) as exc:
                fit = _failed_sample_attempt(st, exc)
            tried.append(((P, phi, ecc), fit))
            if verbose:
                print('round %d start P %.1f: success %s chi2 %.3f %s' % (rnd, P, fit['success'], fit['chi2'], fit['message']))
            if fit['success'] and np.isfinite(fit['chi2'] + fit['chi2_prior']):
                if best is None or fit['chi2'] + fit['chi2_prior'] < best['chi2'] + best['chi2_prior']:
                    best = fit
        if best is None or not has_nb:
            break
        neighbor_indices = list(range(12, 17)) + ([NAMES.index('dplx')] if fit_dplx else [])
        if neighbor_motion == 'quadratic':
            neighbor_indices += [NAMES.index(k) for k in ('a_rel_ra', 'a_rel_dec', 'outer_mu')]
        if np.allclose(best['p'][neighbor_indices], ref[neighbor_indices], atol=1e-3):
            break
        ref = best['p']
    info = dict(no_orbit=flat, candidates=[(q[0], f) for q, f in tried],
                status='ok' if best is not None else 'all_orbit_candidates_failed', delta_chi2=np.nan, delta_bic=np.nan)
    if best is None:
        return None, info
    objective = best['chi2'] + best['chi2_prior']
    alternatives = [dict(period_days=float(f['p'][5]), start_period_days=float(q[0]),
                         delta_objective=float(f['chi2'] + f['chi2_prior'] - objective), success=bool(f['success']),
                         message=f.get('message', ''), nfev=f.get('nfev', 0)) for q, f in tried]
    best['period_alternatives'] = alternatives
    dchi2 = flat['chi2'] + flat['chi2_prior'] - objective
    info.update(delta_chi2=float(dchi2), delta_bic=float(dchi2 - (best['n_free'] - flat['n_free']) * np.log(best['n'])),
                period_alternatives=alternatives)
    best['orbit_score_delta_bic'] = info['delta_bic']
    best['orbit_score_above_10'] = bool(info['delta_bic'] > 10)
    if not best['orbit_score_above_10']:
        best.setdefault('flags', []).append('orbit_not_preferred_by_score')
        best['uncertainty_status'] = 'requires_review'
        if best.get('scientific_status') in (None, 'within_declared_model'):
            best['scientific_status'] = 'orbit_not_supported_by_score'
    return best, info


# ---------------------------------------------------------------------------------------------------------------- neighbor search (no prior)
# Each window is a 1D projection of the sky on the scan direction, and the scan angles differ between transits, so the light that a
# single-star model leaves in all windows can be mapped back onto the sky (tomography). The map below is a matched filter: for every trial
# offset (dra, ddec) from the binary, the least-squares flux of a point source there, fitted to the residuals of all windows at once, with
# its S/N. The binary's along-scan position is free in every transit (a nuisance parameter per transit, like the binary's own centroid),
# so the orbit, wrong astrometry and any other per-transit shift of the binary do not enter the map; the neighbor is found from the light
# it adds outside a shift of the binary's profile. A 1D window keeps the sign of the offset (the binary is the reference and the samples
# are ordered along the scan), so a neighbor at +s and at -s differ, but for a neighbor much closer than the LSF width (~100 mas) the part
# that is not a shift is nearly even in s (a broadening), and the mirror position (-dra, -ddec) then fits almost as well.
# ASSUMED: static neighbor in the map (its relative motion of a few mas over the mission is fitted only in the refinement), same parallax.

def fit_single_star(d, c_funcs, fit_lsf_shape=False, fit_lsf=False, max_nfev=2000):
    """single-star sample fit (no neighbor, no orbit) from a linear 5-parameter start on the window centroids; fit_lsf, fit_lsf_shape as
    fit_samples (the fitted LSF is then used by neighbor_map and fit_free_binary through p)"""
    t, psi, pf, obs, err = window_centroids(d)
    start = _linear_5p(t, psi, pf, obs, err)
    start.update(log10_N=float(np.log10(np.median((d['counts'] - d['background']).sum(-1)))), background=float(np.median(d['background'])))
    return fit_samples(d, start, c_funcs, fit_lsf=fit_lsf, fit_lsf_shape=fit_lsf_shape, orbit=False, neighbor=False, max_nfev=max_nfev)


def _free_binary_model(d, p, u_b, N, B, nb=None):
    """counts with the binary at a free along-scan position u_b per transit and a neighbor nb = (dra, ddec, pmra_rel, pmdec_rel, log10_f)
    relative to it (same parallax); LSF settings from p"""
    m = N * _profile(d, d['x'], u_b[:, None, None], 0, p) + B
    if nb is not None:
        s = gt.along_scan_separation(d['psi'], *gt.tertiary_offset(d['t'], *nb[:4]))
        m = m + N * 10 ** nb[4] * _profile(d, d['x'], (u_b + s)[:, None, None], 1, p)
    return m


def fit_free_binary(d, p, nb=None, f_max=1.0, fit_lsf=False, fit_lsf_shape=False, max_nfev=200):
    """
    Least-squares fit with the binary's along-scan position free in every transit (no astrometric or orbit model), its counts N and the
    background B, and optionally a neighbor nb = (dra, ddec, pmra_rel, pmdec_rel, log10_f) starting values (all five fitted).
    f_max: upper bound on the flux ratio. With the binary free in every transit, a neighbor of flux ratio f at +s and a binary at u is the
    same model as a binary at u + s with a neighbor of 1 / f at -s, so the fit needs f <= 1 (the window is centred on the brighter star).
    fit_lsf: also fit the LSF width scale (reference LSF only), shared by both stars.
    fit_lsf_shape: also fit the shape coefficients of d's LSF (_shape_names: the colour modes, or those of d['lsf_model'], per FOV if it
    says so), shared by both stars, with their Gaussian priors (prior rows are included in chi2). The LSF origin is not fitted: the free
    per-transit positions absorb it.
    p: parameter vector (order NAMES) for the starting position of the binary and the LSF settings. Returns dict(u_b, N, B, nb, nb_err,
    chi2, model, n_par, p = p with the fitted N, B and LSF width).
    """
    if has_apertures(d):
        raise ValueError('Use fit_samples for native AC apertures, which require a pixel likelihood')
    _validate_windows(d)
    if _is_2d(d):
        raise NotImplementedError('free-position neighbor discovery supports 1D windows only')
    if fit_lsf and (d.get('nu') is not None or d.get('lsf_model') is not None):
        raise ValueError('fit_lsf is inactive for this profile')
    from scipy import sparse
    T, n_win = d['x'].shape[0], d['x'][0].size
    u0, _ = _positions(d['t'], d['psi'], d['plx_factor'], p[:5], 0.0, 0.0, None)
    y, s = d['counts'].ravel(), d['sigma'].ravel()
    i_w = NAMES.index('log10_lsf_scale')
    n_l = 1 if fit_lsf else 0
    i_c = [NAMES.index(k) for k in _shape_names(d)] if fit_lsf_shape else []
    n_c = len(i_c)
    sig_c = 1.0 if d.get('lsf_model') is None else d['lsf_model']['prior_sigma']
    n_g = 2 + n_l + n_c + (5 if nb is not None else 0)
    k_nb = T + 2 + n_l + n_c                                         # first neighbor entry of q

    def unpack(q):
        pp = p.copy()
        pp[NAMES.index('log10_N')], pp[NAMES.index('background')] = q[T], q[T + 1]
        if fit_lsf:
            pp[i_w] = q[T + 2]
        if n_c:
            pp[i_c] = q[T + 2 + n_l:k_nb]
        return pp, (q[:T], 10 ** q[T], q[T + 1], q[k_nb:] if nb is not None else None)

    def resid(q):
        pp, args = unpack(q)
        r = (y - _free_binary_model(d, pp, *args).ravel()) / s
        return np.concatenate([r, q[T + 2 + n_l:k_nb] / sig_c]) if n_c else r
    q0 = np.concatenate([u0, [p[NAMES.index('log10_N')], p[NAMES.index('background')]], [p[i_w]] * n_l, p[i_c], [] if nb is None else nb])
    rows = np.arange(T * n_win)
    jac_sp = sparse.hstack([sparse.csr_matrix((np.ones(T * n_win), (rows, rows // n_win)), shape=(T * n_win, T)),
                            sparse.csr_matrix(np.ones((T * n_win, n_g)))]).tocsr()
    if n_c:                                                          # prior rows of the shape coefficients
        jac_sp = sparse.vstack([jac_sp, sparse.csr_matrix((np.ones(n_c), (np.arange(n_c), T + 2 + n_l + np.arange(n_c))), shape=(n_c, T + n_g))]).tocsr()
    xs = np.concatenate([np.full(T, 0.1), [0.001, 0.1], [0.001] * n_l, [0.1] * n_c, [1.0, 1.0, 0.1, 0.1, 0.01][:n_g - 2 - n_l - n_c]])
    hi = np.full(len(q0), np.inf)
    if nb is not None:
        hi[-1] = np.log10(f_max)
        q0[-1] = min(q0[-1], hi[-1] - 1e-3)
    sol = least_squares(resid, q0, jac_sparsity=jac_sp, bounds=(-np.inf, hi), x_scale=xs, method='trf', diff_step=1e-7, max_nfev=max_nfev)
    pp, (u_b, N, B, nbf) = unpack(sol.x)
    out = dict(u_b=u_b, N=N, B=B, nb=nbf, chi2=float(np.sum(sol.fun ** 2)), model=_free_binary_model(d, pp, u_b, N, B, nbf), n_par=len(sol.x),
               success=bool(sol.success), optimizer_status=int(sol.status), message=str(sol.message), nfev=int(sol.nfev),
               p=pp, lsf_scale=float(10 ** pp[i_w]), lsf_coeffs=pp[i_c].copy())
    if nb is not None:
        J = sol.jac.toarray() if sparse.issparse(sol.jac) else sol.jac
        cov, diag = _scaled_covariance(J)
        out['nb_err'] = np.sqrt(np.maximum(np.diag(cov)[k_nb:], 0))
        out['nb_err'][~diag['identifiable'][k_nb:]] = np.nan
        out['covariance_diagnostics'] = diag
    return out


def neighbor_map(d, p_single, extent_mas=1500.0, pixel_mas=5.0, s_step=2.0, free=None):
    """
    Matched-filter detection map of a point source next to the binary, from the window residuals of a single-star model.
    For a trial offset (dra, ddec) the source's along-scan offset in transit k is s_k = dra sin(psi_k) + ddec cos(psi_k) and its window
    template T = N P(x - u_k - s_k) (u_k: the binary's fitted position in transit k, N its counts). With the residuals r and weights
    1/sigma^2, the least-squares amplitude of T, with the nuisance parameters (u_k per transit, N, B) refitted, is
        a = T'Wr / I,   I = T'WT - T'WJ (J'WJ)^-1 J'WT,   S/N = a sqrt(I),
    where J holds the derivatives of the single-star model with respect to the nuisance parameters (Gauss-Newton, linear in a). a is the
    neighbor's flux in units of the binary's (the flux ratio, biased low where the single-star fit absorbed some of its light).
    All terms are sums over transits of functions of s_k alone, tabulated per transit on an s grid (step s_step mas) and interpolated:
    the map costs O(n_transits x n_pixels). p_single: fit_single_star(...)['p'] (LSF settings, starting positions). free: a
    fit_free_binary(d, p_single) result (computed if None). extent_mas: half-width of the square map; pixel_mas: its pixel size.
    Returns dict(dra, ddec = 1D pixel centres (mas), snr, amp, sigma_amp (2D, [ddec, dra]), free, chi2_single).
    """
    if has_apertures(d):
        raise ValueError('The AL-only neighbor map does not model native AC apertures')
    free = free or fit_free_binary(d, p_single)
    p_single = free['p']                                             # with the LSF width of the free-binary fit
    u_b, N = free['u_b'], free['N']
    x, w = d['x'], 1.0 / d['sigma'] ** 2
    r = d['counts'] - free['model']
    h = 0.01
    D = N * (_profile(d, x, u_b[:, None, None] + h, 0, p_single) - _profile(d, x, u_b[:, None, None] - h, 0, p_single)) / (2 * h)
    Q = N * _profile(d, x, u_b[:, None, None], 0, p_single)        # d model / d ln N;  d model / d B = 1
    E = (D * D * w).sum((1, 2))                                      # per-transit shift block of J'WJ
    U = np.stack([(D * Q * w).sum((1, 2)), (D * w).sum((1, 2))], -1)  # shift - (ln N, B) coupling
    V = np.array([[(Q * Q * w).sum(), (Q * w).sum()], [(Q * w).sum(), w.sum()]])
    S_inv = np.linalg.inv(V - U.T @ (U / E[:, None]))               # Schur complement of the global block
    g = np.arange(-extent_mas, extent_mas + pixel_mas / 2, pixel_mas)
    s_max = extent_mas * np.sqrt(2) + 2 * s_step
    sg = np.arange(-s_max, s_max + s_step / 2, s_step)
    dz = 0.25                                                       # the neighbor's window profile tabulated in x - u (mas): a lookup
    zg = np.arange(-3900.0, 3900.0 + dz / 2, dz)                    # on a uniform grid is much faster than np.interp on the LSF grid
    m = d.get('lsf_model')
    per_fov = d.get('dr4_line_response') is not None or (m is not None and _model_uses_fov(m))
    prof = {f: _profile(d, zg, 0.0, 1, p_single, fov=f) for f in ((1, 2) if per_fov else (1,))}

    def template(z, f=1):
        prof_n = prof[f]
        fi = np.clip((z - zg[0]) / dz, 0, len(zg) - 1.001)
        i0 = fi.astype(int)
        return prof_n[i0] + (fi - i0) * (prof_n[i0 + 1] - prof_n[i0])
    tab = np.empty((len(u_b), len(sg), 4))
    for k in range(len(u_b)):                                       # per transit: b, c - e^2/E, h~, k~ on the s grid
        Tk = N * template(x[k][None] - u_b[k] - sg[:, None, None], int(d['fov'][k]) if per_fov else 1)
        wk = w[k][None]
        e = (Tk * D[k][None] * wk).sum((1, 2))
        tab[k, :, 0] = (Tk * r[k][None] * wk).sum((1, 2))
        tab[k, :, 1] = (Tk * Tk * wk).sum((1, 2)) - e ** 2 / E[k]
        tab[k, :, 2] = (Tk * Q[k][None] * wk).sum((1, 2)) - U[k, 0] / E[k] * e
        tab[k, :, 3] = (Tk * wk).sum((1, 2)) - U[k, 1] / E[k] * e
    DX, DY = np.meshgrid(g, g)
    acc = np.zeros(DX.shape + (4,))
    for k in range(len(u_b)):
        fi = (gt.along_scan_separation(d['psi'][k], DX, DY) - sg[0]) / s_step
        i0 = np.clip(fi.astype(int), 0, len(sg) - 2)
        fr = (fi - i0)[..., None]
        acc += (1 - fr) * tab[k, i0] + fr * tab[k, i0 + 1]
    gv = acc[..., 2:]
    info = acc[..., 1] - np.einsum('...i,ij,...j->...', gv, S_inv, gv)
    ok = info > 1e-9 * np.nanmax(info)
    info = np.where(ok, info, np.nan)
    amp = acc[..., 0] / info
    return dict(dra=g, ddec=g, snr=np.where(ok, acc[..., 0] / np.sqrt(info), 0.0), amp=np.where(ok, amp, 0.0),
                sigma_amp=np.where(ok, 1 / np.sqrt(info), np.inf), free=free, chi2_single=free['chi2'])


def find_neighbor(d, c_funcs, p_single=None, extent_mas=1500.0, pixel_mas=5.0, snr_peak=4.0, n_peaks=3, dchi2_min=50.0, ambiguity_dchi2=10.0,
                  min_sep_mas=40.0, fit_lsf_shape=False, fit_lsf=False, keep_map=False, max_nfev=2000):
    """
    Find a neighbor without a position prior. (1) Single-star sample fit (fit_single_star) and the free-binary single-star fit
    (fit_free_binary). (2) Detection map (neighbor_map). (3) Up to n_peaks local maxima with S/N > snr_peak and positive flux (at least
    min_sep_mas apart), each refined by fit_free_binary with a neighbor (no orbit: the binary
    is free in every transit; position, linear relative motion and flux ratio <= 1 fitted). (4) Significance: delta_chi2 = chi2(single star) -
    chi2(with neighbor), both with the binary free per transit, so the orbit does not leak into it; detected if the best delta_chi2 >=
    dchi2_min (calibrated on simulations without a neighbor: sample_fit/neighbor_search_test.py). The other candidates' delta_chi2 are
    also against the single star, so near a bright neighbor they include part of its light (sidelobes): they are not independent
    detections. Mirror: the best candidate refined again from (-dra, -ddec); ambiguous if it stays on that side and its delta_chi2 is within
    ambiguity_dchi2 of the best (search_samples then tries both). fit_lsf: fit the LSF width (reference LSF) in the single-star fits and in
    every refinement, so that a wrong LSF width is not taken for a neighbor (a 1 % wider true LSF otherwise gives a false neighbor at
    ~10-20 mas in every simulated system; sample_fit/README.md). fit_lsf_shape: fit the shape coefficients of d's LSF (colour modes or
    d['lsf_model']) in the single-star fits and in every refinement (changed 2026-10-25; before, only in the first single-star fit).
    Returns dict(detected, best, mirror, ambiguous, candidates (sorted by delta_chi2; each dict(dra, ddec, pmra_rel, pmdec_rel, flux_ratio,
    errors, delta_chi2, map_snr, map_dra, map_ddec, map_amp)), chi2_single, p_single [, map]).
    """
    _validate_windows(d)
    if has_apertures(d):
        raise ValueError('The AL-only neighbor map does not model native AC apertures')
    if _is_2d(d):
        raise NotImplementedError('the prior-free neighbor search supports 1D windows only; for 2D windows give a neighbor prior')
    from scipy.ndimage import maximum_filter
    if p_single is None:
        p_single = fit_single_star(d, c_funcs, fit_lsf_shape=fit_lsf_shape, fit_lsf=fit_lsf, max_nfev=max_nfev)['p']
    m = neighbor_map(d, p_single, extent_mas, pixel_mas, free=fit_free_binary(d, p_single, fit_lsf=fit_lsf, fit_lsf_shape=fit_lsf_shape, max_nfev=min(200, max_nfev)))
    free0, snr = m['free'], m['snr']
    if not free0['success']:
        return dict(detected=False, secure=False, calibration_required=True, best=None, mirror=None, ambiguous=False,
                    status='single_star_fit_failed', message=free0.get('message', ''), candidates=[], failed_candidates=[],
                    chi2_single=free0['chi2'], p_single=p_single, max_map_snr=float(np.nanmax(snr)))
    peak = (snr == maximum_filter(snr, size=2 * int(round(min_sep_mas / pixel_mas)) + 1)) & (snr > snr_peak) & (m['amp'] > 0)
    iy, ix = np.nonzero(peak)
    order = np.argsort(-snr[iy, ix])[:n_peaks]
    starts = [(m['dra'][ix[j]], m['ddec'][iy[j]], snr[iy[j], ix[j]], m['amp'][iy[j], ix[j]]) for j in order]

    def refine(dx, dy, sn, a):
        fit = fit_free_binary(d, free0['p'], nb=np.array([dx, dy, 0.0, 0.0, np.log10(np.clip(a, 1e-3, 3.0))]), fit_lsf=fit_lsf,
                              fit_lsf_shape=fit_lsf_shape, max_nfev=min(200, max_nfev))
        q, e = fit['nb'], fit['nb_err']
        f = 10 ** q[4]
        return dict(dra=float(q[0]), ddec=float(q[1]), pmra_rel=float(q[2]), pmdec_rel=float(q[3]), flux_ratio=float(f),
                    errors=dict(dra=float(e[0]), ddec=float(e[1]), pmra_rel=float(e[2]), pmdec_rel=float(e[3]), flux_ratio=float(f * np.log(10) * e[4])),
                    delta_chi2=float(free0['chi2'] - fit['chi2']), map_snr=float(sn), map_dra=float(dx), map_ddec=float(dy), map_amp=float(a),
                    lsf_scale=fit['lsf_scale'], lsf_coeffs=[float(v) for v in fit['lsf_coeffs']],
                    success=fit['success'], message=fit.get('message', ''), nfev=fit.get('nfev', 0),
                    optimizer_status=fit.get('optimizer_status', 0))
    cands, failed = [], []
    for st in starts:
        c = refine(*st)
        if not c['success']:
            failed.append(c)
            continue
        if not np.all(np.isfinite([c['dra'], c['ddec'], c['delta_chi2']])) or c['flux_ratio'] < 1e-4:
            continue
        if all(np.hypot(c['dra'] - o['dra'], c['ddec'] - o['ddec']) > 10.0 for o in cands):
            cands.append(c)
    cands.sort(key=lambda c: -c['delta_chi2'])
    best = cands[0] if cands else None
    mirror, ambiguous = None, False
    if best is not None:                         # the mirror of the best: refined from (-dra, -ddec); ambiguous if it stays there and fits as well
        mirror = refine(-best['dra'], -best['ddec'], np.nan, best['flux_ratio'])
        mirror['stays'] = bool(mirror['dra'] * best['dra'] + mirror['ddec'] * best['ddec'] < 0)
        ambiguous = bool(mirror['success'] and mirror['stays'] and best['delta_chi2'] - mirror['delta_chi2'] < ambiguity_dchi2)
        if mirror['success'] and mirror['delta_chi2'] > best['delta_chi2'] and mirror['stays']:
            best, mirror = mirror, best
    out = dict(detected=bool(best is not None and best['delta_chi2'] >= dchi2_min), best=best, mirror=mirror, ambiguous=ambiguous,
               candidates=cands, chi2_single=free0['chi2'], p_single=p_single, max_map_snr=float(snr.max()), lsf_scale_single=free0['lsf_scale'])
    # Discovery remains an uncalibrated hypothesis. Keep close pairs visible:
    # the profile width labels a degeneracy regime and never removes a candidate.
    grid = np.linspace(-500.0, 500.0, 2001)
    profile = _profile(d, grid, 0.0, 0, p_single, fov=1)
    half = grid[profile >= 0.5 * np.max(profile)]
    width = float(np.ptp(half)) if len(half) > 1 else np.nan
    sep = float(np.hypot(best['dra'], best['ddec'])) if best is not None else np.nan
    shape_ambiguous = bool(best is not None and sep < width)
    out.update(secure=False, calibration_required=True, shape_ambiguous=shape_ambiguous,
               resolvability='within_profile_fwhm' if shape_ambiguous else 'outside_profile_fwhm' if best is not None else 'no_candidate',
               profile_fwhm_mas=width, failed_candidates=failed,
               status='ambiguous_shape' if out['detected'] and shape_ambiguous else 'candidate_requires_calibration' if out['detected'] else 'no_detection')
    if keep_map:
        out['map'] = m
    return out

"""Synthetic two-spectrum RV experiment; no stellar or DR4 calibration.

Wavelengths are vacuum nm. The analytic absorption lines resemble the Ca
triplet but their depths, widths and wavelengths are illustrative choices.
The -0.146 km/s/mas displacement law is the DR3 approximation in Holl et al.
(2023), doi:10.1051/0004-6361/202245353, section 3.3. Its transfer to DR4 is
unverified. eta means true minus assumed AL position of each spectrum.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

C_KMS = 299792.458
AL_RV_KMS_PER_MAS = -0.146


@dataclass(frozen=True)
class SyntheticTemplate:
    name: str
    centers_nm: tuple
    depths: tuple
    intrinsic_sigma_kms: tuple


def analytic_template(kind='primary'):
    """Return an explicitly synthetic spectrum, not an atmosphere template."""
    ca = (850.04, 854.44, 866.45)
    if kind == 'primary':
        return SyntheticTemplate(kind, ca, (.32, .48, .40), (9., 9., 9.))
    if kind == 'line_rich':
        return SyntheticTemplate(kind, ca + (851.3, 858.2, 862.1, 868.3),
                                 (.48, .62, .55, .09, .12, .08, .10), (6.,) * 7)
    if kind == 'featureless_wd':
        return SyntheticTemplate(kind, (), (), ())
    raise ValueError('kind must be primary, line_rich, or featureless_wd')


def template_flux(wavelength_nm, template, velocity_kms=0., resolving_power=11500.):
    """Gaussian intrinsic lines convolved with a Gaussian constant-R response.

Equivalent width in log wavelength is conserved by analytic convolution.
The velocity is represented by the relativistic longitudinal Doppler shift.
"""
    wave = np.asarray(wavelength_nm, float)
    if wave.ndim != 1 or len(wave) < 3 or np.any(~np.isfinite(wave)) or np.any(wave <= 0) or np.any(np.diff(wave) <= 0):
        raise ValueError('wavelength_nm must be a finite, increasing positive vector')
    velocity = float(velocity_kms)
    if not np.isfinite(velocity) or abs(velocity) >= C_KMS:
        raise ValueError('velocity must be finite and subluminal')
    if not np.isfinite(resolving_power) or resolving_power <= 0:
        raise ValueError('resolving_power must be positive')
    if not (len(template.centers_nm) == len(template.depths) == len(template.intrinsic_sigma_kms)):
        raise ValueError('template line arrays must have equal lengths')
    flux = np.ones_like(wave)
    shift = C_KMS * np.arctanh(velocity / C_KMS)
    inst = C_KMS / (2 * np.sqrt(2 * np.log(2)) * resolving_power)
    for center, depth, intrinsic in zip(template.centers_nm, template.depths, template.intrinsic_sigma_kms):
        if center <= 0 or not 0 <= depth < 1 or intrinsic <= 0:
            raise ValueError('template requires positive wavelengths/widths and depths in [0,1)')
        width = np.hypot(intrinsic, inst)
        z = (C_KMS * np.log(wave / center) - shift) / width
        flux -= depth * intrinsic / width * np.exp(-.5 * z**2)
    if np.any(flux < 0):
        raise ValueError('overlapping synthetic lines produce negative flux')
    return flux


def _geometry(al_offsets_mas, rvs_flux_ratio, throughput):
    eta = np.asarray(al_offsets_mas, float)
    if eta.ndim == 1:
        eta = eta[None, :]
    if eta.ndim != 2 or eta.shape[1] != 2 or np.any(~np.isfinite(eta)):
        raise ValueError('al_offsets_mas must have shape (nscan,2)')
    ratio = float(rvs_flux_ratio)
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError('RVS continuum flux ratio must be finite and nonnegative')
    try:
        through = np.broadcast_to(np.asarray(throughput, float), eta.shape)
    except ValueError as error:
        raise ValueError('throughput must broadcast to (nscan,2)') from error
    if np.any(~np.isfinite(through)) or np.any(through < 0) or np.any(through[:, 0] + ratio * through[:, 1] <= 0):
        raise ValueError('throughput must be nonnegative with positive total light')
    return eta, ratio, through


def composite_spectrum(wavelength_nm, templates, rv_kms, al_offsets_mas,
                       rvs_flux_ratio, throughput=(1., 1.), resolving_power=11500.):
    """Normalized two-light spectrum for one or multiple scans.

The two RVs are intrinsic velocities. Equal intrinsic RVs still yield distinct
line positions when AL offsets differ. Intrinsic RVS continuum ratio and
throughput multiply; neither is inferred from G-band light. Unit throughput
is an idealization with no window truncation, overlap, or AC loss model.
The small geometric shift is added to RV in km/s as in the DR3 approximation.
"""
    eta, ratio, through = _geometry(al_offsets_mas, rvs_flux_ratio, throughput)
    rv = np.asarray(rv_kms, float)
    if rv.shape != (2,) or np.any(~np.isfinite(rv)) or len(templates) != 2:
        raise ValueError('two finite velocities and two templates are required')
    out = []
    for offsets, trans in zip(eta, through):
        spectra = [template_flux(wavelength_nm, templates[k], rv[k] + AL_RV_KMS_PER_MAS * offsets[k], resolving_power)
                   for k in range(2)]
        out.append((trans[0] * spectra[0] + ratio * trans[1] * spectra[1]) / (trans[0] + ratio * trans[1]))
    return np.asarray(out)


def _data(flux, sigma, nlambda):
    y = np.asarray(flux, float)
    if y.ndim == 1:
        y = y[None, :]
    try:
        s = np.broadcast_to(np.asarray(sigma, float), y.shape)
    except ValueError as error:
        raise ValueError('sigma must broadcast to flux') from error
    if y.ndim != 2 or y.shape[1] != nlambda or np.any(~np.isfinite(y)) or np.any(~np.isfinite(s)) or np.any(s <= 0):
        raise ValueError('finite flux and positive finite independent sigma required; mask invalid bins explicitly')
    return y, s


def _profile_line(flux, sigma, model):
    # Continuum offset and nonnegative absorption strength are fitted, so
    # featureless contaminating continuum need not bias a single-star RV.
    z = np.column_stack((np.ones(len(model)), 1 - model)) / sigma[:, None]
    beta = np.linalg.lstsq(z, flux / sigma, rcond=None)[0]
    if beta[1] > 0:  # y = continuum - depth * absorption
        beta = np.array([np.sum(flux / sigma**2) / np.sum(1 / sigma**2), 0.])
    return (beta[0] + beta[1] * (1 - model) - flux) / sigma, beta


def fit_single_velocity(wavelength_nm, flux, sigma, template, velocity_bounds=(-120., 120.),
                        resolving_power=11500., grid_size=81):
    """Independent apparent RV per scan with profiled continuum/line strength.

Uncertainties assume independent fixed Gaussian errors and the synthetic
template. Multiple competitive grid minima and bound hits are reported.
"""
    y, s = _data(flux, sigma, len(wavelength_nm))
    lo, hi = map(float, velocity_bounds)
    if not lo < hi or grid_size < 5:
        raise ValueError('ordered bounds and grid_size >=5 are required')
    grid = np.linspace(lo, hi, int(grid_size))
    result = []
    for data, err in zip(y, s):
        def residual(v):
            model = template_flux(wavelength_nm, template, v, resolving_power)
            return _profile_line(data, err, model)[0]
        chi = np.array([np.sum(residual(v)**2) for v in grid])
        idx = [i for i in range(1, len(grid) - 1) if chi[i] <= min(chi[i - 1], chi[i + 1])]
        candidates = [(float(chi[0]), lo), (float(chi[-1]), hi)]
        for i in idx:
            opt = minimize_scalar(lambda v: np.sum(residual(v)**2), bounds=(grid[i - 1], grid[i + 1]), method='bounded')
            candidates.append((float(opt.fun), float(opt.x)))
        candidates.sort()
        best, velocity = candidates[0]
        derivative = (residual(velocity + .01) - residual(velocity - .01)) / .02
        info = float(derivative @ derivative)
        ambiguous = any(c - best <= 9 and abs(v - velocity) > 2 for c, v in candidates[1:])
        boundary = min(velocity - lo, hi - velocity) < .05
        status = 'unidentifiable' if info < 1e-10 else 'multimodal' if ambiguous else 'boundary' if boundary else 'ok'
        result.append(dict(rv_kms=velocity if info >= 1e-10 else None,
                           sigma_kms=1 / np.sqrt(info) if status == 'ok' else None,
                           chi2=best, status=status, candidates=[dict(rv_kms=v, delta_chi2=c - best) for c, v in candidates]))
    return result


def fit_two_velocities(wavelength_nm, flux, sigma, templates, al_offsets_mas,
                       rvs_flux_ratio, throughput=(1., 1.), velocity_bounds=(-120., 120.),
                       starts=((-50., -50.), (-50., 50.), (0., 0.), (50., -50.), (50., 50.)),
                       resolving_power=11500., max_nfev=150):
    """Fit one shared constant RV pair across scans, fixed light/templates.

Known geometry, throughput and normalized continua are conditioned upon.
Covariance is local Gauss--Newton with supplied fixed independent errors.
Distinct converged minima are retained. Finite starts cannot prove uniqueness.
"""
    eta, ratio, trans = _geometry(al_offsets_mas, rvs_flux_ratio, throughput)
    y, s = _data(flux, sigma, len(wavelength_nm))
    if len(eta) != len(y):
        raise ValueError('one geometry row required per spectrum')
    bounds = tuple(map(float, velocity_bounds))
    if not bounds[0] < bounds[1] or not starts:
        raise ValueError('ordered bounds and at least one start required')
    def residual(rv):
        return ((composite_spectrum(wavelength_nm, templates, rv, eta, ratio, trans, resolving_power) - y) / s).ravel()
    solutions, failures = [], []
    for start in starts:
        initial = np.asarray(start, float)
        if initial.shape != (2,) or np.any(~np.isfinite(initial)) or np.any(initial <= bounds[0]) or np.any(initial >= bounds[1]):
            raise ValueError('each start must be a finite pair strictly within bounds')
        fit = least_squares(residual, initial, bounds=bounds, max_nfev=max_nfev,
                            diff_step=1e-4, ftol=1e-9, xtol=1e-8, gtol=1e-7)
        if not fit.success:
            failures.append(dict(start=initial.tolist(), message=fit.message))
            continue
        chi2 = float(fit.fun @ fit.fun)
        if any(np.linalg.norm(fit.x - old['rv_kms']) < .2 for old in solutions):
            continue
        singular = np.linalg.svd(fit.jac, compute_uv=False)
        rank = int(np.sum(singular > max(singular[0], 1e-30) * 1e-8))
        boundary = bool(np.any(np.minimum(fit.x - bounds[0], bounds[1] - fit.x) < .05))
        covariance = np.linalg.inv(fit.jac.T @ fit.jac) if rank == 2 and not boundary else None
        solutions.append(dict(rv_kms=fit.x.tolist(), chi2=chi2, rank=rank, boundary=boundary,
                              covariance_kms2=None if covariance is None else covariance.tolist(),
                              singular_values=singular.tolist(), nfev=int(fit.nfev)))
    solutions.sort(key=lambda v: v['chi2'])
    if not solutions:
        return dict(status='numerical_failure', solutions=[], failures=failures, covariance_kms2=None, rv_kms=None)
    best = solutions[0]
    for item in solutions:
        item['delta_chi2'] = item['chi2'] - best['chi2']
    ambiguous = any(item['delta_chi2'] <= 9 for item in solutions[1:])
    status = 'unidentifiable' if best['rank'] < 2 else 'multimodal' if ambiguous else 'boundary' if best['boundary'] else 'ok'
    return dict(status=status, rv_kms=best['rv_kms'] if best['rank'] == 2 else None,
                covariance_kms2=best['covariance_kms2'] if status == 'ok' else None,
                solutions=solutions, failures=failures,
                assumptions='fixed synthetic templates/flux/geometry/throughput; independent supplied Gaussian sigma; constant RVs; finite multistart search')

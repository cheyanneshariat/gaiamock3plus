"""Bounded N-point-source window prototype with competing orbital hosts.

SIMULATION/EXPLORATORY: fixed calibrated AL profiles, constant source flux
ratios, fixed sample covariance, linear source motions and one native
GaiaMock photocenter orbit. No AC throughput, outer curvature, variable light,
host probabilities or calibrated period confidence is supplied. The catalog is
one independent Gaussian measurement, with its complete covariance used once.
Source 0 fixes coordinates and flux normalization, independently of the host.
Catalog positions normally describe linear-orbit-center offsets. Optional
epoch-aware positions describe independently measured G-band photocenters.
Catalog proper motions and parallaxes must still measure the baseline motion;
an orbit-contaminated five-parameter catalog requires its own measurement model.
Alternatively, a proposal provides starts and no measurement residual.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit.transit_noise import TransitNoise
from gaiamock3plus import gaiamock_tertiary as gt

RELATIVE_NAMES = ('dra', 'ddec', 'pmra_rel', 'pmdec_rel', 'dplx', 'log10_f')
BASE_NAMES = tuple(gs.NAMES[:12])
LIMITATIONS = ('exploratory_multi_source_model', 'fixed_LSF_conditional_errors',
               'independent_fixed_sigma', 'finite_host_period_search',
               'AC_throughput_unmodelled', 'constant_flux_linear_neighbors')


def _position_epoch(catalog):
    keys = ('position_epoch_years', 'position_parallax_factors', 'position_passband')
    present = [key in catalog for key in keys]
    if not any(present):
        return None
    if not all(present):
        raise ValueError('epoch-aware positions require position_epoch_years, position_parallax_factors and explicit position_passband=G together')
    epoch = np.asarray(catalog['position_epoch_years'], float)
    factors = np.asarray(catalog['position_parallax_factors'], float)
    if epoch.shape != () or not np.isfinite(epoch):
        raise ValueError('position_epoch_years must be a finite scalar in native years from the common reference epoch')
    if factors.shape != (2,) or not np.all(np.isfinite(factors)):
        raise ValueError('position_parallax_factors must be a finite (RA*, Dec) vector')
    if catalog['position_passband'] != 'G':
        raise ValueError('epoch-aware positions currently require G-band photocenters; other passbands need an explicit model')
    return float(epoch), factors


def _catalog(catalog):
    _position_epoch(catalog)
    ids = list(catalog['source_ids'])
    if (not ids or any(not isinstance(i, str) or not i for i in ids)
            or len(set(ids)) != len(ids)):
        raise ValueError('source_ids must contain unique nonempty strings')
    nu = np.ma.asarray(catalog['nu'], float).filled(np.nan)
    mean = _scene_mean(catalog['mean'], ids)
    n = 6 * (len(ids) - 1)
    if nu.shape != (len(ids),) or not np.all(np.isfinite(nu)) or np.any(nu <= 0):
        raise ValueError('nu requires one finite positive fixed color per source')
    if 'start_mean' in catalog:
        _scene_mean(catalog['start_mean'], ids)
    mode = catalog.get('constraint_mode', 'independent')
    if mode == 'proposal_only':
        if 'covariance' in catalog or 'measured_indices' in catalog or _position_epoch(catalog) is not None:
            raise ValueError('a scene proposal can only supply starting parameters')
        return ids, nu, mean, None
    if mode != 'independent':
        raise ValueError('constraint_mode must be independent or proposal_only')
    indices = np.asarray(catalog.get('measured_indices', np.arange(n)))
    cov = np.asarray(catalog['covariance'], float)
    if (indices.ndim != 1 or not np.issubdtype(indices.dtype, np.integer)
            or np.any((indices < 0) | (indices >= n)) or len(np.unique(indices)) != len(indices)):
        raise ValueError('measured_indices must select distinct relative parameter coordinates')
    if cov.shape != (len(indices), len(indices)) or not np.all(np.isfinite(cov)) or not np.allclose(cov, cov.T):
        raise ValueError('catalog covariance must be finite, symmetric and match measured coordinates')
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError as exc:
        raise ValueError('catalog covariance must be positive definite') from exc
    return ids, nu, mean, chol


def _scene_mean(value, ids):
    mean = np.asarray(value, float)
    if len(ids) == 1 and mean.size == 0:
        mean = mean.reshape(0, 6)
    if mean.shape != (len(ids) - 1, 6) or not np.all(np.isfinite(mean)):
        raise ValueError('catalog mean must have shape (n_sources-1, 6)')
    return mean


def parameter_names(catalog):
    ids, _, _, _ = _catalog(catalog)
    return BASE_NAMES + tuple(f'{label}.{key}' for label in ids[1:] for key in RELATIVE_NAMES)


def _host_index(host, ids):
    if host is None:
        return None
    if isinstance(host, str):
        if host not in ids:
            raise ValueError('host must identify a catalog source')
        return ids.index(host)
    if isinstance(host, (int, np.integer)) and not isinstance(host, (bool, np.bool_)) and 0 <= host < len(ids):
        return int(host)
    raise ValueError('host must be None, a source ID, or its nonnegative index')


def _validate(data, catalog):
    if gs.has_apertures(data):
        raise ValueError('Native AC apertures use gaiamock_samples.fit_samples for two sources')
    gs._validate_windows(data)
    if data.get('window', '1d') != '1d' or np.shape(data['counts'])[-1] not in (12, 18):
        raise ValueError('multi-source prototype supports homogeneous 12/18-sample 1D windows only')
    if data.get('variable_neighbor', False) or data.get('finite_chromatic_inner_binary', False):
        raise ValueError('variable source ratios and finite inner components are unsupported')
    if data.get('lsf_model') is None:
        raise ValueError('supply an explicit fixed LSF model in data[lsf_model]')
    return _catalog(catalog)


def _fixed_orbit(fixed_orbit, fixed_period):
    if fixed_orbit is None:
        return None
    elements = np.asarray(fixed_orbit, float)
    if (fixed_period is not None or elements.shape != (3,) or not np.all(np.isfinite(elements))
            or elements[0] <= 0 or not 0 <= elements[2] < 1):
        raise ValueError('fixed_orbit must be (positive period in days, native phase in radians, eccentricity)')
    return tuple(elements)


def _positions(p, data, cf, n_sources, host):
    t, psi, pf = (np.asarray(data[k], float) for k in ('t', 'psi', 'plx_factor'))
    sp, cp = np.sin(psi), np.cos(psi)
    base = (p[0] + p[3]*t)*sp + (p[1] + p[4]*t)*cp + p[2]*pf
    pos = np.broadcast_to(base, (n_sources, len(t))).copy()
    relative = np.asarray(p[12:]).reshape(n_sources-1, 6)
    for j, (ra, dec, pmra, pmdec, plx, _) in enumerate(relative, 1):
        pos[j] += (ra + pmra*t)*sp + (dec + pmdec*t)*cp + plx*pf
    if host is not None:
        X, Y = gt._orbit_basis(t, *p[5:8], cf)
        pos[host] += (p[9]*X + p[11]*Y)*sp + (p[8]*X + p[10]*Y)*cp
    flux = np.r_[1., 10.**relative[:, 5]]
    return pos, flux


def scene_prediction(p, data, c_funcs, catalog, host=None):
    """Unit-reference-flux source profiles and absolute AL positions.

    ``components`` has shape (source, epoch, CCD, AL sample), including each
    source's relative flux. ``profile`` is their sum. All source identities,
    fixed colors and sample coordinates remain unchanged across host trials.
    """
    ids, nu, _, _ = _validate(data, catalog)
    h = _host_index(host, ids)
    p = np.asarray(p, float)
    if p.shape != (12+6*(len(ids)-1),) or not np.all(np.isfinite(p)):
        raise ValueError('finite p must follow parameter_names(catalog)')
    if h is not None and (p[5] <= 0 or not 0 <= p[7] < 1):
        raise ValueError('orbital host requires a positive period and 0 <= eccentricity < 1')
    return _scene_prediction(p, dict(data, nu=nu), c_funcs, ids, h)


def _scene_prediction(p, data, c_funcs, ids, host_index):
    pos, flux = _positions(p, data, c_funcs, len(ids), host_index)
    components = np.stack([flux[j] * gs._profile(data, data['x'],
        pos[j, :, None, None], j, p=None) for j in range(len(ids))])
    return dict(source_ids=ids, positions=pos, relative_flux=flux,
                components=components, profile=components.sum(axis=0))


def _linear_photometry(profile, data):
    # This is the native gs._profile_window_photometry algebra. Keep its
    # unconstrained coefficients and explicit rank/nonpositive diagnostics.
    q, y, s = (np.asarray(v, float) for v in (profile, data['counts'], data['sigma']))
    w = 1/s**2
    s0, s1, s2 = w.sum(-1), (w*q).sum(-1), (w*q*q).sum(-1)
    norms = np.stack([np.sqrt(s2), np.sqrt(s0)], -1)
    safe = np.where(norms > 0, norms, 1.)
    normal = np.zeros(norms.shape[:-1] + (2, 2))
    normal[..., 0, 0] = norms[..., 0] > 0
    normal[..., 1, 1] = 1.
    normal[..., 0, 1] = normal[..., 1, 0] = s1/(safe[..., 0]*safe[..., 1])
    eig = np.linalg.eigvalsh(normal)
    rank = (eig > np.maximum(eig[..., -1:], 1.)*1e-10).sum(-1)
    inverse = np.linalg.pinv(normal, rcond=1e-10)
    rhs = np.stack([(w*q*y).sum(-1), (w*y).sum(-1)], -1)/safe
    beta = np.einsum('...ij,...j->...i', inverse, rhs)/safe
    covariance = inverse/(safe[..., :, None]*safe[..., None, :])
    model = beta[..., 0, None]*q + beta[..., 1, None]
    return dict(model=model, counts=beta[..., 0], background=beta[..., 1],
                conditional_covariance=covariance, rank=rank,
                condition=np.where(eig[..., 0] > 0,
                    eig[..., 1]/np.maximum(eig[..., 0], 1e-300), np.inf))


def profile_photometry(p, data, c_funcs, catalog, host=None):
    """Profile a common flux and background per CCD at fixed scene parameters."""
    noise = TransitNoise(data) if data.get('transit_noise') is not None else None
    return _profile_photometry(scene_prediction(p, data, c_funcs, catalog, host), data, noise)


def _profile_photometry(scene, data, noise=None):
    photo = _linear_photometry(scene['profile'], data)
    if noise is not None:
        projected = _linear_photometry(scene['profile'], dict(data, counts=noise.direction))
        photo = noise.profile(photo, projected)
    return dict(**scene, **photo,
                component_counts=scene['components']*photo['counts'][None, ..., None])


def catalog_residual(p, catalog, host=None, c_funcs=None):
    """Whiten one independent catalog measurement with its full covariance.

    Without epoch metadata, positions constrain linear-orbit-center offsets
    exactly as before. With the jointly required epoch, (RA*,Dec) parallax
    factors and explicit G passband, positions constrain relative photocenters
    at that native epoch. Predictions include relative PM/parallax and the
    candidate host's orbit, with source 0 subtracted from every relative row.
    Other catalog coordinates retain their baseline interpretation. Supplied
    means and covariance remain fixed throughout competing host/orbit trials.
    """
    ids, _, mean, chol = _catalog(catalog)
    indices = catalog.get('measured_indices')
    return _catalog_residual(np.asarray(p, float), c_funcs, _host_index(host, ids),
                             mean, chol, _position_epoch(catalog),
                             None if indices is None else np.asarray(indices, int))


def _catalog_residual(p, c_funcs, host_index, mean, chol, epoch, indices):
    if chol is None or not len(chol):
        return np.empty(0)
    relative = p[12:].reshape(mean.shape)
    if epoch is not None:
        relative = relative.copy()
        t, factors = epoch
        relative[:, :2] += relative[:, 2:4]*t + relative[:, 4, None]*factors
        if host_index is not None:
            if c_funcs is None:
                raise ValueError('epoch-aware orbital positions require the native Kepler functions')
            if p[5] <= 0 or not 0 <= p[7] < 1:
                raise ValueError('orbital host requires a positive period and 0 <= eccentricity < 1')
            X, Y = gt._orbit_basis(np.array([t]), *p[5:8], c_funcs)
            orbit = np.array([p[9]*X[0]+p[11]*Y[0], p[8]*X[0]+p[10]*Y[0]])
            if host_index == 0:
                relative[:, :2] -= orbit
            else:
                relative[host_index-1, :2] += orbit
    delta = (relative-mean).ravel()
    return solve_triangular(chol, delta if indices is None else delta[indices], lower=True)


def scene_residual(p, data, c_funcs, catalog, host=None):
    photo = profile_photometry(p, data, c_funcs, catalog, host)
    r = photo['whitened_residual'] if 'whitened_residual' in photo else (data['counts']-photo['model'])/data['sigma']
    return np.r_[r.ravel(), catalog_residual(p, catalog, host=host, c_funcs=c_funcs)]


def _initial(data, catalog, period_start):
    ids, _, mean, _ = _catalog(catalog)
    if 'start_mean' in catalog:
        mean = _scene_mean(catalog['start_mean'], ids)
    t, psi, pf = (np.asarray(data[k], float) for k in ('t', 'psi', 'plx_factor'))
    bg = np.percentile(data['counts'], 10, axis=-1, keepdims=True)
    weight = np.maximum(np.asarray(data['counts'])-bg, 0.)
    total = weight.sum(axis=(1, 2))
    obs = np.divide((weight*data['x']).sum(axis=(1, 2)), total,
                    out=np.mean(data['x'], axis=(1, 2)), where=total > 0)
    rel = np.zeros_like(obs)
    for ra, dec, pmra, pmdec, plx, logf in mean:
        rel += 10.**logf*((ra+pmra*t)*np.sin(psi)+(dec+pmdec*t)*np.cos(psi)+plx*pf)
    obs -= rel/(1+np.sum(10.**mean[:, 5]))
    astro = gs._linear_5p(t, psi, pf, obs, np.ones_like(obs))
    return np.r_[[astro[k] for k in BASE_NAMES[:5]], period_start, np.zeros(4), mean.ravel()]


def fit_scene(data, c_funcs, catalog, host=None, start=None,
              period_start=(400., 0., .3), period_bounds=(30., 2000.), max_nfev=200,
              *, fixed_period=None, fixed_orbit=None):
    """Local scene fit. Errors condition on fixed colors, LSF and stated model.

    ``host=None`` fits the common no-orbit model. ``start`` may be a packed
    vector or a mapping with names returned by parameter_names. This function
    accepts an orbital start. Only search_hosts performs blind period searches.
    """
    ids, nu, mean, chol = _validate(data, catalog)
    host_index = _host_index(host, ids)
    if (not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1
            or len(period_bounds) != 2 or not np.all(np.isfinite(period_bounds))
            or not 0 < period_bounds[0] < period_bounds[1]):
        raise ValueError('require positive max_nfev and finite increasing positive period bounds')
    names = parameter_names(catalog)
    full = _initial(data, catalog, period_start)
    if start is not None:
        if isinstance(start, dict):
            unknown = set(start)-set(names)
            if unknown:
                raise ValueError('unknown start parameters: '+str(sorted(unknown)))
            full = np.array([start.get(k, v) for k, v in zip(names, full)], float)
        else:
            full = np.array(start, dtype=float, copy=True)
    if full.shape != (len(names),) or not np.all(np.isfinite(full)):
        raise ValueError('start must be finite and match parameter_names')
    elements = _fixed_orbit(fixed_orbit, fixed_period)
    free = np.ones(len(full), dtype=bool)
    if host_index is None:
        free[5:12] = False
        full[8:12] = 0.
    elif elements is not None:
        full[5:8] = elements
        free[5:8] = False
    elif fixed_period is not None:
        if not np.isfinite(fixed_period) or fixed_period <= 0:
            raise ValueError('fixed_period must be positive and finite in days')
        full[5] = fixed_period
        free[5] = False
    lower, upper = np.full(len(full), -np.inf), np.full(len(full), np.inf)
    lower[5], upper[5] = period_bounds
    lower[7], upper[7] = 0., .99
    # Broad numerical guards prevent exponent overflow. Bound hits are retained
    # and prevent provisional reporting. These are not empirical flux priors.
    lower[17::6], upper[17::6] = -12., 12.
    full[free] = np.clip(full[free], lower[free]+1e-10, upper[free]-1e-10)
    scale = np.r_[[1., 1., 1., 1., 1., max(full[5], 1.), .2, .1, 1., 1., 1., 1.],
                   np.tile([10., 10., 1., 1., 1., .1], len(ids)-1)]

    def unpack(q):
        answer = full.copy()
        answer[free] = q
        return answer

    configured = dict(data, nu=nu)
    noise = TransitNoise(data) if data.get('transit_noise') is not None else None
    epoch = _position_epoch(catalog)
    indices = catalog.get('measured_indices')
    if indices is not None:
        indices = np.asarray(indices, int)

    def photometry(p):
        return _profile_photometry(_scene_prediction(p, configured, c_funcs, ids, host_index), data, noise)

    def residual(q):
        p = unpack(q)
        photo = photometry(p)
        if noise is None:
            r = (np.asarray(data['counts']) - photo['model']) / data['sigma']
        else:
            r = photo['whitened_residual']
        return np.r_[r.ravel(), _catalog_residual(p, c_funcs, host_index, mean, chol, epoch, indices)]

    sol = least_squares(residual,
        full[free], bounds=(lower[free], upper[free]), x_scale=scale[free],
        diff_step=1e-6, max_nfev=max_nfev)
    p = unpack(sol.x)
    photo = photometry(p)
    covariance, diagnostic = gs._scaled_covariance(sol.jac)
    n = np.size(data['counts'])
    _, data_diagnostic = gs._scaled_covariance(sol.jac[:n])
    public_cov = covariance.copy()
    public_cov[~diagnostic['identifiable'], :] = np.nan
    public_cov[:, ~diagnostic['identifiable']] = np.nan
    cov = np.full((len(p), len(p)), np.nan)
    cov[np.ix_(free, free)] = public_cov
    active = {names[i]: int(v) for i, v in zip(np.flatnonzero(free), sol.active_mask) if v}
    errors = np.sqrt(np.maximum(np.diag(cov), 0.))
    for key in active:
        errors[names.index(key)] = np.nan
    n_profiled = 2*int(np.prod(np.shape(data['counts'])[:2]))
    n_free = int(free.sum())+n_profiled
    chi2 = float(np.dot(sol.fun[:n], sol.fun[:n]))
    chi2_prior = float(np.dot(sol.fun[n:], sol.fun[n:]))
    dof = n-n_free
    f2 = float(np.sqrt(9*dof/2)*((chi2/dof)**(1/3)+2/(9*dof)-1)) if dof > 0 else np.nan
    flags = list(LIMITATIONS)
    if diagnostic['rank'] < int(free.sum()):
        flags.append('rank_deficient')
    if active:
        flags.append('active_parameter_bound')
    if np.any(photo['rank'] < 2):
        flags.append('window_photometry_rank_deficient')
    if np.any(photo['counts'] <= 0):
        flags.append('nonpositive_window_source_counts')
    if dof <= 0 or (np.isfinite(f2) and f2 > 5):
        flags.append('excess_sample_residuals')
    if noise is not None:
        flags.remove('independent_fixed_sigma')
    elif data.get('transit_id') is not None:
        flags.append('shared_transit_covariance_unmodelled')
    period_at_bound = (host_index is not None and fixed_period is None and elements is None
                       and (p[5] <= 1.01*period_bounds[0] or p[5] >= .99*period_bounds[1]))
    if period_at_bound:
        flags.append('period_at_bound')
    if host_index is not None and p[5]/365.25 > np.ptp(data['t']):
        flags.append('partial_orbit')
    a0 = float(gm.get_Campbell_elements(*p[8:12])[0]) if host_index is not None else 0.
    sigma_a0 = np.nan
    if host_index is not None and diagnostic['rank'] == int(free.sum()) and not active:
        grad = np.zeros(len(p))
        for i in range(8, 12):
            step = 1e-5*max(1., abs(p[i]))
            plus, minus = p[8:12].copy(), p[8:12].copy()
            plus[i-8] += step
            minus[i-8] -= step
            grad[i] = (gm.get_Campbell_elements(*plus)[0]-gm.get_Campbell_elements(*minus)[0])/(2*step)
        variance = grad[free]@covariance@grad[free]
        if variance > 0 and a0 > 0 and not period_at_bound:
            sigma_a0 = float(np.sqrt(variance))
    return dict(p=p, names=names, errors=errors, covariance=cov,
        covariance_diagnostics=diagnostic, data_covariance_diagnostics=data_diagnostic,
        source_ids=ids, host=None if host_index is None else ids[host_index], host_index=host_index,
        success=bool(sol.success and np.all(np.isfinite(sol.fun))),
        status='converged' if sol.success else 'optimizer_failed',
        message=str(sol.message), optimizer_status=int(sol.status), nfev=int(sol.nfev),
        optimality=float(sol.optimality), active_bounds=active, flags=flags,
        chi2=chi2, chi2_prior=chi2_prior, objective=chi2+chi2_prior,
        n=n, n_free=n_free, n_optimized=int(free.sum()), n_profiled=n_profiled,
        nominal_degrees_of_freedom=dof, chi2_per_dof=chi2/dof if dof > 0 else np.nan,
        residual_f2=f2, model_counts=photo['model'], component_counts=photo['component_counts'],
        relative_flux=photo['relative_flux'], positions=photo['positions'],
        window_counts=photo['counts'], window_background=photo['background'],
        window_photometry_rank=photo['rank'], window_photometry_condition=photo['condition'],
        window_photometry_conditional_covariance=photo['conditional_covariance'],
        transit_noise=None if noise is None else noise.info,
        period_at_bound=bool(period_at_bound), a0_mas=a0, sigma_a0_mas=sigma_a0,
        uncertainty_status='conditional_local_gaussian', scientific_status='exploratory',
        orbit=host_index is not None, global_mode_completeness=False)


def host_shift_diagnostic(null_fit, data, c_funcs, catalog, host):
    """Per-transit host displacement at the common null, for candidate starts.

    The source derivative is projected orthogonally to each window's whitened
    common-flux and background columns. CCD information is then combined.
    Errors condition on all null positions, relative fluxes and calibration.
    These are search diagnostics, never independent measurements or priors.
    """
    ids, nu, _, _ = _validate(data, catalog)
    h = _host_index(host, ids)
    if h is None:
        raise ValueError('a source host is required')
    scene = profile_photometry(null_fit['p'], data, c_funcs, catalog, None)
    configured = dict(data, nu=nu)
    u = scene['positions'][h, :, None, None]
    step = .02
    deriv = scene['relative_flux'][h]*(gs._profile(configured, data['x'], u+step, h)
        - gs._profile(configured, data['x'], u-step, h))/(2*step)
    deriv *= scene['counts'][..., None]
    sigma = np.asarray(data['sigma'])
    residual = (np.asarray(data['counts'])-scene['model'])/sigma
    projected = np.empty_like(deriv)
    for index in np.ndindex(deriv.shape[:2]):
        design = np.column_stack((scene['profile'][index]/sigma[index], 1/sigma[index]))
        v = deriv[index]/sigma[index]
        projected[index] = v-design@np.linalg.lstsq(design, v, rcond=1e-10)[0]
    information = np.sum(projected**2, axis=(1, 2))
    good = np.isfinite(information) & (information > 1e-20)
    shift = np.full(len(information), np.nan)
    error = np.full(len(information), np.inf)
    shift[good] = np.sum(projected*residual, axis=(1, 2))[good]/information[good]
    error[good] = 1/np.sqrt(information[good])
    return dict(t=np.asarray(data['t']), psi=np.asarray(data['psi']),
        plx_factor=np.asarray(data['plx_factor']), obs=scene['positions'][h]+shift,
        shift=shift, error=error, information=information, valid=good)


def _failure(host, stage, message, period_start=None):
    return dict(host=host, stage=stage, success=False, status='numerical_failure',
                message=str(message), period_start=period_start,
                resolution='unresolved', resolved_by=None)


def _fit_with_continuation(data, c_funcs, catalog, host, label, stage,
                           attempts, failures, candidate_index, period_start,
                           period_bounds, max_nfev, retry_max_nfev, start=None,
                           *, fixed_period=None, fixed_orbit=None):
    """Keep both solver calls; only an evaluation-limit stop can continue once.

    Restarting least_squares resets its trust region. This is a bounded new
    solver call at the terminal point, not an uninterrupted optimization.
    Attempt indices and resolution links are local to the host (or null) list.
    """
    original_failure = None
    previous = None
    for budget in (max_nfev, retry_max_nfev):
        if not budget:
            break
        index = len(attempts)
        attempt = dict(period_start=period_start, candidate_index=candidate_index,
                       attempt_index=index, continuation_of=None if previous is None else index-1,
                       max_nfev=int(budget), start=None if start is None else np.array(start, copy=True),
                       fit=None, usable=False)
        attempts.append(attempt)
        try:
            options = {} if fixed_period is None else dict(fixed_period=fixed_period)
            if fixed_orbit is not None:
                options['fixed_orbit'] = fixed_orbit
            fit = fit_scene(data, c_funcs, catalog, host=host, start=start,
                period_start=period_start, period_bounds=period_bounds, max_nfev=budget, **options)
            attempt['fit'] = fit
            p = np.asarray(fit['p'], float)
            finite = (p.shape == (12+6*(len(catalog['source_ids'])-1),)
                      and np.all(np.isfinite(p)) and np.isfinite(fit['objective']))
            # A continuation solves the same objective from the saved point.
            # A worse endpoint cannot resolve the original interrupted trial.
            nonworsening = previous is None or fit['objective'] <= previous['objective']
            if fit['success'] and finite and nonworsening:
                attempt['usable'] = True
                if original_failure is not None:
                    original_failure.update(resolution='resolved_by_continuation', resolved_by=index)
                return fit
            message = fit['message']
            if not finite:
                message = 'nonfinite or malformed terminal fit'
            elif not nonworsening:
                message = 'continuation increased the objective'
            failure = _failure(label, stage, message, period_start)
        except (TypeError, ValueError, FloatingPointError, OverflowError,
                np.linalg.LinAlgError, RuntimeError) as exc:
            failure = _failure(label, stage, exc, period_start)
            fit, finite = None, False
        failure.update(attempt_index=index, candidate_index=candidate_index)
        failures.append(failure)
        attempt['failure'] = failure
        ecc_limit = .99 if fixed_orbit is None else fixed_orbit[2]
        in_bounds = (finite and (fixed_orbit is not None or fixed_period is not None
                                  or period_bounds[0] <= p[5] <= period_bounds[1])
                     and 0. <= p[7] <= ecc_limit and np.all(np.abs(p[17::6]) <= 12.))
        if (previous is not None or not retry_max_nfev or not in_bounds
                or fit['success'] or fit.get('optimizer_status') != 0):
            return None
        original_failure, previous = failure, fit
        start = p.copy()
    return None


def _select(null, hosts, failures, n_sources):
    valid = [r for r in hosts if r.get('fit') is not None and r['fit']['success']]
    valid.sort(key=lambda r: r['fit']['objective'])
    ranking = [dict(host=r['host'], objective=r['fit']['objective'],
                    chi2=r['fit']['chi2'], chi2_prior=r['fit']['chi2_prior']) for r in valid]
    gap = (ranking[1]['objective']-ranking[0]['objective']) if len(ranking) >= 2 else np.nan
    chosen, status = None, 'no_valid_orbital_fit'
    if valid:
        best = valid[0]['fit']
        delta = null['objective']-best['objective']-(best['n_free']-null['n_free'])*np.log(best['n'])
        best['diagnostic_delta_bic'] = float(delta)
        blocked = {'excess_sample_residuals', 'window_photometry_rank_deficient',
                   'nonpositive_window_source_counts', 'rank_deficient', 'active_parameter_bound',
                   'period_at_bound', 'partial_orbit', 'shared_transit_covariance_unmodelled'}
        if len(valid) != n_sources or failures:
            status = 'incomplete_host_period_search'
        elif blocked.intersection(best['flags']):
            status = 'fit_requires_review'
        elif delta <= 10:
            status = 'orbit_not_preferred_by_diagnostic_score'
        elif not np.isfinite(gap) or gap <= 10:
            status = 'host_ambiguous'
        else:
            chosen, status = valid[0]['host'], 'provisional_host_preference'
    return dict(chosen_host=chosen, ranking=ranking, gap=float(gap), status=status,
                score_interpretation='provisional diagnostic scores; no calibrated host probability')


def search_hosts(data, c_funcs, catalog, period_bounds=(30., 2000.),
                 n_candidates=1, max_nfev=200, seed=0, retry_max_nfev=0,
                 *, fixed_period=None, fixed_orbit=None):
    """Blind finite native period search for every host and one common null.

    The current native periodogram search is deterministic. ``seed`` is saved
    for reproducibility and future randomized starts; it changes no global RNG.
    Each host receives gs._period_candidates' native candidate plus at most
    n_candidates additional circular minima, with equal local-fit budgets.
    Positive ``retry_max_nfev`` permits one continuation per evaluation-limited
    fit, from its finite terminal point. Defaults preserve the original budget.
    All attempts and historical failures remain available. Only a converged,
    finite, non-worsening continuation resolves an interrupted trial. Unresolved
    failures prevent a provisional host choice. This does not certify a global
    search, calibrated host probabilities, or instrument-model adequacy.
    """
    ids, _, _, _ = _validate(data, catalog)
    if not isinstance(n_candidates, (int, np.integer)) or n_candidates < 0:
        raise ValueError('n_candidates must be a nonnegative integer')
    if not isinstance(seed, (int, np.integer)):
        raise ValueError('seed must be an integer')
    if (not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1
            or len(period_bounds) != 2 or not np.all(np.isfinite(period_bounds))
            or not 0 < period_bounds[0] < period_bounds[1]):
        raise ValueError('require positive max_nfev and finite increasing positive period bounds')
    if (isinstance(retry_max_nfev, (bool, np.bool_))
            or not isinstance(retry_max_nfev, (int, np.integer)) or retry_max_nfev < 0):
        raise ValueError('retry_max_nfev must be a nonnegative integer')
    if fixed_period is not None and (not np.isfinite(fixed_period) or fixed_period <= 0):
        raise ValueError('fixed_period must be positive and finite in days')
    elements = _fixed_orbit(fixed_orbit, fixed_period)
    failures, hosts, null_attempts = [], [], []
    settings = dict(seed=int(seed), period_bounds=tuple(period_bounds), fixed_period=fixed_period,
                    fixed_orbit=elements,
                    n_candidates=int(n_candidates), max_nfev=int(max_nfev),
                    retry_max_nfev=int(retry_max_nfev),
                    max_nfev_per_trial=int(max_nfev+retry_max_nfev),
                    global_mode_completeness=False)
    null = _fit_with_continuation(data, c_funcs, catalog, None, None, 'null',
        null_attempts, failures, None, (np.sqrt(period_bounds[0]*period_bounds[1]), 0., .1),
        period_bounds, max_nfev, retry_max_nfev)
    if null is None:
        return dict(null=null_attempts[-1]['fit'], null_attempts=null_attempts,
                    hosts=[], chosen_host=None, ranking=[], gap=np.nan,
                    status='null_failed', failed_attempts=failures,
                    unresolved_failures=list(failures), **settings)
    for h, label in enumerate(ids):
        attempts, diagnostic, candidates = [], None, []
        try:
            diagnostic = host_shift_diagnostic(null, data, c_funcs, catalog, h)
            good = diagnostic['valid']
            visits = np.asarray(data.get('transit_id', np.arange(len(good))))
            if np.unique(visits[good]).size < 10:
                raise ValueError('fewer than ten usable transit host-shift diagnostics')
            args = [diagnostic[k][good] for k in ('t', 'psi', 'plx_factor', 'obs', 'error')]
            if elements is not None:
                candidates = [elements]
            elif fixed_period is None:
                candidates = gs._period_candidates(*args, c_funcs, *period_bounds, n_candidates)
            else:
                candidates = [(fixed_period, phase, .15)
                              for phase in np.linspace(0., 2*np.pi, n_candidates+1, endpoint=False)]
            if not len(candidates):
                raise ValueError('native period search returned no candidates')
        except (ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError, RuntimeError) as exc:
            failures.append(_failure(label, 'period_candidates', exc))
        for candidate_index, candidate in enumerate(candidates):
            try:
                candidate = tuple(map(float, candidate))
                if len(candidate) != 3 or not np.all(np.isfinite(candidate)):
                    raise ValueError('nonfinite native period candidate')
                _, mu = gm.get_astrometric_chi2(*args, *candidate, c_funcs)
                st = null['p'].copy()
                st[5:8] = candidate
                st[8:12] = mu[[7, 5, 8, 6]]
                # Initialize the candidate host's own linear astrometry. Its
                # independent catalog residual stays in the ensuing full fit.
                astro = mu[[0, 2, 4, 1, 3]]
                if h == 0:
                    st[:5] = astro
                else:
                    offset = 12+6*(h-1)
                    st[offset:offset+5] = (astro-st[:5])[[0, 1, 3, 4, 2]]
                _fit_with_continuation(data, c_funcs, catalog, h, label, 'local_orbit',
                    attempts, failures, candidate_index, candidate, period_bounds,
                    max_nfev, retry_max_nfev, start=st, fixed_period=fixed_period, fixed_orbit=elements)
            except (TypeError, ValueError, FloatingPointError, OverflowError, np.linalg.LinAlgError, RuntimeError) as exc:
                failure = _failure(label, 'local_orbit', exc, candidate)
                failures.append(failure)
                failure.update(attempt_index=len(attempts), candidate_index=candidate_index)
                attempts.append(dict(period_start=candidate, candidate_index=candidate_index,
                    attempt_index=len(attempts), continuation_of=None, fit=None,
                    failure=failure, usable=False))
        valid = [a['fit'] for a in attempts if a.get('usable', False)]
        best = min(valid, key=lambda f: f['objective']) if valid else None
        hosts.append(dict(host=label, host_index=h, fit=best, attempts=attempts,
                          candidates=candidates, shift_diagnostic=diagnostic))
    unresolved = [f for f in failures if f['resolution'] == 'unresolved']
    return dict(null=null, null_attempts=null_attempts, hosts=hosts,
                failed_attempts=failures, unresolved_failures=unresolved, **settings,
                **_select(null, hosts, unresolved, len(ids)))

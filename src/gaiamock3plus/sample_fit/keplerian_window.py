"""Exact bound outer-orbit window fits, conditional on stated external priors.

The inner photocenter, native Kepler solver, LSF evaluation and parameter order
come from GaiaMock/gaiamock_samples. No shared model is modified. One exact
relative trajectory supplies both the tertiary position and opposite inner
barycentric reflex. This local optimizer does not search distant outer/inner
period aliases or establish hierarchical stability.

Outer elements use days, radians and mas. `phi_p = 2*pi*Tp/period`, with Tp in
days from the same reference epoch as the inner orbit. `omega` is the ascending
node and `w` the argument of periastron, as in gaiamock_tertiary. The angular
axis, fitted positive parallax and period imply a dynamical total mass. Its
external uncertainty enters the likelihood once, alongside the mass fraction.

Short arcs need external information. Freeing every element does not mean that
every element is measured by the windows. Inspect both data-only rank and the
rank after external priors, alternative starts, and parameter profiles. Fixing
elements is supported only as an explicitly labeled conditional experiment.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt
from gaiamock3plus.sample_fit.outer_motion import outer_trajectory

OUTER_KEYS = ('period', 'phi_p', 'ecc', 'omega', 'inc', 'w', 'a_rel_mas', 'mass_fraction')
OUTER_NAMES = tuple('outer_' + key for key in OUTER_KEYS)
NAMES = tuple(gs.NAMES) + OUTER_NAMES
OFFSET = len(gs.NAMES)
SCALE = np.r_[gs.SCALE, 1000.0, 0.1, 0.05, 0.2, 0.2, 0.2, 10.0, 0.05]
ANGLE_KEYS = ('phi_p', 'omega', 'w')
DERIVED_PRIOR_KEYS = ('dra', 'ddec', 'pmra_rel', 'pmdec_rel')
DEFAULT_INNER_FREE = tuple(gs.NAMES[:12]) + ('log10_f',)


def _pair(value, name, positive_mean=False, unit_interval=False):
    if (not isinstance(value, (tuple, list, np.ndarray)) or len(value) != 2
            or not np.all(np.isfinite(value)) or value[1] <= 0):
        raise ValueError(name + ' requires (finite mean, finite positive sigma)')
    mean, sigma = map(float, value)
    if positive_mean and mean <= 0:
        raise ValueError(name + ' mean must be positive')
    if unit_interval and not 0 < mean < 1:
        raise ValueError(name + ' mean must lie in (0,1)')
    return mean, sigma


def _wrapped(value):
    return np.arctan2(np.sin(value), np.cos(value))


def _whiten(delta, covariance, sigmas, name):
    if covariance is None:
        return np.asarray(delta) / np.asarray(sigmas)
    covariance = np.asarray(covariance, float)
    n = len(delta)
    if covariance.shape != (n, n) or not np.all(np.isfinite(covariance)) or not np.allclose(covariance, covariance.T):
        raise ValueError(name + ' must be a finite symmetric covariance in the reported prior order')
    if not np.allclose(np.diag(covariance), np.asarray(sigmas) ** 2, rtol=1e-6, atol=1e-15):
        raise ValueError(name + ' diagonal must agree with the supplied marginal sigmas')
    try:
        return np.linalg.solve(np.linalg.cholesky(covariance), delta)
    except np.linalg.LinAlgError as exc:
        raise ValueError(name + ' must be positive definite; exact constraints belong in fixed parameters') from exc


def pack_parameters(inner_start, outer_start, mass_fraction_prior=None):
    """Pack explicit starts. Old linear/quadratic neighbor columns are replaced."""
    inner = dict(inner_start)
    outer = dict(outer_start)
    if 'phi_p' not in outer and 'Tp' in outer and 'period' in outer:
        outer['phi_p'] = 2 * np.pi * outer['Tp'] / outer['period']
    if 'mass_fraction' not in outer and mass_fraction_prior is not None:
        outer['mass_fraction'] = mass_fraction_prior[0]
    missing = [key for key in DEFAULT_INNER_FREE if key not in inner]
    missing += ['outer.' + key for key in OUTER_KEYS if key not in outer]
    if missing:
        raise ValueError('Missing explicit starting values: ' + ', '.join(missing))
    p = np.array([inner.get(key, 0.0) for key in gs.NAMES] + [outer[key] for key in OUTER_KEYS], float)
    p[12:16] = 0.0
    p[[gs.NAMES.index(key) for key in ('dplx', 'a_rel_ra', 'a_rel_dec', 'outer_mu')]] = 0.0
    if not np.all(np.isfinite(p)):
        raise ValueError('All supplied active/fixed profile starting values must be finite')
    _validate_physical(p)
    return p


def _validate_physical(p):
    p = np.asarray(p, float)
    if p.shape != (len(NAMES),) or not np.all(np.isfinite(p)):
        raise ValueError('Packed parameters must be finite and match keplerian_window.NAMES')
    o = dict(zip(OUTER_KEYS, p[OFFSET:]))
    if p[2] <= 0 or p[5] <= 0 or o['period'] <= 0 or o['a_rel_mas'] <= 0:
        raise ValueError('Bound model requires positive parallax, inner/outer period and angular outer axis')
    if not 0 <= p[7] < 1 or not 0 <= o['ecc'] < 1:
        raise ValueError('Inner/outer eccentricity must lie in [0,1)')
    if not 0 <= o['inc'] <= np.pi or not 0 < o['mass_fraction'] < 1:
        raise ValueError('Outer inclination must lie in [0,pi] and mass fraction in (0,1)')
    return o


def outer_coordinates(p, t_ast_yr, c_funcs):
    """Exact relative/reflex coordinates, with an explicit common affine gauge.

    The fitted five astrometric parameters describe the inner-orbit center's
    tangent line at t=0. We remove R(0)+Rdot(0)*t only from the common reflex.
    This is a change of linear reference position/proper motion, not a Taylor
    approximation to the relative trajectory. Both full barycentric trajectories
    are also returned for a mass-weighted-center check.
    """
    o = _validate_physical(p)
    t = np.asarray(t_ast_yr, float)
    if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t)):
        raise ValueError('Epochs must be a nonempty finite one-dimensional array in years')
    total_mass = (o['a_rel_mas'] / p[2]) ** 3 / (o['period'] / 365.25) ** 2
    mu = o['mass_fraction']
    native = dict(period=o['period'], Tp=o['phi_p'] * o['period'] / (2 * np.pi),
                  ecc=o['ecc'], omega=o['omega'], inc=o['inc'], w=o['w'], a_rel_mas=o['a_rel_mas'])
    path = outer_trajectory(np.r_[t, 0.0], native, (1 - mu) * total_mass, mu * total_mass,
                            c_funcs, parallax_mas=p[2])
    relative = np.array([path['x_rel'][:-1], path['y_rel'][:-1]])
    position0 = np.array([path['x_rel'][-1], path['y_rel'][-1]])
    # Native x=B*X+G*Y, y=A*X+F*Y. Differentiate Kepler's equation in years.
    node, inc, w, a = o['omega'], o['inc'], o['w'], o['a_rel_mas']
    A = a * (np.cos(w) * np.cos(node) - np.sin(w) * np.sin(node) * np.cos(inc))
    B = a * (np.cos(w) * np.sin(node) + np.sin(w) * np.cos(node) * np.cos(inc))
    F = -a * (np.sin(w) * np.cos(node) + np.cos(w) * np.sin(node) * np.cos(inc))
    G = -a * (np.sin(w) * np.sin(node) - np.cos(w) * np.cos(node) * np.cos(inc))
    E0 = gm.solve_kepler_eqn_on_array(M=np.array([-o['phi_p']]), ecc=o['ecc'], c_funcs=c_funcs)[0]
    edot = (2 * np.pi * 365.25 / o['period']) / (1 - o['ecc'] * np.cos(E0))
    xdot, ydot = -np.sin(E0) * edot, np.sqrt(1 - o['ecc'] ** 2) * np.cos(E0) * edot
    velocity0 = np.array([B * xdot + G * ydot, A * xdot + F * ydot])
    remainder = relative - position0[:, None] - velocity0[:, None] * t
    centered_reflex = -mu * remainder
    return dict(relative_xy=relative, relative_position0_mas=position0, relative_velocity0_mas_yr=velocity0,
                reflex_barycentric_xy=-mu * relative, neighbor_barycentric_xy=(1 - mu) * relative,
                reflex_centered_xy=centered_reflex, neighbor_centered_xy=relative + centered_reflex,
                total_mass_msun=float(total_mass), inner_mass_msun=float((1 - mu) * total_mass),
                tertiary_mass_msun=float(mu * total_mass), mass_fraction=float(mu), outer=native,
                baseline_frame='inner_orbit_center_tangent_at_reference_epoch', epoch_reference_yr=0.0)


def positions(p, d, c_funcs):
    """One inner photocenter and one bound tertiary; a common physical parallax."""
    path = outer_coordinates(p, d['t'], c_funcs)
    X, Y = gt._orbit_basis(d['t'], p[5], p[6], p[7], c_funcs)
    inner = np.array([p[9] * X + p[11] * Y, p[8] * X + p[10] * Y])
    t = np.asarray(d['t'])
    baseline = np.array([p[0] + p[3] * t, p[1] + p[4] * t])
    binary = baseline + path['reflex_centered_xy'] + inner
    neighbor = baseline + path['neighbor_centered_xy']
    psi = np.asarray(d['psi'])
    al = lambda xy: xy[0] * np.sin(psi) + xy[1] * np.cos(psi) + p[2] * np.asarray(d['plx_factor'])
    result = dict(binary_xy=binary, neighbor_xy=neighbor, inner_photocenter_xy=inner,
                  binary_al=al(binary), neighbor_al=al(neighbor), outer=path)
    if gs._is_2d(d):
        ac = lambda xy: -xy[0] * np.cos(psi) + xy[1] * np.sin(psi) + p[2] * np.asarray(d['plx_factor_ac'])
        result.update(binary_ac=ac(binary), neighbor_ac=ac(neighbor))
    return result


def unit_profile(p, d, c_funcs):
    if gs.has_apertures(d):
        raise ValueError('Native AC apertures use gaiamock_samples.fit_samples for two sources')
    pos = positions(p, d, c_funcs)
    if gs._is_2d(d):
        binary = gs._profile_2d(d, pos['binary_al'], pos['binary_ac'], 0, p[:OFFSET])
        neighbor = gs._profile_2d(d, pos['neighbor_al'], pos['neighbor_ac'], 1, p[:OFFSET])
    else:
        binary = gs._profile(d, d['x'], pos['binary_al'][:, None, None], 0, p[:OFFSET])
        neighbor = gs._profile(d, d['x'], pos['neighbor_al'][:, None, None], 1, p[:OFFSET])
    return binary + 10 ** p[16] * neighbor


def model_counts(p, d, c_funcs):
    """Shared source counts/background, primarily for equation checks."""
    return 10 ** p[17] * unit_profile(p, d, c_funcs) + p[18]


def _profile_photometry(p, d, c_funcs):
    """Exact unconstrained weighted linear N_w/B_w solve in every window."""
    template = unit_profile(p, d, c_funcs)
    shape = template.shape[:2]
    q = template.reshape(shape + (-1,))
    y = np.asarray(d['counts']).reshape(q.shape)
    weight = 1 / np.asarray(d['sigma']).reshape(q.shape) ** 2
    norm = np.stack([np.sqrt(np.sum(weight * q * q, -1)), np.sqrt(weight.sum(-1))], -1)
    safe = np.where(norm > 0, norm, 1.0)
    normal = np.zeros(shape + (2, 2))
    normal[..., 0, 0], normal[..., 1, 1] = norm[..., 0] > 0, 1.0
    normal[..., 0, 1] = normal[..., 1, 0] = (weight * q).sum(-1) / (safe[..., 0] * safe[..., 1])
    eig = np.linalg.eigvalsh(normal)
    rank = (eig > np.maximum(eig[..., -1:], 1.0) * 1e-10).sum(-1)
    rhs = np.stack([(weight * q * y).sum(-1), (weight * y).sum(-1)], -1) / safe
    beta = np.einsum('...ij,...j->...i', np.linalg.pinv(normal, rcond=1e-10), rhs) / safe
    model = gs._window_expand(d, beta[..., 0]) * template + gs._window_expand(d, beta[..., 1])
    return dict(model=model, counts=beta[..., 0], background=beta[..., 1], rank=rank,
                conditional_covariance=np.linalg.pinv(normal, rcond=1e-10) / (safe[..., :, None] * safe[..., None, :]))


def prior_residual(p, d, c_funcs, prior=None, outer_priors=None, total_mass_prior=None, mass_fraction_prior=None,
                   outer_prior_covariance=None, mass_prior_covariance=None):
    """External measurements. Derived imaging offsets constrain exact R(0)."""
    path = outer_coordinates(p, np.array([0.0]), c_funcs)
    prior = dict(prior or {})
    outer_priors = dict(outer_priors or {})
    residuals = []
    derived = dict(zip(DERIVED_PRIOR_KEYS, np.r_[path['relative_position0_mas'], path['relative_velocity0_mas_yr']]))
    for key, pair in prior.items():
        mean, sigma = _pair(pair, 'prior.' + key)
        if key in DERIVED_PRIOR_KEYS:
            value = derived[key]
        elif key in gs.NAMES and key not in ('dplx', 'outer_mu', 'a_rel_ra', 'a_rel_dec'):
            value = p[gs.NAMES.index(key)]
        else:
            raise ValueError('Unsupported bound-model prior: ' + key)
        residuals.append((value - mean) / sigma)
    order = [key for key in OUTER_KEYS if key in outer_priors]
    if any(key not in OUTER_KEYS or key == 'mass_fraction' for key in outer_priors):
        raise ValueError('Use outer geometric keys; supply mass_fraction_prior separately once')
    delta, sigmas = [], []
    for key in order:
        mean, sigma = _pair(outer_priors[key], 'outer_priors.' + key)
        difference = p[OFFSET + OUTER_KEYS.index(key)] - mean
        delta.append(_wrapped(difference) if key in ANGLE_KEYS else difference)
        sigmas.append(sigma)
    if order:
        residuals.extend(_whiten(delta, outer_prior_covariance, sigmas, 'outer_prior_covariance'))
    elif outer_prior_covariance is not None:
        raise ValueError('outer_prior_covariance needs geometric prior entries')
    mass_mean, mass_sigma = _pair(total_mass_prior, 'total_mass_prior', positive_mean=True)
    mu_mean, mu_sigma = _pair(mass_fraction_prior, 'mass_fraction_prior', unit_interval=True)
    residuals.extend(_whiten([path['total_mass_msun'] - mass_mean, path['mass_fraction'] - mu_mean],
                              mass_prior_covariance, [mass_sigma, mu_sigma], 'mass_prior_covariance'))
    return np.asarray(residuals, float)


def sample_residual(p, d, c_funcs, prior=None, outer_priors=None, total_mass_prior=None, mass_fraction_prior=None,
                    window_photometry=True, outer_prior_covariance=None, mass_prior_covariance=None):
    model = _profile_photometry(p, d, c_funcs)['model'] if window_photometry else model_counts(p, d, c_funcs)
    image = ((np.asarray(d['counts']) - model) / np.asarray(d['sigma'])).ravel()
    external = prior_residual(p, d, c_funcs, prior, outer_priors, total_mass_prior, mass_fraction_prior,
                               outer_prior_covariance, mass_prior_covariance)
    return np.r_[image, external]


def fitted_counts(fit, d, c_funcs):
    return _profile_photometry(fit['p'], d, c_funcs)['model'] if fit['window_photometry'] else model_counts(fit['p'], d, c_funcs)


def _a0_gradient(p):
    a0 = float(gm.get_Campbell_elements(*p[8:12])[0])
    gradient = np.zeros(len(NAMES))
    if a0 <= 0:
        return a0, gradient, False
    A, B, F, G = p[8:12]
    u, v = 0.5 * np.sum(p[8:12] ** 2), A * G - B * F
    discriminant = u * u - v * v
    if discriminant <= 1e-12 * max(u * u, 1e-300):
        return a0, gradient, False
    root = np.sqrt(discriminant)
    gradient[8:12] = np.array([A + (A * u - G * v) / root, B + (B * u + F * v) / root,
                              F + (F * u + B * v) / root, G + (G * u - A * v) / root]) / (2 * a0)
    return a0, gradient, True


def _fit_setup(d, inner_start, outer_start, *, prior, outer_priors, total_mass_prior, mass_fraction_prior,
               free_outer, free_inner, window_photometry, max_nfev, period_bounds, outer_period_bounds,
               outer_prior_covariance, mass_prior_covariance):
    """Shared parameter packing, constraints and external measurements for bound-window fits."""
    gs._validate_windows(d)
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError('max_nfev must be a positive integer')
    _pair(total_mass_prior, 'total_mass_prior', positive_mean=True)
    _pair(mass_fraction_prior, 'mass_fraction_prior', unit_interval=True)
    p0 = pack_parameters(inner_start, outer_start, mass_fraction_prior)
    outer_free = tuple(OUTER_KEYS if free_outer is None else free_outer)
    inner_free = tuple(DEFAULT_INNER_FREE if free_inner is None else free_inner)
    if not window_photometry and free_inner is None:
        inner_free += ('log10_N', 'background')
    if len(set(outer_free)) != len(outer_free) or not set(outer_free) <= set(OUTER_KEYS):
        raise ValueError('free_outer must contain distinct OUTER_KEYS')
    allowed_inner = set(DEFAULT_INNER_FREE) | ({'log10_N', 'background'} if not window_photometry else set())
    if len(set(inner_free)) != len(inner_free) or not set(inner_free) <= allowed_inner:
        raise ValueError('free_inner includes an inactive or duplicate parameter')
    prior, outer_priors = dict(prior or {}), dict(outer_priors or {})
    if set(outer_priors) - set(outer_free):
        raise ValueError('A geometric outer prior was supplied for a fixed/inactive element')
    if any(key not in DERIVED_PRIOR_KEYS and key not in inner_free for key in prior):
        raise ValueError('An image/astrometric prior was supplied for a fixed/inactive parameter')
    active = [gs.NAMES.index(key) for key in inner_free] + [OFFSET + OUTER_KEYS.index(key) for key in outer_free]
    active = np.asarray(active, int)
    lower, upper = np.full(len(NAMES), -np.inf), np.full(len(NAMES), np.inf)
    if not 0 < period_bounds[0] < period_bounds[1] or not 0 < outer_period_bounds[0] < outer_period_bounds[1]:
        raise ValueError('Inner/outer period bounds must be positive and increasing')
    lower[2] = 1e-9
    lower[5], upper[5] = period_bounds
    lower[7], upper[7] = 0.0, 0.99
    lower[OFFSET], upper[OFFSET] = outer_period_bounds
    lower[OFFSET + 2], upper[OFFSET + 2] = 0.0, 0.99
    lower[OFFSET + 4], upper[OFFSET + 4] = 0.0, np.pi
    lower[OFFSET + 6] = 1e-9
    lower[OFFSET + 7], upper[OFFSET + 7] = 1e-8, 1 - 1e-8
    if np.any(p0 < lower) or np.any(p0 > upper):
        raise ValueError('Starting values lie outside the stated physical/search bounds')
    options = dict(prior=prior, outer_priors=outer_priors, total_mass_prior=tuple(total_mass_prior),
                   mass_fraction_prior=tuple(mass_fraction_prior), window_photometry=bool(window_photometry),
                   outer_prior_covariance=outer_prior_covariance, mass_prior_covariance=mass_prior_covariance)
    return p0, active, lower, upper, options


def fit_keplerian_windows(d, inner_start, c_funcs, outer_start, *, prior=None, outer_priors=None,
                          total_mass_prior=None, mass_fraction_prior=None, free_outer=None, free_inner=None,
                          window_photometry=True, max_nfev=300, period_bounds=(10.0, 10000.0),
                          outer_period_bounds=(1.0, 1e7), outer_prior_covariance=None, mass_prior_covariance=None):
    """One local joint fit with uncertain exact outer elements and shared gravity.

    `free_outer=None` frees all eight OUTER_KEYS. A subset leaves explicitly
    fixed elements and omits their uncertainty. Geometric outer priors may be
    supplied for any free subset. The total-mass/fraction measurements are
    mandatory and uncertain. Optional covariances preserve correlations within
    each external block; the blocks are assumed independent of image data and
    of each other. Do not count the same external imaging twice through both
    R(0) and independently treated orbital-element priors.

    `prior['dra','ddec']` constrain exact relative coordinates at t=0, and
    `pmra_rel/pmdec_rel` their exact derivatives. Those measurements are never
    applied to old linear-neighbor placeholders. The bound pair shares parallax.
    The returned p uses this module's appended order, not gs.model_counts.
    Calibration is fixed; reported covariance is mode-conditional statistical
    uncertainty plus the specified external priors, not calibration transfer.
    """
    p0, active, lower, upper, options = _fit_setup(
        d, inner_start, outer_start, prior=prior, outer_priors=outer_priors,
        total_mass_prior=total_mass_prior, mass_fraction_prior=mass_fraction_prior,
        free_outer=free_outer, free_inner=free_inner, window_photometry=window_photometry,
        max_nfev=max_nfev, period_bounds=period_bounds, outer_period_bounds=outer_period_bounds,
        outer_prior_covariance=outer_prior_covariance, mass_prior_covariance=mass_prior_covariance)
    if not len(active):
        raise ValueError('At least one parameter must be free')
    outer_free = [OUTER_KEYS[i - OFFSET] for i in active if i >= OFFSET]
    inner_free = [gs.NAMES[i] for i in active if i < OFFSET]
    outer_priors = options['outer_priors']
    def unpack(q):
        p = p0.copy()
        p[active] = q
        return p
    def residual(q):
        return sample_residual(unpack(q), d, c_funcs, **options)
    residual(p0[active])  # Validate all prior blocks before entering the optimizer.
    solution = least_squares(residual, p0[active], bounds=(lower[active], upper[active]),
                              x_scale=SCALE[active], diff_step=1e-6, max_nfev=max_nfev)
    p = unpack(solution.x)
    n = np.size(d['counts'])
    local, diagnostic = gs._scaled_covariance(solution.jac)
    _, data_diagnostic = gs._scaled_covariance(solution.jac[:n])
    public = local.copy()
    public[~diagnostic['identifiable'], :] = np.nan
    public[:, ~diagnostic['identifiable']] = np.nan
    bound_mask = np.asarray(solution.active_mask) != 0
    public[bound_mask, :], public[:, bound_mask] = np.nan, np.nan
    covariance = np.full((len(NAMES), len(NAMES)), np.nan)
    covariance[np.ix_(active, active)] = public
    errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    a0, gradient, differentiable = _a0_gradient(p)
    sensitive = np.flatnonzero(np.abs(gradient[active]) > 0)
    a0_variance = (gradient[active][sensitive] @ public[np.ix_(sensitive, sensitive)] @ gradient[active][sensitive]
                   if differentiable and len(sensitive) else np.nan)
    sigma_a0 = float(np.sqrt(max(a0_variance, 0))) if np.isfinite(a0_variance) else np.nan
    fixed_outer = [key for key in OUTER_KEYS if key not in outer_free]
    flags = ['local_mode_only', 'fixed_LSF_calibration_uncertainty_omitted', 'hierarchical_stability_not_assessed']
    if fixed_outer:
        flags.append('fixed_outer_element_uncertainty_omitted')
    if not set(gs.NAMES[5:12]) <= set(inner_free):
        flags.append('fixed_inner_orbit_element_uncertainty_omitted')
    if data_diagnostic['rank'] < len(active):
        flags.append('outer_or_inner_parameters_require_external_information')
    if diagnostic['rank'] < len(active):
        flags.append('rank_deficient_with_priors')
    if diagnostic['condition'] > 1e8:
        flags.append('ill_conditioned_with_priors')
    if np.any(bound_mask):
        flags.append('active_parameter_bound')
    if not differentiable:
        flags.append('nonlinear_a0_requires_profile')
    photo = _profile_photometry(p, d, c_funcs) if window_photometry else None
    if photo is not None and np.any(photo['rank'] < 2):
        flags.append('rank_deficient_window_photometry')
    if photo is not None and np.any(photo['counts'] <= 0):
        flags.append('nonpositive_window_source_counts')
    if photo is not None and np.any(photo['background'] < 0):
        flags.append('negative_window_background')
    path = outer_coordinates(p, d['t'], c_funcs)
    f = float(10 ** p[16])
    result = dict(p=p, names=list(NAMES), errors=errors, covariance=covariance, covariance_diagnostics=diagnostic,
                  data_covariance_diagnostics=data_diagnostic, free_indices=active, free_parameters=[NAMES[i] for i in active],
                  success=bool(solution.success and np.all(np.isfinite(solution.fun))),
                  status='converged_local_mode' if solution.success else 'optimizer_failed',
                  optimizer_status=int(solution.status), message=str(solution.message), nfev=int(solution.nfev),
                  optimality=float(solution.optimality), active_bounds={NAMES[i]: int(mask) for i, mask in zip(active, solution.active_mask) if mask},
                  chi2=float(np.sum(solution.fun[:n] ** 2)), chi2_prior=float(np.sum(solution.fun[n:] ** 2)),
                  n=n, n_optimized=len(active), n_profiled=int(2 * np.prod(np.shape(d['counts'])[:2])) if window_photometry else 0,
                  a0_mas=a0, sigma_a0_mas=sigma_a0, flux_ratio=f,
                  sigma_flux_ratio=float(f * np.log(10) * errors[16]), outer=dict(zip(OUTER_KEYS, p[OFFSET:])),
                  outer_errors=dict(zip(OUTER_KEYS, errors[OFFSET:])), fixed_outer_elements={key: p[OFFSET + OUTER_KEYS.index(key)] for key in fixed_outer},
                  dynamical_total_mass_msun=path['total_mass_msun'], inner_mass_msun=path['inner_mass_msun'], tertiary_mass_msun=path['tertiary_mass_msun'],
                  baseline_frame=path['baseline_frame'], epoch_reference_yr=0.0, flags=flags,
                  model_kind='exact_keplerian_windows', native_sample_model_compatible=False,
                  period_alternatives='not_searched', hierarchical_stability='not_assessed',
                  uncertainty_scope='mode_conditional_statistical_and_stated_external_priors; calibration_fixed',
                  outer_prior_order=[key for key in OUTER_KEYS if key in outer_priors], mass_prior_order=['total_mass_msun', 'mass_fraction'],
                  prior_blocks_assumed_independent=True, **options)
    result['n_free'] = result['n_optimized'] + result['n_profiled']
    result['model_counts'] = photo['model'] if photo is not None else model_counts(p, d, c_funcs)
    if photo is not None:
        result.update(window_counts=photo['counts'], window_background=photo['background'],
                      window_photometry_conditional_covariance=photo['conditional_covariance'])
    return result

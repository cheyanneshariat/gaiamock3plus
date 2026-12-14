"""Mode-conditional target profiles with a shared Gaussian calibration nuisance.

All calibration covariance modes enter once. The Gaussian is the independent
isolated-star calibration's local approximation. Target data condition its shared
nuisances; target truth and calibration-star samples never enter this likelihood.
"""
import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import least_squares
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as empirical
from gaiamock3plus.sample_fit.profile_uncertainty import _interval, _alias_evidence


def calibration_factor(calibration):
    mean = np.asarray(calibration['parameters'], float)
    covariance = np.asarray(calibration['covariance'], float)
    if mean.ndim != 1 or not len(mean) or not np.all(np.isfinite(mean)):
        raise ValueError('calibration parameters must be a finite nonempty vector')
    if covariance.shape != (len(mean),) * 2:
        raise ValueError('calibration covariance and parameters disagree')
    if not np.all(np.isfinite(covariance)) or not np.allclose(covariance, covariance.T, rtol=1e-10, atol=1e-14):
        raise ValueError('calibration covariance must be finite and symmetric')
    # Do not discard covariance modes or add an arbitrary regularizing floor.
    return np.linalg.cholesky(covariance)


def calibrated_fit(fit, data, c_funcs, calibration, fixed=None, start=None,
                   period_bounds=(10., 1e4), max_nfev=100,
                   calibration_coordinates='standardized_raw', target_color_optimization=True):
    """Refit a window target and shared Gaussian calibration, optionally fixing coordinates.

    The fixed target coordinate's prior remains in sample_residual. Calibration
    whitened coefficients z have one unit-normal penalty. The default optimizer
    uses standardized raw calibration coordinates to reuse unchanged LSF curves.
    ``calibration_coordinates='whitened'`` retains the reference parameterization.
    Both parameterizations use exactly the same full covariance and objective.
    Public calibration_z and warm starts always use whitened coordinates.
    With fixed explicit target colors, the default builds only their required
    interpolation endpoints. Unused raw shape coefficients have exact zero
    target derivatives; their full correlated Gaussian prior remains active.
    ``target_color_optimization=False`` retains the full-table reference.
    This window-only helper
    rejects joint-RV inputs and active target LSF terms that duplicate calibration.
    """
    if not fit.get('success'):
        raise ValueError('a successful starting window fit is required')
    if data.get('lsf_transfer_id') is not None or not data.get('calibration_uncertainty_complete', True):
        raise ValueError('complete independent calibration covariance is required; extended calibration uncertainty is unavailable')
    if fit.get('n_rv', 0) or fit.get('rv_parameters') is not None:
        raise ValueError('joint-RV inputs require their complete likelihood; this helper is window-only')
    if (not isinstance(max_nfev, (int, np.integer)) or isinstance(max_nfev, (bool, np.bool_)) or max_nfev < 1
            or len(period_bounds) != 2 or not 0 < period_bounds[0] < period_bounds[1] or not np.all(np.isfinite(period_bounds))):
        raise ValueError('max_nfev must be a positive integer and period bounds finite, positive and increasing')
    metadata = calibration['metadata']
    if (not metadata.get('success') or metadata.get('active_bounds')
            or metadata.get('data_rank', -1) != metadata.get('data_parameters', -2)):
        raise ValueError('Gaussian calibration must be converged, interior and data-identified')
    if data.get('lsf_model', {}).get('calibration_id') != metadata['data_sha256']:
        raise ValueError('target and nuisance calibration identities disagree')
    if fit.get('neighbor_motion', 'linear') != 'linear':
        raise ValueError('this prototype profiles the linear-neighbor window model')
    factor = calibration_factor(calibration)
    if calibration_coordinates not in ('standardized_raw', 'whitened'):
        raise ValueError('calibration_coordinates must be standardized_raw or whitened')
    mean = np.asarray(calibration['parameters'], float)
    ncal = len(mean)
    raw_scale = np.sqrt(np.diag(calibration['covariance']))
    raw_to_white = solve_triangular(factor, np.diag(raw_scale), lower=True)
    n_shape = 2 * len(calibration['nu_grid']) * len(empirical.CENTERS_MAS)
    if ncal != n_shape + 2:
        raise ValueError('calibration must contain the full shape vector and two FoV origins')
    color_grid = np.asarray(calibration['nu_grid'], float)
    color_indices = np.arange(len(color_grid))
    optimize_colors = bool(target_color_optimization and calibration_coordinates == 'standardized_raw'
                           and data.get('nu') is not None)
    if optimize_colors:
        colors = np.asarray(data['nu'], float)
        if colors.shape != (2,) or not np.all(np.isfinite(colors)):
            raise ValueError('fixed target colors must be two finite scalar values')
        weights = np.array([empirical._colour_weights(color, color_grid) for color in colors])
        color_indices = np.flatnonzero(np.any(weights != 0., axis=0))
    used_calibration = np.ones(ncal, bool)
    if optimize_colors:
        used_calibration[:n_shape] = False
        shape_indices = np.arange(n_shape).reshape(2, len(color_grid), len(empirical.CENTERS_MAS))
        used_calibration[shape_indices[:, color_indices].ravel()] = True
    active = np.asarray(fit['free_indices'], int)
    if (active.ndim != 1 or len(np.unique(active)) != len(active) or np.any(active < 0)
            or np.any(active >= len(gs.NAMES))):
        raise ValueError('target active indices must be unique current parameter indices')
    if np.any((active >= gs.NAMES.index('log10_lsf_scale')) & (active < gs.NAMES.index('dplx'))):
        raise ValueError('shared LSF nuisance terms belong to calibration, not additional active target LSF parameters')
    base = np.asarray(fit['p'] if start is None else start['p'], float).copy()
    if base.shape != (len(gs.NAMES),) or not np.all(np.isfinite(base[active])):
        raise ValueError('target start must have the current parameter shape and finite active values')
    fixed = dict(fixed or {})
    for name, value in fixed.items():
        if name not in gs.NAMES or gs.NAMES.index(name) not in active or not np.isscalar(value) or not np.isfinite(value):
            raise ValueError('profile coordinate must be a finite active target parameter')
        base[gs.NAMES.index(name)] = value
    free = np.array([i for i in active if gs.NAMES[i] not in fixed], int)
    lo, hi = np.full(len(base), -np.inf), np.full(len(base), np.inf)
    lo[5], hi[5], lo[7], hi[7] = period_bounds[0], period_bounds[1], 0., .99
    if np.any(base[active] < lo[active]) or np.any(base[active] > hi[active]):
        raise ValueError('starting or fixed coordinate outside physical bounds')
    z = np.zeros(ncal) if start is None else np.asarray(start['calibration_z'], float)
    if z.shape != (ncal,) or not np.all(np.isfinite(z)):
        raise ValueError('calibration start must have one finite coefficient per covariance mode')
    # TRF initializes its radius from the parameter norm. Roundoff residues of
    # the exact prior mean can otherwise give a vanishing initial radius when
    # the sole target coordinate is fixed. All nuisance modes remain free.
    z = np.where(np.abs(z) < np.sqrt(np.finfo(float).eps), 0., z)
    cal_start = factor @ z / raw_scale if calibration_coordinates == 'standardized_raw' else z
    q0 = np.r_[base[free], cal_start]
    lower, upper = np.r_[lo[free], np.full(ncal, -np.inf)], np.r_[hi[free], np.full(ncal, np.inf)]
    n_data = np.asarray(data['counts']).size
    evaluations = 0
    cache = dict(q=None, residual=None)

    def unpack(q):
        p = base.copy()
        p[free] = q[:len(free)]
        cal = q[len(free):]
        cp = mean + (raw_scale * cal if calibration_coordinates == 'standardized_raw' else factor @ cal)
        coefficients = cp[:n_shape].reshape(2, len(color_grid), len(empirical.CENTERS_MAS))
        model = empirical._table_from_parameters(color_grid[color_indices],
            coefficients[:, color_indices], cp[n_shape:])
        return p, dict(data, lsf_model=model)

    def residual(q):
        nonlocal evaluations
        if cache['q'] is not None and np.array_equal(q, cache['q']):
            return cache['residual']
        evaluations += 1
        p, updated = unpack(q)
        cal = q[len(free):]
        penalty = raw_to_white @ cal if calibration_coordinates == 'standardized_raw' else cal
        r = np.r_[gs.sample_residual(p, updated, c_funcs, prior=fit['prior'],
                                    window_photometry=fit['window_photometry']), penalty]
        if r.ndim != 1 or len(r) < n_data + ncal or not np.all(np.isfinite(r)):
            raise FloatingPointError('target/calibration residual must be finite and retain all data/prior rows')
        cache.update(q=np.array(q, copy=True), residual=r)
        return r

    scale = np.r_[gs.SCALE[free], np.ones(ncal)]
    def jacobian(q):
        # A relative diff_step collapses at tiny roundoff-valued warm starts.
        # Standardized calibration coordinates need a resolvable absolute step.
        center = residual(q)
        steps = 1e-5 * np.maximum(np.abs(q), scale)
        steps[len(free):] = 1e-4 * np.maximum(np.abs(q[len(free):]), 1.)
        columns = []
        for i, step in enumerate(steps):
            if i >= len(free) and not used_calibration[i-len(free)]:
                # These coefficients do not enter either fixed target color.
                # Keep all Gaussian prior rows and correlations exactly.
                column = np.zeros_like(center)
                column[-ncal:] = raw_to_white[:, i-len(free)]
                columns.append(column)
                continue
            direction = 1. if upper[i] - q[i] >= step else -1.
            room = upper[i] - q[i] if direction > 0 else q[i] - lower[i]
            h = direction * min(step, room)
            if not np.isfinite(h) or h == 0:
                raise ValueError('active coordinate has no resolvable finite-difference direction')
            trial = q.copy()
            trial[i] += h
            columns.append((residual(trial) - center) / h)
        return np.column_stack(columns)

    sol = least_squares(residual, q0, jac=jacobian, bounds=(lower, upper),
        x_scale=scale, max_nfev=max_nfev)
    covariance, diagnostics = gs._scaled_covariance(sol.jac)
    public = covariance[:len(free), :len(free)].copy()
    identified = diagnostics['identifiable'][:len(free)] & (sol.active_mask[:len(free)] == 0)
    public[~identified, :] = np.nan
    public[:, ~identified] = np.nan
    p, _ = unpack(sol.x)
    r = sol.fun
    calibration_z = raw_to_white @ sol.x[len(free):] if calibration_coordinates == 'standardized_raw' else sol.x[len(free):]
    return dict(success=bool(sol.success and np.all(np.isfinite(r))), status=int(sol.status),
        message=str(sol.message), nfev=int(sol.nfev), residual_evaluations=evaluations, p=p, free_indices=free,
        calibration_z=calibration_z, calibration_id=metadata['data_sha256'],
        calibration_parameters=mean + factor @ calibration_z,
        calibration_coordinate_system=calibration_coordinates,
        target_color_optimization=optimize_colors, target_color_indices=color_indices,
        calibration_parameters_with_target_derivative=int(used_calibration.sum()),
        covariance=public, errors=np.sqrt(np.maximum(np.diag(public), 0)), covariance_diagnostics=diagnostics,
        n_optimized=len(sol.x), active_bounds=sol.active_mask,
        objective=float(r @ r), chi2_data=float(r[:n_data] @ r[:n_data]),
        chi2_target_prior=float(r[n_data:-ncal] @ r[n_data:-ncal]),
        chi2_calibration=float(r[-ncal:] @ r[-ncal:]),
        a0_mas=float(gs.gm.get_Campbell_elements(*p[8:12])[0]),
        approximation='Gaussian isolated-star calibration nuisance, all covariance modes',
        fixed=fixed, mode_conditional=True)


def profile_calibrated(fit, data, c_funcs, calibration, name, grid, max_nfev=100, period_bounds=(10., 1e4)):
    requested_grid = np.asarray(grid, float)
    if (requested_grid.ndim != 1 or len(requested_grid) < 3 or not np.all(np.isfinite(requested_grid))
            or np.any(np.diff(requested_grid) <= 0)):
        raise ValueError('grid must be finite, strictly increasing, and have at least three values')
    if name not in gs.NAMES or gs.NAMES.index(name) not in fit['free_indices']:
        raise ValueError('profile coordinate must be an active target parameter')
    baseline = calibrated_fit(fit, data, c_funcs, calibration, max_nfev=max_nfev, period_bounds=period_bounds)
    if not baseline['success']:
        return dict(status='baseline_failed', baseline=baseline, nodes=[], grid=requested_grid, requested_grid=requested_grid)
    grid = np.unique(np.r_[requested_grid, baseline['p'][gs.NAMES.index(name)]])
    nodes = []

    def node_at(value, starts):
        attempts, candidates = [], []
        for label, start in starts:
            if start is None:
                continue
            try:
                result = calibrated_fit(fit, data, c_funcs, calibration, fixed={name:float(value)}, start=start,
                                        max_nfev=max_nfev, period_bounds=period_bounds)
                attempts.append(dict(start=label, success=result['success'], status=result['status'],
                    objective=result['objective'], nfev=result['nfev'], message=result['message']))
                if result['success']:
                    candidates.append(result)
            except Exception as error:
                attempts.append(dict(start=label, success=False, status='exception', error=repr(error)))
        best = min(candidates, key=lambda x:x['objective']) if candidates else None
        return dict(value=float(value), success=best is not None, fit=best, attempts=attempts)

    previous = None
    for value in grid:
        node = node_at(value, [('baseline', baseline), ('previous_node', previous)])
        nodes.append(node)
        previous = node['fit']
    successful = [node for node in nodes if node['success']]
    baseline_refit_required = False
    baseline_refit = None
    if successful:
        lowest = min(successful, key=lambda node:node['fit']['objective'])['fit']
        tolerance = max(1e-7, 1e-8 * abs(baseline['objective']))
        if lowest['objective'] < baseline['objective'] - tolerance:
            # One bounded repair establishes a genuinely free-coordinate minimum.
            try:
                baseline_refit = calibrated_fit(fit, data, c_funcs, calibration, start=lowest,
                                                max_nfev=max_nfev, period_bounds=period_bounds)
            except Exception as error:
                baseline_refit = dict(success=False, status='exception', error=repr(error))
            if baseline_refit['success'] and baseline_refit['objective'] <= lowest['objective'] + tolerance:
                baseline = baseline_refit
                center = float(baseline['p'][gs.NAMES.index(name)])
                if center not in grid:
                    node = node_at(center, [('refined_baseline', baseline)])
                    nodes.append(node)
                    nodes.sort(key=lambda row:row['value'])
                    grid = np.array([node['value'] for node in nodes])
            else:
                baseline_refit_required = True
    objective = np.array([node['fit']['objective'] if node['success'] else np.nan for node in nodes])
    reference = min(baseline['objective'], np.nanmin(objective)) if np.any(np.isfinite(objective)) else baseline['objective']
    delta = objective - reference
    sampled = bool(any(node['success'] and node['value'] == baseline['p'][gs.NAMES.index(name)] for node in nodes))
    aliases = _alias_evidence(fit)
    intervals = {}
    for level in (1., 3.84):
        interval, bracket, status = _interval(grid, delta, level, sampled, not all(node['success'] for node in nodes), aliases)
        if baseline_refit_required:
            interval, bracket, status = None, None, 'baseline_requires_refit'
        intervals[str(level)] = dict(interval=interval, bracket=bracket, status=status)
    return dict(status='completed', parameter=name, requested_grid=requested_grid.copy(), grid=grid,
        delta_objective=delta, baseline=baseline, baseline_refit=baseline_refit,
        baseline_refit_required=baseline_refit_required, reference_objective=float(reference), minimum_sampled=sampled,
        known_alias_ambiguity=aliases, nodes=nodes, intervals=intervals, mode_conditional=True,
        interpretation='Calibration nuisance profiled jointly. No global alias or posterior-weight claim.')

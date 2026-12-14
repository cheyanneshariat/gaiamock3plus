"""Mode-conditional one-parameter profiles of the sample likelihood.

The calibration and supplied noise model stay fixed. These are reoptimized,
penalized likelihood profiles, not posterior samples or a global alias search.
"""
import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock_samples as gs


def _crossing(grid, delta, center, threshold, direction):
    inside = center
    outside = center + direction
    while 0 <= outside < len(grid) and delta[outside] <= threshold:
        inside = outside
        outside += direction
    if not 0 <= outside < len(grid):
        return None, None
    fraction = (threshold - delta[inside]) / (delta[outside] - delta[inside])
    value = grid[inside] + fraction * (grid[outside] - grid[inside])
    return float(value), tuple(sorted((float(grid[inside]), float(grid[outside]))))


def _interval(grid, delta, threshold, minimum_sampled, failed, aliases):
    if failed:
        return None, None, 'failed_grid_nodes'
    if aliases:
        return None, None, 'alias_ambiguity'
    if not minimum_sampled:
        return None, None, 'minimum_not_sampled'
    inside = delta <= threshold
    starts = np.flatnonzero(inside & np.r_[True, ~inside[:-1]])
    if len(starts) != 1:
        return None, None, 'disconnected_profile_regions'
    center = int(np.argmin(delta))
    lower, lower_bracket = _crossing(grid, delta, center, threshold, -1)
    upper, upper_bracket = _crossing(grid, delta, center, threshold, 1)
    if lower is None or upper is None:
        return None, None, 'threshold_not_bracketed'
    return (lower, upper), (lower_bracket, upper_bracket), 'bracketed_mode_conditional'


def _alias_evidence(fit):
    flags = set(fit.get('flags', []))
    if fit.get('alias_ambiguous', False) or flags.intersection({'period_alias', 'ambiguous_period', 'multiple_period_modes'}):
        return True
    period_index = gs.NAMES.index('P')
    if period_index not in set(fit['free_indices']):
        return False
    period = float(fit['p'][period_index])
    # This adopts the project's existing 5% distinction between recovered periods.
    # It flags already-known competing modes; the local profile cannot certify
    # that additional aliases are absent.
    return any(row.get('success', True) and np.isfinite(row.get('delta_objective', np.inf))
               and row.get('delta_objective', np.inf) <= 3.84
               and np.isfinite(row.get('period_days', np.nan))
               and abs(row['period_days'] / period - 1) > 0.05
               for row in fit.get('period_alternatives', []))


def profile_parameter(fit, d, c_funcs, name, grid, period_bounds=(10.0, 1e4), max_nfev=300):
    """Fix one active raw parameter and reoptimize every other free parameter.

    ``name`` uses gs.NAMES, for example 'P', 'log10_f', or 'ecc'. The strictly
    increasing grid has that parameter's native units. Derived a0 is reported
    at each optimum but is not an independently constrained profile coordinate.

    Each node starts from the original fit, then from a neighboring solution in
    each direction. Failed attempts remain in the result. A node is valid only
    when a start converges with finite residuals. The Gaussian penalty on the
    fixed coordinate stays in the residual, including outer_mu and LSF priors.

    Intervals use delta objective 1 and 3.84, the local one-parameter likelihood
    ratio approximation. They require a sampled minimum, successful nodes, one
    connected sublevel region, and both crossings bracketed. Known period aliases
    suppress intervals. Linear interpolation locates crossings inside the returned
    grid brackets. Grid refinement and an alias search remain separate checks.
    """
    if not fit.get('success', False):
        raise ValueError('profile_parameter requires a converged starting fit')
    if name not in gs.NAMES:
        raise ValueError('name must be a raw parameter in gaiamock_samples.NAMES')
    free = np.asarray(fit['free_indices'], dtype=int)
    fixed = gs.NAMES.index(name)
    if fixed not in free:
        raise ValueError('can only profile an active fitted parameter')
    if not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1:
        raise ValueError('max_nfev must be a positive integer')
    grid = np.asarray(grid, dtype=float)
    if grid.ndim != 1 or len(grid) < 3 or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0):
        raise ValueError('grid must contain at least three finite, strictly increasing values')
    if not (0 < period_bounds[0] < period_bounds[1] and np.isfinite(period_bounds[1])):
        raise ValueError('period_bounds must be finite, positive and increasing')
    original = np.asarray(fit['p'], dtype=float).copy()
    if original.shape != (len(gs.NAMES),) or not np.all(np.isfinite(original[free])):
        raise ValueError('fit parameter vector and active indices must be finite and current')
    other = free[free != fixed]
    low, high = np.full(len(original), -np.inf), np.full(len(original), np.inf)
    low[gs.NAMES.index('P')], high[gs.NAMES.index('P')] = period_bounds
    low[gs.NAMES.index('ecc')], high[gs.NAMES.index('ecc')] = 0.0, 0.99
    if 'outer_mu' in gs.NAMES and gs.NAMES.index('outer_mu') in free:
        low[gs.NAMES.index('outer_mu')], high[gs.NAMES.index('outer_mu')] = 0.0, 1.0
    prior = fit.get('prior', {})
    photo = bool(fit.get('window_photometry', False))
    n_data = np.asarray(d['counts']).size

    def residual(p):
        result = np.asarray(gs.sample_residual(p, d, c_funcs, prior=prior, window_photometry=photo), dtype=float)
        if result.ndim != 1 or len(result) < n_data or not np.all(np.isfinite(result)):
            raise FloatingPointError('sample residual must be finite and include all data rows')
        return result

    def summaries(r):
        return float(r[:n_data] @ r[:n_data]), float(r[n_data:] @ r[n_data:])

    reference_data, reference_prior = summaries(residual(original))
    reference = reference_data + reference_prior
    nodes = [dict(success=False, p=None, objective=np.inf, attempts=[]) for _ in grid]

    def attempt(index, start, label):
        value = grid[index]
        node = nodes[index]
        if not low[fixed] <= value <= high[fixed]:
            node['attempts'].append(dict(start=label, success=False, status='outside_parameter_bounds',
                                         message='fixed grid value lies outside the fitted physical bounds', nfev=0))
            return
        base = start.copy()
        base[fixed] = value

        def unpack(q):
            p = base.copy()
            p[other] = q
            return p

        try:
            if len(other):
                initial = np.clip(base[other], low[other] + 1e-10, high[other] - 1e-10)
                solution = least_squares(lambda q: residual(unpack(q)), initial,
                                         bounds=(low[other], high[other]), x_scale=gs.SCALE[other],
                                         diff_step=1e-6, max_nfev=max_nfev, method='trf')
                p, r = unpack(solution.x), np.asarray(solution.fun)
                success = bool(solution.success and np.all(np.isfinite(r)))
                status, message, evaluations = int(solution.status), str(solution.message), int(solution.nfev)
            else:
                p = base
                r = residual(p)
                success, status, message, evaluations = True, 1, 'fixed coordinate evaluated; no other free parameters', 1
            data_chi2, prior_chi2 = summaries(r)
            objective = data_chi2 + prior_chi2
            node['attempts'].append(dict(start=label, success=success, status=status, message=message, nfev=evaluations,
                                         chi2_data=data_chi2, chi2_prior=prior_chi2, objective=objective))
            if success and objective < node['objective']:
                node.update(success=True, p=p, objective=objective, chi2_data=data_chi2,
                            chi2_prior=prior_chi2, status='converged', message=message)
        except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as exc:
            node['attempts'].append(dict(start=label, success=False, status='exception', message=str(exc), nfev=None))

    # Independent original starts prevent either directional pass from owning the
    # entire profile. Neighbor starts then help follow curved likelihood valleys.
    for i in range(len(grid)):
        attempt(i, original, 'original_fit')
    for order, label in ((range(len(grid)), 'left_neighbor'), (range(len(grid) - 1, -1, -1), 'right_neighbor')):
        previous = None
        for i in order:
            if previous is not None:
                attempt(i, previous, label)
            if nodes[i]['success']:
                previous = nodes[i]['p'].copy()

    successful = np.array([node['success'] for node in nodes])
    objective = np.array([node['objective'] for node in nodes])
    if np.any(successful) and np.min(objective[successful]) < reference:
        reference = float(np.min(objective[successful]))
        minimum_sampled = True
        reference_source = 'profile_grid'
    else:
        minimum_sampled = bool(np.any(successful & np.isclose(grid, original[fixed], rtol=1e-7, atol=1e-10)))
        reference_source = 'original_fit'
    delta = np.where(successful, objective - reference, np.nan)
    parameters = np.full((len(grid), len(original)), np.nan)
    data_chi2, prior_chi2 = np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    status, messages = [], []
    a0, flux_ratio, periods = np.full(len(grid), np.nan), np.full(len(grid), np.nan), np.full(len(grid), np.nan)
    for i, node in enumerate(nodes):
        if node['success']:
            p = node['p']
            parameters[i], data_chi2[i], prior_chi2[i] = p, node['chi2_data'], node['chi2_prior']
            if fit.get('orbit', True):
                a0[i] = float(gs.gm.get_Campbell_elements(*p[8:12])[0])
            flux_ratio[i], periods[i] = 10 ** p[16], p[5]
            status.append(node['status'])
            messages.append(node['message'])
        else:
            status.append('no_converged_start')
            messages.append('; '.join(row['message'] for row in node['attempts']))
    aliases = _alias_evidence(fit)
    intervals, brackets, interval_status = {}, {}, {}
    for key, threshold in (('delta_1', 1.0), ('delta_3.84', 3.84)):
        ci, bracket, state = _interval(grid, delta, threshold, minimum_sampled, not np.all(successful), aliases)
        intervals[key], brackets[key], interval_status[key] = ci, bracket, state
    return dict(parameter=name, grid=grid.copy(), chi2_data=data_chi2, chi2_prior=prior_chi2,
                objective=np.where(successful, objective, np.nan), delta_objective=delta,
                parameters=parameters, a0_mas=a0, flux_ratio=flux_ratio, period_days=periods,
                success=successful, status=status, message=messages, attempts=[node['attempts'] for node in nodes],
                confidence_intervals=intervals, interval_brackets=brackets, interval_status=interval_status,
                thresholds={'delta_1': 1.0, 'delta_3.84': 3.84}, reference_objective=reference,
                reference_source=reference_source, minimum_sampled=minimum_sampled, known_alias_ambiguity=aliases,
                interpretation='mode_conditional_penalized_likelihood_profile_with_fixed_calibration',
                calibration_uncertainty_included=False, global_alias_search=False,
                interval_method='one_parameter_likelihood_ratio_approximation; linear interpolation within sampled brackets')

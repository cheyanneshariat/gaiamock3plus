"""Fixed-calibration period diagnostic for the clean signed-amplitude joint fit.

This refits nuisance parameters at prescribed periods. It provides candidate
modes and objective curves, not posterior probabilities, calibrated intervals,
or a global alias search. No injected period enters the grid or optimizer.
"""
from copy import deepcopy
import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import joint_rv as jr


def default_grid(fit):
    """Seventeen blind periods spanning 0.85--1.20 times the saved best period."""
    period = float(fit['p'][gs.NAMES.index('P')])
    if not np.isfinite(period) or period <= 0:
        raise ValueError('saved best period must be finite and positive')
    return np.linspace(.85 * period, 1.20 * period, 17)


def profile_period(fit, data, rv, c_funcs, grid, max_nfev=200):
    """Fix each supplied P and refit other window parameters, signed K and offsets.

    Existing target priors and specified jitter remain unchanged. Calibration is
    held fixed in data['lsf_model']. Each node uses the saved best solution and a
    successful previous-node continuation. All attempts, including failures, are
    retained. Returned p/RV dictionaries can seed a subsequent unconstrained fit.
    """
    if not fit.get('success') or not fit.get('rv_parameters'):
        raise ValueError('a converged joint window/RV fit is required')
    if fit['rv_parameters'].get('amplitude_mode') != 'free_signed':
        raise ValueError('this diagnostic supports free_signed amplitude only')
    if not isinstance(max_nfev, (int, np.integer)) or isinstance(max_nfev, (bool, np.bool_)) or max_nfev < 1:
        raise ValueError('max_nfev must be a positive integer')
    grid = np.asarray(grid, float)
    if grid.ndim != 1 or len(grid) < 3 or not np.all(np.isfinite(grid)) or np.any(grid <= 0) or np.any(np.diff(grid) <= 0):
        raise ValueError('grid must contain at least three finite positive increasing periods')
    original = np.asarray(fit['p'], float)
    active = np.asarray(fit['free_indices'], int)
    period_index = gs.NAMES.index('P')
    if period_index not in active:
        raise ValueError('the saved period must be an active joint parameter')
    if original.shape != (len(gs.NAMES),) or not np.all(np.isfinite(original[active])):
        raise ValueError('saved window parameters and active indices must be current and finite')
    free = active[active != period_index]
    prior = fit.get('prior', {})
    photometry = bool(fit.get('window_photometry', False))
    template = deepcopy(fit['rv_parameters'])
    observed = jr.validate_rvs(rv, template['time_reference'], template.get('jitter_kms', 0.))
    n_window_active = int(fit.get('n_window_optimized', len(active)))
    saved_rv_names = fit['joint_parameter_names'][n_window_active:]
    trend = 'rv_trend_kms_yr' in saved_rv_names
    rv_names = ['K_signed_kms'] + ['gamma:' + label for label in observed['labels']] + (['rv_trend_kms_yr'] if trend else [])
    if list(saved_rv_names) != rv_names:
        raise ValueError('saved RV nuisance names must match all instruments and optional trend')
    names = [gs.NAMES[i] for i in free] + rv_names
    lo, hi = np.full(len(original), -np.inf), np.full(len(original), np.inf)
    lo[gs.NAMES.index('ecc')], hi[gs.NAMES.index('ecc')] = 0., .99
    if 'outer_mu' in gs.NAMES and gs.NAMES.index('outer_mu') in free:
        lo[gs.NAMES.index('outer_mu')], hi[gs.NAMES.index('outer_mu')] = 0., 1.
    lower, upper = np.r_[lo[free], np.full(len(rv_names), -np.inf)], np.r_[hi[free], np.full(len(rv_names), np.inf)]
    scale = np.r_[gs.SCALE[free], np.ones(len(rv_names))]
    n_window, n_prior = np.asarray(data['counts']).size, len(prior)

    def residual_at(p, params):
        r = np.asarray(jr.joint_residual(p, params, data, rv, c_funcs, prior=prior, window_photometry=photometry), float)
        expected = n_window + n_prior + len(observed['t_day'])
        if r.shape != (expected,) or not np.all(np.isfinite(r)):
            raise FloatingPointError('joint residual has invalid rows or nonfinite values')
        return r

    def objective_parts(r):
        return dict(chi2_window_data=float(r[:n_window] @ r[:n_window]),
                    chi2_prior=float(r[n_window:n_window + n_prior] @ r[n_window:n_window + n_prior]),
                    chi2_rv=float(r[n_window + n_prior:] @ r[n_window + n_prior:]), objective=float(r @ r))

    baseline = dict(p=original.copy(), rv_parameters=deepcopy(template), success=True,
                    status='saved_joint_fit', **objective_parts(residual_at(original, template)))
    if 'objective' in fit and not np.isclose(baseline['objective'], fit['objective'], rtol=1e-8, atol=1e-6):
        raise ValueError('saved objective differs from supplied data/calibration/priors; reconstruct the original likelihood first')

    def attempt(period, start, label):
        base = np.asarray(start['p'], float).copy()
        base[period_index] = period
        params0 = start['rv_parameters']
        initial_rv = [params0['K_signed_kms']] + [params0['gamma_kms'][name] for name in observed['labels']]
        if trend:
            initial_rv.append(params0['trend_kms_yr'])
        initial = np.r_[base[free], initial_rv]
        # Avoid a tiny roundoff-valued warm start setting a vanishing TRF radius.
        initial = np.where(np.abs(initial / scale) < np.sqrt(np.finfo(float).eps), 0., initial)
        initial = np.clip(initial, lower + 1e-10, upper - 1e-10)
        evaluations = 0
        cache = dict(q=None, r=None)

        def unpack(q):
            p = base.copy()
            p[free] = q[:len(free)]
            values = q[len(free):]
            params = deepcopy(template)
            params['K_signed_kms'] = float(values[0])
            params['gamma_kms'] = {str(name): float(values[i + 1]) for i, name in enumerate(observed['labels'])}
            if trend:
                params['trend_kms_yr'] = float(values[-1])
            return p, params

        def residual(q):
            nonlocal evaluations
            if cache['q'] is not None and np.array_equal(q, cache['q']):
                return cache['r']
            evaluations += 1
            p, params = unpack(q)
            r = residual_at(p, params)
            cache.update(q=q.copy(), r=r)
            return r

        def jacobian(q):
            # Absolute parameter-scaled floors retain sensitivity at zero/tiny
            # nuisances. Explicit relative diff_step can erase those columns.
            center = residual(q)
            steps = 1e-5 * np.maximum(np.abs(q), scale)
            columns = []
            for i, step in enumerate(steps):
                direction = 1. if upper[i] - q[i] >= step else -1.
                room = upper[i] - q[i] if direction > 0 else q[i] - lower[i]
                h = direction * min(step, room)
                if not np.isfinite(h) or h == 0:
                    raise ValueError('no resolvable finite-difference direction within parameter bounds')
                trial = q.copy()
                trial[i] += h
                columns.append((residual(trial) - center) / h)
            return np.column_stack(columns)

        try:
            sol = least_squares(residual, initial, jac=jacobian, bounds=(lower, upper),
                                 x_scale=scale, max_nfev=max_nfev, method='trf')
            p, params = unpack(sol.x)
            _, diagnostic = gs._scaled_covariance(sol.jac)
            return dict(start=label, success=bool(sol.success and np.all(np.isfinite(sol.fun))),
                        status=int(sol.status), message=str(sol.message), nfev=int(sol.nfev),
                        residual_evaluations=evaluations, p=p, rv_parameters=params,
                        covariance_rank=diagnostic['rank'], n_optimized=len(names),
                        active_bounds={names[i]: int(v) for i, v in enumerate(sol.active_mask) if v},
                        **objective_parts(sol.fun))
        except Exception as error:
            return dict(start=label, success=False, status='exception', message=repr(error),
                        nfev=None, residual_evaluations=evaluations)

    nodes, previous = [], None
    for period in grid:
        attempts = [attempt(float(period), baseline, 'saved_best')]
        if previous is not None:
            attempts.append(attempt(float(period), previous, 'previous_node'))
        valid = [row for row in attempts if row['success']]
        best = min(valid, key=lambda row: row['objective']) if valid else None
        nodes.append(dict(period_days=float(period), success=best is not None, fit=best, attempts=attempts))
        previous = best
    success = np.array([node['success'] for node in nodes])
    objective = np.array([node['fit']['objective'] if node['success'] else np.nan for node in nodes])
    reference = min(baseline['objective'], float(np.nanmin(objective))) if np.any(success) else baseline['objective']
    delta = objective - reference
    minima = []
    for i, node in enumerate(nodes):
        if not node['success']:
            continue
        neighbor_values = [objective[j] for j in (i - 1, i + 1) if 0 <= j < len(grid) and success[j]]
        if not neighbor_values or all(objective[i] <= value for value in neighbor_values):
            minima.append(dict(index=i, period_days=float(grid[i]), objective=float(objective[i]),
                               boundary=i in (0, len(grid) - 1), p=node['fit']['p'],
                               rv_parameters=node['fit']['rv_parameters']))
    candidate = min([baseline] + [node['fit'] for node in nodes if node['success']], key=lambda row:row['objective'])
    tolerance = max(1e-7, abs(baseline['objective']) * 1e-8)
    return dict(grid=grid.copy(), baseline=baseline, nodes=nodes, success=success, objective=objective,
                delta_objective=delta, delta_vs_saved=objective - baseline['objective'],
                reference_objective=reference, minima=minima, best_candidate=candidate,
                best_candidate_improves_saved=bool(candidate['objective'] < baseline['objective'] - tolerance),
                optimizer_reported_total_nfev=sum(row['nfev'] or 0 for node in nodes for row in node['attempts']),
                residual_evaluations=sum(row['residual_evaluations'] for node in nodes for row in node['attempts']),
                status='completed' if np.all(success) else 'completed_with_failed_nodes',
                calibration_uncertainty_included=False, calibration_status='held_fixed',
                interpretation='local joint period profile for alias diagnosis; no confidence intervals, mass inference or global mode probability',
                target_prior_included_once=True, specified_jitter_fixed=True)

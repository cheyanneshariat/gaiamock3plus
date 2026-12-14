"""Finite, multimode period reporting for calibrated window fits.

The objective profiles the independent Gaussian LSF measurement jointly with
the target. Its sublevel sets are likelihood-ratio *approximations*, not
calibrated confidence intervals or posterior probabilities. A finite grid and
finite candidate list cannot establish that every orbital alias was found.
Numerical fit parameters and their native local errors are never modified.
"""
import copy
import time
import numpy as np

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import calibrated_profile as cp


PERIOD = gs.NAMES.index('P')


def supported_ranges(grid, delta, threshold):
    """Keep every sampled support component, including open ends and failures.

    Crossings use linear interpolation in period, and retain their actual grid
    brackets. A missing node breaks a component and leaves an unresolved end.
    The numerical search limit is reported as an open end, never a physical
    upper/lower limit. No support is inferred across a failed node.
    """
    grid, delta = np.asarray(grid, float), np.asarray(delta, float)
    if (grid.ndim != 1 or delta.shape != grid.shape or len(grid) < 2
            or not np.all(np.isfinite(grid)) or np.any(np.diff(grid) <= 0)
            or not np.isfinite(threshold) or threshold <= 0):
        raise ValueError('ordered finite grid, matching delta and positive threshold required')
    inside = np.isfinite(delta) & (delta <= threshold)
    ranges = []
    starts = np.flatnonzero(inside & np.r_[True, ~inside[:-1]])
    ends = np.flatnonzero(inside & np.r_[~inside[1:], True])
    for first, last in zip(starts, ends):
        row = dict(sampled_indices=[int(first), int(last)], threshold=float(threshold))
        for label, index, direction in [('lower', first, -1), ('upper', last, 1)]:
            neighbor = index + direction
            bracket = None
            value = float(grid[index])
            if neighbor < 0 or neighbor >= len(grid):
                reason, opened = 'searched_domain_boundary', True
            elif not np.isfinite(delta[neighbor]):
                reason, opened = 'failed_node', True
            else:
                fraction = (threshold - delta[index]) / (delta[neighbor] - delta[index])
                value = float(grid[index] + fraction * (grid[neighbor] - grid[index]))
                bracket = sorted([float(grid[index]), float(grid[neighbor])])
                reason, opened = 'sampled_crossing', False
            row.update({label + '_days': value, label + '_open': opened,
                        label + '_reason': reason, label + '_bracket_days': bracket})
        ranges.append(row)
    return ranges


def _attempt(fit, data, c_funcs, calibration, start, bounds, limit, fixed=None):
    started = time.monotonic()
    try:
        result = cp.calibrated_fit(fit, data, c_funcs, calibration, start=start,
                                  fixed=fixed, period_bounds=bounds, max_nfev=limit)
        if result.get('success') and not np.isfinite(result.get('objective', np.nan)):
            result = dict(result, success=False, message='nonfinite objective')
        return dict(result, elapsed_seconds=time.monotonic()-started)
    except (ValueError, RuntimeError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(success=False, status='exception', message=str(error), nfev=0,
                    elapsed_seconds=time.monotonic()-started)


def _record(label, result):
    keys = ('success', 'status', 'message', 'objective', 'nfev', 'residual_evaluations', 'elapsed_seconds')
    return dict(start=label, **{key: result[key] for key in keys if key in result})


def _starting_states(fit, search_info, ncal):
    states = [('original_fit', dict(p=np.array(fit['p'], copy=True), calibration_z=np.zeros(ncal)))]
    outcomes = []
    supplied = (search_info or {}).get('candidates')
    if supplied is not None:
        for i, (period, candidate) in enumerate(supplied):
            label = 'search_candidate_' + str(i)
            row = dict(start=label, start_period_days=None if period is None else float(period),
                       success=bool(candidate.get('success')), source='full_native_candidate',
                       message=candidate.get('message', ''))
            outcomes.append(row)
            p = np.asarray(candidate.get('p', []), float)
            if (candidate.get('success') and p.shape == np.shape(fit['p'])
                    and np.all(np.isfinite(p[np.asarray(fit['free_indices'], int)]))):
                states.append((label, dict(p=p.copy(), calibration_z=np.zeros(ncal))))
            elif candidate.get('success'):
                row.update(success=False, message='candidate has invalid parameter vector')
    else:
        for i, candidate in enumerate(fit.get('period_alternatives', [])):
            period = candidate.get('period_days', np.nan)
            period = np.nan if period is None else period
            label = 'reported_candidate_' + str(i)
            good = bool(candidate.get('success', True) and np.isfinite(period) and period > 0)
            outcomes.append(dict(start=label, start_period_days=float(period), success=good,
                                 source='period_only_reconstructed_start', message=candidate.get('message', '')))
            if good:
                p = np.array(fit['p'], copy=True)
                p[PERIOD] = period
                states.append((label, dict(p=p, calibration_z=np.zeros(ncal))))
    # Identical original/candidate states need one numerical fit, but remain in
    # native outcomes. Distinct nuisance states at the same period are retained.
    unique = []
    for label, state in states:
        if not any(np.array_equal(state['p'], old['p']) for _, old in unique):
            unique.append((label, state))
    return unique, outcomes


def _local_grid(result, bounds, points):
    p = float(result['p'][PERIOD])
    indices = list(result['free_indices'])
    sigma = result['errors'][indices.index(PERIOD)] if PERIOD in indices else np.nan
    # Local covariance chooses resolution only. It never defines support.
    width = min(.5, max(.002, 4 * sigma / p)) if np.isfinite(sigma) and sigma > 0 else .1
    return np.unique(np.r_[p, np.clip(p * np.exp(np.linspace(-width, width, points)), *bounds)])


def infer_period(fit, data, c_funcs, calibration, *, search_info=None,
                 period_bounds=(10., 1e5), broad_grid=None, n_grid=17,
                 local_points=5, max_nfev=100, thresholds=(1., 3.84),
                 score_threshold=10., max_repairs=1, crossing_refinements=2):
    """Refit observed candidates and a wide, calibration-aware period profile.

    ``search_info`` is the diagnostics returned by ``gs.search_samples``. Pass
    it to retain full competing-mode starts and to refit the no-orbit model
    under the same calibration likelihood. Saved ``period_alternatives`` can
    supply P-only starts if full states are unavailable; this is recorded.

    The broad grid, candidate states and local covariance determine search
    locations. Injected truth is neither required nor accepted. Both domain
    boundaries are always sampled. Increase the finite upper search bound to
    assess a long-period tail. It is not a physical maximum orbital period.

    Every numerical attempt remains visible. Failed native candidates,
    nonconverged refits or failed grid nodes suppress a reliable single period.
    Even a successful result remains conditional on the finite mode search,
    the scene model, the supplied noise and the Gaussian LSF approximation.
    """
    bounds = np.asarray(period_bounds, float)
    if (bounds.shape != (2,) or not np.all(np.isfinite(bounds)) or not 0 < bounds[0] < bounds[1]
            or not isinstance(n_grid, (int, np.integer)) or isinstance(n_grid, (bool, np.bool_)) or n_grid < 3
            or not isinstance(local_points, (int, np.integer)) or local_points < 3
            or not isinstance(max_repairs, (int, np.integer)) or max_repairs < 0
            or not isinstance(crossing_refinements, (int, np.integer)) or crossing_refinements < 0
            or not isinstance(max_nfev, (int, np.integer)) or isinstance(max_nfev, (bool, np.bool_)) or max_nfev < 1
            or not np.isfinite(score_threshold)):
        raise ValueError('finite increasing positive domain and valid search settings required')
    levels = np.asarray(thresholds, float)
    if levels.ndim != 1 or not len(levels) or not np.all(np.isfinite(levels)) or np.any(levels <= 0):
        raise ValueError('thresholds must be positive finite objective differences')
    # The reporting guard always examines at least the conventional 3.84
    # diagnostic level, even if a caller requests a narrower display level.
    levels = np.unique(np.r_[levels, 1., 3.84])
    if not fit.get('success') or PERIOD not in fit.get('free_indices', []):
        raise ValueError('a successful fit with an active period is required')
    if data.get('lsf_transfer_id') is not None or not data.get('calibration_uncertainty_complete', True):
        raise ValueError('complete independent calibration covariance is required; this target declares omitted calibration uncertainty')
    # Validate the Gaussian before interpreting any attempted optimization.
    ncal = len(cp.calibration_factor(calibration))
    if broad_grid is None:
        broad = np.geomspace(*bounds, n_grid)
    else:
        broad = np.asarray(broad_grid, float)
        if (broad.ndim != 1 or len(broad) < 3 or not np.all(np.isfinite(broad))
                or np.any(np.diff(broad) <= 0) or broad[0] < bounds[0] or broad[-1] > bounds[1]):
            raise ValueError('broad_grid must be ordered, finite and inside period_bounds')
    broad = np.unique(np.r_[bounds, broad])
    states, native = _starting_states(fit, search_info, ncal)
    mode_attempts, free_fits = [], []
    for label, start in states:
        result = _attempt(fit, data, c_funcs, calibration, start, bounds, max_nfev)
        mode_attempts.append(dict(_record(label, result), fit=result))
        if result['success']:
            free_fits.append(result)
    original_period = float(fit['p'][PERIOD])
    result = dict(original_period_days=original_period, native_candidate_outcomes=native,
        mode_attempts=mode_attempts, nodes=[], best_refit=None, null_refit=None,
        searched_domain_days=bounds.copy(), broad_grid_days=broad.copy(),
        settings=dict(n_grid=n_grid, local_points=local_points, max_nfev=max_nfev,
                      thresholds=levels.copy(), score_threshold=float(score_threshold), max_repairs=max_repairs),
        calibration_id=calibration['metadata']['data_sha256'],
        native_alias_requires_review=bool(fit.get('alias_ambiguous') or
            set(fit.get('flags', [])).intersection({'period_alias', 'ambiguous_period', 'multiple_period_modes'})),
        approximation='joint profile of all independent Gaussian LSF covariance modes',
        support_interpretation='finite-search penalized objective sublevel sets; likelihood-ratio approximation; no calibrated confidence or posterior probability',
        global_mode_completeness=False, physical_period_maximum_assumed=False,
        native_fit_modified=False)
    if not free_fits:
        result.update(status='all_mode_refits_failed', grid_days=np.array([]),
                      delta_objective=np.array([]), support={})
        result['reporting'] = summarize_period(result)
        return result
    nodes = {}

    def evaluate(values):
        previous = None
        for value in sorted(values):
            if float(value) in nodes:
                previous = nodes[float(value)]['fit']
                continue
            nearest = min(free_fits, key=lambda f: (abs(np.log(f['p'][PERIOD] / value)), f['objective']))
            starts = [('nearest_refitted_mode', nearest)]
            if previous is not None and not np.array_equal(previous['p'], nearest['p']):
                starts.append(('previous_profile_node', previous))
            attempts, good = [], []
            for label, start in starts:
                candidate = _attempt(fit, data, c_funcs, calibration, start, bounds,
                                     max_nfev, fixed={'P': float(value)})
                attempts.append(_record(label, candidate))
                if candidate['success']:
                    good.append(candidate)
            best = min(good, key=lambda f: f['objective']) if good else None
            nodes[float(value)] = dict(period_days=float(value), success=best is not None,
                                       fit=best, attempts=attempts)
            previous = best

    best_objective = min(f['objective'] for f in free_fits)
    local_ceiling = max(8., 2*float(max(levels)))
    local_modes = [f for f in free_fits if f['objective'] <= best_objective+local_ceiling]
    result['local_support_selection'] = dict(delta_objective_ceiling=local_ceiling,
        rule='all candidates refitted and their centers sampled; extra local nodes for near-best refitted modes',
        decisions=[dict(period_days=float(f['p'][PERIOD]), delta_objective=float(f['objective']-best_objective),
                        extra_local_nodes=bool(f['objective'] <= best_objective+local_ceiling)) for f in free_fits])
    grid = np.unique(np.r_[broad, original_period, [f['p'][PERIOD] for f in free_fits],
        *[_local_grid(f, bounds, local_points) for f in local_modes]])
    if grid[0] < bounds[0] or grid[-1] > bounds[1]:
        raise ValueError('original fitted period is outside requested search domain')
    evaluate(grid)
    repairs = []
    consistent = False
    for repair in range(max_repairs + 1):
        best = min(free_fits, key=lambda f: f['objective'])
        good_nodes = [n['fit'] for n in nodes.values() if n['success']]
        lowest = min(good_nodes, key=lambda f: f['objective']) if good_nodes else best
        tolerance = max(1e-7, 1e-8 * abs(best['objective']))
        consistent = lowest['objective'] >= best['objective'] - tolerance
        if consistent or repair == max_repairs:
            break
        candidate = _attempt(fit, data, c_funcs, calibration, lowest, bounds, max_nfev)
        repairs.append(dict(_record('profile_minimum_free_refit', candidate), fit=candidate))
        if not candidate['success']:
            break
        free_fits.append(candidate)
        evaluate(_local_grid(candidate, bounds, local_points))
    result['repair_attempts'] = repairs
    result['best_refit'] = min(free_fits, key=lambda f: f['objective'])
    result['best_refit_period_days'] = float(result['best_refit']['p'][PERIOD])
    # Refine actual crossing brackets rather than attaching spurious precision
    # to interpolation across a wide logarithmic search grid. This is bounded
    # numerical refinement, not a new statistical calibration.
    result['settings']['crossing_refinements'] = int(crossing_refinements)
    for _ in range(crossing_refinements):
        ordered = [nodes[x] for x in sorted(nodes)]
        grid = np.array([n['period_days'] for n in ordered])
        objective = np.array([n['fit']['objective'] if n['success'] else np.nan for n in ordered])
        reference = min(result['best_refit']['objective'], np.nanmin(objective)) if np.any(np.isfinite(objective)) else result['best_refit']['objective']
        midpoints = []
        for level in levels:
            for row in supported_ranges(grid, objective-reference, level):
                for side in ('lower', 'upper'):
                    bracket = row[side+'_bracket_days']
                    if bracket is not None:
                        midpoints.append(float(np.mean(bracket)))
        evaluate(np.unique(midpoints))
    result['nodes'] = [nodes[x] for x in sorted(nodes)]
    _polish_final_profile(result, fit, data, c_funcs, calibration, max_polishes=2, max_nfev=max_nfev)
    score = fit.get('orbit_score_delta_bic', (search_info or {}).get('delta_bic', np.nan))
    score_source = 'native_fixed_calibration_diagnostic'
    null = (search_info or {}).get('no_orbit')
    if null is not None:
        null_result = _attempt(null, data, c_funcs, calibration, None, bounds, max_nfev)
        result['null_refit'] = null_result
        score_source = 'joint_calibration_penalized_BIC_diagnostic'
        if null_result['success']:
            n = np.asarray(data['counts']).size
            score = null_result['objective'] - result['best_refit']['objective'] - (len(fit['free_indices'])-len(null['free_indices']))*np.log(n)
        else:
            score = np.nan
    result['score'] = dict(delta_bic=float(score), source=score_source,
                           threshold=float(score_threshold), calibrated_detection_probability=False)
    result['reporting'] = summarize_period(result)
    result['status'] = result['reporting']['status']
    return result


def _refresh_profile(result):
    result['nodes'].sort(key=lambda n:n['period_days'])
    grid = np.array([n['period_days'] for n in result['nodes']], float)
    objective = np.array([n['fit']['objective'] if n['success'] else np.nan for n in result['nodes']])
    best = result['best_refit']
    reference = min(best['objective'], np.nanmin(objective)) if np.any(np.isfinite(objective)) else best['objective']
    tolerance = max(1e-7, 1e-8*abs(best['objective']))
    result['best_refit_period_days'] = float(best['p'][PERIOD])
    result['best_refit_consistent_with_profile'] = bool(reference >= best['objective']-tolerance)
    at_best = np.flatnonzero(grid == result['best_refit_period_days'])
    result['best_refit_sampled_on_profile'] = bool(len(at_best) and np.isfinite(objective[at_best[0]])
        and abs(objective[at_best[0]]-best['objective']) <= tolerance)
    result.update(grid_days=grid, objective=objective, reference_objective=float(reference),
                  delta_objective=objective-reference)
    result['support'] = {str(float(level)):supported_ranges(grid, objective-reference, level)
                         for level in result['settings']['thresholds']}
    return tolerance


def _free_profile_candidate(result, candidate):
    """A converged free optimum also optimizes a subset with its P held fixed."""
    if not candidate.get('success') or not np.isfinite(candidate.get('objective', np.nan)):
        return
    period = float(candidate['p'][PERIOD])
    existing = next((node for node in result['nodes'] if node['period_days']==period), None)
    if existing is None:
        result['nodes'].append(dict(period_days=period, success=True, fit=candidate, attempts=[],
            profile_candidate_source='converged_free_coordinate_fit', free_solution_candidates=[candidate]))
    else:
        existing.setdefault('free_solution_candidates', []).append(candidate)
        if not existing['success'] or candidate['objective'] < existing['fit']['objective']:
            existing.update(success=True, fit=candidate, profile_candidate_source='converged_free_coordinate_fit')


def _polish_final_profile(result, fit, data, c_funcs, calibration, max_polishes, max_nfev):
    """Finish after crossing refinement, without generating more local grids."""
    original_nodes = len(result['nodes'])
    attempts = list(result.get('post_refinement_polish_attempts', []))
    _free_profile_candidate(result, result['best_refit'])
    for _ in range(max_polishes):
        tolerance = _refresh_profile(result)
        if result['best_refit_consistent_with_profile'] and result['best_refit_sampled_on_profile']:
            break
        good = [node['fit'] for node in result['nodes'] if node['success']]
        if not good:
            break
        lowest = min(good, key=lambda row:row['objective'])
        candidate = _attempt(fit, data, c_funcs, calibration, lowest,
                             result['searched_domain_days'], max_nfev)
        attempts.append(dict(_record('lowest_final_profile_node', candidate), fit=candidate,
                             phase='after_crossing_refinement', target_period_free=True))
        if not candidate['success']:
            break
        _free_profile_candidate(result, candidate)
        if candidate['objective'] < result['best_refit']['objective']:
            result['best_refit'] = candidate
        if candidate['objective'] > lowest['objective']+tolerance:
            # Retain an unresolved numerical discrepancy. No tolerance is
            # relaxed and no unsuccessful result is manufactured as a minimum.
            break
    _refresh_profile(result)
    result['post_refinement_polish_attempts'] = attempts
    if result.get('final_polish_provenance'):
        result.setdefault('previous_final_polish_provenance', []).append(result['final_polish_provenance'])
    result['final_polish_provenance'] = dict(existing_nodes_retained=original_nodes,
        maximum_free_polishes=int(max_polishes), new_local_grids=False,
        consistency_tolerance='max(1e-7, 1e-8*abs(best_objective)), unchanged',
        free_solutions_are_evaluated_profile_candidates=True)


def finalize_period(result, fit, data, c_funcs, calibration, *, max_polishes=2, max_nfev=None):
    """Finalize saved evaluated nodes with bounded free-coordinate polishing.

    This makes an additive copy. It preserves the previous report and every
    evaluated node/attempt. It generates no new fixed-period grids. A converged
    free fit is a valid evaluated profile candidate at its own fitted period.
    The same strict objective-agreement criterion still gates scalar reporting.
    """
    if (not isinstance(max_polishes, (int, np.integer)) or isinstance(max_polishes, (bool, np.bool_))
            or max_polishes < 0):
        raise ValueError('max_polishes must be a nonnegative integer')
    updated = copy.deepcopy(result)
    if result.get('best_refit') is None:
        updated['cached_finalization_status'] = 'no_profile_to_finalize'
        return updated
    if (data.get('lsf_transfer_id') is not None or not data.get('calibration_uncertainty_complete', True)
            or result.get('calibration_id') != calibration['metadata']['data_sha256']
            or data.get('lsf_model', {}).get('calibration_id') != calibration['metadata']['data_sha256']):
        raise ValueError('saved profile and complete independent target calibration must agree')
    limit = result['settings']['max_nfev'] if max_nfev is None else max_nfev
    if not isinstance(limit, (int, np.integer)) or isinstance(limit, (bool, np.bool_)) or limit < 1:
        raise ValueError('max_nfev must be a positive integer')
    previous_objective = result['best_refit']['objective']
    updated['previous_reporting'] = copy.deepcopy(result.get('reporting'))
    updated['previous_status'] = result.get('status')
    updated['previous_best_refit'] = copy.deepcopy(result['best_refit'])
    _polish_final_profile(updated, fit, data, c_funcs, calibration, max_polishes, limit)
    if (updated.get('score', {}).get('source') == 'joint_calibration_penalized_BIC_diagnostic'
            and updated['score'].get('delta_bic') is not None and np.isfinite(updated['score']['delta_bic'])):
        updated['score']['delta_bic'] += previous_objective-updated['best_refit']['objective']
    updated['reporting'] = summarize_period(updated)
    updated['status'] = updated['reporting']['status']
    updated['cached_finalization_status'] = 'retained_nodes_and_bounded_free_polish'
    return updated


def summarize_period(result):
    """Select a cautious public report while preserving every native diagnostic."""
    if result.get('best_refit') is None:
        return dict(status='all_mode_refits_failed', reasons=['all_mode_refits_failed'],
            reliable=False, period_days=None, sigma_days=None, supported_ranges={})
    support = result['support']
    # A larger display level can merge distinct lower-level modes. Preserve
    # the canonical gate and every requested equally or more conservative set.
    assessment_levels = sorted({3.84, *(float(level) for level in result['settings']['thresholds'] if level >= 3.84)})
    assessed = [support.get(str(level), []) for level in assessment_levels]
    score = result.get('score', {}).get('delta_bic', np.nan)
    reasons = []
    if not np.isfinite(score) or score <= result['settings']['score_threshold']:
        reasons.append('orbit_not_preferred_by_diagnostic_score')
    if (any(not n['success'] for n in result['nodes'])
            or any(not a['success'] for a in result['mode_attempts'])
            or any(not a['success'] for a in result.get('repair_attempts', []))
            or any(not a['success'] for a in result.get('post_refinement_polish_attempts', []))
            or any(not a['success'] for a in result['native_candidate_outcomes'])):
        reasons.append('incomplete_numerical_search')
    if not result['best_refit_consistent_with_profile']:
        reasons.append('profile_minimum_requires_free_refit')
    if not result.get('best_refit_sampled_on_profile', True):
        reasons.append('best_refit_not_reproduced_on_profile')
    if result.get('native_alias_requires_review') and not result['native_candidate_outcomes']:
        reasons.append('unassessed_native_alias_evidence')
    if any(len(ranges) > 1 for ranges in assessed):
        reasons.append('disconnected_period_support')
    if any(not ranges for ranges in assessed):
        reasons.append('no_sampled_support')
    if any(r['lower_open'] or r['upper_open'] for ranges in assessed for r in ranges):
        reasons.append('open_period_support')
    reliable = not reasons
    period = result['best_refit_period_days']
    local = support.get('1.0', [])
    error, error_brackets = None, None
    if reliable and len(local) == 1 and not local[0]['lower_open'] and not local[0]['upper_open']:
        error_brackets = dict(lower_days=local[0]['lower_bracket_days'], upper_days=local[0]['upper_bracket_days'])
        width = local[0]['upper_days'] - local[0]['lower_days']
        # A small bracket relative to the supported width is required before
        # returning interpolated asymmetric errors. Full brackets always remain.
        if all(np.ptp(bracket) <= .1*width for bracket in error_brackets.values()):
            error = [period-local[0]['lower_days'], local[0]['upper_days']-period]
    return dict(status=reasons[0] if reasons else 'single_bounded_mode_in_finite_search',
        reasons=reasons, reliable=reliable, period_days=period if reliable else None,
        reliability_scope='conditional on the finite searched modes and assumed likelihood',
        best_refit_period_days=period, original_period_days=result['original_period_days'],
        sigma_days=None, delta_1_asymmetric_errors_days=error,
        delta_1_crossing_brackets_days=error_brackets,
        supported_ranges=support, interpretation=result['support_interpretation'])


def reliable_period(result):
    """Return the reportable period in days, or None for an unsafe scalar report."""
    report = result.get('reporting')
    return (report if report is not None else summarize_period(result)).get('period_days')

"""Conditional joint window/clean-component RV prototype.

Times must already share one declared barycentric time scale and reference epoch.
This module does no wavelength or time-system conversion and accepts no blended
RVS velocity. Default signed K is independent of photocenter size and implies no
mass inference. Instrument offsets, an optional linear RV trend, and specified
fixed jitter accompany GaiaMock's native RV curve.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs

AU_KM = 149597870.7
DAY_S = 86400.0


def sb2_barycenter(rv_primary_kms, rv_secondary_kms, epoch_covariance_kms2, *,
                   mass_ratio, mass_ratio_error=0.):
    """Reduce clean, labeled SB2 pairs to velocities of their inner barycenter.

    Subtract any known component-dependent zero points first. The covariance
    order is primary, secondary for each epoch. Supply an independent
    secondary-to-primary mass ratio and its small Gaussian uncertainty.
    A mass ratio inferred from these same velocities needs a joint SB2
    likelihood. The returned shared error is a signed derivative times the
    mass-ratio error. Its outer product is the linearized epoch covariance.
    """
    primary, secondary, covariance = (
        np.asarray(value, float) for value in
        (rv_primary_kms, rv_secondary_kms, epoch_covariance_kms2)
    )
    if (primary.ndim != 1 or not primary.size or secondary.shape != primary.shape
            or not np.all(np.isfinite([primary, secondary]))):
        raise ValueError('supply matching finite vectors of paired SB2 velocities')
    if (covariance.shape != (len(primary), 2, 2)
            or not np.all(np.isfinite(covariance))
            or not np.allclose(covariance, covariance.swapaxes(1, 2), rtol=1e-12, atol=0.)):
        raise ValueError('SB2 covariance must contain symmetric 2 by 2 blocks')
    eigenvalues = np.linalg.eigvalsh(covariance)
    if np.any(eigenvalues[:, 0] < -1e-12 * np.abs(eigenvalues[:, 1])):
        raise ValueError('SB2 covariance must be positive semidefinite')
    q, q_error = float(mass_ratio), float(mass_ratio_error)
    if not np.all(np.isfinite([q, q_error])) or q <= 0 or q_error < 0:
        raise ValueError('mass ratio must be positive with finite nonnegative uncertainty')
    weights = np.array([1., q]) / (1. + q)
    variance = weights @ covariance @ weights
    shared = q_error * ((secondary - primary) / (1. + q)) / (1. + q)
    if np.any(~np.isfinite(variance)) or np.any(variance <= 0) or np.any(~np.isfinite(shared)):
        raise ValueError('propagated SB2 errors must be finite with positive measurement variance')
    return dict(rv_kms=primary * weights[0] + secondary * weights[1],
                sigma_kms=np.sqrt(variance), shared_error_kms=shared)


def validate_rvs(rv, time_reference, jitter_kms=0.0):
    """Validate clean identified velocities; t_day is relative to reference_epoch_jd.

    Required provenance: component, source, contamination_status='clean',
    calibration_status ('verified' or simulation-only 'declared_simulation'),
    time_scale (TCB/TDB), reference_epoch_jd, velocity_frame='barycentric'.
    Time transformations and checks of released Gaia calibration remain upstream.
    Optional shared_error_kms defines a fixed rank-one covariance across epochs.
    """
    required = ('t_day', 'rv_kms', 'sigma_kms', 'component', 'source', 'contamination_status',
                'calibration_status', 'time_scale', 'reference_epoch_jd', 'velocity_frame')
    missing = [key for key in required if key not in rv]
    if missing:
        raise ValueError('RV data require ' + ', '.join(missing))
    if not str(rv['component']).strip() or rv['contamination_status'] != 'clean':
        raise ValueError('a declared clean, identified RV component is required')
    if rv['source'] not in ('simulation', 'ground_based', 'gaia_rvs'):
        raise ValueError('source must explicitly identify simulation, ground_based, or gaia_rvs')
    allowed = ('verified', 'declared_simulation') if rv['source'] == 'simulation' else ('verified',)
    if rv['calibration_status'] not in allowed or rv['velocity_frame'] != 'barycentric':
        raise ValueError('unknown calibration or velocity frame is outside clean-component mode')
    if rv['source'] == 'gaia_rvs' and rv.get('geometry_correction_status') != 'verified':
        raise ValueError('unknown RVS positional wavelength registration is outside clean-component mode')
    if not isinstance(time_reference, dict) or not {'time_scale', 'reference_epoch_jd'} <= time_reference.keys():
        raise ValueError('declare the window time_scale and reference_epoch_jd in time_reference')
    scale = str(rv['time_scale']).upper()
    epoch = float(rv['reference_epoch_jd'])
    window_epoch = float(time_reference['reference_epoch_jd'])
    if not np.isfinite(window_epoch):
        raise ValueError('the window reference epoch must be finite')
    if (scale not in ('TCB', 'TDB') or scale != str(time_reference['time_scale']).upper()
            or not np.isfinite(epoch) or abs(epoch - window_epoch) > 1e-9):
        raise ValueError('RV and window times must share the declared scale and exact reference epoch')
    t, y, sigma = (np.asarray(rv[key], float) for key in ('t_day', 'rv_kms', 'sigma_kms'))
    if t.ndim != 1 or len(t) < 1 or y.shape != t.shape or sigma.shape != t.shape:
        raise ValueError('RV times, measurements and errors must be matching nonempty vectors')
    if not all(np.all(np.isfinite(a)) for a in (t, y, sigma)) or np.any(sigma <= 0):
        raise ValueError('RV arrays must be finite and measured errors strictly positive')
    instrument = np.asarray(rv.get('instrument', np.full(len(t), 'instrument_0'))).astype(str)
    if instrument.shape != t.shape or np.any(np.char.str_len(instrument) == 0):
        raise ValueError('instrument labels must identify each RV measurement')
    labels, inverse = np.unique(instrument, return_inverse=True)
    if isinstance(jitter_kms, dict):
        if any(label not in jitter_kms for label in labels):
            raise ValueError('specified jitter needs every instrument label')
        jitter = np.array([jitter_kms[label] for label in instrument], float)
    else:
        jitter = np.broadcast_to(np.asarray(jitter_kms, float), t.shape).copy()
    if np.any(~np.isfinite(jitter)) or np.any(jitter < 0):
        raise ValueError('specified fixed jitter must be finite and nonnegative')
    effective = np.hypot(sigma, jitter)
    shared = np.asarray(rv.get('shared_error_kms', np.zeros_like(sigma)), float)
    if shared.shape != t.shape or not np.all(np.isfinite(shared)):
        raise ValueError('shared_error_kms must be a finite vector matching the RV rows')
    direction = shared / effective
    length = np.linalg.norm(direction)
    if not np.isfinite(length):
        raise ValueError('shared RV covariance exceeds the supported numeric range')
    if length:
        direction /= length
    weight = 1. - 1. / np.hypot(1., length)
    return dict(t_day=t, rv_kms=y, sigma_kms=sigma, sigma_effective_kms=effective,
                shared_direction=direction, shared_weight=weight,
                specified_jitter_kms=jitter, instrument=instrument, labels=labels, inverse=inverse,
                component=str(rv['component']), source=rv['source'], time_reference=dict(time_reference))


def whiten_rvs(values, data):
    """Apply the same fixed Gaussian weighting to RV vectors and design columns."""
    sigma = data['sigma_effective_kms']
    shared = data['shared_direction']
    weight = data['shared_weight']
    if values.ndim == 1:
        scaled = values / sigma
        return scaled if not weight else scaled - weight * shared * (shared @ scaled)
    scaled = values / sigma[:, None]
    return scaled if not weight else scaled - weight * np.outer(shared, shared @ scaled)


def _campbell(p, anchor=None):
    a0, node, w, inc = gm.get_Campbell_elements(*np.asarray(p)[8:12])
    if not np.all(np.isfinite([a0, node, w, inc])) or a0 <= 1e-12:
        raise ValueError('RV sharing requires a nonzero, finite photocenter orientation; exact photocenter cancellation is outside this prototype')
    if anchor is not None:
        # Astrometry determines w modulo pi. Lift it onto one continuous local
        # branch. Signed K represents the unresolved line-of-sight/light sign.
        w += np.pi * np.round((anchor - w) / np.pi)
    return float(a0), float(node), float(w), float(inc)


def physical_primary_amplitude(p):
    """Dark-secondary/primary-photocenter coupling only; km/s from mas and days."""
    a0, _, _, inc = _campbell(p)
    if p[2] <= 0 or p[5] <= 0 or not 0 <= p[7] < 1:
        raise ValueError('physical amplitude requires positive parallax/period and bound eccentricity')
    return float(2 * np.pi * (a0 / p[2]) * AU_KM * np.sin(inc) / (p[5] * DAY_S * np.sqrt(1 - p[7] ** 2)))


def _rv_curve(orbit, data, gamma, K, trend, cf):
    P, phi, ecc, w = orbit
    pred = gm.predict_radial_velocities(data['t_day'], P, phi * P / (2 * np.pi), ecc, w, K, 0., cf)
    return pred + np.asarray(gamma)[data['inverse']] + trend * data['t_day'] / 365.25


def predict_rv(p, rv, rv_parameters, c_funcs):
    """Predict a joint fit; saved branch/provenance live in rv_parameters."""
    data = validate_rvs(rv, rv_parameters['time_reference'])
    _, _, w, _ = _campbell(p, rv_parameters['w_anchor'])
    K = (rv_parameters['K_signed_kms'] if rv_parameters['amplitude_mode'] == 'free_signed'
         else rv_parameters['node_sign'] * physical_primary_amplitude(p))
    gamma = [rv_parameters['gamma_kms'][label] for label in data['labels']]
    return _rv_curve((p[5], p[6], p[7], w), data, gamma, K, rv_parameters.get('trend_kms_yr', 0.), c_funcs)


def joint_residual(p, rv_parameters, d, rv, c_funcs, prior=None, window_photometry=False):
    """One copy of window residual/prior rows followed by weighted RV rows."""
    window = gs.sample_residual(p, d, c_funcs, prior=prior, window_photometry=window_photometry)
    if rv is None:
        return window
    data = validate_rvs(rv, rv_parameters['time_reference'], rv_parameters.get('jitter_kms', 0.))
    return np.r_[window, whiten_rvs(data['rv_kms'] - predict_rv(p, rv, rv_parameters, c_funcs), data)]


def fit_window_only(d, start, c_funcs, **kwargs):
    """The original sample fitter supplies the independent window-only baseline."""
    return gs.fit_samples(d, start, c_funcs, **kwargs)


def _initial_linear(data, orbit, cf, outer_trend, fixed_K=None):
    shape = gm.predict_radial_velocities(data['t_day'], orbit[0], orbit[1] * orbit[0] / (2 * np.pi), orbit[2], orbit[3], 1., 0., cf)
    columns = ([] if fixed_K is not None else [shape])
    columns += [np.asarray(data['inverse'] == i, float) for i in range(len(data['labels']))]
    if outer_trend:
        columns.append(data['t_day'] / 365.25)
    matrix = whiten_rvs(np.array(columns).T, data)
    target = whiten_rvs(data['rv_kms'] - (0. if fixed_K is None else fixed_K * shape), data)
    return np.linalg.lstsq(matrix, target, rcond=None)[0]


def _solve(fun, initial, low, high, scale, max_nfev):
    solution = least_squares(fun, np.clip(initial, low + 1e-10, high - 1e-10), bounds=(low, high),
                             x_scale=scale, diff_step=1e-6, method='trf', max_nfev=max_nfev)
    covariance, diag = gs._scaled_covariance(solution.jac)
    errors = np.sqrt(np.maximum(np.diag(covariance), 0))
    errors[~diag['identifiable']] = np.nan
    errors[solution.active_mask != 0] = np.nan
    return solution, covariance, diag, errors


def _rv_parameter_record(data, coefficients, mode, anchor, node_sign, jitter, trend):
    offset = 1 if mode == 'free_signed' else 0
    return dict(amplitude_mode=mode, K_signed_kms=float(coefficients[0]) if offset else None,
                gamma_kms={str(label): float(coefficients[offset + i]) for i, label in enumerate(data['labels'])},
                trend_kms_yr=float(coefficients[-1]) if trend else 0., w_anchor=float(anchor), node_sign=int(node_sign),
                jitter_kms=jitter, time_reference=data['time_reference'], component=data['component'],
                velocity_frame='barycentric')


def fit_joint(window_fit, d, rv, c_funcs, *, time_reference=None, starts=None, period_bounds=(10., 1e4),
              max_nfev=300, jitter_kms=0., outer_trend=False, amplitude_mode='free_signed',
              inner_light_fraction=None, photocenter_tracks_component=False, node_signs=(-1, 1)):
    """Jointly refit all active window parameters and clean-component RV nuisances.

    starts contains additional complete window-fit dictionaries or full p vectors,
    normally including competing periods from the window search. No truth starts
    are generated. Failed starts remain in candidates. The best local converged
    objective is retained; this is not a global period/alias certification.

    free_signed K does not equate a primary's orbit with the photocenter and gives
    no mass inference. dark_primary requires explicit zero inner light fraction
    and primary/photocenter identification. Both node signs are then tried.
    Jitter is specified, never fitted. The optional trend is an independent
    line-of-sight velocity slope; an angular acceleration does not determine it.
    """
    if not window_fit.get('success', False):
        raise ValueError('a converged window fit is required')
    if (not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1
            or not 0 < period_bounds[0] < period_bounds[1] or not np.isfinite(period_bounds[1])):
        raise ValueError('provide positive max_nfev and positive increasing period bounds')
    if amplitude_mode not in ('free_signed', 'dark_primary'):
        raise ValueError('amplitude_mode must be free_signed or explicit dark_primary')
    data = None if rv is None else validate_rvs(rv, time_reference, jitter_kms)
    if data is not None:
        for key in ('time_scale', 'reference_epoch_jd'):
            if key in d and d[key] != time_reference[key]:
                raise ValueError('declared joint time reference differs from window metadata')
    if data is not None and amplitude_mode == 'dark_primary':
        if data['component'] != 'primary' or inner_light_fraction != 0. or not photocenter_tracks_component:
            raise ValueError('dark_primary needs primary identification, zero inner light fraction, and explicit photocenter identification')
        if not node_signs or any(sign not in (-1, 1) for sign in node_signs):
            raise ValueError('node_signs must contain -1 and/or +1')
    free = np.asarray(window_fit['free_indices'], int)
    prior, photo = window_fit.get('prior', {}), bool(window_fit.get('window_photometry', False))
    base = np.asarray(window_fit['p'], float)
    all_starts = [base] + [np.asarray(start['p'] if isinstance(start, dict) else start, float) for start in (starts or [])]
    if any(start.shape != base.shape for start in all_starts):
        raise ValueError('every joint start must contain the complete current window parameter vector')
    names = [gs.NAMES[i] for i in free]
    rv_names = [] if data is None else ((['K_signed_kms'] if amplitude_mode == 'free_signed' else [])
                + ['gamma:' + label for label in data['labels']] + (['rv_trend_kms_yr'] if outer_trend else []))
    joint_names = names + rv_names
    low, high = np.full(len(base), -np.inf), np.full(len(base), np.inf)
    low[5], high[5], low[7], high[7] = *period_bounds, 0., .99
    if 'outer_mu' in gs.NAMES and gs.NAMES.index('outer_mu') in free:
        low[gs.NAMES.index('outer_mu')], high[gs.NAMES.index('outer_mu')] = 0., 1.
    if amplitude_mode == 'dark_primary':
        low[2] = 1e-9
    bounds = (np.r_[low[free], np.full(len(rv_names), -np.inf)], np.r_[high[free], np.full(len(rv_names), np.inf)])
    scales = np.r_[gs.SCALE[free], np.full(len(rv_names), 1.)]
    n_window = np.asarray(d['counts']).size
    n_prior = len(prior)
    candidates, best = [], None
    for number, start in enumerate(all_starts):
        for node_sign in ((0,) if data is None or amplitude_mode == 'free_signed' else node_signs):
            attempt = dict(start_index=number, start_period_days=float(start[5]), node_sign=int(node_sign))
            try:
                if (not np.all(np.isfinite(start[free])) or not period_bounds[0] <= start[5] <= period_bounds[1]
                        or not 0 <= start[7] <= .99):
                    raise ValueError('joint start has a nonfinite or out-of-bounds active/orbit parameter')
                anchor = 0. if data is None else _campbell(start)[2]
                initial_rv = np.array([]) if data is None else _initial_linear(
                    data, (start[5], start[6], start[7], anchor), c_funcs, outer_trend,
                    None if amplitude_mode == 'free_signed' else node_sign * physical_primary_amplitude(start))
                def unpack(q):
                    p = start.copy()
                    p[free] = q[:len(free)]
                    params = None if data is None else _rv_parameter_record(data, q[len(free):], amplitude_mode, anchor, node_sign, jitter_kms, outer_trend)
                    return p, params
                def residual(q):
                    p, params = unpack(q)
                    return joint_residual(p, params, d, rv, c_funcs, prior, photo)
                sol, covariance, diag, errors = _solve(residual, np.r_[start[free], initial_rv], *bounds, scales, max_nfev)
                p, params = unpack(sol.x)
                objective = float(sol.fun @ sol.fun)
                attempt.update(success=bool(sol.success and np.isfinite(objective)), objective=objective,
                               status=int(sol.status), message=str(sol.message), nfev=int(sol.nfev), period_days=float(p[5]),
                               covariance_rank=diag['rank'], active_bounds={joint_names[i]: int(v) for i, v in enumerate(sol.active_mask) if v})
                if attempt['success'] and (best is None or objective < best['objective']):
                    best = dict(p=p, params=params, solution=sol, covariance=covariance, diagnostics=diag,
                                errors=errors, objective=objective, candidate=dict(attempt))
            except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as error:
                attempt.update(success=False, status='exception', message=str(error), nfev=None)
            candidates.append(attempt)
    if best is None:
        return None, dict(status='all_joint_starts_failed', candidates=candidates)
    return _joint_output(best, candidates, window_fit, d, rv, data, c_funcs, free, joint_names, period_bounds), dict(status='ok', candidates=candidates)


def _joint_output(best, candidates, window_fit, d, rv, data, cf, free, joint_names, period_bounds):
    p, sol, diag = best['p'], best['solution'], best['diagnostics']
    n_window, n_prior = np.asarray(d['counts']).size, len(window_fit.get('prior', {}))
    nfree = len(free)
    cov = np.full((len(p), len(p)), np.nan)
    public = best['covariance'][:nfree, :nfree].copy()
    identified = diag['identifiable'][:nfree]
    public[~identified, :] = np.nan
    public[:, ~identified] = np.nan
    cov[np.ix_(free, free)] = public
    error = np.full(len(p), np.nan)
    error[free] = best['errors'][:nfree]
    flags = ['prototype_clean_component_RV' if data is not None else 'window_only_refit',
             'local_mode_and_fixed_calibration_uncertainty']
    if diag['rank'] < len(joint_names):
        flags.append('rank_deficient')
    if best['candidate']['active_bounds']:
        flags.append('active_parameter_bound')
    if p[7] < 1e-5:
        flags.append('circular_periastron_phase_degeneracy')
        error[6] = np.nan
        cov[6, :] = np.nan
        cov[:, 6] = np.nan
    partial = p[5] > np.ptp(d['t']) * 365.25
    at_bound = p[5] < 1.01 * period_bounds[0] or p[5] > .99 * period_bounds[1]
    if partial:
        flags.append('partial_orbit')
    if at_bound:
        flags.append('period_at_bound')
    output = dict(p=p, names=gs.NAMES, errors=error, covariance=cov, free_indices=free.copy(),
                  prior=window_fit.get('prior', {}), window_photometry=window_fit.get('window_photometry', False),
                  success=True, status='converged', message=best['candidate']['message'], nfev=best['candidate']['nfev'],
                  chi2=float(sol.fun[:n_window] @ sol.fun[:n_window]),
                  chi2_prior=float(sol.fun[n_window:n_window + n_prior] @ sol.fun[n_window:n_window + n_prior]),
                  chi2_rv=float(sol.fun[n_window + n_prior:] @ sol.fun[n_window + n_prior:]), objective=best['objective'],
                  n=n_window, n_rv=0 if data is None else len(data['t_day']),
                  n_profiled=window_fit.get('n_profiled', 0), n_free=len(joint_names) + window_fit.get('n_profiled', 0),
                  n_optimized=len(joint_names), n_window_optimized=nfree,
                  joint_covariance=best['covariance'], joint_parameter_names=joint_names,
                  joint_covariance_is_identifiable_subspace_pseudoinverse=True,
                  covariance_diagnostics=diag, active_bounds=best['candidate']['active_bounds'], candidates=candidates,
                  rv_parameters=best['params'], flags=flags, partial_orbit=bool(partial), period_at_bound=bool(at_bound),
                  orbit=window_fit.get('orbit', True), fit_dplx=window_fit.get('fit_dplx', False),
                  neighbor_motion=window_fit.get('neighbor_motion', 'linear'),
                  uncertainty_status='local_conditional_requires_review', calibration_uncertainty_included=False,
                  clean_rv_lsf_calibration_independence_assumed=True,
                  calibration_transfer_scope='theta covariance supports independent window-LSF transfer; direct LSF-to-RV derivative assumed zero',
                  ascending_node_resolved=False, photocenter_component_sign_identified=False,
                  mass_inference='not_provided; free signed amplitude does not identify component/photocenter axis ratio')
    a0 = gm.get_Campbell_elements(*p[8:12])[0]
    output.update(a0_mas=float(a0), flux_ratio=float(10 ** p[16]), sigma_flux_ratio=float(10 ** p[16] * np.log(10) * error[16]))
    grad = np.zeros(len(p))
    for i in range(8, 12):
        h = 1e-5 * max(abs(p[i]), .01)
        plus, minus = p.copy(), p.copy()
        plus[i] += h
        minus[i] -= h
        grad[i] = (gm.get_Campbell_elements(*plus[8:12])[0] - gm.get_Campbell_elements(*minus[8:12])[0]) / (2 * h)
    orbital = np.isin(free, np.arange(5, 12))
    variance_a0 = grad[free] @ best['covariance'][:nfree, :nfree] @ grad[free]
    output['sigma_a0_mas'] = (float(np.sqrt(variance_a0))
                              if np.all(identified[orbital]) and not at_bound and a0 > 0 and variance_a0 > 0 else np.nan)
    if output['neighbor_motion'] == 'quadratic':
        ai = [gs.NAMES.index(k) for k in ('a_rel_ra', 'a_rel_dec')]
        mi = gs.NAMES.index('outer_mu')
        output.update(outer_mass_fraction=(float(p[mi]), float(error[mi])), relative_acceleration_mas_yr2=p[ai].copy(),
                      relative_acceleration_errors_mas_yr2=error[ai].copy(), outer_motion_validity='quadratic_outer_arc_requires_validation')
        flags.append('quadratic_outer_arc_requires_validation')
    if gs._is_2d(d):
        flags.append('experimental_2d_psf')
    if output['window_photometry']:
        photo = gs._profile_window_photometry(p, d, cf)
        output.update(window_counts=photo['counts'], window_background=photo['background'],
                      window_photometry_rank=photo['rank'], window_photometry_condition=photo['condition'])
        # The complete nonlinear joint covariance has already marginalized RV nuisances.
        derivative = np.empty(photo['counts'].shape + (2, nfree))
        for j, i in enumerate(free):
            h = 1e-5 * max(abs(p[i]), gs.SCALE[i], 1e-3)
            plus, minus = p.copy(), p.copy()
            plus[i] += h
            minus[i] -= h
            pp, mm = gs._profile_window_photometry(plus, d, cf), gs._profile_window_photometry(minus, d, cf)
            derivative[..., 0, j] = (pp['counts'] - mm['counts']) / (2 * h)
            derivative[..., 1, j] = (pp['background'] - mm['background']) / (2 * h)
        marginal = photo['conditional_covariance'] + np.einsum('...ai,ij,...bj->...ab', derivative, best['covariance'][:nfree, :nfree], derivative)
        if not np.all(identified):
            marginal[:] = np.nan
        marginal[photo['rank'] < 2] = np.nan
        output.update(window_photometry_covariance=marginal, window_counts_error=np.sqrt(np.maximum(marginal[..., 0, 0], 0)),
                      window_background_error=np.sqrt(np.maximum(marginal[..., 1, 1], 0)))
    output['model_counts'] = gs.fitted_counts(output, d, cf)
    if data is not None:
        output['rv_prediction_kms'] = predict_rv(p, rv, output['rv_parameters'], cf)
        output['rv_residual_kms'] = data['rv_kms'] - output['rv_prediction_kms']
        offset = 1 if output['rv_parameters']['amplitude_mode'] == 'free_signed' else 0
        output['rv_errors'] = {name: float(value) for name, value in zip(joint_names[nfree:], best['errors'][nfree:])}
        if offset:
            output['sigma_K_kms'] = float(best['errors'][nfree])
        else:
            output['rv_parameters']['K_signed_kms'] = output['rv_parameters']['node_sign'] * physical_primary_amplitude(p)
            gradient_K = np.zeros(nfree)
            for j, i in enumerate(free):
                h = 1e-5 * max(abs(p[i]), gs.SCALE[i], 1e-3)
                plus, minus = p.copy(), p.copy()
                plus[i] += h
                minus[i] -= h
                gradient_K[j] = (physical_primary_amplitude(plus) - physical_primary_amplitude(minus)) / (2 * h)
            output['sigma_K_kms'] = (float(np.sqrt(max(gradient_K @ best['covariance'][:nfree, :nfree] @ gradient_K, 0)))
                                     if np.all(identified[orbital]) and not at_bound else np.nan)
        if np.sin(_campbell(p)[3]) < 1e-5:
            flags.append('face_on_orientation_degeneracy')
    return output


def fit_rv_only(rv, c_funcs, *, time_reference, starts, period_bounds=(10., 1e4), max_nfev=300,
                jitter_kms=0., outer_trend=False):
    """RV-only local multistart. Each explicit start supplies P, phi_p, ecc and w.

    No astrometric likelihood or orientation enters. Caller supplies independently
    searched period/phase starts. Signed K and free w retain a redundant discrete
    sign convention; covariance is local and circular phase degeneracy is flagged.
    """
    if (not starts or not isinstance(max_nfev, (int, np.integer)) or max_nfev < 1
            or not 0 < period_bounds[0] < period_bounds[1] or not np.isfinite(period_bounds[1])):
        raise ValueError('RV-only fit needs explicit starts and valid finite period/evaluation bounds')
    data = validate_rvs(rv, time_reference, jitter_kms)
    names = ['P', 'phi_p', 'ecc', 'w', 'K_signed_kms'] + ['gamma:' + label for label in data['labels']]
    if outer_trend:
        names.append('rv_trend_kms_yr')
    low, high = np.full(len(names), -np.inf), np.full(len(names), np.inf)
    low[0], high[0], low[2], high[2] = *period_bounds, 0., .99
    candidates, best = [], None
    for i, start in enumerate(starts):
        attempt = dict(start_index=i, start_period_days=float(start['P']))
        try:
            orbit = np.array([start[k] for k in ('P', 'phi_p', 'ecc', 'w')], float)
            if not np.all(np.isfinite(orbit)) or not period_bounds[0] <= orbit[0] <= period_bounds[1] or not 0 <= orbit[2] <= .99:
                raise ValueError('RV start has nonfinite or out-of-bounds orbital elements')
            linear = _initial_linear(data, orbit, c_funcs, outer_trend)
            def prediction(q):
                gamma = q[5:5 + len(data['labels'])]
                return _rv_curve(q[:4], data, gamma, q[4], q[-1] if outer_trend else 0., c_funcs)

            def residual(q):
                return whiten_rvs(data['rv_kms'] - prediction(q), data)

            sol, cov, diag, errors = _solve(residual, np.r_[orbit, linear], low, high, np.ones(len(names)), max_nfev)
            objective = float(sol.fun @ sol.fun)
            attempt.update(success=bool(sol.success and np.isfinite(objective)), status=int(sol.status),
                           message=str(sol.message), nfev=int(sol.nfev), objective=objective, period_days=float(sol.x[0]))
            if attempt['success'] and (best is None or objective < best['chi2_rv']):
                best = dict(parameters=sol.x, names=names, errors=errors, covariance=cov, covariance_diagnostics=diag,
                            chi2_rv=objective, success=True, status='converged', message=str(sol.message), nfev=int(sol.nfev),
                            active_bounds={names[j]: int(v) for j, v in enumerate(sol.active_mask) if v},
                            time_reference=dict(time_reference), jitter_kms=jitter_kms, outer_trend=bool(outer_trend),
                            rv_prediction_kms=prediction(sol.x),
                            flags=['RV_only_local_multistart', 'fixed_jitter_and_calibration', 'no_mass_inference'])
        except (ValueError, FloatingPointError, RuntimeError, np.linalg.LinAlgError) as error:
            attempt.update(success=False, status='exception', message=str(error), nfev=None)
        candidates.append(attempt)
    if best is not None:
        best['candidates'] = candidates
        if best['covariance_diagnostics']['rank'] < len(names):
            best['flags'].append('rank_deficient')
        if best['parameters'][2] < 1e-5:
            best['flags'].append('circular_periastron_phase_degeneracy')
            best['errors'][[1, 3]] = np.nan
            best['covariance'][[1, 3], :] = np.nan
            best['covariance'][:, [1, 3]] = np.nan
        best['period_at_bound'] = bool(best['parameters'][0] < 1.01 * period_bounds[0] or best['parameters'][0] > .99 * period_bounds[1])
        best['partial_orbit'] = bool(best['parameters'][0] > np.ptp(data['t_day']))
        if best['period_at_bound']:
            best['flags'].append('period_at_bound')
        if best['partial_orbit']:
            best['flags'].append('partial_RV_orbit')
    return best, dict(status='ok' if best is not None else 'all_RV_starts_failed', candidates=candidates)


def predict_rv_only(fit, rv, c_funcs):
    data = validate_rvs(rv, fit['time_reference'])
    q = fit['parameters']
    return _rv_curve(q[:4], data, q[5:5 + len(data['labels'])], q[4], q[-1] if fit['outer_trend'] else 0., c_funcs)

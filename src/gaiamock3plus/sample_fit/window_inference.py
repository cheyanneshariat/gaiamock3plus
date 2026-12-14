"""Assessed window-orbit entry point with separate numerical and period results.

The supported assessed route is a clean 18-sample 1D window, one constant-light
neighbor with independent imaging information, and a point inner photocenter.
It preserves native GaiaMock fit parameters for plots and diagnostic inspection.
Use the separate period report for quoted periods and searched support ranges.
"""
import numpy as np
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import period_inference as pi


def _unreported(reason, fit=None, search_info=None):
    return dict(status=reason, reporting=dict(status=reason, reasons=[reason],
        reliable=False, period_days=None, sigma_days=None, supported_ranges={}),
        original_period_days=None if fit is None else float(fit['p'][5]),
        native_fit_modified=False, global_mode_completeness=False,
        native_diagnostic_delta_bic=(search_info or {}).get('delta_bic'),
        support_interpretation='No reportable period range established by this assessment.')


def _scope_problem(data):
    if data.get('lsf_transfer_id') is not None or not data.get('calibration_uncertainty_complete', True):
        return 'extended_calibration_covariance_unavailable'
    if data.get('window', '1d') != '1d':
        return 'unsupported_image_response'
    if np.shape(data.get('counts'))[-1:] != (18,):
        return 'unsupported_sample_class'
    if data.get('n_neighbors', 1) != 1 or data.get('variable_neighbor', False):
        return 'unsupported_scene'
    if data.get('finite_chromatic_inner_binary', False):
        return 'unsupported_scene'
    return None


def assess_window_fit(fit, search_info, data, c_funcs, calibration, *,
                      period_options=None, profile_low_evidence=False):
    """Assess a retained native fit without using injected truth.

    The default pre-screen avoids expensive profiles of unpreferred orbits.
    Its fixed-calibration delta-BIC threshold is a declared diagnostic rule.
    A requested low-evidence profile still has the inference module's own
    same-likelihood score gate. Passing either gate is not a cleanliness or
    global-mode guarantee. Excess image residuals withhold orbital reporting.
    """
    problem = _scope_problem(data)
    if problem:
        return _unreported(problem, fit, search_info)
    if fit is None or not fit.get('success'):
        return _unreported('native_fit_failed', fit, search_info)
    flags = set(fit.get('flags', []))
    if flags.intersection({'shared_transit_covariance_unmodelled', 'neighbor_discovery_requires_calibration'}):
        return _unreported('measurement_model_requires_validation', fit, search_info)
    if fit.get('scientific_status') in ('model_inadequate', 'outside_validated_image_scope') or flags.intersection({
        'excess_sample_residuals', 'nonpositive_window_source_counts', 'window_photometry_rank_deficient'}):
        return _unreported('image_model_requires_review', fit, search_info)
    options = dict(period_options or {})
    threshold = options.get('score_threshold', 10.)
    score = (search_info or {}).get('delta_bic', fit.get('orbit_score_delta_bic', np.nan))
    if not profile_low_evidence and (not np.isfinite(score) or score <= threshold):
        result = _unreported('orbit_not_preferred_by_native_score', fit, search_info)
        result['native_diagnostic_delta_bic'] = float(score) if np.isfinite(score) else None
        return result
    return pi.infer_period(fit, data, c_funcs, calibration, search_info=search_info, **options)


def fit_window_orbit(data, c_funcs, calibration, *, prior, search_options=None,
                     period_options=None, profile_low_evidence=False):
    """Search a known-neighbor scene and return native fit plus period assessment.

    ``prior`` is independent imaging information in the native gs.search_samples
    format. Unsupported known scene metadata returns an explicit outcome.
    Unknown extra sources can still escape these gates; inspect the residuals.
    Original input arrays and native fit p/errors remain unchanged.
    """
    problem = _scope_problem(data)
    if problem:
        return dict(fit=None, search_info={}, period=_unreported(problem))
    if not prior:
        raise ValueError('the assessed known-neighbor route requires independent imaging information')
    options = dict(n_candidates=3, n_rounds=2, period_range=(10., 1e4),
                   max_nfev=600, fit_dplx=True, window_photometry=True)
    supplied = dict(search_options or {})
    if 'prior' in supplied:
        raise ValueError('supply the independent imaging prior once')
    if supplied.get('neighbor_motion', 'linear') != 'linear':
        raise ValueError('the calibrated period assessment currently supports a linear neighbor')
    if supplied.get('fit_lsf_shape', False) or supplied.get('fit_lsf', False):
        raise ValueError('the independent calibration owns the LSF nuisance terms')
    options.update(supplied)
    configured = dict(data)
    identifier = calibration['metadata']['data_sha256']
    if configured.get('lsf_model') is None:
        configured['lsf_model'] = calibration['model']
    elif configured['lsf_model'].get('calibration_id') != identifier:
        raise ValueError('input profile and independent calibration identities disagree')
    fit, info = gs.search_samples(configured, c_funcs, prior=prior, **options)
    assessment = assess_window_fit(fit, info, configured, c_funcs, calibration,
        period_options=period_options, profile_low_evidence=profile_low_evidence)
    return dict(fit=fit, search_info=info, period=assessment)

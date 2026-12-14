"""Finite sensitivity of a multi-source search to an independent shared LSF.

This is conditional on an externally calibrated profile family and supplied
probe coordinates. It supplies neither marginal host probabilities nor total
period confidence intervals. Every probe shares one instrument realization
across all sources, CCDs and host/null trials. Target photons never train the
calibration, select the probes or enter a second calibration likelihood here.
"""
from __future__ import annotations

import copy
import inspect

import numpy as np

from gaiamock3plus.sample_fit import empirical_lsf as empirical
from gaiamock3plus.sample_fit import multi_source as multi
from gaiamock3plus.sample_fit.calibrated_profile import calibration_factor


LIMITATIONS = (
    'finite_supplied_calibration_probes_do_not_establish_coverage',
    'no_calibrated_host_probability_or_total_period_interval',
    'conditional_on_independent_local_Gaussian_calibration_and_profile_family',
    'source_identity_disjointness_is_checked_against_caller_declaration',
    'raw_data_independence_and_instrument_transfer_require_external_validation',
    'each_member_retains_the_finite_host_period_search_limits',
)


def _identities(mapping, labels, name):
    if (not isinstance(mapping, dict) or set(mapping) != set(labels)
            or any(not isinstance(value, str) or not value.strip()
                   for value in mapping.values())
            or len(set(mapping.values())) != len(mapping)):
        raise ValueError(f'{name} must map every recorded label to a unique nonempty canonical source ID')
    return set(mapping.values())


def _provenance(provenance, metadata, scene_ids):
    if not isinstance(provenance, dict):
        raise ValueError('explicit independent calibration provenance is required')
    for key in ('identity_namespace', 'independence_statement'):
        if not isinstance(provenance.get(key), str) or not provenance[key].strip():
            raise ValueError(f'provenance requires a nonempty {key}')
    labels = metadata.get('source_labels')
    if (not isinstance(labels, (list, tuple)) or len(labels) < 2
            or any(not isinstance(label, str) or not label for label in labels)
            or len(set(labels)) != len(labels)):
        raise ValueError('calibration must record unique independent training source labels')
    training = _identities(provenance.get('calibration_source_ids'), labels, 'calibration_source_ids')
    target = _identities(provenance.get('scene_source_ids'), scene_ids, 'scene_source_ids')
    if training & target:
        raise ValueError('calibration and target scene source identities overlap')
    return copy.deepcopy(provenance)


def _table(calibration, parameters):
    grid = np.asarray(calibration['nu_grid'], float)
    n_shape = 2 * len(grid) * len(empirical.CENTERS_MAS)
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        model = empirical._table_from_parameters(
            grid, parameters[:n_shape].reshape(2, len(grid), len(empirical.CENTERS_MAS)),
            parameters[n_shape:])
    curves = np.asarray(model['nominal_fov'])
    if (not np.all(np.isfinite(curves)) or np.any(curves < 0)
            or np.any(curves.sum(axis=-1) <= 0)):
        raise ValueError('calibration member has invalid or empty profiles')
    model['calibration_id'] = calibration['metadata']['data_sha256']
    return model


def _validate(data, catalog, calibration, offsets, provenance):
    ids, colors, _, _ = multi._validate(data, catalog)
    metadata = calibration['metadata']
    if (not metadata.get('success') or metadata.get('active_bounds')
            or metadata.get('data_rank', -1) != metadata.get('data_parameters', -2)):
        raise ValueError('independent calibration must be converged, interior and data-identified')
    for source in (data, calibration, metadata):
        if (source.get('lsf_transfer_id') is not None
                or not source.get('calibration_uncertainty_complete', True)):
            raise ValueError('complete shared shape/origin covariance is required; extended transfer is unsupported')
    identity = metadata.get('data_sha256')
    if not isinstance(identity, str) or not identity:
        raise ValueError('independent calibration must retain its data identity')
    grid = np.asarray(calibration['nu_grid'], float)
    if (grid.ndim != 1 or not len(grid) or not np.all(np.isfinite(grid))
            or np.any(grid <= 0) or np.any(np.diff(grid) <= 0)):
        raise ValueError('calibration colors must be finite, positive and strictly increasing')
    for color in colors:
        empirical._colour_weights(color, grid)
    mean = np.asarray(calibration['parameters'], float)
    if mean.shape != (2 * len(grid) * len(empirical.CENTERS_MAS) + 2,):
        raise ValueError('calibration must retain the complete shape vector and two field origins')
    factor = calibration_factor(calibration)
    declared = _provenance(provenance, metadata, ids)
    central = _table(calibration, mean)
    for model in (calibration['model'], data['lsf_model']):
        if (model.get('calibration_id') != identity or model.get('kind') != 'table'
                or not np.array_equal(model.get('nu'), grid)
                or np.shape(model.get('nominal_fov')) != central['nominal_fov'].shape
                or not np.allclose(model['nominal_fov'], central['nominal_fov'], rtol=1e-12, atol=1e-15)
                or model.get('n_modes', 0) != 0):
            raise ValueError('target table, calibration table and full parameter mean must agree')
    probes = np.asarray(offsets, float)
    if (probes.ndim != 2 or probes.shape[1] != len(mean) or not len(probes)
            or not np.all(np.isfinite(probes)) or np.any(np.all(probes == 0, axis=1))
            or len(np.unique(probes, axis=0)) != len(probes)):
        raise ValueError('supply at least one unique finite nonzero full-covariance probe; the central member is added automatically')
    return ids, mean, factor, central, np.vstack((np.zeros(len(mean)), probes)), declared


def _member_summary(result, source_ids):
    """Check numerical completeness independently of a claimed chosen host."""
    entries = result.get('hosts', [])
    fits = {entry['host']: entry.get('fit') for entry in entries}
    null = result.get('null') or {}
    complete = (len(entries) == len(source_ids) and set(fits) == set(source_ids)
                and bool(null.get('success'))
                and np.isfinite(null.get('objective', np.nan))
                and not result.get('unresolved_failures', result.get('failed_attempts', [])))
    periods = {}
    for source_id in source_ids:
        fit = fits.get(source_id)
        if fit is None or not fit.get('success'):
            complete = False
            continue
        parameters = np.asarray(fit.get('p', []), float)
        if (parameters.ndim != 1 or len(parameters) < 12
                or not np.all(np.isfinite(parameters)) or parameters[5] <= 0
                or not np.isfinite(fit.get('objective', np.nan))):
            complete = False
            continue
        periods[source_id] = float(parameters[5])
    choice = result.get('chosen_host')
    provisional = (complete and result.get('status') == 'provisional_host_preference'
                   and choice in source_ids)
    return dict(numerically_complete=bool(complete), provisional=bool(provisional),
                chosen_host=choice if provisional else None, periods_days=periods)


def search_calibration_ensemble(data, c_funcs, catalog, calibration, whitened_offsets,
                                *, provenance, search_kwargs=None):
    """Repeat identical scene searches at an independent calibration mean/probes.

    ``whitened_offsets`` has one row per explicitly supplied nonzero probe and
    one column per full calibration parameter. With L the full Cholesky factor,
    a member uses q = mean + L @ offset. The central mean is always prepended.
    Standard-normal draws may be supplied with an externally recorded seed, or
    fixed directions may test stated sensitivities. Neither option establishes
    coverage with a finite collection. This routine adds no default probes.

    ``provenance`` contains identity_namespace, independence_statement, and two
    mappings: calibration_source_ids maps every calibration source_label to a
    canonical identity; scene_source_ids maps every catalog source_id likewise.
    All identities must use one declared namespace. Disjointness is checked;
    the independence of the underlying observations is the caller's assertion.

    ``search_kwargs`` is passed unchanged to every search_hosts call, including
    optional retry budgets. Each call refits its own common null and every host.
    No calibration penalty or target-based member weighting is applied. Each
    member retains its complete native result. Period extrema are finite-probe
    sensitivities, with no photon-noise or alias confidence interpretation.

    A host is retained only if every requested member completes and returns the
    same provisional choice. This remains conditional on the supplied probes;
    an absent instrument-error direction can still produce a false consensus.
    Existing single-neighbor and fixed-LSF APIs are unchanged.
    """
    ids, mean, factor, central, offsets, declaration = _validate(
        data, catalog, calibration, whitened_offsets, provenance)
    kwargs = dict(search_kwargs or {})
    # Reject misspelled/conflicting call arguments before starting any search.
    inspect.signature(multi.search_hosts).bind(data, c_funcs, catalog, **kwargs)
    members = []
    for index, offset in enumerate(offsets):
        parameters = mean + factor @ offset
        record = dict(index=index, kind='central' if index == 0 else 'supplied_probe',
                      whitened_offset=offset.copy(), calibration_parameters=parameters,
                      result=None, numerically_complete=False, provisional=False,
                      chosen_host=None, periods_days={})
        try:
            model = central if index == 0 else _table(calibration, parameters)
            configured = dict(data, lsf_model=model)
            result = multi.search_hosts(configured, c_funcs, catalog, **kwargs)
            record.update(result=result, **_member_summary(result, ids))
            record['status'] = result['status']
        except (TypeError, KeyError, ValueError, FloatingPointError, OverflowError,
                np.linalg.LinAlgError, RuntimeError) as exc:
            record.update(status='member_failure', error=f'{type(exc).__name__}: {exc}')
        members.append(record)
    complete = all(member['numerically_complete'] for member in members)
    choices = {member['chosen_host'] for member in members if member['provisional']}
    chosen = None
    if not complete:
        status = 'incomplete_calibration_sensitivity'
    elif len(choices) > 1:
        status = 'calibration_sensitive_host_choice'
    elif not all(member['provisional'] for member in members):
        status = 'host_withheld_by_calibration_member'
    else:
        chosen = next(iter(choices))
        status = 'provisional_host_stable_over_supplied_calibration_members'
    spans = {}
    for source_id in ids:
        values = [member['periods_days'][source_id] for member in members
                  if source_id in member['periods_days']]
        spans[source_id] = dict(n_available=len(values), n_requested=len(members),
            minimum_days=min(values) if values else None,
            maximum_days=max(values) if values else None)
    return dict(status=status, chosen_host=chosen, members=members,
        n_requested=len(members), n_numerically_complete=sum(m['numerically_complete'] for m in members),
        n_provisional=sum(m['provisional'] for m in members),
        host_period_sensitivity=spans, calibration_id=calibration['metadata']['data_sha256'],
        calibration_metadata=copy.deepcopy(calibration['metadata']), provenance=declaration,
        search_kwargs=copy.deepcopy(kwargs), source_ids=list(ids),
        calibration_covariance=np.array(calibration['covariance'], copy=True),
        calibration_mean=mean.copy(), nu_grid=np.array(calibration['nu_grid'], copy=True),
        calibrated_host_probability=False, period_confidence_interval=False,
        global_mode_completeness=False, limitations=LIMITATIONS,
        interpretation='finite conditional sensitivity to supplied shared calibration probes; no member weights or probabilities')

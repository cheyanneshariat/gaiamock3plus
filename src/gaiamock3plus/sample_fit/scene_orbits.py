"""Fit original AL CCD samples for a proposed scene and an unknown orbital host.

The finite searches and diagnostic score gaps have no calibrated coverage or
false-alarm interpretation. A shared response realization applies to the whole
scene. Positions or orbital starts derived from the same photons add no penalty.
"""
from __future__ import annotations

import inspect
from itertools import combinations

import numpy as np

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import multi_source as multi
from gaiamock3plus.sample_fit import multi_source_calibration as calibration_tools
from gaiamock3plus.sample_fit.window_holdout import (assess_predictions, select_windows, separate_measurement_visits,
                                      split_transits, validate_scene_provenance)


SCORE_GAP = 10.0  # The existing multi-source diagnostic gap.
BLOCKING_FLAGS = {
    'rank_deficient', 'active_parameter_bound', 'period_at_bound', 'partial_orbit',
    'window_photometry_rank_deficient', 'nonpositive_window_source_counts',
    'excess_sample_residuals', 'shared_transit_covariance_unmodelled',
}


def _text(record, key):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f'a nonempty {key} is required')
    return value


def _scenes(proposals, measurements, data=None):
    if not proposals:
        raise ValueError('supply at least one scene proposal')
    measurements = dict(measurements or {})
    scenes = []
    labels = set()
    for proposal in proposals:
        label = _text(proposal, 'label')
        if label in labels:
            raise ValueError('scene proposal labels must be unique')
        labels.add(label)
        if any(key in proposal for key in ('covariance', 'measured_indices', 'position_epoch_years')):
            raise ValueError('place independent image measurements in independent_measurements')
        catalog = dict(source_ids=list(proposal['source_ids']), nu=np.asanyarray(proposal['nu'], float),
                       mean=np.asarray(proposal['mean'], float), constraint_mode='proposal_only')
        source_ids, colors, starts, _ = multi._catalog(catalog)
        measurement = measurements.pop(label, None)
        if measurement is not None:
            if measurement.get('relationship') not in ('independent', 'disjoint_gaia_visits'):
                raise ValueError('an image measurement must explicitly declare independent observations or disjoint Gaia visits')
            measurement = separate_measurement_visits(measurement, data)
            _text(measurement, 'measurement_id')
            _text(measurement, 'independence_statement')
            if 'position_epoch_years' in measurement:
                _text(measurement, 'observer')
            if ('source_ids' in measurement and list(measurement['source_ids']) != source_ids
                    or 'nu' in measurement and not np.array_equal(measurement['nu'], colors)):
                raise ValueError('image measurement identities and colors must match the scene')
            catalog.update(measurement, source_ids=source_ids, nu=colors, start_mean=starts,
                           constraint_mode='independent')
            if multi._catalog(catalog)[3].size == 0:
                raise ValueError('an independent measurement needs observed coordinates')
        scenes.append(dict(label=label, catalog=catalog, measurement=measurement,
                           proposal_provenance=proposal.get('provenance'),
                           proposal_score=proposal.get('score')))
    if measurements:
        raise ValueError('independent measurement label does not identify a scene proposal')
    return scenes


def _comparable(first, second):
    a, b = first['measurement'], second['measurement']
    if a is None or b is None:
        return a is None and b is None
    if first['catalog']['source_ids'] != second['catalog']['source_ids']:
        return False
    keys = ('measurement_id', 'relationship', 'gaia_transit_ids', 'mean', 'covariance', 'measured_indices',
            'position_epoch_years', 'position_parallax_factors', 'position_passband', 'observer')
    return all(np.array_equal(a.get(key), b.get(key)) for key in keys)


def _response_members(data, scenes, responses, calibration, offsets, provenance):
    if calibration is None:
        if offsets is not None or provenance is not None:
            raise ValueError('empirical calibration parameters require a calibration')
        if responses is None and data.get('lsf_model') is None:
            raise ValueError('supply a reference LSF or explicit response realizations')
        members = ([dict(label='supplied_lsf', lsf_model=data['lsf_model'])] if responses is None
                   else [dict(response) for response in responses])
    else:
        if offsets is None:
            raise ValueError('supply preregistered full-covariance response offsets')
        union = {}
        for scene in scenes:
            for source_id, color in zip(scene['catalog']['source_ids'], scene['catalog']['nu']):
                if source_id in union and union[source_id] != color:
                    raise ValueError('source colors must agree across scenes for a calibration ensemble')
                union[source_id] = color
        catalog = dict(source_ids=list(union), nu=list(union.values()),
                       mean=np.zeros((len(union)-1, 6)), constraint_mode='proposal_only')
        configured = dict(data, lsf_model=calibration['model'])
        if (data.get('lsf_model') or {}).get('calibration_id') is not None:
            configured['lsf_model'] = data['lsf_model']
        _, mean, factor, central, probes, declaration = calibration_tools._validate(
            configured, catalog, calibration, offsets, provenance)
        members = []
        for index, probe in enumerate(probes):
            p = mean + factor @ probe
            member = dict(label=f'calibration_{index}', whitened_offset=probe,
                          calibration_parameters=p, calibration_provenance=declaration,
                          provenance=calibration['metadata'])
            try:
                member['lsf_model'] = (central if index == 0
                                       else calibration_tools._table(calibration, p))
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                member['response_failure'] = str(exc)
            members.append(member)
        members.extend(dict(response) for response in (responses or []))
    names = [_text(member, 'label') for member in members]
    if not names or len(set(names)) != len(names):
        raise ValueError('response realizations need unique labels')
    return members


def _configure(data, response):
    model = response['lsf_model']
    if not isinstance(model, dict):
        raise ValueError('supply a native fixed LSF model for each response')
    configured = dict(data, lsf_model=model)
    if 'origin_mas' in response:
        offsets = np.asarray(response['origin_mas'], float)
        if offsets.shape != np.shape(data['counts'])[:2] or not np.all(np.isfinite(offsets)):
            raise ValueError('origin_mas requires one finite offset per CCD in mas')
        configured['x'] = np.asarray(data['x']) - offsets[..., None]
    return configured


def _mode_key(row):
    return row['source_ids'], row['host']


def _same_mode(first, second, span_days):
    if _mode_key(first) != _mode_key(second):
        return False
    a, b = first['period_days'], second['period_days']
    return a is None if b is None else a is not None and abs(1/a - 1/b)*span_days < .5


def _unique_modes(rows, span_days):
    """Group starts within half a cycle of frequency drift over the observed span."""
    modes = []
    for row in sorted(rows, key=lambda row: row['score']):
        if not any(_same_mode(row, previous, span_days) for previous in modes):
            modes.append(row)
    return modes


def _trials(search, label, source_ids, *, cross=False):
    groups = [(None, search.get('null_attempts', []))] + [
        (entry['host'], entry['attempts']) for entry in search.get('hosts', [])]
    trials = []
    for host, attempts in groups:
        for attempt in attempts:
            fit = attempt.get('fit')
            if not attempt.get('usable') or fit is None:
                continue
            trials.append(dict(scene_label=label, source_ids=tuple(source_ids), host=host,
                period_days=float(fit['p'][5]) if host is not None else None,
                chi2=fit['chi2'], chi2_independent=fit['chi2_prior'], objective=fit['objective'],
                score=float(fit['objective'] + fit['n_optimized']*np.log(fit['n'])),
                attempt_index=attempt['attempt_index'], cross_response_start=cross, fit=fit))
    return trials


def _assess_member(member, span_days, comparable, independent_simulation):
    member['modes'] = modes = _unique_modes(member['trials'], span_days)
    member['retained_modes'] = []
    if not comparable and modes:
        return 'independent_measurements_differ_across_scenes'
    if not modes:
        return 'incomplete_search'
    best = modes[0]
    for row in modes:
        row['delta_score'] = row['score'] - best['score']
    member['retained_modes'] = retained = [row for row in modes if row['delta_score'] <= SCORE_GAP]
    if any(scene.get('error') or scene['unresolved_failures'] for scene in member['scenes']):
        return 'incomplete_search'
    if best['host'] is None or any(row['host'] is None for row in retained):
        return 'orbit_not_preferred_by_diagnostic_score'
    if any(row['source_ids'] != best['source_ids'] for row in retained):
        return 'source_count_or_association_ambiguous'
    if any(row['host'] != best['host'] for row in retained):
        return 'host_ambiguous'
    if len(retained) > 1:
        return 'period_ambiguous'
    flags = BLOCKING_FLAGS.intersection(best['fit']['flags'])
    if independent_simulation:
        flags.discard('shared_transit_covariance_unmodelled')
    if flags:
        return 'fit_requires_review'
    return 'provisional_scene_orbit'


def _cross_response_trials(members, scenarios, c_funcs, span_days, search_settings):
    initial = [list(member['trials']) for member in members]
    for index, member in enumerate(members):
        if member.get('error'):
            continue
        for scene in member['scenes']:
            if scene.get('error'):
                continue
            catalog = scenarios[scene['label']]['catalog']
            foreign = [dict(row, response_label=other['label'])
                       for j, other in enumerate(members) if j != index
                       for row in initial[j] if row['scene_label'] == scene['label']
                       and row['host'] is not None]
            # Always retry a foreign basin in the target response. A nearby
            # native minimum does not prove that the two starting states coincide.
            for n, start in enumerate(_unique_modes(foreign, span_days)):
                attempts, failures = [], []
                p = start['fit']['p']
                multi._fit_with_continuation(member['data'], c_funcs, catalog,
                    start['host'], start['host'], 'cross_response_orbit', attempts,
                    failures, n, tuple(p[5:8]), search_settings['period_bounds'],
                    search_settings['max_nfev'], search_settings['retry_max_nfev'],
                    start=p, fixed_period=search_settings['fixed_period'],
                    fixed_orbit=search_settings['fixed_orbit'])
                scene['cross_response_attempts'].append(dict(
                    from_response=start['response_label'], from_attempt=start['attempt_index'],
                    host=start['host'], attempts=attempts, failed_attempts=failures))
                scene['unresolved_failures'].extend(
                    fail for fail in failures if fail['resolution'] == 'unresolved')
                trial_search = dict(hosts=[dict(host=start['host'], attempts=attempts)])
                member['trials'].extend(_trials(trial_search, scene['label'],
                                               catalog['source_ids'], cross=True))


def fit_window_scene_orbits(data, c_funcs, scene_proposals, *, independent_measurements=None,
                            responses=None, calibration=None, whitened_offsets=None,
                            calibration_provenance=None, search_options=None,
                            simulation_provenance=None, predictive_validation=None):
    """Fit each proposed scene with a common null and an orbit on each source.

    A proposal has a unique label, ordered source_ids, fixed colors (nu in
    inverse micrometres) and one row of starting relative parameters per
    neighbor. Rows are RA*, Dec, PM in RA*, PM in Dec, parallax difference and
    log10 flux ratio in G. The first source defines the coordinates and flux
    normalization. A no-neighbor proposal uses mean=[]. Every combination
    uses the same input CCD counts and uncertainties. Scores from Gaia 2D or
    another reconstruction are metadata. They never enter an objective.

    Independent measurements map a proposal label to a Gaussian measurement
    with mean, covariance, measurement_id, relationship='independent' and an
    independence_statement. measured_indices can select a subset of the
    flattened relative coordinates. Dated G positions additionally require
    position_epoch_years, position_parallax_factors, position_passband='G'
    and observer. For proposed counts with different measured coordinates
    there is no comparable joint model score.

    For an estimate from separate Gaia visits, set relationship to
    'disjoint_gaia_visits' and supply gaia_transit_ids. Its visits must
    exclude every fitted or reserved window. The supplied covariance must
    still account for shared calibration as appropriate.

    Each response has a label, fixed lsf_model and optional CCD-shaped
    origin_mas correction and provenance. An independent empirical
    calibration can add its mean and supplied joint covariance probes.
    Data are evaluated conditionally once per response, with no multiplying
    evidence or probability weights across responses. Search options are
    multi_source.search_hosts options, including fixed_period in days, or
    fixed_orbit=(period_days, native_periastron_phase_radians, eccentricity)
    for an effectively exact external anchor. The projected geometry
    remains free. At zero eccentricity the phase is a convention. Fixed
    periods may lie outside the blind-search domain.

    A draft-native simulation with a declared known independent CCD noise
    model can provide simulation_provenance. It requires kind='synthetic',
    independent_ccd_noise=True, shared_transit_offsets=False and a nonempty
    generator description. This affects the provisional decision only.
    Native fit flags are retained. Independent-sample scoring of real
    repeated CCD visits remains guarded.

    ``predictive_validation`` reserves complete transits before all scene fits.
    Use fixed inputs that were prepared independently or on the training
    transits. Record that provenance and give explicit heldout_transit_ids or
    holdout_every (default four). A training candidate must predict reserved
    samples better than the static and searched competing modes in every
    response. The check may withhold a result and cannot promote another mode.

    Returns original and cross-response trials, distinct host/period modes,
    provisional fits when they agree, and reasons for withholding them.
    The 10-point gap is a diagnostic. Period endpoints and local errors do
    not establish confidence intervals, even for an isolated source.
    """
    if simulation_provenance is not None:
        if (simulation_provenance.get('kind') != 'synthetic'
                or simulation_provenance.get('independent_ccd_noise') is not True
                or simulation_provenance.get('shared_transit_offsets') is not False):
            raise ValueError('simulation_provenance must declare synthetic independent CCD noise with zero shared offsets')
        _text(simulation_provenance, 'generator')
    scenes = _scenes(list(scene_proposals), independent_measurements, data)
    specifications = _response_members(data, scenes, responses, calibration,
                                       whitened_offsets, calibration_provenance)
    signature = inspect.signature(multi.search_hosts)
    bound = signature.bind(data, c_funcs, scenes[0]['catalog'], **dict(search_options or {}))
    bound.apply_defaults()
    settings = {key: bound.arguments[key] for key in ('period_bounds', 'fixed_period', 'fixed_orbit',
                'n_candidates', 'max_nfev', 'retry_max_nfev', 'seed')}
    gs._validate_windows(data)
    epoch_span_days = float(np.ptp(data['t'])*365.25)
    span_days = epoch_span_days
    prediction = None
    if predictive_validation is not None:
        heldout, prediction = split_transits(data, **predictive_validation)
        validate_scene_provenance(scenes, prediction)
        span_days = float(np.ptp(np.asarray(data['t'])[~heldout])*365.25)
        prediction['training_span_days'] = span_days
    comparable = all(_comparable(a, b) for a, b in combinations(scenes, 2))
    catalogs = {scene['label']: scene['catalog'] for scene in scenes}
    members = []
    for response in specifications:
        member = dict(response, scenes=[], trials=[])
        members.append(member)
        try:
            if response.get('response_failure'):
                raise ValueError(response['response_failure'])
            configured = member['data'] = _configure(data, response)
            gs._validate_windows(configured)
            if prediction is not None:
                member['prediction_data'] = select_windows(configured, heldout)
                configured = member['data'] = select_windows(configured, ~heldout)
        except (KeyError, TypeError, ValueError) as exc:
            member.update(status='response_failure', error=str(exc), modes=[], retained_modes=[])
            continue
        for scene in scenes:
            label, catalog = scene['label'], scene['catalog']
            record = dict(label=label, search=None, cross_response_attempts=[], unresolved_failures=[])
            member['scenes'].append(record)
            try:
                search = multi.search_hosts(configured, c_funcs, catalog, **settings)
                record.update(search=search, unresolved_failures=list(search['unresolved_failures']))
                member['trials'].extend(_trials(search, label, catalog['source_ids']))
            except (KeyError, TypeError, ValueError, RuntimeError,
                    FloatingPointError, np.linalg.LinAlgError) as exc:
                record['error'] = f'{type(exc).__name__}: {exc}'
    _cross_response_trials(members, {scene['label']: scene for scene in scenes},
                           c_funcs, span_days, settings)
    for member in members:
        member.pop('data', None)
        if not member.get('error'):
            member['status'] = _assess_member(member, span_days, comparable,
                                               simulation_provenance is not None)
    statuses = {member['status'] for member in members}
    fit = None
    if statuses == {'provisional_scene_orbit'}:
        preferred = [member['retained_modes'][0] for member in members]
        if all(_same_mode(a, b, span_days) for a, b in combinations(preferred, 2)):
            status, fit = 'provisional_scene_orbit', preferred[0]['fit']
        else:
            status = 'response_sensitive_scene_host_or_period'
    elif len(statuses) == 1:
        status = statuses.pop()
    else:
        status = 'withheld_across_response_realizations'
    if prediction is not None:
        prediction.update(training_status=status, status='not_tested_without_training_candidate', responses=[])
        if fit is not None:
            checks = [assess_predictions(member, member['prediction_data'], c_funcs, catalogs,
                                         prediction['min_delta_chi2']) for member in members]
            prediction['responses'] = checks
            outcomes = {check['status'] for check in checks}
            if outcomes == {'passed'}:
                prediction['status'] = 'passed'
            else:
                prediction['status'] = 'unresolved' if 'unresolved' in outcomes else 'failed'
                status = 'heldout_prediction_' + prediction['status']
                fit = None
        for member in members:
            member.pop('prediction_data', None)
    counts = np.asarray(data['counts'])
    period_origin = ('fixed_external' if (settings['fixed_period'] is not None
                     or settings['fixed_orbit'] is not None) else 'blind_window_search')
    window_ids = {key: data[key] for key in ('source_id', 'transit_id', 'ccd_index', 'ccd_row', 'fov')
                  if key in data}
    result = dict(status=status, fit=fit, host=None if fit is None else fit['host'],
        period_days=None if fit is None else float(fit['p'][5]), response_members=members,
        proposals=scenes, search_settings=settings, score_gap=SCORE_GAP,
        period_origin=period_origin, window_identities=window_ids,
        epoch_span_days=epoch_span_days, n_samples=counts.size, n_ccd_windows=int(np.prod(counts.shape[:2])),
        n_visits=len(np.unique(data.get('transit_id', np.arange(len(counts))))),
        native_epoch_image=bool(data.get('native_epoch_image', False)),
        simulation_provenance=simulation_provenance,
        data_metadata=data.get('metadata'), adapter_outcomes=data.get('adapter_outcomes'),
        period_confidence_interval=False, calibrated_host_probability=False,
        global_mode_completeness=False)
    if prediction is not None:
        result['predictive_validation'] = prediction
    return result

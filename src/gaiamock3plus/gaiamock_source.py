"""Load and fit the available measurements of one Gaia source."""

from numbers import Integral
from os import PathLike

from astropy.table import Table

from gaiamock3plus.dr4_epoch_image import EpochProductMissing, fetch_epoch_product, read_epoch_images
from gaiamock3plus.gaiamock_observations import (
    REFERENCE_EPOCH_JD_TCB, _identifier_column, _source_identifier, read_epoch_astrometry,
)
from gaiamock3plus.gaiamock_orbits import EclipseEphemeris, Orbit, _check_reference
from gaiamock3plus.gaiamock_systems import fit_system
from gaiamock3plus.sample_fit.joint_rv import validate_rvs
from gaiamock3plus.sample_fit.paired_rv import InsufficientPairedOrbitData, PairedRVProfile


_NATIVE_PRODUCTS = ('EPOCH_ASTROMETRY', 'EPOCH_IMAGE')
_GAIA_CLOCK = dict(time_scale='TCB', reference_epoch_jd=REFERENCE_EPOCH_JD_TCB)


def _require_one_velocity_series(rv, paired_rv):
    if rv is not None and paired_rv is not None:
        raise ValueError('choose either clean single-component RVs or original velocity pairs. '
                         'A fit combining scalar RVs and velocity pairs is unavailable.')


def _source_rows(source_id, product, local, requested, client, local_format):
    if local is None and product not in requested:
        return None, dict(status='not_requested')
    if local is None:
        origin = 'Gaia DR4 DataLink'
        try:
            table = fetch_epoch_product(source_id, product, client=client)
        except EpochProductMissing:
            return None, dict(status='missing', origin=origin, reason='empty_response')
    elif isinstance(local, (str, PathLike)):
        origin = str(local)
        if local_format == 'aip_delivery':
            from gaiamock3plus.gaiamock_aip import read_aip_epoch_product
            table = read_aip_epoch_product(local, source_id, product.lower())
        else:
            table = Table.read(local)
    elif isinstance(local, Table):
        origin = 'supplied table'
        table = local
    else:
        raise TypeError(f'{product} needs a local path or an Astropy Table')
    if len(table):
        if 'source_id' not in table.colnames:
            raise ValueError(f'{product} needs source_id')
        table = table[_identifier_column(table, 'source_id') == source_id]
    report = dict(origin=origin)
    if 'gaiamock3plus_aip' in table.meta:
        report['aip_delivery'] = dict(table.meta['gaiamock3plus_aip'])
    if not len(table):
        return None, dict(report, status='missing', reason='no_rows_for_source')
    return table, dict(report, status='available', rows=len(table))


def load_gaia_source(source_id, *, epoch_astrometry=None, epoch_image=None, rv=None, paired_rv=None,
                     fetch=(), client=None, astrometry_options=None, image_options=None, local_format=None):
    """Load one exact Gaia ID, its native epoch products and optional clean RVs.

    Supply local paths or Astropy tables. For native Gaia@AIP Data Delivery
    files, plain or gzipped, use ``local_format='aip_delivery'``. ``fetch`` explicitly lists DataLink
    products to request. An empty product is recorded; transport errors and
    invalid input identities or units raise. The accepted schema is the June
    prerelease for astrometry and the restricted native image schema. The
    ungated WC1 image reader has also been checked against released files.

    Image adaptation uses native astrometry rows for matched CCD times and
    requires explicit reader options. For RVs supply the native fitter's clean
    component or paired-velocity dictionary with the same source ID and a
    declared common clock. Supply only one velocity input. Raw RVS archive
    rows are not adapted here.
    """
    sid = _source_identifier(source_id)
    if local_format not in (None, 'aip_delivery'):
        raise ValueError("local_format must be None or 'aip_delivery'")
    _require_one_velocity_series(rv, paired_rv)
    if isinstance(fetch, str):
        raise ValueError('fetch must list EPOCH_ASTROMETRY and/or EPOCH_IMAGE')
    fetch = tuple(fetch)
    if any(item not in _NATIVE_PRODUCTS for item in fetch):
        raise ValueError('fetch must list EPOCH_ASTROMETRY and/or EPOCH_IMAGE')
    if any(local is not None and product in fetch
           for product, local in zip(_NATIVE_PRODUCTS, (epoch_astrometry, epoch_image))):
        raise ValueError('choose local rows or DataLink for each product')
    ast_rows, ast = _source_rows(sid, 'EPOCH_ASTROMETRY', epoch_astrometry, fetch, client, local_format)
    image_rows, image = _source_rows(sid, 'EPOCH_IMAGE', epoch_image, fetch, client, local_format)
    al = windows = None
    native_centroid_input = None
    if ast_rows is not None:
        al = read_epoch_astrometry(ast_rows, sid, **(astrometry_options or {}))
        metadata = al['metadata']
        ast.update(observations=len(al['t_ast_yr']), solution_id=al['solution_id'],
                   schema=metadata['schema'], time_reference=dict(_GAIA_CLOCK),
                   outcomes=al['outcomes'], retained_ccds=len(al['ccd_data']['t_ast_yr']),
                   binned=al['binned'], noise_model=metadata['error_model'],
                   shared_visit_error_mas=metadata['shared_visit_error_mas'],
                   includes_agis_source_excess_noise=metadata['includes_agis_source_excess_noise'])
        if not ast['observations']:
            ast.update(status='unusable', reason='no_retained_astrometry')
            # Direct CCD centroiding still needs the native transit flags.
            native_centroid_input = al
            al = None
    if image_rows is not None:
        if ast_rows is None:
            image.update(status='blocked', reason='missing_epoch_astrometry_for_image_times')
        elif image_options is None:
            image.update(status='needs_configuration', reason='image_reader_options_required')
        else:
            images = read_epoch_images(image_rows, ast_rows, source_id=sid, **image_options)
            windows = images['sources'].get(sid)
            metadata = images['metadata']
            image.update(outcomes=images['outcomes'], schema=metadata['schema'],
                         window_class=metadata['window_class'], samples_per_window=metadata['n_samples'],
                         noise_model=metadata['noise_model'], final_dr4_validated=metadata['final_dr4_validated'],
                         time_reference=dict(_GAIA_CLOCK),
                         observations=0 if windows is None else len(windows['t']))
            if windows is None:
                image.update(status='unusable', reason='no_supported_image_samples')
    velocity = dict(status='not_supplied')
    if rv is not None:
        if _source_identifier(rv.get('source_id')) != sid:
            raise ValueError('RV source_id does not match the requested Gaia source')
        if 'instrument' not in rv:
            raise ValueError('clean RV data require instrument labels')
        reference = {key: rv[key] for key in _GAIA_CLOCK if key in rv}
        validate_rvs(rv, reference, rv.get('jitter_kms', 0.))
        if al is not None or windows is not None:
            _check_reference(_GAIA_CLOCK, reference)
        velocity.update(status='available', origin=rv['source'], observations=len(rv['t_day']),
                        component=rv['component'], time_reference=reference)
    pairs = dict(status='not_supplied')
    if paired_rv is not None:
        if _source_identifier(paired_rv.get('source_id')) != sid:
            raise ValueError('paired RV source_id does not match the requested Gaia source')
        clock = _GAIA_CLOCK if al is not None or windows is not None else None
        profile = PairedRVProfile(paired_rv, time_reference=clock)
        pairs.update(status='available', origin=profile.source, observations=len(profile.time_days),
                     components=profile.components, time_reference=profile.time_reference,
                     component_order=profile.component_order,
                     covariance_provenance=profile.covariance_provenance,
                     covariance_model='one supplied 2 by 2 block per epoch, independent epochs',
                     calibration_status=paired_rv['calibration_status'],
                     geometry_correction_status=paired_rv.get('geometry_correction_status'))
    source = dict(source_id=sid, astrometry=al, windows=windows, rv=rv, paired_rv=paired_rv,
                  products=dict(epoch_astrometry=ast, epoch_image=image, rv=velocity, paired_rv=pairs))
    if native_centroid_input is not None and windows is not None:
        source['native_centroid_input'] = native_centroid_input
    return source


def _inconclusive(provenance, reason, **details):
    return dict(provenance, route=None, cascade_stage='inconclusive', reason=reason,
                fit=None, supported_periods_days=(), **details)


def _window_evidence(windows, response_members=None):
    """Describe the responses used and the scope of the conditional CCD fit."""
    if response_members is None:
        response_members = (dict(label='fixed_response', lsf_model=windows['lsf_model']),)
    responses = []
    for member in response_members:
        model = member.get('lsf_model')
        model = model if isinstance(model, dict) else {}
        # Perturbed ensemble responses carry the parent calibration separately.
        origin = member.get('provenance')
        metadata = origin if isinstance(origin, dict) else {}
        responses.append(dict(label=member['label'], kind=model.get('kind'),
                              calibration_id=model.get('calibration_id', metadata.get('data_sha256')),
                              provenance=model.get('calibration_provenance', metadata.get('provenance', origin)),
                              status=member.get('status')))
    result = dict(epoch_astrometry_role='ccd_times_and_geometry_only',
                  light_status='ccd_conditional', responses=tuple(responses))
    if windows.get('transit_noise') is not None:
        result['transit_noise'] = {key: windows['transit_noise'][key]
                                   for key in ('sigma_mas', 'calibration_id', 'provenance')}
    return result


def _fit_paired_source(al, pairs, inner_orbit, blend_suspected, provenance, fit_options):
    from gaiamock3plus import fit_orbits

    timing = (dict(eclipse=inner_orbit) if isinstance(inner_orbit, EclipseEphemeris) else
              dict(anchors=(inner_orbit,)) if inner_orbit is not None else {})
    try:
        result = fit_orbits(al, paired_rv=pairs, n_orbits=1 if inner_orbit is None else 2,
                            **timing, **fit_options)
    except InsufficientPairedOrbitData as error:
        return _inconclusive(provenance | dict(used_products=()),
                             'insufficient_paired_orbit_data', detail=str(error))
    assessments = result['details']['period_assessment']
    blended_al = al is not None and blend_suspected
    supported = tuple(p['reported_period_days'] for p in assessments
                      if p['reported_period_days'] is not None and not blended_al)
    components = provenance['products']['paired_rv']['components']
    return dict(result, **provenance,
                cascade_stage='outer_orbit_candidate' if supported else 'inconclusive',
                orbit_status=result['status'], supported_periods_days=supported,
                period_assessments=assessments, second_status='not_assessed',
                source_status='blend_unchecked' if blended_al else 'association_requires_evidence',
                reference_component=f'barycentre of {components[0]} and {components[1]}')


def _fit_configured_windows(source, windows, window_model, max_orbits, window_options, fit_options):
    from gaiamock3plus import fit_orbits

    orbit_count, velocity_name = {'bound': (2, None), 'joint_rv': (1, 'rv'),
                                  'paired_rv': (2, 'paired_rv')}[window_model]
    if orbit_count > max_orbits:
        raise ValueError(f'window_model={window_model!r} needs max_orbits=2')
    provenance = dict(source_id=str(source['source_id']), products=source['products'], used_products=())
    if windows is None:
        return _inconclusive(provenance, 'image_product_unavailable')
    if velocity_name is not None and source.get(velocity_name) is None:
        return _inconclusive(provenance, f'{velocity_name}_product_unavailable')
    if not window_options:
        return _inconclusive(provenance, 'window_model_configuration_required')
    if windows.get('lsf_model') is None:
        return _inconclusive(provenance, 'window_response_required')
    velocities = {} if velocity_name is None else {velocity_name: source[velocity_name]}
    try:
        native = fit_orbits(windows=windows, n_orbits=orbit_count, window_model=window_model,
                            window_options=window_options, **velocities, **fit_options)
    except InsufficientPairedOrbitData as error:
        return _inconclusive(provenance, 'insufficient_paired_orbit_data', detail=str(error))
    provenance['used_products'] = ('epoch_image', *velocities)
    if native['status'] == 'no_localized_rv_start':
        provenance['used_products'] = ('paired_rv',)
    else:
        provenance['window_evidence'] = _window_evidence(windows)
    # This comparison conditions on a proposed scene or a bound system.
    # Success alone does not establish orbital multiplicity or host identity.
    return dict(native, **provenance, cascade_stage='inconclusive', orbit_status=native['status'],
                supported_periods_days=(), period_assessments=(),
                second_status='not_assessed', source_status='window_scene_conditional')


def fit_gaia_source(source, *, method='auto', blend_suspected=False, max_orbits=2,
                    window_options=None, window_model='scene', inner_orbit=None,
                    multipeak_options=None, **fit_options):
    """Compare motion with the available products from ``load_gaia_source``.

    Auto uses the along-scan positions and any clean RVs or velocity pairs.
    With pairs the search tests one common-motion period. Supply an Orbit or
    EclipseEphemeris as inner_orbit to supply inner timing independently.
    For visit-binned AL alone, the anchored search compares an added outer
    orbit with inner-only, outer-only, trend and scan-angle alternatives.
    Use method='astrometry' to request this comparison when RVs are present.
    Auto switches to the CCD scene for a suspected blend with usable windows
    and scene proposals, or when configured windows are the only usable input.
    CCD and centroid likelihoods are never combined here. Choose window_model
    'bound', 'joint_rv' or 'paired_rv' explicitly for a conditional physical
    fit. Use the same window options as fit_orbits. Supply a fixed instrument
    response in window_options['lsf_model'] or, for a scene, use responses or
    calibration to evaluate response alternatives.

    Use method='multipeak' with multipeak_options for the conditional WC2
    centroid comparison. It derives one AL measurement per visit from the
    supplied two-star scene and never fits the same visit a second time.
    """
    if method not in ('auto', 'astrometry', 'windows', 'rv', 'multipeak'):
        raise ValueError('method must be auto, astrometry, windows, rv or multipeak')
    if not isinstance(max_orbits, Integral) or isinstance(max_orbits, bool) or max_orbits not in (1, 2):
        raise ValueError('max_orbits must be 1 or 2')
    if window_model not in ('scene', 'bound', 'joint_rv', 'paired_rv'):
        raise ValueError('choose scene, bound, joint_rv or paired_rv for window_model')
    if inner_orbit is not None:
        if not isinstance(inner_orbit, (Orbit, EclipseEphemeris)):
            raise TypeError('inner_orbit must be Orbit or EclipseEphemeris')
        if method not in ('auto', 'astrometry') or window_model != 'scene' or max_orbits != 2:
            raise ValueError('inner_orbit needs auto or astrometry with AL positions and max_orbits=2')
    al, windows, rv = (source[key] for key in ('astrometry', 'windows', 'rv'))
    pairs = source.get('paired_rv')
    _require_one_velocity_series(rv, pairs)
    if method == 'multipeak':
        from gaiamock3plus.sample_fit.dr4_multipeak import measure_wc2_multipeak

        if multipeak_options is None:
            raise ValueError('method=multipeak requires multipeak_options')
        if window_options is not None or window_model != 'scene' or rv is not None or pairs is not None:
            raise ValueError('method=multipeak is a conditional astrometry-only fit')
        provenance = dict(source_id=str(source['source_id']), products=source['products'], used_products=())
        if al is None:
            al = source.get('native_centroid_input')
        if al is None or windows is None:
            return _inconclusive(provenance, 'multipeak_requires_native_images_and_astrometry')
        positions, report = measure_wc2_multipeak(al, windows, **multipeak_options)
        provenance['multipeak'] = report
        if report['include_multipeak'] and not report['multipeak_visits']:
            return _inconclusive(provenance, 'no_usable_multipeak_visits', astrometry=positions)
        if not len(positions['transit_id']):
            return _inconclusive(provenance, 'no_usable_clean_visits', astrometry=positions)
        result = fit_system(astrometry=positions, source_id=source['source_id'],
                            max_orbits=max_orbits, **fit_options)
        provenance['used_products'] = ('epoch_image', 'epoch_astrometry')
        return dict(result, **provenance, astrometry=positions, route='wc2_multipeak',
                    conditional_periods_days=result['supported_periods_days'], supported_periods_days=(),
                    cascade_stage='inconclusive', source_status='window_scene_conditional')
    if multipeak_options is not None:
        raise ValueError('multipeak_options require method=multipeak')
    window_options = dict(window_options or {})
    response = window_options.pop('lsf_model', None)
    if windows is not None and response is not None:
        windows = dict(windows, lsf_model=response)
    if window_model != 'scene':
        if method not in ('auto', 'windows'):
            raise ValueError('the configured window fit needs method=auto or windows')
        return _fit_configured_windows(source, windows, window_model, max_orbits, window_options, fit_options)
    window_reason = None
    if windows is None:
        window_reason = 'image_product_unavailable'
    elif window_options.get('scene_proposals') is None and (blend_suspected or windows.get('nu') is None):
        window_reason = 'window_scene_configuration_required'
    elif (windows.get('lsf_model') is None
          and not any(window_options.get(key) is not None for key in ('responses', 'calibration'))):
        window_reason = 'window_response_required'
    wants_windows = method == 'windows' or (method == 'auto' and
                                            (blend_suspected or (al is None and rv is None and pairs is None)))
    use_windows = wants_windows and window_reason is None
    if use_windows or method == 'windows':
        inputs = dict(windows=windows if use_windows else None)
    else:
        inputs = dict(astrometry=al if method != 'rv' else None,
                      rv=rv if method != 'astrometry' else None,
                      paired_rv=pairs if method != 'astrometry' else None)
    used = tuple(product for name, product in (
        ('astrometry', 'epoch_astrometry'), ('windows', 'epoch_image'), ('rv', 'rv'),
        ('paired_rv', 'paired_rv'),
    ) if inputs.get(name) is not None)
    provenance = dict(source_id=str(source['source_id']), products=source['products'], used_products=used)
    if wants_windows and window_reason is not None:
        provenance['window_routing_reason'] = window_reason
    if inner_orbit is not None:
        unused = provenance | dict(used_products=())
        if inputs.get('astrometry') is None:
            reason = 'inner_orbit_requires_al_and_paired_rv' if pairs is not None else 'inner_orbit_requires_al'
            return _inconclusive(unused, reason)
        if inputs.get('rv') is not None:
            return _inconclusive(unused, 'inner_orbit_scalar_rv_not_supported')
        if inputs.get('paired_rv') is None:
            from gaiamock3plus.sample_fit.anchored_source import fit_anchored_centroids

            if not al['binned']:
                return _inconclusive(unused, 'inner_orbit_requires_visit_binned_al')
            result = fit_anchored_centroids(al, inner_orbit, blend_suspected=blend_suspected,
                                            **fit_options)
            return dict(result, **provenance)
    if not used:
        reason = 'no_usable_products' if method == 'auto' else 'requested_product_unavailable'
        return _inconclusive(provenance, reason)
    if inputs.pop('paired_rv', None) is not None:
        return _fit_paired_source(inputs['astrometry'], pairs, inner_orbit, blend_suspected,
                                  provenance, fit_options)
    result = fit_system(**inputs, source_id=source['source_id'], blend_suspected=blend_suspected,
                        max_orbits=max_orbits, window_options=window_options if use_windows else None,
                        **fit_options)
    stage = 'inconclusive'
    if use_windows:
        native = result['diagnostics']['native']
        provenance['window_evidence'] = _window_evidence(windows, native['details']['response_members'])
    if not use_windows and result['source_status'] != 'blend_unchecked':
        stage = {
            'one_orbit_supported': 'binary_orbit',
            'two_orbits_supported': 'two_orbit_candidate',
            'trend_without_localized_orbit': 'acceleration',
        }.get(result['orbit_status'], stage)
        if (result['selected_model'] == 'baseline' and result['orbit_status'] == 'no_localized_orbit'
                and result['second_status'] != 'search_unresolved'):
            stage = 'single_star'
    return dict(result, **provenance, cascade_stage=stage)

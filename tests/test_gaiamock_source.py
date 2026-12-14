"""Exercise the source workflow with public or synthetic native tables."""

import os
from dataclasses import replace
from pathlib import Path

from astropy.table import Table
import numpy as np
import pytest

from gaiamock3plus import CompanionEvidence, assess_companion, fit_gaia_source, load_gaia_source
from gaiamock3plus.gaiamock_orbits import Orbit, eclipse_mask
from gaiamock3plus.gaiamock_samples import lsf_model
from gaiamock3plus.orbit_examples import compact_example, sky_and_velocity
from gaiamock3plus.sample_fit.empirical_lsf import load_calibration
from gaiamock3plus.sample_fit.paired_rv import PairedRVProfile
from test_epoch_image import MockDataLink, arguments, native_rows
from test_gaiamock_observations import REFERENCE_NS, SOURCE_ID, native_table
from test_joint_paired_orbits import eclipse_case, projected_orbit
from test_paired_orbits import keplerian_motion, synthetic_pairs


def _native_centroids(data):
    """Package independent synthetic visits as native-shaped tables."""
    n = len(data.t_ast_yr)
    times = REFERENCE_NS + np.rint(data.t_ast_yr * 31_557_600 * 1e9).astype(np.int64)
    repeat_ccds = lambda values: np.repeat(values[:, None], 10, axis=1)
    return Table(dict(
        source_id=np.full(n, SOURCE_ID, dtype=np.int64),
        transit_id=np.arange(n, dtype=np.int64) + 2**57,
        ra0=np.full(n, 150.), dec0=np.full(n, 20.),
        obs_time_tcb=repeat_ccds(times), obs_time_bary_corr=np.zeros(n),
        scan_pos_angle=repeat_ccds(np.rad2deg(data.psi)), parallax_factor_al=data.plx_factor,
        centroid_pos_al=repeat_ccds(data.ast_obs), centroid_pos_error_al=repeat_ccds(data.ast_err * 3),
        used_by_agis_al=np.tile([False] + [True] * 9, (n, 1)),
        ccd_proc_flags=np.zeros((n, 10), dtype=np.int16),
    ))


def test_missing_unrequested_and_rejected_products_remain_distinct():
    client = MockDataLink(dict(EPOCH_IMAGE=[]))
    unusable = native_table()
    unusable['used_by_agis_al'][:] = False
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=unusable,
                              fetch=('EPOCH_IMAGE',), client=client)
    products = source['products']
    assert products['epoch_astrometry']['status'] == 'unusable'
    assert products['epoch_astrometry']['rows'] == 2
    assert len(products['epoch_astrometry']['outcomes']) == 2
    assert products['epoch_image']['status'] == 'missing'
    assert products['epoch_image']['reason'] == 'empty_response'
    assert products['rv']['status'] == 'not_supplied'
    assert products['paired_rv']['status'] == 'not_supplied'
    assert fit_gaia_source(source)['cascade_stage'] == 'inconclusive'
    missing = load_gaia_source(SOURCE_ID + 2, epoch_astrometry=unusable)
    assert missing['products']['epoch_astrometry']['reason'] == 'no_rows_for_source'
    assert missing['products']['epoch_image']['status'] == 'not_requested'


def test_source_report_preserves_centroid_noise_settings():
    source = load_gaia_source(
        SOURCE_ID, epoch_astrometry=native_table(),
        astrometry_options=dict(shared_visit_error_mas=.25, add_agis_excess_noise=True),
    )
    report = fit_gaia_source(source, method='windows')
    product = report['products']['epoch_astrometry']
    assert product['observations'] == 2
    assert product['retained_ccds'] == 12
    assert product['binned'] is True
    assert product['noise_model'] == source['astrometry']['metadata']['error_model']
    assert product['shared_visit_error_mas'] == .25
    assert product['includes_agis_source_excess_noise'] is True
    assert not report['used_products']


def test_images_keep_geometry_and_configuration_outcomes():
    image, geometry = native_rows(source_id=SOURCE_ID)
    ast = native_table()[:1]
    for name in geometry:
        ast[name][0] = geometry[name]
    images = Table(rows=[image])
    blocked = load_gaia_source(SOURCE_ID, epoch_image=images)
    assert blocked['products']['epoch_image']['status'] == 'blocked'
    no_config = load_gaia_source(SOURCE_ID, epoch_image=images, epoch_astrometry=ast)
    assert no_config['products']['epoch_image']['status'] == 'needs_configuration'
    client = MockDataLink(dict(EPOCH_ASTROMETRY=ast, EPOCH_IMAGE=images))
    source = load_gaia_source(SOURCE_ID, fetch=('EPOCH_ASTROMETRY', 'EPOCH_IMAGE'), client=client,
                              image_options=arguments())
    assert source['products']['epoch_image']['observations'] == 8
    assert source['products']['epoch_image']['origin'] == 'Gaia DR4 DataLink'
    assert source['products']['epoch_image']['samples_per_window'] == 18
    assert source['products']['epoch_image']['final_dr4_validated'] is False
    assert np.all(source['windows']['transit_id'] == image['transit_id'])
    result = fit_gaia_source(source, method='windows')
    assert result['reason'] == 'requested_product_unavailable'
    assert result['window_routing_reason'] == 'window_scene_configuration_required'

    image['g_class'] = 1
    unsupported = load_gaia_source(SOURCE_ID, epoch_astrometry=ast, epoch_image=Table(rows=[image]),
                                   image_options=arguments())
    assert unsupported['products']['epoch_image']['status'] == 'unusable'
    assert unsupported['products']['epoch_image']['outcomes'][0]['reason'] == 'unsupported_window_class'


def test_blend_routing_uses_only_the_samples_or_flags_centroid_fallback(monkeypatch):
    from gaiamock3plus import gaiamock_source

    image, geometry = native_rows(source_id=SOURCE_ID)
    ast = native_table()[:1]
    for name in geometry:
        ast[name][0] = geometry[name]
    _, rv, _ = compact_example(include_rv=True)
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=ast, epoch_image=Table(rows=[image]),
                              rv=dict(rv, source_id=SOURCE_ID), image_options=arguments(colours=(1.5, 1.4)))
    calls = []

    def compare_motion(**inputs):
        calls.append(inputs)
        result = dict(orbit_status='one_orbit_supported', route='sample_or_centroid',
                      source_status='blend_unchecked', selected_model='one_orbit')
        if 'windows' in inputs:
            members = [dict(label='supplied_lsf', lsf_model=inputs['windows']['lsf_model'],
                            status='provisional_scene_orbit')]
            result['diagnostics'] = dict(native=dict(details=dict(response_members=members)))
        return result

    monkeypatch.setattr(gaiamock_source, 'fit_system', compare_motion)
    options = dict(scene_proposals=[{
        'source_ids': ['target', 'neighbor'], 'nu': [1.5, 1.4], 'mean': [30., 40.],
    }])
    response = lsf_model('colour', n_modes=0)
    report = fit_gaia_source(source, blend_suspected=True, window_options=dict(options, lsf_model=response))
    assert report['used_products'] == ('epoch_image',)
    assert 'astrometry' not in calls[0] and 'rv' not in calls[0]
    assert calls[0]['windows']['lsf_model'] is response
    assert 'lsf_model' not in source['windows']
    assert report['cascade_stage'] == 'inconclusive'
    assert report['window_evidence']['epoch_astrometry_role'] == 'ccd_times_and_geometry_only'
    assert report['window_evidence']['light_status'] == 'ccd_conditional'
    assert report['window_evidence']['responses'][0]['kind'] == 'colour'

    report = fit_gaia_source(source, blend_suspected=True)
    assert report['used_products'] == ('epoch_astrometry', 'rv')
    assert report['window_routing_reason'] == 'window_scene_configuration_required'
    assert report['cascade_stage'] == 'inconclusive'
    report = fit_gaia_source(source, blend_suspected=True, window_options=options)
    assert report['window_routing_reason'] == 'window_response_required'
    assert report['used_products'] == ('epoch_astrometry', 'rv')
    assert 'window_evidence' not in report


def test_exact_source_id_and_clock_are_required_for_a_join():
    _, rv, _ = compact_example(include_rv=True)
    rv = dict(rv, source_id=SOURCE_ID)
    with pytest.raises(ValueError, match='exact positive int64'):
        load_gaia_source(float(SOURCE_ID), rv=rv)
    with pytest.raises(ValueError, match='does not match'):
        load_gaia_source(SOURCE_ID + 1, rv=rv)
    with pytest.raises(ValueError, match='same declared time reference'):
        load_gaia_source(SOURCE_ID, epoch_astrometry=native_table(), rv=dict(rv, time_scale='TDB'))
    assert load_gaia_source(str(SOURCE_ID), rv=rv)['products']['rv']['status'] == 'available'


@pytest.mark.parametrize('astrometric_signal', [True, False])
def test_paired_source_recovery_and_companion_gate(astrometric_signal):
    data, pairs, eclipse, truth, beta = eclipse_case(outer_a=3.1 if astrometric_signal else 0.)
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=_native_centroids(data),
                              paired_rv=dict(pairs, source_id=str(SOURCE_ID)))
    product = source['products']['paired_rv']
    assert product['observations'] == len(pairs['t_day'])
    assert product['components'] == pairs['components']
    system = fit_gaia_source(source, inner_orbit=eclipse, period_bounds=(190., 1600.),
                            search_options=dict(max_grid_size=220, n_period_starts=4, tail_checks=3))
    assert system['used_products'] == ('epoch_astrometry', 'paired_rv')
    assert system['route'] == 'along_scan_paired_rv'
    assert system['cascade_stage'] == 'outer_orbit_candidate'
    assert system['supported_periods_days'] == pytest.approx((truth[0],), abs=6.)
    assert system['fit']['mass_fraction'] == pytest.approx(beta, abs=.001)
    assert system['fit']['astrometry']['inner_orbit'] == eclipse.native_orbit()
    assert (system['fit']['outer_photocenter'] is not None) == astrometric_signal
    evidence = CompanionEvidence(
        source_id=SOURCE_ID, pair=(system['reference_component'], 'tertiary'),
        period_days=(558., 578.), companion_mass_msun=(.49, .57),
        reference_absolute_g_mag=(6.22, 6.38), g_light_fraction=(0., .01),
        mass_provenance='synthetic external dynamical interval',
        light_provenance='synthetic independent G-band limit',
        association_verified=True, light_kind='upper_limit', light_status='validated_independent')
    comparison = assess_companion(system, evidence, dwarf_dimming_mag=.65)
    if astrometric_signal:
        assert comparison['status'] == 'both_ordinary_models_excluded'
        luminous = replace(evidence, g_light_fraction=(.08, .12), light_kind='measurement')
        assert assess_companion(system, luminous, dwarf_dimming_mag=.65)['status'] == 'ordinary_models_not_excluded'
        misidentified = replace(evidence, pair=(pairs['components'][0], 'tertiary'))
        rejected = assess_companion(system, misidentified, dwarf_dimming_mag=.65)
        assert 'reference_component_mismatch' in rejected['reasons']
    else:
        assert comparison['status'] == 'withheld'
        assert 'shared_motion_not_supported_in_both_observables' in comparison['reasons']


def test_paired_source_checks_identity_clock_and_insufficient_data():
    _, pairs, eclipse, _, _ = eclipse_case()
    pairs = dict(pairs, source_id=SOURCE_ID)
    with pytest.raises(ValueError, match='does not match'):
        load_gaia_source(SOURCE_ID + 1, paired_rv=pairs)
    with pytest.raises(ValueError, match='exact reference epoch'):
        load_gaia_source(SOURCE_ID, epoch_astrometry=native_table(),
                         paired_rv=dict(pairs, time_scale='TDB'))
    with pytest.raises(ValueError, match='choose either'):
        load_gaia_source(SOURCE_ID, rv={}, paired_rv=pairs)
    short = dict(pairs, **{key: pairs[key][:3] for key in ('t_day', 'rv_kms', 'covariance_kms2', 'instrument')})
    source = load_gaia_source(SOURCE_ID, paired_rv=short)
    assert fit_gaia_source(source, method='rv')['reason'] == 'insufficient_paired_orbit_data'
    assert fit_gaia_source(source, inner_orbit=eclipse)['reason'] == 'inner_orbit_requires_al_and_paired_rv'
    assert fit_gaia_source(source, window_model='paired_rv')['reason'] == 'image_product_unavailable'


@pytest.mark.parametrize('outer_a,inner_a,expected_model', [
    (3.1, .45, 'outer_and_inner'),
    (0., .45, 'inner_only'),
    (3.1, 0., 'outer_only'),
])
def test_anchored_source_eclipse_and_outer_only_rivals(outer_a, inner_a, expected_model):
    data, _, eclipse, truth, _ = eclipse_case(outer_a=outer_a, inner_a=inner_a)
    eclipse = replace(eclipse, covariance=np.diag([.00025**2, .003**2]))
    keep = eclipse_mask(data, eclipse, exposure_days=4.42/86400)
    assert (~keep).sum() >= 3
    contaminated = replace(data, ast_obs=data.ast_obs + 500.*(~keep))
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=_native_centroids(contaminated))
    result = fit_gaia_source(source, inner_orbit=eclipse, period_bounds=(190., 1600.),
                             search_options=dict(max_grid_size=220, n_period_starts=4, tail_checks=3))
    assert result['used_products'] == ('epoch_astrometry',)
    assert result['selected_model'] == expected_model
    assert result['inner_timing']['supplied'] is eclipse
    assert result['inner_timing']['period_origin'] == 'external'
    assert result['inner_timing']['al_photocentre_status'] == ('candidate' if inner_a else 'unresolved')
    assert result['supported_periods_days'] == (pytest.approx((truth[0],), abs=10.) if outer_a else ())
    np.testing.assert_array_equal(result['diagnostics']['retained_visit_mask'], keep)
    for model in result['models'].values():
        if model['fit'] is not None:
            np.testing.assert_array_equal(model['fit'].mask, keep)
    if outer_a:
        assessment, = result['period_assessments']
        assert assessment['al_support'] == 'candidate'
        assert assessment['rv_support'] == 'omitted'
        assert assessment['phase_coverage_by_observable']['al']['cycles'] > 3.
        assert result['fit'].covariance.shape[0] > 5


def test_anchored_source_preserves_an_eccentric_anchor_and_withholds_the_outer_partial_arc():
    rng = np.random.default_rng(7151)
    data, _, _, _, _ = eclipse_case(outer_a=0., inner_a=0.)
    t = rng.uniform(-650., 650., len(data.t_ast_yr))
    psi = data.psi
    pf = np.sin(2*np.pi*t/365.25)*np.sin(psi) + .5*np.cos(2*np.pi*t/365.25)*np.cos(psi)
    inner = Orbit(24., .25, 15.)
    outer = Orbit(2090., .20, 60.)
    inner_al = projected_orbit(t, psi, inner.period_days, inner.eccentricity, inner.tp_days,
                              .45, 1.34, .3, .4)
    outer_al = projected_orbit(t, psi, outer.period_days, outer.eccentricity, outer.tp_days,
                              9., .68, .7, .3)
    sky = np.sin(psi)*(.7+2.*t/365.25) + np.cos(psi)*(-1.3-4.*t/365.25) + 10.*pf
    short = replace(data, t_ast_yr=t/365.25, plx_factor=pf,
                    ast_obs=sky+inner_al+outer_al+rng.normal(0., .09, len(t)))
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=_native_centroids(short))
    result = fit_gaia_source(source, method='astrometry', inner_orbit=inner, period_bounds=(850., 3500.),
                             search_options=dict(max_grid_size=220, n_period_starts=4, tail_checks=3))
    assert result['supported_periods_days'] == ()
    assert result['inner_timing']['fitted'] == inner
    assert result['orbit_status'] in ('trend_without_localized_orbit', 'partial_orbit', 'ambiguous_period')
    outer_assessment, = result['period_assessments']
    assert outer_assessment['phase_coverage_by_observable']['al']['cycles'] < 1.15
    assert 'partial_phase_coverage' in outer_assessment['reasons']


def test_anchored_source_prefers_scan_angle_terms_for_a_binary_with_scan_systematics():
    data, _, eclipse, _, _ = eclipse_case(outer_a=0.)
    scan_bias = .75*np.sin(3*data.psi) - .45*np.cos(5*data.psi)
    biased = replace(data, ast_obs=data.ast_obs+scan_bias)
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=_native_centroids(biased))
    result = fit_gaia_source(source, inner_orbit=eclipse, period_bounds=(190., 1600.),
                             search_options=dict(max_grid_size=220, n_period_starts=4, tail_checks=3))
    assert result['selected_model'] == 'inner_and_scan_angle'
    assert result['inner_timing']['al_photocentre_status'] == 'candidate'
    assert result['supported_periods_days'] == ()


def test_anchored_source_withholds_trend_when_scan_angle_rivals_are_unidentifiable():
    data, _, eclipse, _, _ = eclipse_case(outer_a=0., inner_a=0.)
    angle = np.resize([.30, .70, 1.90, 3.20], len(data.t_ast_yr))
    time = data.t_ast_yr
    obs = 10. * data.plx_factor
    obs += (.7 + 2. * time + 6. * time**2) * np.sin(angle)
    obs += (-1.3 - 4. * time) * np.cos(angle)
    obs += np.random.default_rng(31).normal(0., data.ast_err)
    limited = replace(data, psi=angle, ast_obs=obs)
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=_native_centroids(limited))
    options = dict(inner_orbit=eclipse, period_bounds=(190., 1600.),
                   search_options=dict(max_grid_size=220, n_period_starts=4, tail_checks=3))
    without_scan = fit_gaia_source(source, check_scan_angle=False, **options)
    assert without_scan['cascade_stage'] == 'acceleration'
    result = fit_gaia_source(source, **options)
    assert result['selected_model'] == 'acceleration'
    assert 'scan_angle' in result['diagnostics']['unresolved_models']
    assert result['cascade_stage'] == 'inconclusive'
    assert result['orbit_status'] == 'model_comparison_unresolved'
    assert result['supported_periods_days'] == ()


def test_anchored_source_requires_binned_al_and_refuses_implicit_scalar_rv():
    data, _, eclipse, _, _ = eclipse_case()
    table = _native_centroids(data)
    unbinned = load_gaia_source(SOURCE_ID, epoch_astrometry=table, astrometry_options=dict(binned=False))
    assert fit_gaia_source(unbinned, inner_orbit=eclipse)['reason'] == 'inner_orbit_requires_visit_binned_al'
    _, rv, _ = compact_example(include_rv=True)
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=table, rv=dict(rv, source_id=SOURCE_ID))
    assert fit_gaia_source(source, inner_orbit=eclipse)['reason'] == 'inner_orbit_scalar_rv_not_supported'
    with pytest.raises(ValueError, match='outer period range'):
        fit_gaia_source(source, method='astrometry', inner_orbit=eclipse, period_bounds=(1., 3.))


def test_source_refuses_missing_covariance_or_misassigned_epoch_components():
    _, pairs, _, _, _ = eclipse_case()
    pairs = dict(pairs, source_id=SOURCE_ID)
    missing = dict(pairs)
    del missing['covariance_kms2']
    with pytest.raises(ValueError, match='require covariance_kms2'):
        load_gaia_source(SOURCE_ID, paired_rv=missing)
    order = np.tile(pairs['components'], (len(pairs['t_day']), 1))
    order[3] = order[3, ::-1]
    with pytest.raises(ValueError, match='row 4 disagrees'):
        load_gaia_source(SOURCE_ID, paired_rv=dict(pairs, epoch_components=order))
    order[3] = ('', pairs['components'][1])
    with pytest.raises(ValueError, match='row 4 disagrees'):
        load_gaia_source(SOURCE_ID, paired_rv=dict(pairs, epoch_components=order))
    survey_pairs = dict(pairs, source='gaia_rvs', calibration_status='verified')
    with pytest.raises(ValueError, match='positional wavelength registration'):
        load_gaia_source(SOURCE_ID, paired_rv=survey_pairs)


def test_hot_velocity_and_cool_pair_remain_separate(record_property):
    sid = '6000000000000000731'
    outer_period, inner_period = 731., 91.7
    _, hot, truth = compact_example((outer_period,), (0.,), (.23,), include_rv=True)
    hot = dict(hot, source_id=sid, component='hot star')
    rng = np.random.default_rng(4139)
    dates = np.sort(rng.uniform(-1080., 1080., 60))
    outer = truth['orbits'][0] | {'axis': 1.}
    _, _, _, rate = sky_and_velocity(dates, **outer)
    scale = (2*np.pi/outer_period * np.sin(outer['inclination'])
             / np.sqrt(1.-outer['eccentricity']**2))
    outer_shape = rate/scale
    inner_shape = keplerian_motion(dates, inner_period, .19, 14., amplitude=1.)
    block = np.array([[.25**2, .015], [.015, .28**2]])
    cool = -4.*outer_shape[:, None] + inner_shape[:, None]*np.array([16., -18.]) + [31.4, 31.8]
    cool += rng.multivariate_normal(np.zeros(2), block, size=len(dates))
    names = ('cool A', 'cool B')
    metadata = {key: hot[key] for key in ('source', 'time_scale', 'reference_epoch_jd',
                                         'velocity_frame', 'calibration_status', 'contamination_status')}
    pairs = dict(metadata, source_id=sid, t_day=dates, rv_kms=cool, components=names,
                 covariance_kms2=np.tile(block, (len(dates), 1, 1)),
                 covariance_provenance='known generating covariance',
                 instrument=['cool arm']*len(dates), epoch_components=np.tile(names, (len(dates), 1)))
    hot_source = load_gaia_source(sid, rv=hot)
    cool_source = load_gaia_source(sid, paired_rv=pairs)
    with pytest.raises(ValueError, match='choose either'):
        load_gaia_source(sid, rv=hot, paired_rv=pairs)
    mixed_source = dict(cool_source, rv=hot, products=dict(cool_source['products'],
                        rv=hot_source['products']['rv']))
    with pytest.raises(ValueError, match='choose either'):
        fit_gaia_source(mixed_source, method='rv', period_bounds=(350., 1300.))

    blend = dict(metadata, source_id=sid, t_day=dates, rv_kms=cool @ [.6, .4],
                 sigma_kms=np.full(len(dates), np.sqrt(np.array([.6, .4]) @ block @ [.6, .4])),
                 component='unresolved cool light', contamination_status='blended',
                 instrument=pairs['instrument'])
    with pytest.raises(ValueError, match='clean, identified'):
        load_gaia_source(sid, rv=blend)

    hot_fit = fit_gaia_source(hot_source, method='rv', max_orbits=1, period_bounds=(350., 1300.))
    assert hot_fit['used_products'] == ('rv',)
    assert hot_fit['supported_periods_days'] == pytest.approx((outer_period,), abs=6.)
    assert hot_fit['period_assessments'][0]['al_support'] != 'candidate'
    assert hot_fit['fit'].predicted_al_mas.size == 0
    cool_fit = fit_gaia_source(cool_source, method='rv', period_bounds=(350., 1300.))
    assert cool_fit['used_products'] == ('paired_rv',)
    assert cool_fit['supported_periods_days'] == pytest.approx((outer_period,), abs=6.)
    assert cool_fit['fit'].get('outer_photocenter') is None

    phase_fit = PairedRVProfile(pairs).fit_phase_basis(
        inner_shape, outer_shape[:, None], basis_provenance='supplied generating inner and outer ephemerides')
    assert phase_fit['status'] == 'fit'
    assert phase_fit['semiamplitudes_kms'] == pytest.approx((16., 18.), abs=.16)
    assert phase_fit['common_coefficients'] == pytest.approx((-4.,), abs=.15)
    record_property('hot_outer_period_days', hot_fit['supported_periods_days'][0])
    record_property('cool_common_period_days', cool_fit['supported_periods_days'][0])
    record_property('cool_inner_semiamplitudes_kms', phase_fit['semiamplitudes_kms'].tolist())


def test_forecast_scans_and_independent_pairs_keep_a_weak_sky_fit_conditional():
    period = 724.
    data, _, truth = compact_example((period,), (.018,), (.32,), g=15.4, schedule='south', seed=639)
    rng = np.random.default_rng(4985)
    days = np.sort(rng.uniform(-1000., 1050., 49))
    _, _, _, depth_rate = sky_and_velocity(days, **(truth['orbits'][0] | {'axis': 1.}))
    pairs, _ = synthetic_pairs(days, 400.*depth_rate, seed=111)
    pairs = dict(pairs, source_id=SOURCE_ID, covariance_provenance='known generating pair covariance',
                 epoch_components=np.tile(pairs['components'], (len(days), 1)))
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=_native_centroids(data), paired_rv=pairs)
    options = dict(period_bounds=(250., 1500.),
                   search_options=dict(max_grid_size=220, n_period_starts=4, tail_checks=3))
    result = fit_gaia_source(source, **options)
    report = result['products']['paired_rv']
    assert report['component_order'] == 'matched_epoch_labels'
    assert report['covariance_provenance'] == pairs['covariance_provenance']
    assert report['calibration_status'] == 'declared_simulation'
    support = result['period_assessments'][0]['support_by_observable']
    assert support['rv']['status'] == 'candidate'
    assert support['al']['status'] == 'weak_signal'
    assert result['fit']['outer_photocenter'] is None
    rv_only = fit_gaia_source(source, method='rv', **options)
    assert rv_only['used_products'] == ('paired_rv',)
    assert rv_only['supported_periods_days'] == pytest.approx((period,), abs=18.)
    assert 'astrometry' not in rv_only['fit']


@pytest.mark.parametrize('rv_start', [True, False])
def test_configured_window_fit_uses_pairs_and_no_centroids(monkeypatch, rv_start):
    import gaiamock3plus

    image, geometry = native_rows(source_id=SOURCE_ID, wc2=True)
    ast = native_table()[:1]
    for name in geometry:
        ast[name][0] = geometry[name]
    _, pairs, _, _, _ = eclipse_case()
    pairs = dict(pairs, source_id=SOURCE_ID)
    source = load_gaia_source(SOURCE_ID, epoch_image=Table(rows=[image]), epoch_astrometry=ast,
                              paired_rv=pairs, image_options=arguments(window_class='wc2'))
    response = load_calibration(Path(__file__).parents[1] / 'src/gaiamock3plus/examples' /
                                'isolated_star_calibration_simulation_v1.npz')['model']
    options = dict(lsf_model=response, period_start='paired_rv')

    def run_fit(**inputs):
        assert inputs['paired_rv'] is pairs and 'astrometry' not in inputs
        assert inputs['windows']['counts'].shape == (8, 1, 12)
        assert inputs['windows']['lsf_model'] is options['lsf_model']
        assert inputs['window_options'] == {'period_start': 'paired_rv'}
        assert inputs['n_orbits'] == 2
        status = 'conditional_joint_fit' if rv_start else 'no_localized_rv_start'
        return dict(route='window_paired_rv', fit={'outer': {'period': 568.}} if rv_start else None,
                    status=status, details={'joint_fit_attempted': rv_start})

    monkeypatch.setattr(gaiamock3plus, 'fit_orbits', run_fit)
    missing = fit_gaia_source(source, window_model='paired_rv',
                              window_options=dict(period_start='paired_rv'))
    assert missing['reason'] == 'window_response_required'
    assert missing['used_products'] == ()
    result = fit_gaia_source(source, window_model='paired_rv', window_options=options)
    assert result['used_products'] == (('epoch_image', 'paired_rv') if rv_start else ('paired_rv',))
    assert result['supported_periods_days'] == ()
    assert result['cascade_stage'] == 'inconclusive'
    assert 'lsf_model' not in source['windows']
    if rv_start:
        fit_response, = result['window_evidence']['responses']
        assert fit_response['calibration_id'] == response['calibration_id']
        assert fit_response['provenance']['kind'] == 'SIMULATION'
        assert result['window_evidence']['light_status'] == 'ccd_conditional'
    else:
        assert 'window_evidence' not in result


@pytest.mark.parametrize('periods,amplitudes,eccentricities,acceleration,expected', [
    ((), (), (), 0., 'single_star'),
    ((), (), (), 1.5, 'acceleration'),
    ((173.,), (1.7,), (.23,), 0., 'binary_orbit'),
    ((83., 1040.), (1.1, 2.7), (.18, .24), 0., 'two_orbit_candidate'),
])
def test_native_synthetic_cascade(periods, amplitudes, eccentricities, acceleration, expected):
    data, _, _ = compact_example(periods, amplitudes, eccentricities)
    extra = acceleration * data.t_ast_yr**2 * np.sin(data.psi)
    table = _native_centroids(replace(data, ast_obs=data.ast_obs + extra))
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=table)
    fit = fit_gaia_source(source, period_bounds=(45., 2600.))
    assert fit['used_products'] == ('epoch_astrometry',)
    assert fit['cascade_stage'] == expected
    assert fit['supported_periods_days'] == pytest.approx(periods, rel=.01)


@pytest.mark.skipif(not os.environ.get('GAIA_DR4_PRERELEASE'), reason='set the official prerelease XML path')
def test_public_gaia4_source_to_orbit():
    source = load_gaia_source(SOURCE_ID, epoch_astrometry=os.environ['GAIA_DR4_PRERELEASE'])
    assert source['products']['epoch_astrometry']['observations'] == 85
    fit = fit_gaia_source(source, period_bounds=(50., 2100.), max_orbits=1)
    assert fit['cascade_stage'] == 'binary_orbit'
    assert fit['supported_periods_days'] == pytest.approx((578.55,), abs=.15)

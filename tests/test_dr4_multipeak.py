"""Run the public WC2 route on a known two-star orbit and native-shaped inputs."""

from astropy.table import Table
import numpy as np
import pytest

from gaiamock3plus.dr4_epoch_image import _REF_FROM_J2010_NS, _NS_PER_YEAR
from gaiamock3plus import fit_gaia_source, load_gaia_source
from gaiamock3plus.orbit_examples import forecast_scans, sky_and_velocity
from gaiamock3plus.sample_fit.dr4_ac_aperture import AcrossScanThroughput
from gaiamock3plus.sample_fit.dr4_faint_response import FaintLineResponse
from test_epoch_image import arguments, native_rows


SIMULATED_SOURCE_ID = 1234567890123456789


def fixture(*, only_flagged=False):
    sid = SIMULATED_SOURCE_ID
    t, angle, pf = forecast_scans()
    keep = np.flatnonzero((2014.82 < t+2017.5) & (t+2017.5 < 2020.0))[::2]
    t, angle, pf = t[keep], angle[keep], pf[keep]
    period = 350.
    x, y, _, _ = sky_and_velocity(t*365.25, period, .2, 48., 1.3, .65, .7, 4.)
    al = x*np.sin(angle) + y*np.cos(angle) + 1.5*pf
    partner = dict(source_id=str(sid+1024), g=20.3, nu_eff=1.48, east_mas=220., north_mas=130.,
                   pmra_mas_yr=0., pmdec_mas_yr=0., parallax_mas=0., provenance="Independent simulation truth")
    profile = FaintLineResponse("wc2")
    throughput = AcrossScanThroughput()
    images, astrometry, flagged = [], [], []
    for i, (time, psi, parallax_factor, center) in enumerate(zip(t, angle, pf, al)):
        image, ast = native_rows(source_id=sid, serial=i, wc2=True)
        # Encode a transit within the released astrometric interval. The
        # CCD times remain independent native TCB samples of the same visit.
        obmt = int((1600 + i*12) * 21600 / 204800e-9)
        tid = np.int64((obmt << 17) | (3 << 12))
        image['transit_id'] = ast['transit_id'] = tid
        ast['obs_time_tcb'][:] = _REF_FROM_J2010_NS + round(time*_NS_PER_YEAR)
        ast['obs_time_bary_corr'] = 0.
        image['scan_pos_angle'][:] = ast['scan_pos_angle'] = np.full(10, np.rad2deg(psi))
        image['parallax_factor_al'] = ast['parallax_factor_al'] = parallax_factor
        ast['nu_eff_used_in_astrometry'] = 1.45
        ast['mu'], ast['ac_rate'] = np.full(10, 983.), 0.
        ast['calculated_pos_ac'] = np.zeros(10)
        ast['centroid_pos_error_al'] = np.full(10, .6)
        ast['used_by_agis_al'] = np.r_[False, False, np.ones(8, bool)]
        ast['multipeak'], ast['blended'] = only_flagged or i % 3 != 0, False
        shift = 4. if ast['multipeak'] else 0.
        ast['centroid_pos_al'][:] = center+shift
        image['sample_pos_al'][:] = center-5.5*58.933
        image['sample_pos_ac'][:] = image['shear_term_ac'][:] = 0.
        image['background'][:] = 1.
        al2 = partner["east_mas"]*np.sin(psi) + partner["north_mas"]*np.cos(psi)
        ac2 = -partner["east_mas"]*np.cos(psi) + partner["north_mas"]*np.sin(psi)
        meta = dict(row=3, ccd=np.arange(2, 10), fov=1, mu=983., year=time+2017.5)
        primary_x = np.broadcast_to((np.arange(12)-5.5)*58.933, (8, 12))
        secondary_x = primary_x + center - al2
        primary = profile.evaluate(primary_x, **meta, nu=1.45, g=17.)
        secondary = profile.evaluate(secondary_x, **meta, nu=partner['nu_eff'], g=partner['g'])
        primary *= throughput.prepare(row=3, ccd=meta['ccd'], fov=1, nu=1.45).fraction(
            primary_x, -1060.8, 1060.8)
        secondary *= throughput.prepare(row=3, ccd=meta['ccd'], fov=1, nu=partner['nu_eff']).fraction(
            secondary_x, -1060.8-ac2, 1060.8-ac2)
        counts = 16000*(primary+10**(-.4*(partner["g"]-17.))*secondary) + 12*4.42
        if ast['multipeak']:
            flagged.append(tid)
            counts[0, 0] += 2500
        # Mark one unusable CCD acquisition without dropping its visit.
        if i == 1:
            image['ccd_acq_flags'][3] = 0x80
        image['af19_samples'][6:] = counts.ravel()
        images.append(image)
        astrometry.append(ast)
    return (load_gaia_source(str(sid), epoch_image=Table(rows=images[::-1]),
                             epoch_astrometry=Table(rows=astrometry),
                             astrometry_options={"min_used_by_agis": 9} if only_flagged else None,
                             image_options=arguments(window_class="wc2", native_apertures=True,
                                                     read_noise_e=4.4, exposure_s=4.42)),
            partner, np.array(flagged), period)


def test_public_multipeak_fit_replaces_flagged_centroids_and_recovers_period():
    source, neighbor, flagged, period = fixture()
    result = fit_gaia_source(source, method="multipeak", max_orbits=1, period_bounds=(60., 1000.),
                             search_options={"backend": "native"},
                             multipeak_options=dict(primary_g=17., neighbor=neighbor,
                                                    visit_errors="isolated_wc2_floor"))
    measured = result["astrometry"]
    report = result["multipeak"]
    assert report["multipeak_visits"] == len(flagged)
    assert len(np.unique(measured["transit_id"])) == len(source["astrometry"]["transit_id"])
    original = dict(zip(source["astrometry"]["transit_id"], source["astrometry"]["ast_obs"]))
    rows = np.isin(measured["transit_id"], flagged)
    changes = [value-original[tid] for tid, value in zip(measured["transit_id"][rows], measured["ast_obs"][rows])]
    assert np.median(changes) == pytest.approx(-4., abs=.65)
    assert result["models"]["one_orbit"]["fit"].orbits[0].period_days == pytest.approx(period, abs=4.)
    assert result["cascade_stage"] == "inconclusive"
    assert result["supported_periods_days"] == ()
    used = [visit for visit in report["visits"] if visit["status"] == "used"]
    reduced, = [visit for visit in used if visit["ccds_used"] == 7]
    assert {"ccd_index": 3, "reason": "missing_ccd_window"} in reduced["ccds"]
    for visit in used:
        formal = visit["formal_visit_error_mas"]
        floor = visit["isolated_star_floor_mas"]
        if visit["multipeak"]:
            assert floor > formal
            assert visit["visit_error_mas"] == floor
        else:
            assert floor is None
            assert visit["visit_error_mas"] == formal

    clean = fit_gaia_source(source, method="multipeak", max_orbits=1, period_bounds=(60., 1000.),
                            search_options={"backend": "native"},
                            multipeak_options=dict(primary_g=17., neighbor=neighbor,
                                                   include_multipeak=False))
    assert clean["multipeak"]["multipeak_visits"] == 0
    for field in ("transit_id", "ast_obs", "ast_err"):
        np.testing.assert_array_equal(clean["astrometry"][field], measured[field][~rows])


def test_multipeak_does_not_require_an_accepted_gaia_visit():
    source, neighbor, flagged, period = fixture(only_flagged=True)
    # The standard AL loader can reject all visits. The CCD route can
    # still use its own four-window test on the native records.
    assert source["products"]["epoch_astrometry"]["status"] == "unusable"
    assert source["astrometry"] is None
    result = fit_gaia_source(source, method="multipeak", max_orbits=1, period_bounds=(60., 1000.),
                             search_options={"backend": "native"},
                             multipeak_options=dict(primary_g=17., neighbor=neighbor))
    assert result["multipeak"]["multipeak_visits"] == len(flagged)
    assert result["models"]["one_orbit"]["fit"].orbits[0].period_days == pytest.approx(period, abs=4.)


def test_multipeak_requires_images_without_falling_back_to_published_centroids():
    source = dict(source_id=str(SIMULATED_SOURCE_ID), astrometry=None, windows=None,
                  rv=None, products={})
    result = fit_gaia_source(source, method="multipeak", multipeak_options={})
    assert result["reason"] == "multipeak_requires_native_images_and_astrometry"
    assert result["used_products"] == ()

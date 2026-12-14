"""Check joint sky and velocity recovery against constructed physical orbits."""
from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import fit_orbits, predict_paired_al, predict_paired_common_rv
from gaiamock3plus.gaiamock_orbits import ALData, EclipseEphemeris, eclipse_mask
from test_paired_orbits import synthetic_pairs
from test_paired_rv import REFERENCE


def eccentric_anomaly(time, period, ecc, tp):
    mean = 2*np.pi*(time-tp)/period
    anomaly = mean.copy()
    for _ in range(18):
        anomaly -= (anomaly-ecc*np.sin(anomaly)-mean)/(1.-ecc*np.cos(anomaly))
    return anomaly


def projected_orbit(time, psi, period, ecc, tp, amplitude, inclination, argument, node):
    anomaly = eccentric_anomaly(time, period, ecc, tp)
    x = np.cos(anomaly)-ecc
    y = np.sqrt(1.-ecc**2)*np.sin(anomaly)
    u = x*np.cos(argument)-y*np.sin(argument)
    v = (x*np.sin(argument)+y*np.cos(argument))*np.cos(inclination)
    north = amplitude*(u*np.cos(node)-v*np.sin(node))
    east = amplitude*(u*np.sin(node)+v*np.cos(node))
    return north*np.cos(psi)+east*np.sin(psi)


def orbital_velocity(time, period, ecc, tp, amplitude, argument):
    anomaly = eccentric_anomaly(time, period, ecc, tp)
    nu = 2*np.arctan2(np.sqrt(1.+ecc)*np.sin(anomaly/2.), np.sqrt(1.-ecc)*np.cos(anomaly/2.))
    return amplitude*(np.cos(nu+argument)+ecc*np.cos(argument))


def eclipse_case(outer_a=3.1, inner_a=.45, outer_k=-4.4, outer_inclination=.88):
    rng = np.random.default_rng(6730)
    period, epoch = 13.37, 3.8
    eclipse = EclipseEphemeris(period, epoch, .52, .47, inclination_deg=86., time_reference=REFERENCE)
    t = np.sort(np.r_[rng.uniform(-950., 950., 68), epoch, epoch+period/2+.244, epoch-.272])
    psi = rng.uniform(0., 2*np.pi, len(t))
    pf = np.sin(2*np.pi*t / 365.25)*np.sin(psi)+.5*np.cos(2*np.pi*t/365.25)*np.cos(psi)
    outer = (568., .28, 20.)
    incl, arg = outer_inclination, .92
    inner_sky = projected_orbit(t, psi, period, 0., eclipse.native_orbit().tp_days,
                                 inner_a, np.radians(86.), 0., .43)
    outer_sky = projected_orbit(t, psi, *outer, outer_a, incl, arg, .39)
    mu = np.sin(psi)*(.7+2.*t/365.25) + np.cos(psi)*(-1.3-4.*t/365.25) + 10.*pf
    al = ALData(t/365.25, psi, pf, mu+inner_sky+outer_sky+rng.normal(0., .09, len(t)),
                np.full(len(t), .09), time_reference=REFERENCE)
    tr = np.sort(rng.uniform(-911., 925., 46))
    rv, beta = synthetic_pairs(tr, orbital_velocity(tr, *outer, outer_k, arg))
    return al, rv, eclipse, outer, beta


def run(al, rv, eclipse=None, bounds=(190., 1600.), **kwargs):
    return fit_orbits(al, paired_rv=rv, n_orbits=1 if eclipse is None else 2, eclipse=eclipse,
                      period_bounds=bounds,
                      search_options={"max_grid_size": 220, "n_period_starts": 4, "tail_checks": 3},
                      **kwargs)


def test_joint_eclipse_mask_and_shared_outer_projection():
    al, rv, eclipse, outer, beta = eclipse_case()
    eclipse = replace(eclipse, covariance=np.diag([.00025**2, .003**2]))
    use = eclipse_mask(al, eclipse, exposure_days=.04)
    assert (~use).sum() >= 3
    contaminated = replace(al, ast_obs=al.ast_obs + 500.*(~use))
    result = run(contaminated, rv, eclipse, exposure_days=.04, paired_profile_periods=[556., 568., 581.])
    assert result["route"] == "along_scan_paired_rv"
    assert result["status"] == "provisional_orbits"
    assessment, = result["details"]["period_assessment"]
    fit = result["fit"]
    np.testing.assert_array_equal(result["details"]["al_mask"], use)
    assert result["details"]["eclipse_timing_covariance_use"] == "mask_only"
    assert fit["n_pairs"] == len(rv["t_day"])
    assert assessment["reported_period_days"] == pytest.approx(outer[0], abs=6.)
    assert fit["mass_fraction"] == pytest.approx(beta, abs=.001)
    assert fit["outer_photocenter"]["a0_mas"] == pytest.approx(3.1, abs=.10)
    assert fit["outer_photocenter"]["inclination_deg"] == pytest.approx(np.degrees(.88), abs=4.)
    assert fit["astrometry"]["conditional_inner_photocenter"]["a0_mas"] == pytest.approx(.45, abs=.12)
    assert fit["chi2"] == pytest.approx(fit["chi2_al"] + fit["chi2_rv"])
    assert fit["degrees_of_freedom"] == use.sum()+len(rv["t_day"])-18
    profile = result["details"]["requested_period_profile"]
    assert profile["reference_check"]["delta_chi2"] == pytest.approx(0., abs=1e-8)
    assert all(point["valid"] and point["chi2"] == pytest.approx(point["chi2_al"]+point["chi2_rv"])
               for point in profile["points"])
    assert np.ptp([point["mass_fraction"] for point in profile["points"]]) > 1e-6
    for baseline in result["details"]["baselines"].values():
        np.testing.assert_array_equal(baseline["astrometry"]["mask"], use)
        assert baseline["astrometry"]["inner_orbit"] == eclipse.native_orbit()
    for model in (fit, *result["details"]["baselines"].values()):
        np.testing.assert_allclose(predict_paired_al(model, al),
                                   model["astrometry"]["predicted_al_mas"], atol=2e-12)

    gaia_id = np.int64(6000000000000000001)
    trimmed = dict(source_id=gaia_id, time_reference=REFERENCE, t_ast_yr=al.t_ast_yr[use],
                   psi=al.psi[use], plx_factor=al.plx_factor[use], ast_obs=al.ast_obs[use],
                   ast_err=al.ast_err[use])
    explicit = run(trimmed, dict(rv, source_id=str(gaia_id)), eclipse, exposure_days=.04)["fit"]
    assert fit["chi2"] == pytest.approx(explicit["chi2"], rel=1e-11)
    np.testing.assert_allclose(fit["astrometry"]["predicted_al_mas"][use],
                               explicit["astrometry"]["predicted_al_mas"], atol=1e-8)
    prediction = predict_paired_common_rv(fit, rv["t_day"], rv["instrument"], time_reference=REFERENCE)
    orbit = fit["orbit"]
    rv_only_curve = orbital_velocity(rv["t_day"], orbit.period_days, orbit.eccentricity, orbit.tp_days,
                                     fit["semiamplitude_kms"], fit["argument_periastron_radians"])
    offset = np.array([fit["effective_offsets_kms"][i] for i in rv["instrument"]])
    np.testing.assert_allclose(prediction, fit["predicted_common_kms"], atol=1e-10)
    np.testing.assert_allclose(prediction-offset, rv_only_curve, atol=1e-10)


def test_rv_period_with_no_detectable_astrometric_orbit():
    al, rv, eclipse, outer, _ = eclipse_case(outer_a=0., inner_a=0.)
    result = run(al, rv, eclipse)
    assessment, = result["details"]["period_assessment"]
    assert assessment["reported_period_days"] == pytest.approx(outer[0], abs=6.)
    assert assessment["support_by_observable"]["rv"]["status"] == "candidate"
    assert assessment["support_by_observable"]["al"]["status"] == "weak_signal"
    assert result["fit"]["outer_photocenter"] is None
    assert result["fit"]["astrometry"]["inner_delta_chi2_conditional"] < 10.


def test_face_on_outer_period_supported_by_astrometry():
    al, rv, eclipse, outer, _ = eclipse_case(outer_k=0., outer_inclination=0.)
    result = run(al, rv, eclipse)
    assessment, = result["details"]["period_assessment"]
    assert assessment["reported_period_days"] == pytest.approx(outer[0], abs=6.)
    assert assessment["support_by_observable"]["al"]["status"] == "candidate"
    assert assessment["support_by_observable"]["rv"]["status"] == "weak_signal"
    assert result["fit"]["outer_photocenter"]["a0_mas"] == pytest.approx(3.1, abs=.10)


def test_joint_no_outer_signal_with_eclipsing_inner_motion():
    al, rv, eclipse, _, _ = eclipse_case(outer_a=0., outer_k=0.)
    result = run(al, rv, eclipse)
    assessment, = result["details"]["period_assessment"]
    assert assessment["status"] == "weak_signal"
    assert result["fit"]["outer_photocenter"] is None
    assert assessment["reported_period_days"] is None


@pytest.mark.parametrize("angular_amplitude", [2.5, 0.])
def test_joint_sky_breaks_a_mirror_alias_when_it_detects_the_orbit(angular_amplitude):
    true = 23.
    rv_time = np.arange(40.) * 8.
    rv, beta = synthetic_pairs(rv_time, 2.*np.cos(2*np.pi*rv_time/true+.2), noise=False)
    rng = np.random.default_rng(590)
    at = np.sort(rng.uniform(-35., 310., 62))
    psi = rng.uniform(0., 2*np.pi, len(at))
    pf = rng.normal(size=len(at))
    signal = projected_orbit(at, psi, true, 0., 0., angular_amplitude, .85, .2, .8)
    al = ALData(at/365.25, psi, pf, 9.*pf+signal, np.full(len(at), .07), time_reference=REFERENCE)
    result = run(al, rv, bounds=(11., 28.), paired_mass_fraction=beta)
    assessment, = result["details"]["period_assessment"]
    if angular_amplitude:
        assert assessment["reported_period_days"] == pytest.approx(true, rel=1e-6)
        assert assessment["support_by_observable"]["al"]["status"] == "candidate"
        assert assessment["alternatives_days"] == ()
    else:
        assert assessment["reported_period_days"] is None
        assert assessment["status"] == "ambiguous_period"
        assert assessment["support_by_observable"]["al"]["status"] == "weak_signal"


def test_joint_rejects_inconsistent_clock_and_unspecified_inner_terms():
    al, rv, eclipse, _, _ = eclipse_case()
    with pytest.raises(ValueError, match="reference epoch"):
        run(al, dict(rv, time_scale="TDB"), eclipse)
    with pytest.raises(ValueError, match="same declared time reference"):
        run(replace(al, time_reference=None), rv, eclipse)
    with pytest.raises(ValueError, match="same declared time reference"):
        run(al, rv, replace(eclipse, time_reference=dict(REFERENCE, time_scale="TDB")))
    with pytest.raises(ValueError, match="one specified inner AL orbit"):
        fit_orbits(al, paired_rv=rv, n_orbits=2)
    with pytest.raises(ValueError, match="different source IDs"):
        fit_orbits(dict(source_id=1), paired_rv=dict(rv, source_id=2))
    with pytest.raises(ValueError, match="exact positive int64"):
        fit_orbits(dict(source_id=np.int64(6000000000000000001)),
                   paired_rv=dict(rv, source_id=float(6000000000000000000)))

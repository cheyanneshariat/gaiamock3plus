from dataclasses import replace

import numpy as np
import pytest

import gaiamock3plus as gm
from gaiamock3plus.orbit_examples import TIME_REFERENCE


def simulated():
    rng = np.random.default_rng(234)
    t = np.sort(rng.uniform(-2.5, 2.5, 96))
    psi = rng.uniform(-np.pi, np.pi, len(t))
    phase = 2*np.pi*t*365.25/81
    y = np.cos(phase)*np.sin(psi) + .5*np.sin(phase)*np.cos(psi)
    f = np.sin(psi + 2*np.pi*t)
    err = np.full_like(t, .035)
    y += 2*f + .16*t**2*np.cos(psi) + rng.normal(size=len(t))*err
    return gm.ALData(t, psi, f, y, err, TIME_REFERENCE)


def test_unresolved():
    data = simulated()
    rows = gm.compare_periods(data, [(78, 84), (154, 170)], motion_orders=(1, 2))
    assert len(rows) == 4
    best = min(rows, key=lambda r: r["bic"])
    assert best is rows[1]
    assert best["fit"].parameters["acceleration_north_mas_yr2"] == pytest.approx(.32, abs=.02)
    assert best["test_chi2_al"] is None
    with pytest.raises(ValueError, match="both astrometry"):
        gm.component_masses(best["fit"], 1., parallax_corrected_mas=2.)


def test_resolved_prediction_and_alignment():
    data = simulated()
    ids = np.arange(len(data.psi)) + 2**58
    pull = .5*np.sin(3*data.psi)
    target = gm.ResolvedComponent(123, ids, replace(data, ast_obs=data.ast_obs+pull),
                                  dict(zip(ids[::-1], pull[::-1])))
    hold = np.arange(len(ids)) % 4 == 0
    def run(star):
        return gm.compare_periods(star, [(78, 84)], motion_orders=(2,), holdout=hold)
    plain, corrected = run(target)
    assert corrected["fit"].parameters["neighbor_amplitude"] == pytest.approx(1., abs=.06)
    assert corrected["test_chi2_al"] < plain["test_chi2_al"]
    changed = replace(target.data, ast_obs=target.data.ast_obs+10*hold)
    assert run(replace(target, data=changed))[1]["bic"] == pytest.approx(corrected["bic"])
    with pytest.raises(ValueError, match="exactly"):
        run(replace(target, pull_mas={123: 1}))
    with pytest.raises(ValueError, match="integer"):
        run(replace(target, transit_id=ids.astype(float)))


def test_spectroscopic_masses():
    data = simulated()
    time = np.linspace(-850, 855, 45)
    rv = dict(t_day=time, rv_kms=15*np.cos(2*np.pi*time/81), sigma_kms=np.ones_like(time),
              instrument=np.repeat("A", len(time)), component="star", source="simulation",
              contamination_status="clean", calibration_status="declared_simulation",
              velocity_frame="barycentric", **TIME_REFERENCE)
    with pytest.raises(ValueError, match="host"):
        gm.compare_periods(data, [(78, 84)], rv=rv, rv_host="other")
    fit = gm.compare_periods(data, [(78, 84)], motion_orders=(2,), rv=rv, rv_host="star")[0]["fit"]
    assert gm.component_masses(fit, 1., parallax_corrected_mas=2.)["m3_msun"] is None
    def orbit(p, host, companion):
        a = (p/365.25)**(2/3)*companion/(host+companion)**(2/3)
        return dict(period_days=p, eccentricity=0., inclination_deg=90.,
                    K_signed_kms=-2*np.pi*a*149597870.7/(p*86400), a0_mas=a*2)
    pair = replace(fit, orbit_parameters=(orbit(800, 1.5, .8), orbit(60, 1., .5)))
    masses = gm.component_masses(pair, 1., parallax_corrected_mas=2.)
    assert masses["m2_msun"] == pytest.approx(.5, rel=.001)
    assert masses["m3_msun"] == pytest.approx(.8, rel=.001)
    for o in masses["orbits"]:
        assert o["k_kms"] == pytest.approx(o["k_phot_kms"])


def test_reciprocal_templates():
    data = simulated()
    ids = (np.arange(len(data.psi)) + 2**40) << 16
    first = gm.ResolvedComponent("111", ids, data)
    second = gm.ResolvedComponent(222, ids+32768, data)
    args = dict(dra_mas=290., ddec_mas=-105., dpmra=5., dpmdec=-8.,
                g_first=13.2, g_second=14., delta_parallax_mas=.8)
    a, b = gm.pair_templates(first, second, **args)
    assert first.pull_mas is None and second.pull_mas is None
    assert set(a.pull_mas) == set(ids)
    assert b.pull_mas == gm.resolved_pull(
        data, second.transit_id, dra_mas=-290., ddec_mas=105., dpmra=-5., dpmdec=8.,
        g_mag=14., neighbor_g_mag=13.2, delta_parallax_mas=-.8)
    with pytest.raises(ValueError, match="distinct"):
        gm.pair_templates(first, first, **args)
    with pytest.raises(ValueError, match="existing"):
        gm.pair_templates(a, b, **args)


def test_failed_geometry_and_exclusions():
    data = simulated()
    bad = replace(data, psi=np.zeros_like(data.psi))
    row, = gm.compare_periods(bad, [(78, 84)], motion_orders=(1,))
    assert row["status"] == "numerical_failure"
    assert row["fit"] is None and row["bic"] is None
    with pytest.raises(ValueError, match="eligible"):
        gm.compare_periods(data, [(78, 84)], mask=data.psi > 0, holdout=data.psi < 0)


def test_resolved_rv_identity():
    star = gm.ResolvedComponent(222, np.arange(1, 97), simulated())
    with pytest.raises(ValueError, match="resolved target"):
        gm.compare_periods(star, [(78, 84)], rv={"component": "111"}, rv_host="111")

from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import fit_eclipsing_sb1
from gaiamock3plus.orbit_examples import TIME_REFERENCE, sky_and_velocity
from test_gaiamock_etv import _system, ORBIT, A1_AU, AU_KM, AU_LIGHT_SECONDS


def example(drift=0.):
    al, timing, _ = _system(84)
    al = replace(al, time_reference=TIME_REFERENCE)
    timing = replace(timing, time_reference=TIME_REFERENCE,
                     t_day=timing.t_day + drift*timing.cycle**2/172800.)
    rng = np.random.default_rng(41)
    t = np.sort(rng.uniform(-1300, 1300, 64))
    _, _, z, rate = sky_and_velocity(t, axis=A1_AU, **ORBIT)
    emission = t - (AU_LIGHT_SECONDS*z + .5*drift*((t-.37)/2.7)**2)/86400
    _, _, _, inner = sky_and_velocity(emission, period=2.7, eccentricity=.14,
                                      epoch=.72, inclination=np.pi/2, node=0.,
                                      argument=.8, axis=.021)
    offsets = np.where(np.arange(len(t)) % 2, 7., -15.)
    velocity = offsets + (inner+rate)*AU_KM/86400. + rng.normal(0., .25, len(t))
    rv = dict(t_day=t, rv_kms=velocity, sigma_kms=np.full(len(t), .25),
              instrument=np.where(offsets > 0, "A", "B"), component="primary",
              source="simulation", contamination_status="clean",
              calibration_status="declared_simulation", velocity_frame="barycentric",
              **TIME_REFERENCE)
    return al, timing, rv


@pytest.mark.parametrize("drift", [0., .003])
def test_recover_component_and_outer_velocity(drift):
    al, timing, rv = example(drift)
    result = fit_eclipsing_sb1(al, timing, rv, period_bounds=(250, 1600),
                               quadratic_ephemeris=bool(drift))
    f = result["best"]
    assert f["outer"].period_days == pytest.approx(700., abs=3.)
    assert f["inner"].period_days == pytest.approx(2.7, abs=.00001)
    assert f["inner"].eccentricity == pytest.approx(.14, abs=.004)
    assert f["offsets_kms"] == pytest.approx({"A": 7., "B": -15.}, abs=.35)
    _, _, depth, rate = sky_and_velocity(rv["t_day"], axis=A1_AU, **ORBIT)
    np.testing.assert_allclose(f["outer_rv_kms"], rate*AU_KM/86400, atol=.6)
    np.testing.assert_allclose(f["delay_at_rv_s"], depth*AU_LIGHT_SECONDS, atol=25.)
    assert f["chi2"] == pytest.approx(f["chi2_al"] + f["chi2_etv"] + f["chi2_rv"])
    assert f["n_parameters"] == 22 + bool(drift)  # Two eclipse types and two RV instruments.
    assert f["chi2"]/f["degrees_of_freedom"] < 1.5


def test_reject_inconsistent_inputs():
    al, timing, rv = example()
    with pytest.raises(ValueError, match="time"):
        fit_eclipsing_sb1(al, timing, dict(rv, time_scale="TDB"))
    with pytest.raises(ValueError, match="clean"):
        fit_eclipsing_sb1(al, timing, dict(rv, contamination_status="blended"))
    with pytest.raises(ValueError, match="outer period"):
        fit_eclipsing_sb1(al, timing, rv, period_bounds=(1., 2000.))


def test_plot_joint(tmp_path):
    import matplotlib.pyplot as plt
    from gaiamock3plus import plot_eclipsing_sb1
    al, timing, rv = example(.003)
    fit = fit_eclipsing_sb1(al, timing, rv, quadratic_ephemeris=True)
    best = fit["best"]
    assert sum(best["effective_dof"].values()) == pytest.approx(best["degrees_of_freedom"])
    assert best["reduced_chi2"] == pytest.approx(best["chi2"]/best["degrees_of_freedom"])
    output = tmp_path / "joint.pdf"
    fig = plot_eclipsing_sb1(fit, n_refits=2, output=output)
    assert output.read_bytes().startswith(b"%PDF")
    ax = next(a for a in fig.axes if a.get_title().startswith("RV residuals"))
    np.testing.assert_allclose(ax.containers[0].lines[0].get_ydata(),
                               rv["rv_kms"]-fit["best"]["predicted_rv_kms"], atol=1e-7)
    plt.close(fig)
    with pytest.raises(ValueError, match="one label"):
        plot_eclipsing_sb1(fit, timing_labels=["one"])

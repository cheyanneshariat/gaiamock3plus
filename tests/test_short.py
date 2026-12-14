import numpy as np
import pytest
from gaiamock3plus import ALData, ResolvedComponent, fit_short_period
from gaiamock3plus.gaiamock_short import xy


def example(period, amplitude):
    rng = np.random.default_rng(42)
    t = np.sort(rng.uniform(-2.7, 2.7, 80))
    p = rng.uniform(0, 6, 80)
    f = rng.normal(size=80)
    w = rng.uniform(0.03, 0.07, 80)
    shift = np.sin(3 * p) + 0.3 * np.sin(5 * p)
    x, y = xy(t, [period, 0.6, 0.33])
    obs = (
        5 * f
        + np.sin(p) * x
        + 0.6 * np.cos(p) * y
        + w * rng.normal(size=len(t))
        + amplitude * shift
    )
    ref = dict(time_scale="TCB", reference_epoch_jd=2457936.875)
    ids = np.arange(80) + 10**17
    return ResolvedComponent(
        101, ids, ALData(t, p, f, obs, w, ref), dict(zip(ids, shift))
    )


@pytest.mark.parametrize("period", [1.52, 6.315, 17.35, 78.5, 1200.0])
def test_joint(period):
    result = fit_short_period(example(period, 2.1), parallax_bias_mas=-0.02)
    fit = result["joint"]
    assert abs(fit["P"] / period - 1) < 0.01
    assert abs(fit["amp"] - 2.1) < 0.05
    assert fit["dof"] == 80 - fit["clip"] - 13
    assert result["candidate"] == (period <= 100)
    assert result["f_phot_msun"] == pytest.approx(
        (fit["a"] / (fit["plx"] + 0.02)) ** 3 / (fit["P"] / 365.25) ** 2
    )


def test_ordinary():
    result = fit_short_period(example(6.315, 0))
    assert result["joint"] is None and result["candidate"]
    assert result["f_phot_msun"] is None
    assert result["selected"]["dof"] == 68
    with pytest.raises(ValueError):
        fit_short_period(example(6.315, 0), parallax_bias_mas=np.nan)

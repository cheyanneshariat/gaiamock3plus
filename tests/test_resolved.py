from dataclasses import replace

import numpy as np
import pytest

from gaiamock3plus import ALData, ResolvedComponent, fit_resolved_pair
from gaiamock3plus.gaiamock_orbits import SearchOptions
from gaiamock3plus import gaiamock_resolved as resolved

REF = dict(time_scale="TCB", reference_epoch_jd=2457936.875)
FAST = SearchOptions(max_grid_size=1400, backend="native", eccentricity_max=0.8)


def pair(period=None, delta=0.0, light=False, seed=58, acc=False):
    rng = np.random.default_rng(seed)
    result = []
    for j in (0, 1):
        t = np.linspace(-2.6, 2.3, 100) + rng.uniform(-0.008, 0.008, 100)
        psi = rng.uniform(-np.pi, np.pi, t.size)
        s, c = np.sin(psi), np.cos(psi)
        pf = s * np.cos(2 * np.pi * t) + 0.4 * c * np.sin(2 * np.pi * t)
        err = rng.uniform(0.04, 0.09, t.size)
        obs = (j + t) * s + (2 - j * t) * c + (3 + j * delta) * pf + rng.normal(size=t.size) * err
        if acc:
            obs += (j + 1) * 0.5 * t * t * c
        if period and j:
            phase = 2 * np.pi * t * 365.25 / period
            obs += 1.2 * s * np.sin(phase) + 0.7 * c * np.cos(phase)
        ids = np.arange(len(t)) + 10**17
        template = None
        if light:
            shift = 0.6 * np.sin(5 * psi)
            obs += (1 + j) * shift
            template = dict(zip(ids[::-1], shift[::-1]))
        result.append(ResolvedComponent(10**18 + j, ids, ALData(t, psi, pf, obs, err, REF), template))
    return result


@pytest.mark.parametrize(
    "delta,light,acc", [(0, False, False), (8, False, False), (5, True, False), (0, True, True)]
)
def test_no_orbit(delta, light, acc):
    a, b = pair(delta=delta, light=light, acc=acc)
    out = fit_resolved_pair(a, b, options=FAST)
    r = out["full"]
    assert r["model"] == ("acceleration" if acc else "linear")
    assert r["separate"] == bool(delta)
    assert r["light"] == light
    f = r["fit"]
    assert f.n_parameters == 9 + bool(delta) + 2 * light + 4 * acc
    assert f.parameters.get("delta_parallax", 0) == pytest.approx(delta, abs=0.07)
    assert "no_orbit" in out["flags"]


def test_joint():
    a, b = pair(171.4, 6.0, True)
    original = b.data.ast_obs.copy()
    for first, second in ((a, b), (b, a)):
        out = fit_resolved_pair(first, second, options=FAST)
        for key in ("full", "late", "interleaved"):
            r = out[key]
            assert r["host"] == b.source_id
            f = r["fit"]
            assert abs(f.orbits[0].period_days - 171.4) < 0.5
            assert f.n_parameters == 19
            g = out["groups"]
            assert not set(g[f.mask]).intersection(g[~f.mask])
            y = np.r_[first.data.ast_obs, second.data.ast_obs]
            e = np.r_[first.data.ast_err, second.data.ast_err]
            z = (y - f.predicted_al_mas) / e
            assert r["red"] == pytest.approx(sum(z[f.mask] ** 2) / (f.mask.sum() - 19))
            if key != "full":
                assert r["test_rms"] == pytest.approx(np.mean(z[~f.mask] ** 2) ** 0.5)
                assert r["test_rms"] < 1.5
    np.testing.assert_array_equal(b.data.ast_obs, original)


def test_no_holdout_leakage():
    a, b = pair(171.4)
    x = fit_resolved_pair(a, b, options=FAST)["late"]
    y = b.data.ast_obs.copy()
    y[~x["fit"].mask[len(y) :]] += 2.0
    changed = replace(b, data=replace(b.data, ast_obs=y))
    z = fit_resolved_pair(a, changed, options=FAST)["late"]
    assert z["host"] == x["host"]
    assert z["fit"].bic == pytest.approx(x["fit"].bic)
    assert z["test_rms"] > 10


def test_annual():
    a, b = pair(365.25)
    assert "annual" in fit_resolved_pair(a, b, options=FAST)["flags"]


def test_reject_inputs():
    a, b = pair()
    for bad in [
        a,
        replace(b, source_id=float(b.source_id)),
        replace(b, source_id=2**63),
        replace(b, transit_id=[1] * 100),
        replace(b, transit_id=b.transit_id.astype(float)),
        replace(b, pull_mas={1: 2}),
        replace(b, data=replace(b.data, time_reference=None)),
        replace(b, data=replace(b.data, orbit_factor=np.ones(100))),
        replace(b, data=replace(b.data, time_reference=dict(REF, time_scale="TDB"))),
    ]:
        with pytest.raises(ValueError):
            fit_resolved_pair(a, bad)


def test_mask_change(monkeypatch):
    a, b = pair()
    original = resolved.fit_fixed

    def broken(*args, **kwargs):
        f = original(*args, **kwargs)
        mask = f.mask.copy()
        mask[0] = False
        return replace(f, mask=mask)

    monkeypatch.setattr(resolved, "fit_fixed", broken)
    with pytest.raises(RuntimeError, match="mask"):
        fit_resolved_pair(a, b)


def test_failed_search(monkeypatch):
    monkeypatch.setattr(resolved, "search_orbits", lambda *args, **kwargs: {"best": None})
    assert "full_incomplete" in fit_resolved_pair(*pair())["flags"]


def test_field_templates():
    from gaiamock3plus import resolved_pull

    a, _ = pair()
    ids = np.arange(1, 101)
    kw = dict(dra_mas=150, ddec_mas=80, dpmra=1, dpmdec=-1, g_mag=14, neighbor_g_mag=15, nu_eff=1.45)
    p = resolved_pull(a.data, ids, **kw)
    q = resolved_pull(a.data, ids + (1 << 15), **kw)
    assert np.max(abs(np.array(list(p.values())) - list(q.values()))) > 1e-6
    with pytest.raises(ValueError):
        resolved_pull(a.data, ids[:-1], **kw)


def test_rank_failure(monkeypatch):
    def fail(*args, **kwargs):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(resolved, "fit_fixed", fail)
    monkeypatch.setattr(resolved, "search_orbits", fail)
    r = fit_resolved_pair(*pair())
    assert r["full"]["fit"] is None
    assert "full_incomplete" in r["flags"]


def test_concentrated_light():
    a, b = pair()
    y = a.data.ast_obs.copy()
    y[0] += 10
    x = np.zeros_like(y)
    x[0] = 1.0
    a = replace(a, data=replace(a.data, ast_obs=y), pull_mas=dict(zip(a.transit_id, x)))
    r = fit_resolved_pair(a, b, options=FAST)
    assert "full_concentrated_light" in r["flags"]


@pytest.mark.parametrize("order", [2, 3])
def test_orbit_with_curvature(order):
    a, b = pair(171.4, acc=True)

    def curved(part):
        d = part.data
        return replace(
            part,
            data=replace(d, ast_obs=d.ast_obs + (order == 3) * 0.3 * d.t_ast_yr**3 * np.sin(d.psi)),
        )

    r = fit_resolved_pair(curved(a), curved(b), options=FAST, orbit_motion_order=order)
    for split in ["full", "late", "interleaved"]:
        fit = r[split]["fit"]
        assert r[split]["host"] == b.source_id
        assert abs(fit.orbits[0].period_days - 171.4) < 0.5
        assert fit.n_parameters == 16 + 4 * (order - 1)
        if split != "full":
            assert r[split]["test_rms"] < r[split]["null_rms"]


def test_jerk_only():
    a, b = pair(acc=True)
    d = b.data
    b = replace(b, data=replace(d, ast_obs=d.ast_obs + 0.7 * d.t_ast_yr**3 * np.sin(d.psi)))
    r = fit_resolved_pair(a, b, options=FAST, orbit_motion_order=3)
    assert r["full"]["model"] == "jerk"
    assert r["full"]["fit"].n_parameters == 17


def test_all_orders():
    a, b = pair(171.4, acc=True)
    out = fit_resolved_pair(a, b, options=FAST, orbit_motion_order="all")
    r = out["full"]
    assert r["selected_order"] == 2
    assert r["host"] == b.source_id
    assert {k[3] for k in r["bic"] if k[0] == b.source_id} == {1, 2, 3}
    assert out["late"]["host_gain"] > 0

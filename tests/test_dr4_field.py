"""Synthetic standard AL transits only. Run with the optional DR4 calibration installed."""
import numpy as np
import pytest
from gaiamock3plus import ALData, ResolvedComponent, fit_resolved_pair

pytest.importorskip("gaiamock.dr4.template")
from gaiamock.dr4.template import field_template, template_score
from gaiamock.dr4 import catalog
from gaiamock3plus.dr4 import fit_dr4

REF = dict(time_scale="TCB", reference_epoch_jd=2457936.875)


def test_injected():
    rng = np.random.default_rng(23)
    t = np.repeat(np.linspace(-2.62, 2.45, 50) + rng.uniform(-0.035, 0.035, 50), 2) + np.tile(
        [0, 0.074 / 365.25], 50
    )
    p = np.repeat(rng.uniform(-3.1, 3.1, 50), 2)
    f = np.sin(2 * np.pi * t) * np.cos(p)
    s = np.full_like(t, 0.03)
    ids = ((np.arange(100) + 2**40) << 16) + np.tile([0, 32768], 50) + 4096 * 4 + 1000
    comps = []
    for j in range(2):
        y = 2 * f + rng.normal(size=len(t)) * s
        if j == 0:
            y += field_template(t, ids, 3.1) * 1.5
        else:
            y += 1.1 * np.sin(p) * np.sin(2 * np.pi * t * 365.25 / 73.4) + 0.8 * np.cos(p) * np.cos(
                2 * np.pi * t * 365.25 / 73.4
            )
        comps.append(ResolvedComponent(111 + j, ids, ALData(t, p, f, y, s, time_reference=REF)))
    sol = fit_resolved_pair(*comps, period_bounds=(40, 200), standard_bp_rp=(3.1, 1.2))
    for key in ["full", "interleaved", "late"]:
        r = sol[key]
        assert r["host"] == 112
        assert abs(r["fit"].orbits[0].period_days - 73.4) < 0.2
        assert abs(r["fit"].orbit_parameters[0]["a0_mas"] - 1.1) < 0.05
        assert abs(r["field_z"][111]) >= 4 and abs(r["field_z"][112]) < 4
        assert np.isclose(r["red"], r["fit"].chi2 / (r["fit"].mask.sum() - r["fit"].n_parameters))
        m = r["fit"].mask[:100]
        assert np.isclose(
            r["field_z"][111],
            template_score(
                t[m], p[m], f[m], comps[0].data.ast_obs[m], s[m], field_template(t, ids, 3.1)[m]
            ),
        )


def example(period=71.4, with_pull=True):
    rng = np.random.default_rng(1993)
    n = 96
    t = np.repeat(np.linspace(-2.6, 2.4, n // 2) + rng.uniform(-0.04, 0.04, n // 2), 2) + np.tile(
        [0.0, 0.074 / 365.25], n // 2
    )
    p = np.repeat(rng.uniform(-3, 3, n // 2), 2)
    f = np.cos(p) * np.sin(2 * np.pi * t)
    tid = ((np.arange(n) + 2**40) << 16) + np.tile([0, 32768], n // 2) + 4096 * 4 + 1000
    w = np.full(n, 0.04)
    T = field_template(t, tid, 3.1)
    pull = 0.8 * np.tanh(2 * np.sin(3 * p)) * np.cos(2 * p)
    M = 2 * np.pi * 365.25 * t / period - 0.7
    E = M.copy()
    for _ in range(12):
        E -= (E - 0.3 * np.sin(E) - M) / (1 - 0.3 * np.cos(E))
    y = (
        4 * f
        + 1.2 * T
        + 0.8 * np.cos(p) * (np.cos(E) - 0.3)
        + 0.42 * np.sin(p) * np.sqrt(0.91) * np.sin(E)
        + rng.normal(size=n) * w
    )
    if with_pull:
        y += pull
    return (t, p, f, y, w, tid), dict(
        source_id=123, g_mag=12.0, bp_rp=3.1, pull_mas=dict(zip(tid, pull)) if with_pull else None
    )


def test_compare_to_catalog():
    args, kw = example(with_pull=False)
    ref = catalog.fit_catalog_solution(
        *args[:5], 12.0, 3.1, np.nan, source_id=123, transit_id=args[-1], run_jackknife=False
    )
    r = fit_dr4(*args, **kw, verify=False)
    for a, b in [
        ("period_days", "period_days"),
        ("a0_mas", "a0_mas"),
        ("reduced_chi2", "reduced_chi2_orbit"),
        ("sigma_a0_mas", "sigma_a0_mas"),
        ("template_alpha", "template_alpha"),
    ]:
        assert r[a] == pytest.approx(ref[b], rel=1e-4)
    assert r["bias_filled"] and r["n_parameters"] == 13
    assert r["parallax_corrected_mas"] == pytest.approx(ref["parallax_corrected_mas"], rel=1e-5)


@pytest.mark.parametrize("period", [6.315, 71.4, 1250.0])
def test_both_columns(period):
    args, kw = example(period)
    r = fit_dr4(*[v[::-1] for v in args], **kw, parallax_bias_mas=0.0)
    assert r["n_parameters"] == 14 and not r["bias_filled"]
    assert r["period_days"] == pytest.approx(period, rel=0.02)
    assert r["a0_mas"] == pytest.approx(0.8, abs=0.06)
    assert r["neighbor_amplitude"] == pytest.approx(1, abs=0.1)
    assert r["template_alpha"] == pytest.approx(1.2, abs=0.25)
    assert r["neighbor_delta_bic"] > 10
    res = r["residual_mas"] / (args[4][::-1] * r["k"])
    assert np.sum(res[r["mask"]] ** 2) / (r["mask"].sum() - 14) == pytest.approx(r["reduced_chi2"])
    assert r["checks"]["split_fail"] == 0
    if period > 1000:
        assert r["checks"]["lp_a0_50"] == pytest.approx(0.8, abs=0.09)
    if period < 10:
        assert r["checks"]["jack_n"] > 0


def test_id_and_error_validation():
    args, kw = example()
    with pytest.raises(ValueError):
        fit_dr4(*args[:5], args[5].astype(float), **kw)
    with pytest.raises(ValueError):
        fit_dr4(*args[:4], -args[4], args[5], **kw)
    kw["pull_mas"].pop(args[5][0])
    with pytest.raises(ValueError):
        fit_dr4(*args, **kw)


def test_neighbor_example(tmp_path):
    """Round-trip exact transit IDs and fit the example in shuffled order."""
    from pathlib import Path
    from runpy import run_path
    from astropy.table import Table

    example_path = Path(__file__).resolve().parents[1] / "examples" / "neighbor_orbit.py"
    api = run_path(str(example_path))
    table = api["simulated_star"]()[::-1]
    path = tmp_path / "epochs.csv"
    table.write(path, format="ascii.csv")
    rows = Table.read(path, format="ascii.csv")
    assert rows["transit_id"].dtype.kind in "iu"
    np.testing.assert_array_equal(rows["transit_id"], table["transit_id"])
    fit = api["fit_star"](rows, 123, 15.0, 1.0, 0.0)
    assert fit["n_epochs"] == 90
    assert abs(fit["period_days"] - 620) < 3
    assert abs(fit["neighbor_amplitude"] - 0.8) < 0.05
    assert fit["reduced_chi2"] < 1.5 < fit["ordinary_reduced_chi2"]


def test_neighbor_inputs(monkeypatch):
    from pathlib import Path
    from astropy.table import Table

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "examples"))
    import fit_neighbor as example

    target = 2**60 + 1
    neighbor = target + 1
    rows = Table(dict(source_id=[neighbor, target], ra=[1., 2.]))
    assert example.catalog_row(rows, target)["ra"] == 2.
    with pytest.raises(ValueError, match="EPOCH_ASTROMETRY"):
        example.compare(rows, {"source_id": target}, {"source_id": neighbor})
    with pytest.raises(ValueError, match="exact"):
        example.select_source(Table(dict(source_id=[float(target)])), target)

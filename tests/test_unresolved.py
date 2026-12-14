"""Synthetic checks for the optional unresolved search."""
from dataclasses import replace
import numpy as np
import pytest

import gaiamock3plus as gm
from gaiamock3plus import gaiamock_cascade as gc
from gaiamock3plus.orbit_examples import compact_example
from gaiamock3plus.unresolved import COLUMN, _prepare, _select


def paired_visits():
    rng = np.random.default_rng(87)
    t = (np.repeat(np.arange(15), 2) * 20 + np.tile([0.0, 0.07], 15)) / 365.25
    p, f = rng.normal(size=(2, len(t)))
    template = np.tile([-0.4, 0.4], 15)
    return gm.ALData(t, p, f, 3 * f - 2 * template, np.full(len(t), 0.1)), template


def epoch(data):
    return {k: getattr(data, k) for k in gc.KEYS}


def test_training_selection_is_independent_of_held_out_measurements():
    data, t = paired_visits()
    train = np.arange(len(t)) < 20
    y = data.ast_obs.copy()
    y[~train] += 100 * t[~train]
    changed = replace(data, ast_obs=y)
    assert gm.template_score(data, t) < -4 < gm.template_score(changed, t)
    assert _select(data, t, train)[1] == _select(changed, t, train)[1]
    assert not _select(data, t, np.arange(len(t)) < 19)[1]["active"]
    assert gm.template_score(data, np.ones_like(t)) == 0
    # A signal confined to the withheld group must disappear on training data.
    y[train] = 3 * data.plx_factor[train]
    full, info = _select(replace(data, ast_obs=y), t)
    assert info["active"]
    assert _select(full, t, train)[0].extra_columns is None


def test_sort_scale_signed_amplitude_and_quartic():
    d, t = paired_visits()
    data, _, _, info = _prepare({k: v[::-1] for k, v in epoch(d).items()}, 2.0, t[::-1])
    assert info["score"] == pytest.approx(gm.template_score(d, t) / 2)
    for target, order, npar in [(data, 1, 6), (gc.with_quartic(data), 3, 12)]:
        fit = gm.fit_fixed(target, motion_order=order)
        assert fit.n_parameters == npar
        assert fit.parameters[COLUMN] == pytest.approx(-2.0)
    with pytest.raises(ValueError, match="template"):
        gm.screen_unresolved(epoch(d), template=t[:-1])


def test_quiet_screen_skips_search(monkeypatch):
    d, t = paired_visits()
    monkeypatch.setattr(gc, "search_orbits", lambda *a, **kw: pytest.fail("unexpected search"))
    assert gm.screen_unresolved(epoch(d), template=t)["status"] == "quiet"


def test_single_orbit_screen():
    d, _, _ = compact_example((900.0,), (3.0,), (0.3,))
    assert gm.screen_unresolved(epoch(d), options=gc.search_options(False))["status"] == "one_sufficient"


def test_joint_sampling_and_folds():
    pytest.importorskip("emcee")
    d, _, _ = compact_example((23.0, 900.0), (0.6, 3.0), (0.1, 0.3))
    t = np.random.default_rng(42).normal(size=len(d.ast_obs))
    a = epoch(replace(d, ast_obs=d.ast_obs + 0.7 * t))
    fit = gm.run_cascade(a, template=t, all_folds=True, return_fits=True, fine=False, source_id=123)
    assert fit["calibration"]["active"]
    assert fit["selected"] == "two_orbits"
    assert fit["outer"]["outer_status"] == "requires_joint_sampling"
    assert fit["vet"]["vet_status"] == "ok"
    assert len(fit["folds"]) == 5
    assert all(np.isfinite(fold["prediction_delta_chi2"]) for fold in fit["folds"])
    assert sum(fold["loss"]["two_orbits"]["n"] for fold in fit["folds"]) == len(t)
    result = gm.sample_two_orbits(a, fit, template=t, steps=60, burn=20, seed=314)
    assert result["summary"]["joint_review"]
    assert np.median(result["samples"]["field_amplitude"]) == pytest.approx(0.7, abs=0.06)
    assert result["summary"]["joint_P2_50"] == pytest.approx(900.0, rel=0.02)
    assert result["summary"]["joint_a2_50"] == pytest.approx(3.0, rel=0.1)
    with pytest.raises(ValueError, match="template"):
        gm.sample_two_orbits(a, fit)


def test_supplementary_preserves_primary_cut(monkeypatch):
    # Fix the selected chi-square to exercise the exact lower boundary independently of the optimizer.
    data, _, _ = compact_example((23., 900.), (.6, 3.), (.1, .3))
    scores = gc.model_stats

    def adjust(name, entry):
        score = scores(name, entry)
        if name == "two_orbits":
            score["reduced_chi2"] = 1.5
        return score

    monkeypatch.setattr(gc, "model_stats", adjust)
    out = gm.run_cascade(epoch(data), fine=False, source_id=123, supplementary=True, outer=False, vet=False)
    assert out["supplementary"] and not out["thresholds_pass"]
    assert out["holdout"]["passed"]

"""Check that a clean checkout contains two portable, executed examples."""
import json
from pathlib import Path

import pytest

@pytest.mark.parametrize("name", ["resolved", "unresolved"])
def test_tutorial(name):
    path = Path(__file__).resolve().parents[1] / (name + ".ipynb")
    cells = json.loads(path.read_text())["cells"]
    code = [cell for cell in cells if cell["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == list(range(1, len(code)+1))
    outputs = [o for c in code for o in c["outputs"]]
    assert not any(o["output_type"] == "error" for o in outputs)
    expected = {"resolved": 2, "unresolved": 3}
    assert sum("image/png" in o.get("data", {}) for o in outputs) == expected[name]
    assert "/Users/" not in path.read_text()


def test_reduced_chi2_uses_retained_rows_and_checks_predictions():
    import numpy as np
    import matplotlib.pyplot as plt
    import gaiamock3plus as gm
    from gaiamock3plus import tutorial
    from gaiamock3plus.orbit_examples import compact_example
    from dataclasses import replace

    data = compact_example((), (), ())[0]
    mask = np.arange(len(data.psi)) % 5 != 0
    fit = gm.fit_fixed(data, mask=mask)
    z = ((data.ast_obs - fit.predicted_al_mas) / data.ast_err)[mask]
    assert tutorial.reduced_chi2(fit) == pytest.approx((z @ z) / (mask.sum() - 5))
    fig = tutorial.plot_residuals(data, {"Single star": fit})
    assert f"{tutorial.reduced_chi2(fit):.2f}" in fig.axes[0].get_title(loc="right")
    plt.close(fig)
    with pytest.raises(ValueError, match="row order"):
        tutorial.plot_residuals(replace(data, ast_obs=data.ast_obs + 1), {"Bad": fit})
    plt.close("all")


def test_real_cascade_keeps_the_same_transits():
    import matplotlib.pyplot as plt
    import numpy as np
    import gaiamock3plus as gm
    from gaiamock3plus.real_figures import plot_cascade, plot_sky_orbits

    path = Path(__file__).resolve().parents[1] / "examples" / "triple.csv"
    rows = np.genfromtxt(path, names=True, delimiter=",")
    epoch = {name: rows[name] for name in rows.dtype.names}
    result = gm.run_cascade(epoch, outer=False, return_fits=True)
    assert result["selected"] == "two_orbits" and result["two_signal"]
    best = result["fits"]["two_orbits"]
    assert len(best.mask) == 124
    assert sorted(o.period_days for o in best.orbits) == pytest.approx([45.5771, 635.4501], rel=1e-4)
    fig = plot_cascade(epoch, result)
    assert [ax.get_title(loc="left").split()[0] for ax in fig.axes] == [
        "5p", "7p", "9p", "12p", "14p", "16p", "19p"]
    assert "1.16" in fig.axes[-1].get_title(loc="right")
    plt.close(fig)
    fig = plot_sky_orbits(epoch, best)
    assert len(fig.axes) == 2 and all(ax.xaxis_inverted() for ax in fig.axes)
    plt.close(fig)


def test_missing_prediction_test_is_explicit(capsys):
    from gaiamock3plus import tutorial

    tutorial.compare_predictions({})
    assert "did not qualify" in capsys.readouterr().out
    tutorial.compare_predictions({"holdout": {"reason": "failed refit"}})
    assert "failed refit" in capsys.readouterr().out


def test_blend_residuals_share_limits():
    import matplotlib.pyplot as plt
    from astropy.table import Table
    from gaiamock3plus import gaiamock, gaiamock_blends as blends
    from gaiamock3plus.real_figures import plot_blend_orbit

    path = Path(__file__).resolve().parents[1] / "examples" / "blend.csv"
    data = blends.epochs_from_arrays(**Table.read(path), g_mag=11.738999, nu_eff=1.5)
    nb = dict(dra=102.961648, ddec=-555.896091, pmra_rel=-0.282696,
              pmdec_rel=-0.628289, dplx=0.834957, flux_ratio=0.050535853)
    epochs = blends.with_blend_jitter(data, nb)
    solver = gaiamock.read_in_C_functions()
    plain = blends.fit_linear_pull(epochs, nb, solver, amplitude=0.)
    blend = blends.fit_linear_pull(epochs, nb, solver, amplitude=None)
    fig = plot_blend_orbit(epochs, plain, blend)
    assert fig.axes[1].get_ylim() == fig.axes[2].get_ylim()
    assert blend["theta"][0] == pytest.approx(226.22, abs=0.1)
    plt.close(fig)
    from gaiamock3plus import tutorial
    scores = tutorial.predict_late_visits(epochs, nb, solver)
    assert scores["Orbit + neighbor"]["n"] == 12
    assert scores["Orbit + neighbor"]["rms"] < scores["Orbit alone"]["rms"]
    assert blend["chi2"] / blend["nu"] == pytest.approx(0.91, abs=0.01)

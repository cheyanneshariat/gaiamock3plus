"""Small plots and model comparisons for the two astrometry tutorials."""

import matplotlib.pyplot as plt
import numpy as np


def reduced_chi2(fit):
    """Along-scan chi-square per degree of freedom for an astrometry-only fit."""
    if fit.predicted_rv_kms.size:
        raise ValueError("Use the joint likelihood for fits with velocities.")
    dof = int(fit.mask.sum()) - fit.n_parameters
    if dof <= 0:
        raise ValueError("No residual degrees of freedom.")
    return fit.chi2_al / dof


def plot_residuals(data, models, *, companion=None, epoch=2017.5):
    """Show the first star's residuals. For pairs the statistic uses both stars."""
    errors = data.ast_err
    n = len(data.psi)
    y = data.ast_obs
    if companion is not None:
        y = np.r_[y, companion.ast_obs]
        errors = np.r_[errors, companion.ast_err]
    style = {"font.family": "serif", "mathtext.fontset": "dejavuserif",
             "font.size": 13, "axes.labelsize": 15, "xtick.top": True,
             "ytick.right": True, "xtick.direction": "in", "ytick.direction": "in"}
    with plt.rc_context(style):
        fig, axes = plt.subplots(len(models), 1, figsize=(9, 2.35 * len(models)),
                                 sharex=True, layout="constrained", squeeze=False)
        for ax, (name, fit) in zip(axes[:, 0], models.items()):
            residual = y - fit.predicted_al_mas
            z = (residual / errors)[fit.mask]
            if not np.isclose(z @ z, fit.chi2_al):
                raise ValueError("Check the data, row order and uncertainties.")
            keep = fit.mask[:n]
            ax.axhline(0, color="0.7", lw=1)
            ax.errorbar(epoch + data.t_ast_yr[keep], residual[:n][keep],
                        yerr=data.ast_err[keep], fmt="o", ms=3.5,
                        color="0.15", ecolor="0.5", lw=0.8)
            periods = sorted(o.period_days for o in fit.orbits)
            if periods:
                name += " (" + ", ".join(f"{p:.2f} d" for p in periods) + ")"
            ax.set_title(name, loc="left", fontsize=14)
            stat = "Pair " if companion is not None else ""
            ax.set_title(stat + rf"$\chi^2_\nu = {reduced_chi2(fit):.2f}$",
                         loc="right", fontsize=14)
            ax.margins(y=0.15)
        fig.supylabel("Along-scan residual (mas)", fontsize=15)
        axes[-1, 0].set_xlabel("Epoch (yr)")
        return fig


def compare_hosts(full, a, b):
    """Compare both possible hosts and no-orbit models on the same visits."""
    print("Model             Light     Period (d)     χ²ν      ΔBIC")
    best = min(full["bic"].values())
    for light in (False, True):
        for kind, label in [("linear", "Linear"), ("acceleration", "Acceleration"),
                            (a, "Orbit on A"), (b, "Orbit on B")]:
            choices = [v for k, v in full["comparisons"].items()
                       if k[0] == kind and k[2] == light]
            if not choices:
                continue
            row = min(choices, key=lambda x: x["bic"])
            period = f'{row["periods"][0]:.2f}' if row["periods"] else "—"
            print(f'{label:17} {"yes" if light else "no":5} {period:12} '
                  f'{row["chi2"]/row["dof"]:8.2f} {row["bic"]-best:9.1f}')


def compare_models(result):
    """Print the complete cascade in order of increasing parameter count."""
    scores = result["fit_models"]
    best = min(row["bic"] for row in scores.values() if row)
    print("Model                              Npar      χ²ν       ΔBIC    Periods (d)")
    for name, row in sorted(scores.items(), key=lambda item: -item[1]["dof"] if item[1] else 0):
        if row is None:
            print(name, "Fit unavailable")
            continue
        periods = ", ".join(f"{p:.2f}" for p in sorted(row["periods"]))
        label = name.replace("_and_", " + ").replace("_", " ").capitalize()
        print(f'{label:34} {result["n"]-row["dof"]:4} {row["reduced_chi2"]:8.2f} '
              f'{row["bic"]-best:10.1f}    {periods}'.rstrip())


def show_transits(rows):
    """Preview a few Gaia transits without rounding the input measurements."""
    print(f"{len(rows)} transits")
    print("Time (yr)   Scan (rad)   Parallax factor   AL (mas)   Error (mas)")
    for row in rows[:3]:
        print(f'{row["t_ast_yr"]:9.4f}   {row["psi"]:10.4f}   {row["plx_factor"]:15.4f}'
              f'   {row["ast_obs"]:8.3f}   {row["ast_err"]:11.4f}')


def compare_orbits(result):
    """Compare the main orbital alternatives against the best BIC in the cascade."""
    scores = result["fit_models"]
    best = min(row["bic"] for row in scores.values() if row)
    print("Model                             χ²ν       ΔBIC")
    for key in ("one_orbit", "two_orbits", "two_orbits_and_acceleration"):
        row = scores[key]
        label = key.replace("_and_", " + ").replace("_", " ").capitalize()
        if row is None:
            print(label, "unavailable")
            continue
        count = result["n"] - row["dof"]
        print(f'{count}p  {label:25} {row["reduced_chi2"]:7.2f}  {row["bic"] - best:9.1f}')


def compare_predictions(result):
    """Compare prediction errors for visits omitted from the fit."""
    check = result.get("holdout", {})
    if "loss" not in check:
        print(check.get("reason", "The fit did not qualify for a prediction test."))
        return
    for model, score in check["loss"].items():
        label = model.replace("_and_", " + ").replace("_", " ").capitalize()
        if score is None:
            print(label, "unavailable")
        else:
            print(f'{label:25} {score["n"]} visits   RMS = {score["rms_mas"]:.3f} mas')


def predict_late_visits(epochs, neighbor, solver):
    """Repeat both period searches without the last fifth of visit groups."""
    from gaiamock3plus import gaiamock_blends as blends

    t = np.asarray(epochs["t_ast_yr"])
    order = np.argsort(t)
    group = np.empty(len(t), dtype=int)
    group[order] = np.cumsum(np.r_[0, np.diff(t[order]) * 365.25 > 0.5])
    test = group >= 0.8 * group.max()
    if (~test).sum() <= 13 or not test.any():
        raise ValueError("Too few independent visits for the prediction check.")
    train = {k: v[~test] if isinstance(v, np.ndarray) and v.shape == t.shape else v
             for k, v in epochs.items()}
    template = blends.pull_template(epochs, neighbor)
    scores = {}
    for name, amplitude in [("Orbit alone", 0.), ("Orbit + neighbor", None)]:
        fit = blends.fit_linear_pull(train, neighbor, solver, amplitude=amplitude)
        design = blends._design(epochs, *fit["theta"], solver)
        prediction = design @ fit["mu"][:9] + fit["amplitude"] * template
        if not np.allclose(prediction[~test], fit["model"]):
            raise ValueError("The prediction does not reproduce the training fit.")
        residual = epochs["ast_obs"][test] - prediction[test]
        scores[name] = dict(period=fit["theta"][0], rms=np.sqrt(np.mean(residual**2)),
                            n=int(test.sum()))
    return scores

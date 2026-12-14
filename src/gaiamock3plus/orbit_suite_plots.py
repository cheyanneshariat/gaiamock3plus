"""gaiamock3+ fit diagnostics in the project's compact figure style."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs


STYLE = Path(__file__).resolve().parent / "sample_fit" / "validation.mplstyle"
RED = "#a32933"
BLUE = "#386482"
GREY = "0.58"


def _epochs(ax, x, y, sigma, label=None):
    ax.errorbar(x, y, yerr=sigma, fmt="o", ms=2.8, lw=0.75, capsize=0,
                color="black", alpha=0.75, label=label)


def sky_orbit(data, fit, component=0, *, ax=None, c_funcs=None):
    """Native orbit panel after removing the other fitted AL terms."""
    if ax is None:
        _, ax = plt.subplots()
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    p = fit.orbit_parameters[component]
    use = fit.mask
    target = data.ast_obs-(fit.predicted_al_mas-fit.orbit_al_mas[component])
    gm.plot_2d_orbit_and_residuals(
        data.t_ast_yr[use], data.psi[use], data.plx_factor[use], target[use], data.ast_err[use],
        p["period_days"], p["eccentricity"], p["tp_days"], 0., 0., 0., 0., 0.,
        p["A"], p["B"], p["F"], p["G"], "dr4", c_funcs, ax=ax)
    for line in ax.lines:
        if line.get_color() == "b":
            line.set_color(RED)
        if line.get_marker() == "o":
            line.set_markersize(3)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"$\Delta\alpha_\ast$ (mas)", fontsize=14)
    ax.set_ylabel(r"$\Delta\delta$ (mas)", fontsize=14)
    return ax


def plot_eclipse(data, result, truth):
    """Show the eclipse mask, photocenter orbit and fit residuals."""
    details = result["details"]
    fit = result["fit"]
    use = details["mask"]
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11.25, 3.25), layout="constrained")
        fold, sky, residual = axes
        fold.plot(truth["phase"], truth["relative_flux"], color=BLUE)
        fold.plot(truth["gaia_phase"][use], truth["gaia_flux"][use], "k.", ms=3, alpha=.65)
        fold.plot(truth["gaia_phase"][~use], truth["gaia_flux"][~use], "x", color=RED, ms=6,
                  label="Excluded")
        fold.set(xlabel="Binary phase", ylabel="Relative flux")
        fold.legend(loc="lower right")
        sky_orbit(data, fit, ax=sky)
        t = data.t_ast_yr[use]
        baseline = details["baseline"]
        residual.plot(t, (data.ast_obs-baseline.predicted_al_mas)[use], "o", ms=3, mfc="none",
                      mec=GREY, alpha=.65, label="Without orbit")
        _epochs(residual, t, (data.ast_obs-fit.predicted_al_mas)[use], data.ast_err[use], "With orbit")
        residual.axhline(0., color=RED, lw=1)
        residual.set(xlabel="Years from J2017.5", ylabel="Along-scan residual (mas)")
        residual.legend(loc="lower right")
    return fig


def plot_astrometry(data, result):
    """Show the fitted AL data and component panels from the same fit."""
    fit = result["fit"]
    count = len(fit.orbits)
    use = fit.mask
    p = data.ast_obs[use] - fit.baseline_al_mas[use]
    q = fit.predicted_al_mas[use] - fit.baseline_al_mas[use]
    t = data.t_ast_yr[use]
    with plt.style.context(STYLE):
        fig = plt.figure(figsize=(7.1+2.4*(count-1), 3.55), layout="constrained")
        grid = fig.add_gridspec(2, count+1, width_ratios=[1.55]+[1]*count, height_ratios=(2.2, 1))
        series = fig.add_subplot(grid[0, 0])
        residual = fig.add_subplot(grid[1, 0], sharex=series)
        _epochs(series, t, p, data.ast_err[use], "Gaia epochs")
        series.plot(t, q, "o", mfc="none", color=RED, ms=4, mew=.85, label="Fit")
        series.set_ylabel("Orbital AL (mas)", fontsize=13)
        series.legend(loc="lower left", bbox_to_anchor=(0, 1), ncol=2, borderaxespad=0.)
        series.tick_params(labelbottom=False)
        _epochs(residual, t, p-q, data.ast_err[use])
        residual.axhline(0., color=RED, lw=1)
        residual.set_xlabel("Years from J2017.5")
        residual.set_ylabel("Residual (mas)", fontsize=11)
        for i in range(count):
            sky = fig.add_subplot(grid[:, i+1])
            sky_orbit(data, fit, i, ax=sky)
            period = fit.orbit_parameters[i]["period_days"]
            sky.set_title(f"{period:.2f} d")
    return fig


def plot_velocities(rv, result):
    """Plot the sum of the component's velocities and the measured residual."""
    fit = result["fit"]
    actual = np.asarray(rv["rv_kms"])
    t = np.asarray(rv["t_day"])/365.25
    sigma = np.asarray(rv["sigma_kms"])
    with plt.style.context(STYLE):
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(6.0, 4.2),
                                 height_ratios=(2.2, 1), layout="constrained")
        _epochs(axes[0], t, actual, sigma, "Measured")
        axes[0].plot(t, fit.predicted_rv_kms, "o", mfc="none", color=RED, ms=4, label="Joint fit")
        axes[0].set_ylabel("Radial velocity (km/s)", fontsize=13)
        axes[0].legend()
        _epochs(axes[1], t, actual-fit.predicted_rv_kms, sigma)
        axes[1].axhline(0., color=RED, lw=1)
        axes[1].set_xlabel("Years from J2017.5")
        axes[1].set_ylabel(r"$\Delta v$ (km/s)", fontsize=11)
    return fig


def plot_period_modes(result, index=0, truth_days=None):
    """Show trial periods ordered from shortest to longest within each fit."""
    fit = result["fit"]
    trials = result["details"]["trials"]
    success = [row for row in trials if row["status"] == "fit"]
    if not success or fit is None:
        raise ValueError("plot needs at least one converged search")
    with plt.style.context(STYLE):
        fig, ax = plt.subplots(figsize=(5.4, 3.15), layout="constrained")
        p = [sorted(t["periods_days"])[index] for t in success]
        q = [t["objective"]-fit.objective for t in success]
        ax.scatter(p, q, color="black", s=19, label="Trial minima")
        if truth_days is not None:
            ax.axvline(truth_days, color=RED, ls="--", label="Injected period")
        ax.set(xscale="log", xlabel="Period (days)", ylabel=r"$\Delta$ objective")
        limits = ax.get_xlim()
        ticks = [x for x in (5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
                 if limits[0] <= x <= limits[1]]
        if len(ticks) >= 2:
            ax.set_xticks(ticks, [str(x) for x in ticks])
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return fig


def plot_windows(x, counts, sigma, model, component, background, positions, colors, *, labels=None):
    """Show the LSF, original CCD samples, fitted stellar light and residuals."""
    shape = counts.shape
    epoch_count, ccd_count, _ = shape
    if len(positions) > 1:
        distance = abs(positions[1]-positions[0])
        at = int(np.argmin(abs(distance-np.median(distance))))
    else:
        at = epoch_count//2
    j = ccd_count//2
    example = (at, j)
    offsets = x[example]-positions[0, at]
    labels = labels or [f"Star {i+1}" for i in range(len(component))]
    colors_plot = (BLUE, "#678048", "#826494")
    with plt.style.context(STYLE):
        fig, panels = plt.subplots(1, 3, figsize=(11.0, 3.45), layout="constrained")
        response, samples, residual = panels
        grid = np.linspace(-345., 345., 500)
        for field, ls in [(1, "-"), (2, "--")]:
            response.plot(grid, gs.gaia_profile(grid, 0., float(colors[0]), field), color=BLUE,
                          ls=ls, label=f"Field {field}")
        response.set(xlabel="Along-scan offset (mas)", ylabel="Light fraction per sample")
        response.legend()
        _epochs(samples, offsets, counts[example], sigma[example], "CCD samples")
        for k, (row, label) in enumerate(zip(component, labels)):
            samples.plot(offsets, row[example]+background[example], ls="--",
                         color=colors_plot[k % len(colors_plot)], label=label)
        samples.plot(offsets, model[example], color=RED, label="Sum")
        samples.set(xlabel="Along-scan offset (mas)", ylabel=r"Electrons per sample")
        samples.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0),
                       ncol=2, fontsize=8.5, columnspacing=1., handlelength=1.8)
        standardized = (counts-model)/sigma
        residual.hist(standardized.ravel(), bins=np.linspace(-5., 5., 41), density=True,
                      histtype="step", color="black", lw=1.35)
        residual_grid = np.linspace(-4.9, 4.9, 250)
        residual.plot(residual_grid, np.exp(-.5*residual_grid**2)/np.sqrt(2*np.pi), color=RED)
        residual.set(xlabel="Sample residual / error", ylabel="Density")
    return fig


def save_figure(fig, output):
    """Write the same figure as a compact vector PDF and a readable PNG."""
    path = Path(output)
    fig.savefig(path.with_suffix(".png"), dpi=250)
    fig.savefig(path.with_suffix(".pdf"))

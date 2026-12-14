"""Diagnostics for the two DR4 examples."""
import matplotlib.pyplot as plt
import numpy as np

STYLE = {
    "font.family": "serif",
    "mathtext.fontset": "dejavuserif",
    "font.size": 15,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.labelsize": 17,
    "axes.linewidth": 1.1,
    "legend.frameon": False,
}
BLUE, ORANGE = "#156698", "#b64b07"


def panel():
    return plt.figure(figsize=(6.4, 5.35), layout="constrained")


def plot_pull(data, neighbor, fit):
    from gaiamock3plus import gaiamock_blends as gb

    x, _ = gb.neighbour_separations(data, neighbor)
    pull = fit["amplitude"] * fit["T"]
    residual = data["ast_obs"] - fit["model"]
    assert np.isclose(np.sum((residual / data["ast_err"]) ** 2), fit["chi2"])
    with plt.rc_context(STYLE):
        fig = panel()
        ax = fig.subplots()
        ax.axhline(0, color=".7", lw=1)
        for flag, marker, color, label in [
            (False, "o", "black", "Single peak"),
            (True, "s", BLUE, "Multiple peaks"),
        ]:
            use = data["multipeak"] == flag
            ax.errorbar(
                x[use],
                (residual + pull)[use],
                yerr=data["ast_err"][use],
                fmt=marker,
                ms=4.5,
                color=color,
                ecolor=".65",
                lw=1,
                label=label,
            )
        ax.plot(x, pull, "_", color=ORANGE, ms=12, mew=2.2, label="Fitted shift")
        ax.set(xlabel="Neighbor offset along scan (mas)", ylabel="Centroid shift (mas)")
        ax.legend(loc="upper left", fontsize=13, handlelength=1, handletextpad=0.4)
        return fig


def plot_orbits(epoch, fit):
    """Project each AL residual onto east after removing the fitted north term."""
    t = 365.25 * epoch["t_ast_yr"]
    s, c = np.sin(epoch["psi"]), np.cos(epoch["psi"])
    use = (abs(s) >= 0.3) & fit.mask
    residual = epoch["ast_obs"] - fit.predicted_al_mas
    assert np.isclose(
        np.sum((residual[fit.mask] / epoch["ast_err"][fit.mask]) ** 2), fit.chi2_al
    )
    with plt.rc_context(STYLE):
        fig = panel()
        axes = fig.subplots(2, 1, sharex=True)
        for j, i in enumerate(
            sorted(range(2), key=lambda i: fit.orbits[i].period_days)
        ):
            o = fit.orbits[i]
            q = fit.orbit_parameters[i]
            phase = ((t - o.tp_days) / o.period_days) % 1

            def sky(E):
                x = np.cos(E) - o.eccentricity
                y = np.sqrt(1 - o.eccentricity**2) * np.sin(E)
                return q["B"] * x + q["G"] * y, q["A"] * x + q["F"] * y

            E = np.linspace(0, 2 * np.pi, 4001)
            model_phase = (E - o.eccentricity * np.sin(E)) / (2 * np.pi)
            east, north = sky(np.interp(phase, model_phase, E))
            assert np.allclose(s * east + c * north, fit.orbit_al_mas[i], atol=2e-5)
            point = (residual + fit.orbit_al_mas[i] - north * c)[use] / s[use]
            ax = axes[j]
            ax.plot(model_phase, sky(E)[0], color=[BLUE, ORANGE][j], lw=2.3)
            ax.errorbar(
                phase[use],
                point,
                yerr=epoch["ast_err"][use] / abs(s[use]),
                fmt="o",
                color="black",
                ms=3.5,
                lw=0.9,
                zorder=3,
            )
            ax.set_title(f"Orbit {j+1}", loc="left", fontsize=15)
            ax.set_title(f"{o.period_days:.2f} days", loc="right", fontsize=15)
            ax.set_xlim(-0.02, 1.02)
            ax.margins(y=0.13)
        fig.supylabel("East offset (mas)", fontsize=17)
        axes[-1].set_xlabel("Orbital phase")
        return fig


def _residual_panel(ax, epoch, prediction, chi2, npar, label):
    x = 2017.5 + epoch["t_ast_yr"]
    y = epoch["ast_obs"] - prediction
    sigma = epoch["ast_err"]
    if not np.isclose(np.sum((y / sigma) ** 2), chi2):
        raise ValueError("The residuals do not reproduce the fitted chi-square.")
    ax.axhline(0, color="0.68", lw=1)
    ax.errorbar(x, y, yerr=sigma, fmt="o", color="0.12", ms=3.4, lw=0.85, ecolor="0.4")
    ax.margins(x=0.025, y=0.1)
    ax.set_title(f"{npar}p   {label}", loc="left", size=13)
    ax.set_title(rf"$\chi^2_\nu = {chi2/(len(y)-npar):,.2f}$", loc="right", size=14)


def plot_cascade(epoch, result):
    """Compare residuals from the main fits, using the same visits throughout."""
    stages = [
        ("baseline", "Position, proper motion and parallax"),
        ("acceleration", "Acceleration"),
        ("jerk", "Jerk"),
        ("one_orbit", "One orbit"),
        ("one_orbit_and_acceleration", "One orbit + acceleration"),
        ("one_orbit_and_scan_angle", "One orbit + scan angle"),
        ("two_orbits", "Two orbits"),
    ]
    with plt.rc_context({**STYLE, "font.size": 12}):
        fig, axes = plt.subplots(
            len(stages), 1, sharex=True, figsize=(9, 12), layout="constrained"
        )
        for ax, (key, label) in zip(axes, stages):
            fit = result["fits"][key]
            if not fit.mask.all():
                raise ValueError("The example requires all visits in every fit.")
            _residual_panel(
                ax, epoch, fit.predicted_al_mas, fit.chi2_al, fit.n_parameters, label
            )
        axes[-1].set_xlabel("Epoch (yr)")
        fig.supylabel("Along-scan residual (mas)", fontsize=16)
        return fig


def _sky_panel(ax, data, prediction, period, phase, ecc, coeff, color, title):
    """Locate each scan on the sky conditional on its fitted across-scan position."""
    B, G, A, F = coeff

    def xy(E):
        X = np.cos(E) - ecc
        Y = np.sqrt(1 - ecc**2) * np.sin(E)
        return B * X + G * Y, A * X + F * Y

    E = np.linspace(0, 2 * np.pi, 10001)
    x, y = xy(E)
    M = (2 * np.pi * 365.25 * data["t_ast_yr"] / period - phase) % (2 * np.pi)
    east, north = xy(np.interp(M, E - ecc * np.sin(E), E))
    s, c = np.sin(data["psi"]), np.cos(data["psi"])
    delta = data["ast_obs"] - prediction
    px, py = east + s * delta, north + c * delta
    dx, dy = s * data["ast_err"], c * data["ast_err"]
    ax.plot(x, y, color=color, lw=2.2)
    ax.plot([px - dx, px + dx], [py - dy, py + dy], color="0.4", lw=0.9)
    ax.scatter(px, py, s=10, c="0.12", zorder=3)
    ax.scatter(0, 0, marker="+", s=110, lw=1.8, c="black", zorder=4)
    ax.scatter(
        x[0],
        y[0],
        marker="x",
        s=55,
        lw=1.9,
        c=ORANGE if color == BLUE else BLUE,
        zorder=4,
    )
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_box_aspect(0.78)
    ax.margins(0.10)
    ax.invert_xaxis()
    from gaiamock3plus.gaiamock_orbits import _photocenter_summary

    elements = _photocenter_summary([A, B, F, G], None)
    ax.text(
        0.04,
        0.05,
        rf"$a_0={elements['a0_mas']:.2f}$ mas"
        + "\n"
        + rf"$e={ecc:.3f},\ i={elements['inclination_deg']:.1f}^\circ$",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=12,
        color=color,
    )
    ax.set_title(title, loc="left", fontsize=14)
    ax.set_title(f"{period:.2f} d", loc="right", fontsize=14)
    ax.set_xlabel("East offset (mas)", fontsize=14)
    ax.set_ylabel("North offset (mas)", fontsize=14)
    return s * east + c * north


def plot_sky_orbits(epoch, fit):
    """Plot the two fitted photocenter orbits, inner first."""
    with plt.rc_context({**STYLE, "font.size": 12}):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
        for j, i in enumerate(
            sorted(range(2), key=lambda i: fit.orbits[i].period_days)
        ):
            o = fit.orbits[i]
            q = fit.orbit_parameters[i]
            along = _sky_panel(
                axes[j],
                epoch,
                fit.predicted_al_mas,
                o.period_days,
                2 * np.pi * o.tp_days / o.period_days,
                o.eccentricity,
                [q[k] for k in "BGAF"],
                (BLUE, ORANGE)[j],
                ("Orbit 1 (inner)", "Orbit 2 (outer)")[j],
            )
            if not np.allclose(along, fit.orbit_al_mas[i], atol=2e-5):
                raise ValueError("Sky projection disagrees with the fitted orbit.")
        return fig


def plot_blend_orbit(epochs, plain, blend):
    """Show the corrected sky orbit and compare the two fits on identical rows."""
    with plt.rc_context({**STYLE, "font.size": 11}):
        fig = plt.figure(figsize=(10.5, 4.6), layout="constrained")
        grid = fig.add_gridspec(2, 2, width_ratios=(1, 1.28))
        sky = fig.add_subplot(grid[:, 0])
        orbit = _sky_panel(
            sky,
            epochs,
            blend["model"],
            *blend["theta"],
            blend["mu"][5:9],
            BLUE,
            "Photocenter",
        )
        t, psi, pf = (epochs[k] for k in ("t_ast_yr", "psi", "plx_factor"))
        base = np.column_stack(
            [np.sin(psi), t * np.sin(psi), np.cos(psi), t * np.cos(psi), pf]
        )
        if not np.allclose(
            base @ blend["mu"][:5] + orbit + blend["amplitude"] * blend["T"],
            blend["model"],
            atol=2e-5,
        ):
            raise ValueError("Expected a single orbit and one neighbor template.")
        a = fig.add_subplot(grid[0, 1])
        b = fig.add_subplot(grid[1, 1], sharex=a, sharey=a)
        for ax, f, label in [(a, plain, "Orbit alone"), (b, blend, "With neighbor")]:
            _residual_panel(ax, epochs, f["model"], f["chi2"], f["n_par"], label)
            ax.set_ylabel("Residual (mas)", fontsize=12)
        a.tick_params(labelbottom=False)
        b.set_xlabel("Epoch (yr)", fontsize=14)
        return fig

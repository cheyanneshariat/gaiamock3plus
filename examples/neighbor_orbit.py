"""Fit standard Gaia DR4 transits with a predicted shift per visit. See docs/resolved.md."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from astropy.table import Table

from gaiamock3plus.dr4 import fit_dr4


def simulated_star():
    """A circular 620-day orbit and a toy scan-dependent shift with scale 0.8."""
    rng = np.random.default_rng(42)
    n = 90
    t = np.sort(rng.uniform(-2.6, 2.45, n))
    psi = rng.uniform(-np.pi, np.pi, n)
    ids = ((2**40 + np.arange(n)) << 16) + (np.arange(n) % 2) * 32768 + 17384
    f = np.cos(psi) * np.sin(2 * np.pi * t)
    phase = 2 * np.pi * t * 365.25 / 620
    orbit = 1.7 * np.cos(psi) * np.cos(phase) + 0.9 * np.sin(psi) * np.sin(phase)
    shift = 0.55 * np.sin(3 * psi)
    err = np.full(n, 0.08)
    y = 1.3 * f + orbit + 0.8 * shift + rng.normal(size=n) * err
    return Table(
        dict(
            transit_id=ids,
            t_ast_yr=t,
            psi=psi,
            plx_factor=f,
            ast_obs=y,
            ast_err=err,
            shift_mas=shift,
        )
    )


def fit_star(table, source_id, g, color, bias=None):
    ids = table["transit_id"]
    # Keep the measured positions intact. Fit one multiplier for all shifts.
    shifts = dict(zip(ids, table["shift_mas"]))
    return fit_dr4(
        table["t_ast_yr"],
        table["psi"],
        table["plx_factor"],
        table["ast_obs"],
        table["ast_err"],
        ids,
        source_id=source_id,
        g_mag=g,
        bp_rp=color,
        parallax_bias_mas=bias,
        pull_mas=shifts,
    )


def show_fit(table, fit, label, output):
    scale = fit["neighbor_amplitude"]
    if scale is None:
        raise ValueError("The neighbor comparison requires a nonzero shift.")
    m = fit["mask"]
    print(label, f"({m.sum()} of {len(m)} visits)")
    print(
        f'Without neighbor  P = {fit["ordinary_period_days"]:.2f} d, '
        f'reduced chi2 = {fit["ordinary_reduced_chi2"]:.2f}'
    )
    print(
        f'With neighbor     P = {fit["period_days"]:.2f} d, '
        f'reduced chi2 = {fit["reduced_chi2"]:.2f}, scale = {scale:.3f}'
    )
    if fit["template_alpha"] is not None:
        print("Both fits include a telescope offset.")
    print(
        f'Alternate period = {fit["runner_up_days"]:.2f} d, '
        f'neighbor delta BIC = {fit["neighbor_delta_bic"]:.2f}'
    )
    print("Passes initial screen:", fit["screen_pass"])
    if fit["checks"] is not None:
        checks = fit["checks"]
        print(
            "Withheld tests won:",
            checks["predict_wins"],
            "  Failed splits:",
            checks["split_fail"],
        )
    if not m.all():
        print("Excluded transit IDs", table["transit_id"][~m].tolist())

    shift = np.asarray(table["shift_mas"])[m]
    residual = fit["residual_mas"][m]
    sigma = np.asarray(table["ast_err"])[m] * fit["k"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    fig.suptitle(label)
    left.errorbar(shift, residual + scale * shift, sigma, fmt="k.", lw=0.8)
    x = np.array([shift.min(), shift.max()])
    left.plot(x, scale * x, color="#156799", label=f"Scale = {scale:.2f}")
    left.legend(frameon=False)
    left.set(
        xlabel="Predicted neighbor shift (mas)", ylabel="Residual + fitted shift (mas)"
    )
    right.axhline(0, color="0.6", lw=1)
    right.errorbar(2017.5 + table["t_ast_yr"][m], residual, sigma, fmt="k.", lw=0.8)
    right.set(xlabel="Year", ylabel="Along-scan residual (mas)")
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", help="Omit for the simulated star")
    parser.add_argument("--source-id", type=int)
    parser.add_argument("--g", type=float)
    parser.add_argument("--bp-rp", type=float)
    parser.add_argument("--bias-mas", type=float)
    parser.add_argument("--output", type=Path, default=Path("neighbor.png"))
    args = parser.parse_args()
    if args.csv:
        if args.source_id is None or args.g is None:
            parser.error("Supply --source-id and --g with the CSV.")
        table = Table.read(args.csv, format="ascii.csv")
        fit = fit_star(table, args.source_id, args.g, args.bp_rp, args.bias_mas)
        label = f"Gaia DR4 {args.source_id}"
    else:
        if any(
            v is not None for v in (args.source_id, args.g, args.bp_rp, args.bias_mas)
        ):
            parser.error("Supply a CSV to fit a real star.")
        table = simulated_star()
        fit = fit_star(table, 123, 15.0, 1.0, 0.0)
        label = "Simulated star"
    show_fit(table, fit, label, args.output)

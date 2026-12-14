"""Is gaiamock's analytic blended-centroid model (al_bias_binary, Lindegren et al. 2022) good enough for a tertiary
at 50-1500 mas?  We compare it with the centroid that a single-source LSF fit gives for a simulated 1-D Gaia window (as the DR4 IPD does
for single-peak windows).

Window model (ASSUMED, simplified):
  AL pixel 58.933 mas; window of 12 (G > 16) or 18 (G <= 16) samples, centred on the primary (sub-pixel phase averaged over 8 values).
  Two LSF shapes, both integrated over the pixel:
    'gauss'       Gaussian, sigma = 38 mas (as in gaiamock_fm/fm/gcore.py)
    'diffraction' band-averaged sinc^2 of a 1.45 m aperture (450-850 nm) smeared by a 20 mas Gaussian (gcore.diffraction_lsf).
  Neither is the calibrated Gaia LSF (Rowell et al. 2021), which DR4 does not publish.
  No noise: the bias is deterministic. The fit has free position and flux; background fixed at 0.
Centroid shift = fitted position - primary position, for a tertiary of flux ratio f = F3 / F_primary at projected AL separation s.
Lindegren model: shift = u * B(f, s/u) with B from gaiamock.al_bias_binary (q = 0: the tertiary's mass does not move the primary here).
   python tertiary_validation/bias_calibration.py   -> tertiary_validation/out/bias_calibration.npz, .png, .txt"""
import os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path.insert(0, ROOT); os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
from gaiamock3plus import gaiamock as gm
from scipy.optimize import least_squares
from scipy.ndimage import gaussian_filter1d
PIX = 58.933


def lsf_table(kind):
    x = np.arange(-4000.0, 4000.01, 1.0)
    if kind == "gauss":
        p = np.exp(-0.5 * (x / 38.0) ** 2)
    else:
        mas = 206264806.0; p = np.zeros_like(x)
        for lam in np.linspace(450e-9, 850e-9, 9): p += np.sinc(1.45 * x / mas / lam) ** 2
        p = gaussian_filter1d(p, 20.0)
    p /= np.trapz(p, x); c = np.concatenate([[0.0], np.cumsum(0.5 * (p[1:] + p[:-1]) * np.diff(x))]); c /= c[-1]
    return x, c


def pixel_profile(xtab, ctab, centres, pos):
    """flux fraction of a unit point source at `pos` falling in pixels centred at `centres` (pixel width PIX)"""
    return np.interp(centres - pos + PIX / 2, xtab, ctab) - np.interp(centres - pos - PIX / 2, xtab, ctab)


def centroid_shift(s, f, n, phase, xtab, ctab):
    centres = (np.arange(n) - (n - 1) / 2) * PIX + phase                       # window centred on the primary, sub-pixel phase
    d = pixel_profile(xtab, ctab, centres, 0.0) + f * pixel_profile(xtab, ctab, centres, s)
    w = 1 / np.sqrt(np.maximum(d, 1e-6))                                          # Poisson weights of the noise-free data
    r = least_squares(lambda p: w * (p[1] * pixel_profile(xtab, ctab, centres, p[0]) - d), x0=[f / (1 + f) * s if abs(s) < 60 else 0.0, 1 + f], method="lm")
    return r.x[0]


def lindegren(s, f, u=90.0):
    return np.array([gm.al_bias_binary(x, q=0.0, f=f, u=u) for x in np.atleast_1d(s)])


if __name__ == "__main__":
    S = np.concatenate([-np.geomspace(1500, 5, 60), np.geomspace(5, 1500, 60)]); FS = [0.02, 0.1, 0.3, 0.6, 1.0]; out = {}
    for kind in ("gauss", "diffraction"):
        xt, ct = lsf_table(kind)
        for n in (12, 18):
            for f in FS:
                out[(kind, n, f)] = np.array([np.mean([centroid_shift(s, f, n, ph, xt, ct) for ph in np.linspace(-PIX / 2, PIX / 2, 8, endpoint=False)]) for s in S])
    lin = {f: lindegren(S, f) for f in FS}
    # best-fitting u per LSF / f (least squares over |s| < 600 mas)
    us = np.linspace(50, 160, 111); lines = []
    for kind in ("gauss", "diffraction"):
        for n in (12, 18):
            for f in FS:
                m = np.abs(S) < 600; y = out[(kind, n, f)]
                err = [np.sqrt(np.mean((lindegren(S[m], f, u) - y[m]) ** 2)) for u in us]; ub = us[int(np.argmin(err))]
                r90 = np.sqrt(np.mean((lin[f][m] - y[m]) ** 2)); mx = np.max(np.abs(lin[f] - y)); peak = np.max(np.abs(y))
                lines.append(f"{kind:12s} n={n:2d} f={f:4.2f}: max |shift| {peak:7.2f} mas; Lindegren u=90: rms diff {r90:6.2f}, max diff {mx:6.2f} mas; best u {ub:5.1f} (rms {min(err):5.2f})")
    open(os.path.join(HERE, "out", "bias_calibration.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
    np.savez(os.path.join(HERE, "out", "bias_calibration.npz"), S=S, FS=FS, **{f"{k[0]}_{k[1]}_{k[2]}": v for k, v in out.items()}, **{f"lin_{f}": v for f, v in lin.items()})
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 14, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True})
    fig, ax = plt.subplots(1, 2, figsize=(14, 5), sharey=True); cols = plt.cm.viridis(np.linspace(0, 0.9, len(FS)))
    for a, n in zip(ax, (12, 18)):
        for f, c in zip(FS, cols):
            a.plot(S, out[("gauss", n, f)], color=c, lw=2, label=f"$f={f}$"); a.plot(S, out[("diffraction", n, f)], color=c, lw=1.5, ls="--"); a.plot(S, lin[f], color=c, lw=1, ls=":")
        a.axhline(0, color="0.6", lw=0.8); a.set_xlabel(r"projected along-scan separation $s$ [mas]"); a.text(0.03, 0.95, f"{n}-sample window\nsolid: Gaussian LSF fit; dashed: diffraction LSF\ndotted: Lindegren model, $u=90$ mas", transform=a.transAxes, va="top", fontsize=11)
    ax[0].set_ylabel("centroid shift [mas]"); ax[1].legend(loc="lower right", frameon=False); fig.tight_layout(); fig.savefig(os.path.join(HERE, "out", "bias_calibration.png"), dpi=130); print("saved tertiary_validation/out/bias_calibration.png")

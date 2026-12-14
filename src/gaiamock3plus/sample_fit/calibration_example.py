"""Calibrate on independent simulated isolated stars, then test held-out stars.

This demonstrates the calibration machinery. It does not establish a real DR4
LSF. The optional stress changes the instrument shape outside the fitted basis.
Run serially: python sample_fit/calibration_example.py NEW_OUTPUT_DIRECTORY
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ["OMP_NUM_THREADS"] = "2"
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as el


def calibrator(nu, seed, label, stress=False):
    rng = np.random.default_rng(seed)
    ra, dec = rng.uniform(0, 360), np.degrees(np.arcsin(rng.uniform(-0.9, 0.9)))
    scans = gm.get_gost_one_position(ra, dec, "dr4")
    psi, pf, jd = gm.fetch_table_element(
        ["scanAngle[rad]", "parallaxFactorAlongScan",
         "ObservationTimeAtBarycentre[BarycentricJulianDateInTCB]"], scans
    )
    t = (np.asarray(jd) - 2457936.875) / 365.25
    fov = gs.fov_from_times(t)
    index = np.unique(np.linspace(0, len(t) - 1, min(40, len(t))).astype(int))
    t, psi, pf, fov = [np.asarray(a)[index] for a in (t, psi, pf, fov)]
    astro = (0.0, 0.0, 5.0, 3.0, -4.0)
    d = gs.simulate_windows(t, psi, pf, astro, (np.zeros(len(t)), np.zeros(len(t))),
                            None, 14.5, rng, colours=(nu, nu),
                            lsf_truth=dict(gaia_edr3=True, fov=fov), centring_mas=35.0)
    for key in ("x", "counts", "sigma"):
        d[key] = d[key][:, :2].copy()
    u = (astro[0] + astro[3] * t) * np.sin(psi) + (astro[1] + astro[4] * t) * np.cos(psi) + astro[2] * pf
    profile = np.zeros_like(d["x"])
    for field in (1, 2):
        curve = gs.gaia_lsf_density(nu, field).copy()
        shift = 0.0
        if stress:
            # A known simulation-only distortion, independent of the fitted
            # Gaussian-feature basis and of calibration-star noise/astrometry.
            x = gs._GRID01
            curve *= np.exp(0.025 * np.cos(x / 67.0) * np.exp(-0.5 * (x / 210.0) ** 2))
            curve /= curve.sum() * 0.1 / gs.PIX
            shift = 0.6 if field == 1 else -0.4
        mask = fov == field
        profile[mask] = np.interp(d["x"][mask] - u[mask, None, None] - shift,
                                  gs._GRID01, curve, left=0.0, right=0.0)
    amplitude = d["n_counts"] * rng.uniform(0.95, 1.05, (len(t), 2, 1))
    background = rng.uniform(12.0, 28.0, (len(t), 2, 1))
    expectation = amplitude * profile + background
    d["counts"] = rng.poisson(expectation) + gs.READ_NOISE * rng.normal(size=expectation.shape)
    d["sigma"] = np.sqrt(expectation + gs.READ_NOISE ** 2)
    d["background"] = background
    return dict(data=d, nu_eff=float(nu), label=label)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output")
    parser.add_argument("--stress", action="store_true")
    parser.add_argument("--max-nfev", type=int, default=100)
    args = parser.parse_args()
    out = Path(args.output)
    if out.exists():
        raise FileExistsError("choose a new versioned output directory")
    out.mkdir(parents=True)
    t0 = time.monotonic()
    training = [calibrator(nu, 70100 + 10 * j + k, f"training_{j}_{k}", args.stress)
                for j, nu in enumerate(gs.GAIA_NU) for k in range(2)]
    heldout = [calibrator(nu, 73100 + j, f"heldout_{j}", args.stress)
               for j, nu in enumerate((1.30, 1.42, 1.54, 1.66))]
    print("independent calibration stars", len(training), "held-out stars", len(heldout), flush=True)
    result = el.fit_calibration(training, nu_grid=np.array(gs.GAIA_NU), max_nfev=args.max_nfev,
                                provenance=dict(kind="SIMULATION", stress_shape=args.stress,
                                                geometry="GaiaMock DR4 scan history",
                                                training_photometry="per-window fitted normalization/background",
                                                sigma="known generating Poisson/read variance, conditional idealization"))
    el.save_calibration(out / "calibration.npz", result)
    print("calibration", result["metadata"], flush=True)
    heldout_results = el.evaluate_isolated(heldout, result)
    report = dict(calibration=result["metadata"], heldout=heldout_results,
                  elapsed_seconds=time.monotonic() - t0,
                  training_seeds=[70100 + 10*j+k for j in range(5) for k in range(2)],
                  heldout_seeds=list(range(73100, 73104)))
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(heldout=heldout_results, elapsed_seconds=report["elapsed_seconds"]), indent=2), flush=True)


if __name__ == "__main__":
    main()

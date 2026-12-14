"""Local two-orbit posterior with Gaussian priors on linear coefficients."""
import numpy as np
from scipy.linalg import solve_triangular

from . import gaiamock_cascade as gc
from .gaiamock_orbits import _baseline
from .unresolved import _prepare


def sample_two_orbits(
    epoch,
    result,
    *,
    template=None,
    steps=3200,
    burn=400,
    seed=0,
    parallax_bias=0.0,
    axis_scale=100.0,
    outer_max=10**4.5,
    c_funcs=None,
):
    """Sample both astrometric orbits around a cascade solution with return_fits=True.

    Use the same epochs and optional template as the fit. Periods are in days,
    parallaxes and photocenter semimajor axes in mas. The sampler assumes the
    default 1 to 10,000 day search. The outer prior extends beyond that limit.
    See docs/unresolved.md for priors, flags and local-mode limitations.
    """
    import emcee
    from .gaiamock import read_in_C_functions

    win = result["selected"]
    if win not in ("two_orbits", "two_orbits_and_acceleration") or "fits" not in result:
        raise ValueError("need a two-orbit cascade result with return_fits=True")
    if not (
        isinstance(steps, (int, np.integer))
        and isinstance(burn, (int, np.integer))
        and 0 <= burn < steps - 19
        and np.isfinite(axis_scale)
        and axis_scale > 0
        and np.isfinite(outer_max)
        and outer_max > 1e4
        and np.isfinite(parallax_bias)
    ):
        raise ValueError("check chain length, burn, scales, prior bounds and parallax bias")
    best = result["fits"][win]
    data, _, _, selection = _prepare(epoch, result["k"], template)
    if result.get("calibration") != selection:
        raise ValueError("supply the same calibration template as the original fit")
    lib = c_funcs if c_funcs is not None else read_in_C_functions()
    t, p, f, y, sig = [getattr(data, k) for k in gc.KEYS]
    base, _ = _baseline(data, gc.MOTION_ORDER[win])
    scales = [1e5] * 4 + [1000.0] + [100.0] * (base.shape[1] - 5)
    for col in (data.extra_columns or {}).values():
        base = np.column_stack([base, col])
        scales.append(20.0)
    # Weak proper priors regularize the large-axis tail on short arcs.
    prior = 1 / np.array(scales + [axis_scale] * 8)
    init = []
    for o in sorted(best.orbits, key=lambda v: v.period_days):
        init.extend([np.log(o.period_days), 2 * np.pi * (o.tp_days / o.period_days % 1), o.eccentricity])
    init = np.array(init)
    rng = np.random.default_rng(seed)
    w = y / sig

    def matrix(x):
        cols = [base]
        for l, phi, e in x.reshape(2, 3):
            cols.append(gc.orbit_design(t, p, f, np.exp(l), phi, e, lib)[:, 5:])
        return np.column_stack(cols) / sig[:, None]

    A = matrix(init)
    ml = np.linalg.lstsq(A, w, rcond=None)[0]
    if not np.isclose(np.sum((A @ ml - w) ** 2), best.chi2, rtol=1e-5, atol=1e-4):
        raise ValueError("epoch likelihood does not reproduce the original fit")

    # Integrate over the linear terms by completing the square. The determinant
    # varies with both orbits and matters especially for partial arcs.
    def density(x, draw=False):
        if not (
            0 < x[0] < np.log(1e4)
            and x[0] < x[3] < np.log(outer_max)
            and 0 <= x[2] < 0.99
            and 0 <= x[5] < 0.99
            and abs(x[1] - init[1]) < np.pi
            and abs(x[4] - init[4]) < np.pi
        ):
            return -np.inf
        A = matrix(x)
        L = np.linalg.cholesky(A.T @ A + np.diag(prior**2))
        m = np.linalg.solve(L.T, np.linalg.solve(L, A.T @ w))
        if draw:
            return m + solve_triangular(L.T, rng.normal(size=len(m)), check_finite=False)
        return -0.5 * (np.sum((w - A @ m) ** 2) + np.sum((m * prior) ** 2)) - np.log(L.diagonal()).sum()

    chains = []
    for stage in range(2):
        start = init + rng.normal(size=(24, 6)) * np.array(
            [min(1e-4, np.exp(init[0]) * 1e-6), 0.002, 0.001, 0.0005, 0.002, 0.001]
        ) * (1 + 3 * stage)
        start[:, [2, 5]] = np.clip(abs(start[:, [2, 5]]), 1e-7, 0.989999)
        start[:, 0] = abs(start[:, 0])
        if not np.isfinite([density(x) for x in start]).all():
            raise ValueError("initial orbit too close to a prior boundary")
        s = emcee.EnsembleSampler(24, 6, density)
        s.random_state = np.random.RandomState(int(rng.integers(2**31))).get_state()
        s.run_mcmc(start, steps, progress=False)
        chains.append(s.get_chain(discard=burn))
    c = np.array(chains)
    tau = emcee.autocorr.integrated_time(np.concatenate(chains, axis=1), tol=0)
    x = c[:, ::10].reshape(-1, 6)
    b = np.array([density(u, True) for u in x])
    out = dict(
        joint_steps=steps,
        joint_tau_max=max(tau),
        joint_ess_min=(steps - burn) * 48 / max(tau),
        joint_outside=float(np.mean(np.exp(x[:, 3]) >= 1e4)),
    )
    samples = {"P1": np.exp(x[:, 0]), "P2": np.exp(x[:, 3]), "plx": b[:, 4] - parallax_bias}
    for i, block in enumerate((b[:, -8:-4], b[:, -4:]), 1):
        B, G, A, F = block.T
        samples[f"a{i}"] = gc.a0_from_thiele_innes(A, B, F, G)
    shifts = []
    for name, values in samples.items():
        h, m, l = np.quantile(values, [0.84, 0.50, 0.16])
        out.update({f"joint_{name}_{q}": v for q, v in zip((16, 50, 84), (l, m, h))})
        shifts.append(abs(np.diff(np.median(values.reshape(2, -1), axis=1))[0]) / max((h - l) / 2, 1e-10))
        if name == "a2":
            out["joint_a2_snr"] = 2 * m / max(h - l, 1e-12)
    out["joint_shift"] = max(shifts)
    out["weak_outer_axis"] = bool(out["joint_a2_snr"] < 3)
    out["short_chains"] = bool(not np.all(np.isfinite(tau) & (tau > 0)) or max(tau) * 20 > steps - burn)
    out["ensemble_disagreement"] = bool(max(shifts) > 0.3)
    out["joint_review"] = out["short_chains"] or out["weak_outer_axis"] or out["ensemble_disagreement"]
    samples["eccentricity1"] = x[:, 2]
    samples["eccentricity2"] = x[:, 5]
    if data.extra_columns:
        samples["field_amplitude"] = b[:, -9]
    return dict(summary=out, samples=samples)

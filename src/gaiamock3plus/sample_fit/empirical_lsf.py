"""Shared empirical AL-profile calibration from independent isolated stars.

The published, pixel-integrated EDR3 profiles are the initial shape and the
unmeasured far-wing continuation. Smooth positive shape corrections and origins
are fitted separately for the two fields of view. Calibration stars have their
own five-parameter astrometry. Counts and background are profiled per window.
Target stars are never part of this calibration likelihood.

This restricted implementation uses diagonal supplied sample errors and a
single window class. A calibration from simulated windows remains a simulation.
"""

from pathlib import Path
import hashlib
import json
from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock_samples as gs


CENTERS_MAS = np.array([-300.0, -120.0, -40.0, 40.0, 120.0, 300.0])
WIDTHS_MAS = np.array([170.0, 75.0, 38.0, 38.0, 75.0, 170.0])
DEFAULT_NU = np.array([1.24, 1.48, 1.72])
ASTRO_NAMES = ("ra", "dec", "plx", "pmra", "pmdec")


def _features(x):
    x = np.asarray(x, float)
    return np.exp(-0.5 * ((x[..., None] - CENTERS_MAS) / WIDTHS_MAS) ** 2)


def _colour_weights(nu, grid):
    if not grid[0] <= nu <= grid[-1]:
        raise ValueError("calibrator color is outside the declared support")
    if len(grid) == 1:
        return np.ones(1)
    j = min(int(np.searchsorted(grid, nu, side="right")) - 1, len(grid) - 2)
    j = max(j, 0)
    w = np.zeros(len(grid))
    q = (nu - grid[j]) / (grid[j + 1] - grid[j])
    w[j], w[j + 1] = 1.0 - q, q
    return w


def _linear_photometry(profile, counts, sigma):
    """Weighted linear source counts/background, independently per CCD window."""
    shape = counts.shape
    p, y, s = (np.asarray(a, float).reshape(-1, shape[-1])
               for a in (profile, counts, sigma))
    w = 1.0 / s ** 2
    a = np.sum(w * p ** 2, axis=1)
    b = np.sum(w * p, axis=1)
    c = np.sum(w, axis=1)
    d = np.sum(w * p * y, axis=1)
    e = np.sum(w * y, axis=1)
    det = a * c - b ** 2
    if np.any(det <= 1e-12 * np.maximum(a * c, 1e-300)):
        raise ValueError("isolated-star photometry is rank deficient")
    flux = (c * d - b * e) / det
    background = (a * e - b * d) / det
    # Exact nonnegative-flux linear profile. This remains defined at poor trial
    # positions instead of aborting an otherwise recoverable optimization.
    flux = np.maximum(flux, 0.0)
    background = (e - b * flux) / c
    model = flux[:, None] * p + background[:, None]
    return ((y - model) / s).reshape(shape), flux, background


def _prepare(calibrators, nu_grid, training=True):
    prepared, labels = [], []
    for i, item in enumerate(calibrators):
        d = item["data"]
        label = str(item.get("label", f"calibrator_{i}"))
        if label in labels:
            raise ValueError("calibrator labels must be unique")
        labels.append(label)
        if d.get("window", "1d") != "1d" or np.asarray(d["counts"]).ndim != 3:
            raise ValueError("empirical calibration currently supports 1D windows")
        nu = float(item["nu_eff"])
        weights = _colour_weights(nu, nu_grid)
        counts = np.asarray(d["counts"], float)
        sigma = np.asarray(d["sigma"], float)
        x = np.asarray(d["x"], float)
        if counts.shape != sigma.shape or counts.shape != x.shape:
            raise ValueError("calibration sample arrays must have identical shapes")
        if not np.all(np.isfinite(counts)) or not np.all(np.isfinite(x)):
            raise ValueError("calibration samples must be finite")
        if not np.all(np.isfinite(sigma) & (sigma > 0)):
            raise ValueError("calibration uncertainties must be finite and positive")
        t, psi, pf = (np.asarray(d[k], float) for k in ("t", "psi", "plx_factor"))
        fov = np.asarray(d["fov"], int)
        if any(a.shape != (len(counts),) for a in (t, psi, pf, fov)):
            raise ValueError("calibration geometry must be supplied per observation")
        if not np.all((fov == 1) | (fov == 2)):
            raise ValueError("field of view labels must be 1 or 2")
        matrix = np.column_stack((np.sin(psi), np.cos(psi), pf,
                                  t * np.sin(psi), t * np.cos(psi)))
        if np.linalg.matrix_rank(matrix) < 5:
            raise ValueError("each calibration star needs a full-rank astrometric design")
        start = item.get("start")
        if start is None:
            _, _, _, obs, err = gs.window_centroids(d)
            start = np.linalg.lstsq(matrix / err[:, None], obs / err, rcond=None)[0]
        elif isinstance(start, dict):
            start = np.array([start.get(k, 0.0) for k in ASTRO_NAMES])
        start = np.asarray(start, float)
        if start.shape != (5,) or not np.all(np.isfinite(start)):
            raise ValueError("calibration astrometric start must have five finite values")
        prepared.append(dict(data=d, matrix=matrix, start=start, weights=weights,
                             nu=nu, fov=fov, label=label))
    if not prepared:
        raise ValueError("at least one isolated star is required")
    if not training:
        return prepared
    if len(prepared) < 2:
        raise ValueError("use at least two independent isolated calibration stars")
    if set(np.concatenate([v["fov"] for v in prepared])) != {1, 2}:
        raise ValueError("both fields of view require calibration observations")
    for field in (1, 2):
        colour_support = np.vstack([v["weights"] for v in prepared if np.any(v["fov"] == field)])
        if np.linalg.matrix_rank(colour_support) < len(nu_grid):
            raise ValueError(f"calibration colors do not constrain field of view {field}")
    return prepared


@lru_cache(maxsize=32)
def _shape_basis(nu, field):
    """Remove flux and first-order origin tangents from smooth shape modes."""
    base = gs.gaia_lsf_density(nu, field)
    modes = base[:, None] * _features(gs._GRID01)
    modes -= base[:, None] * (modes.sum(axis=0) / base.sum())
    derivative = np.gradient(base, 0.1)
    zero_area_derivative = derivative - base * derivative.sum() / base.sum()
    modes -= zero_area_derivative[:, None] * ((derivative @ modes) / (derivative @ zero_area_derivative))
    return modes / np.maximum(base[:, None], 1e-100)


@lru_cache(maxsize=32)
def _endpoint_curve(nu, field, coefficient, shift):
    base = gs.gaia_lsf_density(nu, field)
    curve = base * np.exp(_shape_basis(nu, field) @ np.asarray(coefficient))
    curve /= curve.sum() * 0.1 / gs.PIX
    return np.interp(gs._GRID01 - shift, gs._GRID01, curve, left=0.0, right=0.0)


def _profile(offset, nu, fov, coefficient, shifts, nu_grid):
    """Exactly the same convex interpolation used by exported target tables."""
    fov = np.asarray(fov)
    w = _colour_weights(nu, nu_grid)
    result = np.zeros_like(offset)
    for field in (1, 2):
        keep = fov == field
        if not np.any(keep):
            continue
        for j in np.flatnonzero(w):
            curve = _endpoint_curve(float(nu_grid[j]), field,
                                    tuple(coefficient[field - 1, j]), float(shifts[field - 1]))
            result[keep] += w[j] * np.interp(offset[keep], gs._GRID01, curve, left=0.0, right=0.0)
    return result


def _table_from_parameters(nu_grid, coefficients, shifts):
    """Normalized full-support tables, retaining the initial far-wing assumption."""
    curves = np.empty((2, len(nu_grid), len(gs._GRID01)))
    for field in (1, 2):
        for j, nu in enumerate(nu_grid):
            curves[field - 1, j] = _endpoint_curve(float(nu), field, tuple(coefficients[field - 1, j]),
                                                   float(shifts[field - 1]))
    return dict(kind="table", n_modes=0, fov_shift=True, fov_shape=False,
                prior_sigma=1.0, nu=np.asarray(nu_grid), nominal=np.mean(curves, axis=0),
                nominal_fov=curves, modes=np.empty((0, len(gs._GRID01))), strict_colour_support=True)


def fit_calibration(calibrators, nu_grid=DEFAULT_NU, shape_prior_sigma=0.2,
                    origin_prior_sigma_mas=10.0, max_nfev=120, provenance=None):
    """Fit isolated stars jointly. Caller supplies their isolated-star selection.

    Each input is {'data': sample_dictionary, 'nu_eff': value, 'label': unique_id}.
    Optional start holds five-parameter astrometric starting values, not truth
    constraints. The returned covariance includes calibration-star astrometry
    and profiles linear counts/background. It assumes diagonal supplied errors.
    """
    nu_grid = np.asarray(nu_grid, float)
    if nu_grid.ndim != 1 or len(nu_grid) < 1 or np.any(np.diff(nu_grid) <= 0):
        raise ValueError("color grid must be one-dimensional and increasing")
    if shape_prior_sigma <= 0 or origin_prior_sigma_mas <= 0:
        raise ValueError("calibration prior widths must be positive")
    prepared = _prepare(calibrators, nu_grid)
    n_shape = 2 * len(nu_grid) * len(CENTERS_MAS)
    n_global = n_shape + 2
    q0 = np.concatenate([np.zeros(n_global)] + [v["start"] for v in prepared])

    def residual(q, prior=True):
        coefficient = q[:n_shape].reshape(2, len(nu_grid), len(CENTERS_MAS))
        shifts = q[n_shape:n_global]
        parts = []
        for i, star in enumerate(prepared):
            astro = q[n_global + 5 * i:n_global + 5 * (i + 1)]
            u = star["matrix"] @ astro
            d = star["data"]
            profile = _profile(d["x"] - u[:, None, None], star["nu"], star["fov"],
                               coefficient, shifts, nu_grid)
            r, _, _ = _linear_photometry(profile, d["counts"], d["sigma"])
            parts.append(r.ravel())
        if prior:
            parts.extend([q[:n_shape] / shape_prior_sigma,
                          shifts / origin_prior_sigma_mas])
        return np.concatenate(parts)

    scale = np.concatenate([np.full(n_shape, 0.1), np.ones(2),
                            np.tile([1.0, 1.0, 1.0, 1.0, 1.0], len(prepared))])
    lower, upper = np.full(len(q0), -np.inf), np.full(len(q0), np.inf)
    lower[:n_shape], upper[:n_shape] = -1.0, 1.0
    lower[n_shape:n_global], upper[n_shape:n_global] = -20.0, 20.0
    fit = least_squares(residual, q0, bounds=(lower, upper), x_scale=scale,
                        max_nfev=max_nfev, diff_step=1e-5, ftol=1e-8, xtol=1e-8, gtol=1e-6)
    js = fit.jac * scale[None, :]
    _, singular, vt = np.linalg.svd(js, full_matrices=False)
    keep = singular > singular[0] * 1e-10
    cov_scaled = (vt[keep].T / singular[keep] ** 2) @ vt[keep]
    covariance = scale[:, None] * cov_scaled * scale[None, :]
    coefficient = fit.x[:n_shape].reshape(2, len(nu_grid), len(CENTERS_MAS))
    shifts = fit.x[n_shape:n_global]
    model = _table_from_parameters(nu_grid, coefficient, shifts)
    n_sample = sum(v["data"]["counts"].size for v in prepared)
    n_window = sum(np.prod(v["data"]["counts"].shape[:-1]) for v in prepared)
    data_r = residual(fit.x, prior=False)
    data_singular = np.linalg.svd(js[:n_sample], compute_uv=False)
    data_rank = int(np.sum(data_singular > data_singular[0] * 1e-10))
    digest = hashlib.sha256()
    configuration = dict(version="empirical-lsf-v1", nu_grid=nu_grid.tolist(),
                         centers_mas=CENTERS_MAS.tolist(), widths_mas=WIDTHS_MAS.tolist(),
                         shape_prior_sigma=float(shape_prior_sigma),
                         origin_prior_sigma_mas=float(origin_prior_sigma_mas),
                         source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    digest.update(json.dumps(configuration, sort_keys=True).encode())
    for v in prepared:
        digest.update(v["label"].encode())
        digest.update(np.asarray(v["nu"], dtype=float).tobytes())
        for k in ("x", "counts", "sigma", "t", "psi", "plx_factor", "fov"):
            digest.update(np.ascontiguousarray(v["data"][k]).tobytes())
    metadata = dict(
        status="converged" if fit.success else "numerical_failure",
        success=bool(fit.success), message=str(fit.message), nfev=int(fit.nfev),
        n_samples=int(n_sample), n_windows=int(n_window), n_parameters=int(len(fit.x) + 2 * n_window),
        rank=int(np.sum(keep)), data_rank=data_rank, data_parameters=len(fit.x),
        data_condition=float(data_singular[0] / data_singular[-1]) if data_singular[-1] > 0 else None,
        chi2=float(data_r @ data_r),
        chi2_per_sample=float(np.mean(data_r ** 2)),
        source_labels=[v["label"] for v in prepared],
        source_colors=[v["nu"] for v in prepared], configuration=configuration,
        color_support=[float(nu_grid[0]), float(nu_grid[-1])],
        window_class="clean 1D AF2-9, single calibration class",
        shape_prior_sigma=float(shape_prior_sigma), origin_prior_sigma_mas=float(origin_prior_sigma_mas),
        data_sha256=digest.hexdigest(),
        noise_assumption="supplied diagonal sample errors",
        tail_assumption="published EDR3 mean profiles and assumed far-wing continuation",
        interpretation="independent isolated-star empirical correction; provenance determines simulation or real data",
        provenance=dict(provenance or {}),
    )
    if np.any(fit.active_mask):
        metadata["active_bounds"] = np.flatnonzero(fit.active_mask).tolist()
    model['calibration_id'] = metadata['data_sha256']
    model['calibration_provenance'] = dict(metadata['provenance'])
    return dict(model=model, metadata=metadata, covariance=covariance[:n_global, :n_global],
                parameters=fit.x[:n_global], nu_grid=nu_grid,
                calibration_astrometry=fit.x[n_global:].reshape(-1, 5))


def save_calibration(path, result):
    """Save a compact numeric calibration; refuse to replace an existing file."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    m = result["model"]
    with path.open("xb") as stream:
        np.savez_compressed(stream, nu=m["nu"], nominal_fov=m["nominal_fov"],
                            parameters=result["parameters"], covariance=result["covariance"],
                            metadata=np.array(json.dumps(result["metadata"], sort_keys=True)))


def load_calibration(path):
    """Load a fixed target LSF and its calibration uncertainty without pickle."""
    with np.load(path, allow_pickle=False) as z:
        nu, curves = z["nu"].copy(), z["nominal_fov"].copy()
        parameters, covariance = z["parameters"].copy(), z["covariance"].copy()
        metadata = json.loads(str(z["metadata"]))
    if curves.shape != (2, len(nu), len(gs._GRID01)):
        raise ValueError("calibration grid differs from the supported AL grid")
    if np.any(~np.isfinite(curves)) or np.any(curves < 0):
        raise ValueError("calibrated profiles must be finite and nonnegative")
    model = dict(kind="table", n_modes=0, fov_shift=True, fov_shape=False, prior_sigma=1.0,
                 nu=nu, nominal=np.mean(curves, axis=0), nominal_fov=curves,
                 modes=np.empty((0, len(gs._GRID01))), calibration_id=metadata["data_sha256"],
                 calibration_provenance=metadata.get("provenance", {}),
                 strict_colour_support=True)
    return dict(model=model, metadata=metadata, parameters=parameters,
                covariance=covariance, nu_grid=nu)


def calibration_draw(result, rng):
    """One local Gaussian calibration draw, preserving shared target-window terms."""
    meta = result["metadata"]
    if (not meta.get("success", False) or meta.get("active_bounds") or
            meta.get("data_rank", -1) != meta.get("data_parameters", -2)):
        raise ValueError("Gaussian calibration draws need a converged interior full-data-rank fit")
    q = rng.multivariate_normal(result["parameters"], result["covariance"], check_valid="raise")
    nu = result["nu_grid"]
    n = 2 * len(nu) * len(CENTERS_MAS)
    return _table_from_parameters(nu, q[:n].reshape(2, len(nu), len(CENTERS_MAS)), q[n:n + 2])


def evaluate_isolated(calibrators, result, max_nfev=100):
    """Held-out stars: fit five astrometric terms with a frozen calibration."""
    prepared = _prepare(calibrators, result["nu_grid"], training=False)
    overlap = set(result["metadata"].get("source_labels", [])) & {v["label"] for v in prepared}
    if overlap:
        raise ValueError("held-out calibration stars overlap the training identities")
    rows = []
    for star in prepared:
        d = dict(star["data"], lsf_model=result["model"], nu=(star["nu"], star["nu"]))
        def residual(astro):
            u = star["matrix"] @ astro
            profile = gs._profile(d, d["x"], u[:, None, None], 0)
            r, _, _ = _linear_photometry(profile, d["counts"], d["sigma"])
            return r.ravel()

        fit = least_squares(residual, star["start"], x_scale="jac", max_nfev=max_nfev)
        r = residual(fit.x)
        dof = len(r) - 2 * np.prod(d["counts"].shape[:-1]) - 5
        rows.append(dict(label=star["label"], nu_eff=star["nu"], success=bool(fit.success),
                         n_samples=int(len(r)), chi2_per_sample=float(np.mean(r ** 2)),
                         degrees_of_freedom=int(dof), chi2_per_dof=float((r @ r) / dof),
                         normalized_residual_mean=float(np.mean(r)),
                         astrometry=fit.x.tolist()))
    return rows


def propagate_calibration(fit, data, c_funcs, calibration):
    """First-order transfer of independent calibration covariance to one mode.

    The derivative follows the profiled sample likelihood and its target priors.
    This adds the covariance of shared shape/origin terms once across all target
    windows. It assumes independent calibration stars, a local Gaussian mode,
    a Gauss-Newton Hessian, fixed supplied weights and the calibration family.
    """
    if data.get('lsf_transfer_id') is not None or not data.get('calibration_uncertainty_complete', True):
        return dict(status='extended_origin_covariance_not_propagated',
                    reason='Shared transfer uncertainty is absent from the static-table covariance.')
    meta = calibration["metadata"]
    if data.get("lsf_model", {}).get("calibration_id") != meta.get("data_sha256"):
        raise ValueError("target fit and propagated covariance must use the same calibration")
    if (not meta.get("success", False) or meta.get("active_bounds") or
            meta.get("data_rank", -1) != meta.get("data_parameters", -2)):
        return dict(status="calibration_requires_review")
    if fit.get("period_at_bound", False) or fit.get("partial_orbit", False):
        return dict(status="target_requires_profile_or_joint_posterior",
                    reason="period_boundary_or_incomplete_orbit")
    if not fit["success"] or fit["active_bounds"] or fit["covariance_diagnostics"]["rank"] < fit["n_optimized"]:
        return dict(status="target_requires_profile_or_joint_posterior")
    p, free = fit["p"], fit["free_indices"]
    covariance = fit["covariance"][np.ix_(free, free)]
    if not np.all(np.isfinite(covariance)):
        return dict(status="target_covariance_unavailable")
    prior = fit["prior"]
    window_photo = fit["window_photometry"]

    def residual(parameters, model):
        return gs.sample_residual(parameters, dict(data, lsf_model=model), c_funcs,
                                  prior=prior, window_photometry=window_photo)

    model = calibration["model"]
    objective = residual(p, model)
    if not np.isclose(objective @ objective, fit['chi2'] + fit['chi2_prior'], rtol=1e-8, atol=1e-6):
        raise ValueError("target fit objective differs from the supplied calibration/data")
    columns = []
    for i in free:
        h = 1e-5 * max(abs(p[i]), gs.SCALE[i], 1e-3)
        plus, minus = p.copy(), p.copy()
        plus[i] += h
        minus[i] -= h
        columns.append((residual(plus, model) - residual(minus, model)) / (2 * h))
    jp = np.column_stack(columns)
    q = calibration["parameters"]
    nu = calibration["nu_grid"]
    n_shape = 2 * len(nu) * len(CENTERS_MAS)
    jc = []
    for i in range(len(q)):
        h = 1e-4 * max(abs(q[i]), np.sqrt(max(calibration["covariance"][i, i], 0.0)), 1e-2)
        plus, minus = q.copy(), q.copy()
        plus[i] += h
        minus[i] -= h
        models = [_table_from_parameters(nu, z[:n_shape].reshape(2, len(nu), len(CENTERS_MAS)), z[n_shape:n_shape + 2])
                  for z in (plus, minus)]
        jc.append((residual(p, models[0]) - residual(p, models[1])) / (2 * h))
    transfer = -covariance @ jp.T @ np.column_stack(jc)
    added = transfer @ calibration["covariance"] @ transfer.T
    total = covariance + added
    from gaiamock3plus.gaiamock import get_Campbell_elements
    a, b, f, g = p[8:12]
    norm = 0.5 * (a*a + b*b + f*f + g*g)
    discriminant = max(norm*norm - (a*g - b*f)**2, 0)
    a0_smooth = fit.get('orbit', True) and norm > 1e-20 and np.sqrt(discriminant) > 1e-6 * norm
    grad = np.zeros(len(free))
    if a0_smooth:
        for j, i in enumerate(free):
            if i not in (8, 9, 10, 11):
                continue
            h = 1e-5 * max(abs(p[i]), 0.1)
            plus, minus = p[8:12].copy(), p[8:12].copy()
            plus[i - 8] += h
            minus[i - 8] -= h
            grad[j] = (get_Campbell_elements(*plus)[0] - get_Campbell_elements(*minus)[0]) / (2 * h)
    index = {gs.NAMES[i]: j for j, i in enumerate(free)}
    out = dict(status="local_linear_independent_calibration", covariance_total=total,
               covariance_calibration=added, free_indices=free,
               sigma_a0_statistical=float(np.sqrt(max(grad @ covariance @ grad, 0))) if a0_smooth else None,
               sigma_a0_calibration=float(np.sqrt(max(grad @ added @ grad, 0))) if a0_smooth else None,
               sigma_a0_total=float(np.sqrt(max(grad @ total @ grad, 0))) if a0_smooth else None,
               a0_uncertainty_status='local_gauss_newton' if a0_smooth else 'requires_profile',
               calibration_id=meta["data_sha256"], mode_conditional=True, hessian='Gauss-Newton')
    for name in ("plx", "dplx", "log10_f"):
        if name in index:
            j = index[name]
            scale = fit["flux_ratio"] * np.log(10) if name == "log10_f" else 1.0
            key = "flux_ratio" if name == "log10_f" else name
            out["sigma_" + key + "_total"] = float(scale * np.sqrt(max(total[j, j], 0)))
    return out

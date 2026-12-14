"""Optional along-scan calibration and fast screening for unresolved systems."""
from dataclasses import replace

import numpy as np

from . import gaiamock_cascade as gc

COLUMN = "field_amplitude"


def template_score(data, template):
    """Signed significance of within-visit template variations after a five-parameter fit.

    Supply an independent prediction in mas per transit, in the order of data.
    The errors in data must already include the chosen empirical scale.
    """
    t = data.t_ast_yr
    T = np.asarray(template, dtype=float)
    if T.shape != t.shape or not np.isfinite(T).all():
        raise ValueError("template must be finite and match the epoch array")
    if np.any(np.diff(t) < 0):
        raise ValueError("sort the epochs and template together")
    groups = np.cumsum(np.r_[0, np.diff(t) * 365.25 > 0.3])
    w = 1 / data.ast_err**2
    mean = np.bincount(groups, weights=w * T) / np.bincount(groups, weights=w)
    contrast = (T - mean[groups]) / data.ast_err
    s, c = np.sin(data.psi), np.cos(data.psi)
    design = np.column_stack((s, t * s, c, t * c, data.plx_factor)) / data.ast_err[:, None]
    # Residualize both vectors to avoid roundoff from large proper motions.
    targets = np.column_stack((contrast, data.ast_obs / data.ast_err))
    coef, _, rank, _ = np.linalg.lstsq(design, targets, rcond=None)
    if rank != 5:
        raise ValueError("five-parameter design is rank deficient")
    v, residual = (targets - design @ coef).T
    norm = np.linalg.norm(v)
    if norm <= 1e-12 * max(1.0, np.linalg.norm(T / data.ast_err)):
        return 0.0
    return float((v / norm) @ residual)


def _select(data, template, train=None):
    """Decide on training visits, but retain the full column for prediction."""
    if template is None:
        return data, None
    T = np.asarray(template, dtype=float)
    mask = np.ones(len(T), dtype=bool) if train is None else train
    subset = gc.ALData(*(getattr(data, k)[mask] for k in gc.KEYS), time_reference=data.time_reference)
    z = template_score(subset, T[mask])
    use = bool(mask.sum() >= 20 and abs(z) >= 4)
    columns = dict(data.extra_columns or {})
    columns.pop(COLUMN, None)
    if use:
        columns[COLUMN] = T
    return replace(data, extra_columns=columns or None), dict(score=z, active=use)


def _prepare(epoch, k, template):
    if not np.isfinite(k) or k <= 0:
        raise ValueError("k must be finite and positive")
    data, arrays = gc.epoch_data(epoch, k)
    if template is not None:
        template = np.asarray(template, dtype=float)
        if template.shape != data.t_ast_yr.shape:
            raise ValueError("supply one template value per input transit")
        template = template[np.argsort(epoch["t_ast_yr"], kind="stable")]
    data, selection = _select(data, template)
    return data, arrays, template, selection


def screen_unresolved(
    epoch, *, k=1.0, template=None, c_funcs=None, options=None, period_bounds=gc.PERIOD_BOUNDS
):
    """Skip expensive searches when steady motion or one orbit passes the 1.3 cut.

    Use only for the two-signal search. A failed optimizer never counts as a
    successful single-orbit explanation. The caller handles numerical exceptions.
    """
    data, _, _, selection = _prepare(epoch, k, template)
    baseline = gc.fit_fixed(data, c_funcs=c_funcs)
    if not baseline.valid:
        raise ValueError("invalid baseline fit")
    chi = baseline.chi2 / (len(data.ast_obs) - baseline.n_parameters)
    result = dict(baseline_chi2nu=float(chi), calibration=selection)
    if chi <= gc.SCREEN_CHI2NU[0]:
        return dict(result, status="quiet")
    fit = gc.search_orbits(
        data, period_bounds, n_orbits=1, c_funcs=c_funcs, options=options or gc.search_options()
    )["best"]
    if not gc.valid(fit):
        return dict(result, status="needs_cascade", single_failed=True)
    chi = fit.chi2 / (len(data.ast_obs) - fit.n_parameters)
    status = "one_sufficient" if chi <= gc.SCREEN_CHI2NU[1] else "needs_cascade"
    return dict(result, status=status, single_chi2nu=float(chi), single_failed=False)

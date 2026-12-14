"""Experimental single-host orbit search with alternate neighbor responses."""
import numpy as np

from gaiamock3plus.gaiamock_orbits import ALData, SearchOptions, fit_fixed, search_orbits
from gaiamock3plus.gaiamock_resolved import _component, _identifier, _predictive_score


def _align(mapping, ids, fallback):
    if mapping is None:
        return None
    data = {_identifier(key): float(value) for key, value in mapping.items()}
    if len(data) != len(mapping) or not data.keys() <= set(ids):
        raise ValueError("unexpected or duplicate transit ID")
    if not np.all(np.isfinite(list(data.values()))):
        raise ValueError("omit unavailable CCD shifts instead of supplying nonfinite values")
    return np.array([data.get(i, fallback[k]) for k, i in enumerate(ids)])


def fit_ccd_response(component, projected_mas, *, measured_mas=None, simulated_mas=None,
                     mask=None, options=None, c_funcs=None, period_bounds=(10., 4000.)):
    """Search one host using aligned CCD summaries without replacing AL observations.

    projected_mas maps every transit ID to signed projected AL separation.
    Optional mappings give one-source minus two-source AL centroid (measured)
    or displacement of a simulated blend from the primary (simulated).
    Missing CCD shifts use the catalog template. Supply independent summaries
    for a prospective test. Full-scene estimates may include test information.
    The mask defines training rows. No RV period or free jitter enters the fit.
    """
    sid = _identifier(component.source_id)
    t, psi, pf, obs, err, template = _component(component)
    ids = [_identifier(i) for i in component.transit_id]
    if component.pull_mas is None or projected_mas is None or len(projected_mas) != len(t):
        raise ValueError("supply the catalog light template and complete projected geometry")
    s = _align(projected_mas, ids, template)
    keep = np.ones(len(t), bool) if mask is None else np.asarray(mask)
    if keep.dtype != bool or keep.shape != t.shape or keep.sum() < 15:
        raise ValueError("need a boolean training mask with at least 15 visits")
    if not 0 < period_bounds[0] < period_bounds[1] < np.inf:
        raise ValueError("invalid period limits")
    options = options or SearchOptions(backend="native", max_grid_size=6000, eccentricity_max=.95)
    candidates = {"none": [], "catalog": [template]}
    for name, other in (("measured", _align(measured_mas, ids, template)),
                        ("simulated", _align(simulated_mas, ids, template)),
                        ("core", template*np.exp(-.5*(s/150.)**2))):
        if other is not None:
            candidates[name] = [other]
            candidates[name + "+catalog"] = [other, template]

    records, skipped, seen = [], {}, []
    for name, cols in candidates.items():
        design = np.stack(cols, axis=1) if cols else np.empty((len(t), 0))
        scales = np.max(np.abs(design[keep]), axis=0)
        if np.any(scales <= 1.e-10):
            skipped[name] = "zero support in training"
            continue
        normalized = design/scales
        if cols and np.linalg.cond(normalized[keep]) > 1.e6:
            skipped[name] = "degenerate response"
            continue
        if any(np.array_equal(normalized[keep], old) for old in seen):
            skipped[name] = "duplicate training response"
            continue
        seen.append(normalized[keep])
        extra = {f"response{i}": x for i, x in enumerate(normalized.T)}
        data = ALData(t, psi, pf, obs, err, time_reference=component.data.time_reference,
                      extra_columns=extra)
        for order in (1, 2, 3, 0):
            label = (name, order)
            try:
                if order:
                    fit = fit_fixed(data, (), motion_order=order, mask=keep.copy(), c_funcs=c_funcs)
                else:
                    fit = search_orbits(data, period_bounds, mask=keep.copy(),
                                        options=options, c_funcs=c_funcs)["best"]
            except (FloatingPointError, np.linalg.LinAlgError, ValueError) as exc:
                skipped[label] = str(exc)
                continue
            if fit is None or not fit.valid or not fit.optimizer_success or not np.isfinite(fit.bic):
                skipped[label] = "invalid fit"
                continue
            if not np.array_equal(fit.mask, keep):
                raise RuntimeError("visit mask changed")
            residual = (obs-fit.predicted_al_mas)/err
            if not np.isclose(residual[keep]@residual[keep], fit.chi2_al):
                raise RuntimeError("inconsistent fixed errors")
            if fit.n_parameters >= keep.sum():
                skipped[label] = "no remaining degrees of freedom"
                continue
            records.append((label, fit, data, residual, scales))

    def select(pool):
        if not pool:
            raise ValueError("incomplete CCD comparison")
        cutoff = min(row[1].bic for row in pool)+10
        return min((row for row in pool if row[1].bic <= cutoff),
                   key=lambda row: (row[1].n_parameters, row[1].bic))

    label, fit, data, residual, scales = select(records)
    null = select([row for row in records if row[0][1]])
    base = select([row for row in records if row[0][0] in ("none", "catalog")])
    return dict(source_id=sid, model=label, fit=fit, null_fit=null[1], baseline_fit=base[1],
                scales=scales, red=fit.chi2_al/(keep.sum()-fit.n_parameters),
                bic={row[0]: row[1].bic for row in records}, skipped=skipped,
                incomplete=any(isinstance(key, tuple) for key in skipped),
                test_rms=float(np.sqrt(np.mean(residual[~keep]**2))) if not keep.all() else None,
                prediction=_predictive_score(data, fit, label[1] or 1, c_funcs))

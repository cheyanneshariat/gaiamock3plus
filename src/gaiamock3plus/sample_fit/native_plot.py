"""Conditional orbit display with one point per native FoV transit.

CCD samples remain separate in the image likelihood. This helper combines only
the displayed along-scan residuals. Positions use the fitted neighbor, LSF and
outer reflex, and the plotted orbit projections depend on the fitted orbit.
"""

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus import gaiamock_tertiary as gt


def _inner_prediction(p, t, psi, parallax_factor, c_funcs):
    """Five-parameter motion plus the inner photocenter orbit, in AL mas."""
    x, y = gt._orbit_basis(t, p[5], p[6], p[7], c_funcs)
    orbit_ra = p[9] * x + p[11] * y
    orbit_dec = p[8] * x + p[10] * y
    return ((p[0] + p[3] * t + orbit_ra) * np.sin(psi)
            + (p[1] + p[4] * t + orbit_dec) * np.cos(psi)
            + p[2] * parallax_factor)


def _transit_ids(values, count):
    ids = np.asarray(values)
    if ids.shape != (count,) or ids.dtype.kind not in 'iu':
        raise ValueError('display grouping requires one exact integer transit_id per centroid')
    if np.any(ids < 0) or np.any(ids > np.iinfo(np.int64).max):
        raise ValueError('transit_id is outside nonnegative int64 range')
    return ids.astype(np.int64, copy=False)


def orbit_data(fit, data, c_funcs, combine_transits=True):
    """Return conditional astrometry for GaiaMock's native orbit display.

    At each CCD, subtract the fitted inner 12-parameter prediction from the
    deblended centroid after removal of fitted outer reflex. Average residuals
    by inverse conditional variance within each exact transit_id. Recompute
    the inner prediction at weighted mean time/parallax factor and circular
    mean scan angle, then add the mean residual. This preserves the residual
    statistic even when the CCD times or scan angles differ.

    Data without transit identifiers retain their existing per-transit points.
    Error bars exclude shared calibration, neighbor and fitted-orbit uncertainty.
    This operation never changes the image fit or its likelihood.
    """
    if not fit.get('success', True):
        raise ValueError('orbit display needs a successful fit')
    p = np.asarray(fit['p'], float)
    t, psi, pf, observed, error = gs.deblended_centroids(
        data, p, c_funcs, window_photometry=fit.get('window_photometry', False),
        remove_outer_reflex=True)
    t, psi, pf, observed, error = (np.asarray(a, float) for a in (t, psi, pf, observed, error))
    n = len(t)
    if n == 0 or any(a.shape != (n,) for a in (t, psi, pf, observed, error)):
        raise ValueError('display centroids must be nonempty matching one-dimensional arrays')
    if not all(np.all(np.isfinite(a)) for a in (t, psi, pf, observed, error)) or np.any(error <= 0):
        raise ValueError('display centroids and positive conditional errors must be finite')
    residual = observed - _inner_prediction(p, t, psi, pf, c_funcs)
    combine = bool(combine_transits and data.get('transit_id') is not None)
    ids = None if data.get('transit_id') is None else _transit_ids(data['transit_id'], n)
    if combine:
        # Preserve first appearance, avoiding any float conversion of large IDs.
        groups = {}
        for i, tid in enumerate(ids):
            groups.setdefault(int(tid), []).append(i)
        tt, angles, factors, rr, errors, labels, sizes = [], [], [], [], [], [], []
        for tid, indices in groups.items():
            indices = np.asarray(indices, int)
            weights = 1.0 / error[indices] ** 2
            weights /= weights.sum()
            sine = weights @ np.sin(psi[indices])
            cosine = weights @ np.cos(psi[indices])
            if np.hypot(sine, cosine) < 1e-12:
                raise ValueError('a transit has no defined circular mean scan angle')
            tt.append(weights @ t[indices])
            angles.append(np.arctan2(sine, cosine) % (2 * np.pi))
            factors.append(weights @ pf[indices])
            rr.append(weights @ residual[indices])
            errors.append(np.sqrt(1.0 / np.sum(1.0 / error[indices] ** 2)))
            labels.append(tid)
            sizes.append(len(indices))
        t, psi, pf, residual, error = map(np.asarray, (tt, angles, factors, rr, errors))
        observed = _inner_prediction(p, t, psi, pf, c_funcs) + residual
        ids = np.asarray(labels, dtype=np.int64)
        group_size = np.asarray(sizes, dtype=int)
    else:
        group_size = np.ones(n, dtype=int)
    metadata = dict(
        conditional_display=True, display_combined_by_transit=combine,
        fitted_all_input_ccd_samples=True, fit_repeated=False,
        n_input_centroid_epochs=n, n_display_points=len(t),
        n_fitted_ccd_windows=int(np.prod(np.shape(data['counts'])[:2])) if 'counts' in data else None,
        centroid_errors_conditional=True, shared_calibration_errors_plotted=False,
        neighbor_and_orbit_uncertainty_plotted=False, fitted_outer_reflex_removed=True,
        projection='fitted inner orbit plus along-scan residual',
        weighting='inverse conditional centroid variance; shared errors omitted',
    )
    return dict(t=t, t_ast_yr=t, psi=psi, plx_factor=pf, ast_obs=observed,
                ast_err=error, residuals_mas=residual, transit_id=ids,
                n_combined_centroids=group_size, metadata=metadata)


def plot_orbit(fit, data, c_funcs, *, combine_transits=True, ax=None, data_release='dr4'):
    """Reuse GaiaMock's native orbit plot; return (axes, conditional display data).

    The caller can draw an explicitly labeled injected orbit on the returned
    axes. The existing figure style is preserved.
    """
    display = orbit_data(fit, data, c_funcs, combine_transits=combine_transits)
    if ax is None:
        import matplotlib.pyplot as plt
        _, ax = plt.subplots()
    p = np.asarray(fit['p'], float)
    gm.plot_2d_orbit_and_residuals(
        display['t'], display['psi'], display['plx_factor'], display['ast_obs'], display['ast_err'],
        p[5], p[7], p[6] * p[5] / (2 * np.pi), *p[:5], *p[8:12],
        data_release, c_funcs, ax=ax)
    ax.set_aspect('equal', adjustable='datalim')
    return ax, display

"""Robust along-scan centroiding for fixed-sky native 1D CCD windows."""

import numpy as np
from scipy.optimize import minimize


def fit_fixed_sky_centroids(window, secondary, *, df=5., max_steps=40):
    """Fit target AL and total flux scale with Student-t sample residuals.

    The supplied secondary profile includes its relative flux and position.
    It shares the window flux scale with the primary. The sample noise scale
    is fixed during optimization. Supply it as `variance`, or supply
    `read_noise` to use an observed-count approximation. Coordinates are in
    mas and counts in electrons.
    The returned AL scale is from the local weighted curvature. It omits
    common CCD calibration or neighbour model errors.
    """
    counts = np.asarray(window["data"], float)
    sky = np.asarray(window["sky"], float)
    active = np.asarray(window["area"]) > 0
    centre = np.asarray(window["anchor"], float).copy()
    secondary = np.asarray(secondary, float)
    render = window["fitting"]
    magnitude = window["g"]
    if (counts.ndim != 2 or sky.shape != counts.shape or active.shape != counts.shape
            or secondary.shape != counts.shape or centre.shape != (len(counts), 1)
            or not window["fixed_sky"] or not (df > 0)
            or (active.sum(axis=1) < 4).any()):
        raise ValueError("Expected active native 1D windows, fixed sky, and positive Student degrees of freedom")
    variance = (np.asarray(window["variance"], float) if "variance" in window else
                np.maximum(np.where(active, counts, 0.), sky) + window["read_noise"]**2)
    if variance.shape != counts.shape:
        raise ValueError("Supply one variance per native sample")
    if (not np.isfinite(variance[active]).all() or (variance[active] <= 0).any()
            or not np.isfinite(centre).all() or not np.isfinite(secondary[active]).all()):
        raise ValueError("Expected finite active samples, noise, and source positions")
    inv_var = np.divide(active, variance, out=np.zeros_like(counts), where=active)
    signal = np.where(active, counts - sky, 0.)

    def shape(position):
        return np.where(active, render(position, magnitude) + secondary, 0.)

    def objective(h, flux):
        z2 = (signal - flux[:, None]*h)**2 * inv_var
        loss = z2 if df == np.inf else (df + 1.) * np.log1p(z2/df)
        return loss.sum(axis=1), z2

    def information(h, flux, position, z2):
        precision = inv_var if df == np.inf else inv_var * (df + 1.)/(df + z2)
        slope = flux[:, None] * (shape(position + .05) - shape(position - .05))/.1
        ff = np.sum(precision*h*h, axis=1)
        fx = np.sum(precision*h*slope, axis=1)
        xx = np.sum(precision*slope*slope, axis=1)
        cross = fx / ff
        curvature = xx - fx*cross
        return precision, slope, ff, cross, curvature

    h = shape(centre)
    flux = np.sum(inv_var*h*signal, axis=1) / np.sum(inv_var*h*h, axis=1)
    if not np.isfinite(flux).all() or (flux <= 0).any():
        raise ValueError("Expected a detectable primary in every window")
    objective_value, z2 = objective(h, flux)
    for _ in range(max_steps):
        precision, slope, ff, cross, curvature = information(h, flux, centre, z2)
        if not np.isfinite(curvature).all() or (curvature <= 0).any():
            raise ValueError("AL centroid is not identifiable from the active samples")
        residual = signal - flux[:, None]*h
        flux_score = np.sum(precision*h*residual, axis=1)
        al_score = np.sum(precision*slope*residual, axis=1)
        al_step = np.clip((al_score - cross*flux_score)/curvature, -8., 8.)
        flux_step = flux_score/ff - cross*al_step
        fraction = np.ones(len(flux))
        for _ in range(14):
            trial_at = centre + (fraction*al_step)[:, None]
            trial_flux = np.maximum(flux + fraction*flux_step, 1.)
            trial_shape = shape(trial_at)
            trial_loss, trial_z2 = objective(trial_shape, trial_flux)
            accept = trial_loss <= objective_value + 1.e-10
            if accept.all():
                break
            fraction[~accept] *= .5
        centre = np.where(accept[:, None], trial_at, centre)
        flux = np.where(accept, trial_flux, flux)
        h = np.where(accept[:, None], trial_shape, h)
        objective_value = np.where(accept, trial_loss, objective_value)
        z2 = np.where(accept[:, None], trial_z2, z2)
        if (np.max(np.abs(fraction*al_step)) < .001
                and np.max(np.abs(fraction*flux_step)/flux) < 1.e-5):
            break
    precision, slope, ff, cross, curvature = information(h, flux, centre, z2)
    residual = signal - flux[:, None]*h
    score = np.sum(precision*residual*(slope - cross[:, None]*h), axis=1)
    converged = np.abs(score/curvature) < .01
    for i in np.flatnonzero(~converged):
        # A tabulated response can have derivative discontinuities. Check
        # the actual count likelihood with a bounded derivative-free step.
        start_position = centre[i, 0]
        start_flux = flux[i]

        def loss(q):
            trial = centre.copy()
            trial[i, 0] = start_position + q[0]
            z = (signal[i] - start_flux*np.exp(q[1])*shape(trial)[i])**2 * inv_var[i]
            return np.sum(z if df == np.inf else (df + 1.)*np.log1p(z/df))

        check = minimize(loss, [0., 0.], method="Powell", bounds=((-2., 2.), (-.1, .1)),
                         options={"xtol": 1.e-5, "ftol": 1.e-10})
        if check.success and check.fun <= objective_value[i] + 1.e-8 and abs(check.x[0]) < 1.99:
            centre[i, 0] += check.x[0]
            flux[i] *= np.exp(check.x[1])
            converged[i] = True
    h = shape(centre)
    objective_value, z2 = objective(h, flux)
    precision, _, _, _, curvature = information(h, flux, centre, z2)
    return dict(centre=centre, flux=flux, background=np.max(sky, axis=1),
                scale_mas=curvature**-.5, converged=converged,
                model=flux[:, None]*h + sky, sample_weight=precision,
                sample_chi2=z2, objective=objective_value)

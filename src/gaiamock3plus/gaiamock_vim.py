"""Variability-induced motion (VIM): the photocentre of a binary with a variable component.

Models follow Arenou et al. (2026, Sect. 2.5.3 and App. C, draft), with F(t) the G flux at
each transit and Fbar the reference flux (DR4: ref_flux_g):

  VIMF  w += (Fbar/F(t) - 1) * (D_ra sin psi + D_dec cos psi)         fixed relative position
  VIML  as VIMF with D -> D + Ddot * t                               linearly moving position
  VIMO  every AL orbit column is multiplied by (1 - Fcms * Fbar/F(t))  orbit of the variable star

For VIMO the variable star V orbits with constant star C. The photocentre offset from the
barycentre is r_V [1 - F_C (1 + M_V/M_C) / F(t)], so Fcms * Fbar = F_C (1 + M_V/M_C); with constant
flux the factor is constant and degenerate with the orbit size. VIMF/VIML need no orbit and
describe, e.g., an eclipsing binary with an unresolved third star: its eclipses move the
photocentre toward the third star.

F(t) must be the G flux of the same transits as the AL positions (DR4 epoch photometry joined
by transit_id). The flux errors are not propagated (DPAC adds a model-uncertainty term; Halbwachs
et al. 2023, Eq. 18).
"""

from dataclasses import replace

import numpy as np
from scipy.optimize import minimize_scalar

from gaiamock3plus.gaiamock_orbits import fit_fixed, search_orbits


def _flux_ratio(data, flux, reference_flux):
    flux = np.asarray(flux, float)
    if flux.shape != data.t_ast_yr.shape or not np.all(np.isfinite(flux)) or np.any(flux <= 0):
        raise ValueError("give a positive finite G flux for every AL transit")
    reference = float(np.mean(flux)) if reference_flux is None else float(reference_flux)
    return reference / flux


def with_vim(data, flux, model, *, reference_flux=None, flux_factor_cms=None):
    """AL data carrying the VIMF, VIML or VIMO terms (see the module docstring)."""
    ratio = _flux_ratio(data, flux, reference_flux)
    s, c, t = np.sin(data.psi), np.cos(data.psi), data.t_ast_yr
    if model == "VIMF":
        columns = {"vim_d_ra_mas": (ratio - 1) * s, "vim_d_dec_mas": (ratio - 1) * c}
        return replace(data, extra_columns={**(data.extra_columns or {}), **columns})
    if model == "VIML":
        columns = {"vim_d_ra_mas": (ratio - 1) * s, "vim_d_dec_mas": (ratio - 1) * c,
                   "vim_d_ra_dot_mas_yr": (ratio - 1) * t * s, "vim_d_dec_dot_mas_yr": (ratio - 1) * t * c}
        return replace(data, extra_columns={**(data.extra_columns or {}), **columns})
    if model == "VIMO":
        if flux_factor_cms is None:
            raise ValueError("VIMO needs flux_factor_cms")
        return replace(data, orbit_factor=1 - float(flux_factor_cms) * ratio)
    raise ValueError("model must be VIMF, VIML or VIMO")


def fit_vim_models(data, flux, *, period_bounds=(10., 3000.), reference_flux=None,
                   cms_grid=np.linspace(-1.0, 3.0, 41), motion_order=1, c_funcs=None, options=None):
    """Compare constant light, VIMF, VIML, a constant-light orbit and VIMO on the same transits.

    VIMO profiles the flux factor Fcms over cms_grid, then refines it. The Fcms interval is
    where the profile chi^2 rises by 1 (local, conditional on the best period).
    Returns BIC per model, the preferred model and the fits.
    """
    fits = {"constant": fit_fixed(data, motion_order=motion_order, c_funcs=c_funcs)}
    for model in ("VIMF", "VIML"):
        fits[model] = fit_fixed(with_vim(data, flux, model, reference_flux=reference_flux),
                                motion_order=motion_order, c_funcs=c_funcs)
    fits["orbit"] = search_orbits(data, period_bounds, motion_order=motion_order, c_funcs=c_funcs,
                                  options=options)["best"]

    def vimo(cms, bounds=period_bounds):
        vdata = with_vim(data, flux, "VIMO", reference_flux=reference_flux, flux_factor_cms=cms)
        return search_orbits(vdata, bounds, motion_order=motion_order, c_funcs=c_funcs, options=options)["best"]

    profile = []
    for cms in cms_grid:
        fit = vimo(cms)
        profile.append(fit.chi2 if fit is not None and fit.valid else np.inf)
    profile = np.array(profile)
    k = int(np.argmin(profile))
    best_period = None
    vimo_fit = None
    if np.isfinite(profile[k]):
        seed = vimo(cms_grid[k])
        best_period = seed.orbits[0].period_days
        narrow = (best_period * 0.97, best_period * 1.03)
        lo, hi = cms_grid[max(k - 1, 0)], cms_grid[min(k + 1, len(cms_grid) - 1)]
        refined = minimize_scalar(lambda u: vimo(u, narrow).chi2, bounds=(lo, hi), method="bounded",
                                  options=dict(xatol=1e-3))
        cms_best = float(refined.x)
        vimo_fit = vimo(cms_best, narrow)
        # one more parameter than an ordinary orbit (Fcms)
        vimo_fit = replace(vimo_fit, n_parameters=vimo_fit.n_parameters + 1,
                           bic=vimo_fit.bic + np.log(np.count_nonzero(vimo_fit.mask)))
        fine = np.linspace(lo, hi, 21)
        chi2_fine = np.array([vimo(u, narrow).chi2 for u in fine])
        inside = fine[chi2_fine <= vimo_fit.chi2 + 1]
        interval = (float(inside.min()), float(inside.max())) if inside.size else (np.nan, np.nan)
    fits["VIMO"] = vimo_fit
    bic = {name: (fit.bic if fit is not None and fit.valid else np.inf) for name, fit in fits.items()}
    preferred = min(bic, key=bic.get)
    out = dict(bic=bic, preferred=preferred, fits=fits, vimo_profile=dict(cms_grid=np.asarray(cms_grid),
                                                                           chi2=profile))
    if vimo_fit is not None:
        out["vimo"] = dict(flux_factor_cms=cms_best, cms_interval_dchi2_1=interval,
                           period_days=float(vimo_fit.orbits[0].period_days),
                           a_variable_mas=float(vimo_fit.orbit_parameters[0]["a0_mas"]),
                           note="|Fcms - 1| must be well above 0.1 for a meaningful VIMO (DPAC acceptance)")
    for model in ("VIMF", "VIML"):
        p = fits[model].parameters
        out[model.lower()] = {k: float(v) for k, v in p.items() if k.startswith("vim_")}
    return out

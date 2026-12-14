"""Initialize the physical window fit from a period search in the training RV pairs."""

import numpy as np

from gaiamock3plus.gaiamock_orbits import _check_reference
from gaiamock3plus.sample_fit import keplerian_window as kw
from gaiamock3plus.sample_fit.paired_orbits import search_paired_rv
from gaiamock3plus.sample_fit.paired_window import _observation_reference, fit_paired_windows


def fit_from_velocity_search(windows, pairs, bounds, options, beta, c_funcs, search_options=None):
    """Use an assessed RV candidate once as a start, with no extra likelihood."""
    options = dict(options)
    reference = _observation_reference(windows, pairs)
    _check_reference(reference, pairs)
    outer = dict(options.pop("outer_start", {}))
    required = {"inc", "omega"}
    if not required <= outer.keys() or outer.keys() - (required | {"a_rel_mas", "mass_fraction"}):
        raise ValueError("for an RV period search give outer_start with inc and omega in radians, "
                         "and optionally a_rel_mas and mass_fraction")
    if not np.isfinite([outer["inc"], outer["omega"]]).all() or not 0. <= outer["inc"] <= np.pi:
        raise ValueError("the node must be finite and inclination must lie in [0, pi]")
    searched = {"period", "phi_p", "ecc", "w"}
    free = options.get("free_outer")
    if free is not None:
        free = tuple(free)
        options["free_outer"] = free
        if not searched <= set(free):
            raise ValueError("allow period, phi_p, ecc and w to vary after the RV search")
        inferred = {"a_rel_mas", "mass_fraction"} - outer.keys()
        if not inferred <= set(free):
            raise ValueError("allow a_rel_mas and mass_fraction to vary when initialized from "
                             "the RV period or external mass constraints, or supply independent fixed values")
    mass, _ = kw._pair(options.get("total_mass_prior"), "total_mass_prior", positive_mean=True)
    mu, _ = kw._pair(options.get("mass_fraction_prior"), "mass_fraction_prior", unit_interval=True)
    inner = options.get("inner_start")
    if not isinstance(inner, dict) or not np.isfinite(inner.get("plx", np.nan)) or inner["plx"] <= 0.:
        raise ValueError("supply inner_start with a positive parallax in mas")
    if options.get("paired_host", "inner_binary") != "inner_binary":
        raise ValueError("the two measured velocities must belong to the inner binary")

    search = search_paired_rv(pairs, bounds, mass_fraction=beta, options=search_options, c_funcs=c_funcs)
    assessment = search["period_assessment"]
    if not assessment or assessment[0]["reported_period_days"] is None:
        return dict(route="window_paired_rv", fit=None, status="no_localized_rv_start",
                    details=dict(rv_period_search=search, joint_fit_attempted=False))
    best = search["best"]
    orbit = best["orbit"]
    period = orbit.period_days
    # These two coefficients also preserve mean longitude when e is zero.
    cos_coefficient, sin_coefficient = best["rv_orbit_coefficients_kms"]
    argument = np.arctan2(-sin_coefficient, -cos_coefficient)
    outer.update(period=period, phi_p=2*np.pi*orbit.tp_days/period,
                 ecc=orbit.eccentricity, w=argument)
    outer.setdefault("a_rel_mas", inner["plx"] * (mass*(period/365.25)**2)**(1/3))
    outer.setdefault("mass_fraction", mu)
    result = fit_paired_windows(windows, pairs, outer_start=outer, period_bounds=bounds,
                                paired_mass_fraction=beta, c_funcs=c_funcs, **options)
    result["details"].update(rv_period_search=search, joint_fit_attempted=True,
                             rv_derived_outer_start=outer)
    return result

"""Along-scan terms for the original-pair velocity likelihood."""
import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_orbits import (DAYS_PER_YEAR, EclipseEphemeris, Orbit, _Geometry, _baseline,
                             _check_reference, _linear_fit, _native_basis, _photocenter_summary,
                             eclipse_mask)
from gaiamock3plus.sample_fit.paired_rv import InsufficientPairedOrbitData


class PairedAstrometry:
    """Five native AL terms, a specified inner orbit, and optional outer motion."""

    def __init__(self, data, inner, exposure_days, c_funcs):
        self.data = data
        self.c_funcs = c_funcs
        self.time_days = data.t_ast_yr * DAYS_PER_YEAR
        self.sine = np.sin(data.psi)
        self.cosine = np.cos(data.psi)
        self.mask = np.ones(len(self.time_days), dtype=bool)
        self.inner = inner
        self.inner_orbit = inner
        self.inner_geometry = None
        if isinstance(inner, EclipseEphemeris):
            self.mask = eclipse_mask(data, inner, exposure_days=exposure_days)
            self.inner_orbit = inner.native_orbit()
            if inner.inclination_deg is not None:
                self.inner_geometry = _Geometry(np.cos(np.radians(inner.inclination_deg)), 0.)
        elif inner is not None and not isinstance(inner, Orbit):
            raise TypeError("the specified inner AL orbit must be Orbit or EclipseEphemeris")
        self.used_time = self.time_days[self.mask]
        self.y = data.ast_obs[self.mask]
        self.error = data.ast_err[self.mask]
        self.baselines = (_baseline(data, 1), _baseline(data, 2))
        self.inner_columns = (np.empty((len(self.time_days), 0)) if inner is None
                              else self.orbit_columns(self.inner_orbit, self.inner_geometry))
        if len(self.y) <= 5 + self.inner_columns.shape[1] + 4:
            raise InsufficientPairedOrbitData("too few retained AL positions for the joint orbit")

    def orbit_columns(self, orbit, geometry):
        x, y, _ = _native_basis(self.time_days, orbit, self.c_funcs)
        columns = np.column_stack((x*self.cosine, x*self.sine, y*self.cosine, y*self.sine))
        return columns if geometry is None else columns @ geometry.transform()

    def design(self, orbit, geometry, trend):
        baseline, _ = self.baselines[int(trend)]
        columns = (baseline, self.inner_columns)
        if orbit is not None:
            columns += (self.orbit_columns(orbit, geometry),)
        return np.column_stack(columns)

    def solve(self, orbit=None, geometry=None, trend=False, *, covariance=False):
        design = self.design(orbit, geometry, trend)
        result = _linear_fit(design[self.mask], self.y, self.error, covariance=covariance)
        return result, design

    def diagnostics(self, solution, design, orbit, geometry, trend=False):
        coeff, residual, rank, covariance = solution
        baseline, names = self.baselines[int(trend)]
        base_count = len(names)
        inner_end = base_count + self.inner_columns.shape[1]
        result = dict(chi2=float(residual @ residual), rank=int(rank), n_used=len(self.y),
                      covariance_conditional=covariance, coefficients=coeff, mask=self.mask.copy(),
                      astrometric_parameters=dict(zip(names, coeff[:base_count])),
                      baseline_al_mas=baseline @ coeff[:base_count],
                      predicted_al_mas=design @ coeff)
        if self.inner is not None:
            inner_coeff = coeff[base_count:inner_end]
            result["inner_predicted_al_mas"] = self.inner_columns @ inner_coeff
            result["inner_orbit"] = self.inner_orbit
            result["conditional_inner_photocenter"] = _photocenter_summary(inner_coeff, self.inner_geometry)
            reduced = np.column_stack((design[:, :base_count], design[:, inner_end:]))
            _, reduced_residual, _, _ = _linear_fit(reduced[self.mask], self.y, self.error)
            result["inner_delta_chi2_conditional"] = float(reduced_residual @ reduced_residual - result["chi2"])
        if orbit is not None:
            outer_coeff = coeff[inner_end:]
            result["outer_predicted_al_mas"] = design[:, inner_end:] @ outer_coeff
            result["conditional_outer_photocenter"] = _photocenter_summary(outer_coeff, geometry)
        return result


def predict_al(fit, data, c_funcs):
    """Evaluate the fitted out-of-eclipse astrometry on the native AL coordinates."""
    _check_reference(fit["time_reference"], data.time_reference)
    model = fit["astrometry"]
    coefficients = model["astrometric_parameters"]
    design, names = _baseline(data, 2 if "acceleration_east_mas_yr2" in coefficients else 1)
    prediction = design @ np.array([coefficients[name] for name in names])
    t_day = data.t_ast_yr * DAYS_PER_YEAR
    sine, cosine = np.sin(data.psi), np.cos(data.psi)
    for orbit, term in ((model.get("inner_orbit"), "inner"), (fit.get("orbit"), "outer")):
        if orbit is not None:
            if c_funcs is None and orbit.eccentricity:
                c_funcs = gm.read_in_C_functions()
            x, y, _ = _native_basis(t_day, orbit, c_funcs)
            ti = model[f"conditional_{term}_photocenter"]
            prediction += (x*ti["A"]+y*ti["F"])*cosine + (x*ti["B"]+y*ti["G"])*sine
    return prediction

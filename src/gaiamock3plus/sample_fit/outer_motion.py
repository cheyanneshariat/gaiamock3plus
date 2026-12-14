"""Conditional outer-orbit trajectories using GaiaMock's native conventions.

This helper evaluates an externally specified orbit. It does not infer the outer
orbit or establish hierarchical stability. Mass and trajectory uncertainty remain
separate. An orbit supplied by an injection is a conditional comparison.
"""
import numpy as np

from gaiamock3plus import gaiamock_tertiary as gt


_ORBIT_KEYS = ('period', 'Tp', 'ecc', 'omega', 'inc', 'w', 'a_rel_mas')


def outer_trajectory(t_ast_yr, outer, m_inner, m3, c_funcs,
                     mass_covariance=None, parallax_mas=None):
    """Evaluate relative, inner-reflex and tertiary barycentric sky positions.

    Parameters
    ----------
    t_ast_yr : one-dimensional array
        TCB years from the same Gaia reference epoch used by the sample fitter.
    outer : dict
        period and Tp in days; Tp is measured from that same reference epoch.
        ecc is dimensionless. omega is longitude of the ascending node, inc is
        inclination, and w is argument of periastron, all in radians. a_rel_mas
        is the relative semimajor axis in mas. These are the existing
        gaiamock_tertiary.keplerian_relative_orbit conventions.
    m_inner, m3 : float
        Positive inner-total and tertiary masses in solar masses. They must have
        external scientific justification before use on an observed target.
    mass_covariance : optional (2, 2) array
        External covariance of (m_inner, m3), in solar masses squared. Its linear
        propagation gives the mass-fraction uncertainty. Omission means that no
        mass uncertainty has been established. These errors are conditional on
        the supplied trajectory; no orbital or parallax errors enter them.
    parallax_mas : optional positive float
        Reports the mass implied by angular a, parallax and period for a physical
        consistency check. The helper imposes no arbitrary discrepancy threshold.

    Returns
    -------
    dict
        x_rel/y_rel are tertiary minus inner-orbit-center coordinates. x_reflex/
        y_reflex locate that center relative to the triple barycenter. x_neighbor/
        y_neighbor locate the tertiary relative to the triple barycenter. Add the
        inner photocenter orbit only to the inner-reflex trajectory. All sky
        coordinates are (Delta ra*, Delta dec), in mas.

        The derivative with respect to the mass fraction is (-x_rel, -y_rel).
        One shared uncertain mass fraction therefore gives correlated displacements
        at all epochs. Do not treat the marginal coordinate errors as independent
        astrometric noise.
    """
    t = np.asarray(t_ast_yr, dtype=float)
    if t.ndim != 1 or not len(t) or not np.all(np.isfinite(t)):
        raise ValueError('t_ast_yr must be a nonempty finite one-dimensional array')
    missing = [key for key in _ORBIT_KEYS if key not in outer]
    if missing:
        raise ValueError('outer orbit is missing ' + ', '.join(missing))
    orbit = {key: float(outer[key]) for key in _ORBIT_KEYS}
    if not all(np.isfinite(value) for value in orbit.values()):
        raise ValueError('outer orbit values must be finite')
    if orbit['period'] <= 0 or orbit['a_rel_mas'] <= 0:
        raise ValueError('period [days] and a_rel_mas [mas] must be positive')
    if not 0 <= orbit['ecc'] < 1:
        raise ValueError('a bound outer orbit requires 0 <= ecc < 1')
    if not 0 <= orbit['inc'] <= np.pi:
        raise ValueError('inc must be in [0, pi] radians')
    m_inner, m3 = float(m_inner), float(m3)
    if not np.isfinite(m_inner) or not np.isfinite(m3) or min(m_inner, m3) <= 0:
        raise ValueError('m_inner and m3 must be finite positive solar masses')
    total = m_inner + m3
    fraction = m3 / total
    fraction_gradient = np.array([-m3, m_inner]) / total ** 2
    sigma_fraction = None
    covariance = None
    if mass_covariance is not None:
        covariance = np.asarray(mass_covariance, dtype=float)
        if covariance.shape != (2, 2) or not np.all(np.isfinite(covariance)):
            raise ValueError('mass_covariance must be a finite 2x2 matrix in solar masses squared')
        if not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-14):
            raise ValueError('mass_covariance must be symmetric')
        eigenvalues = np.linalg.eigvalsh(covariance)
        tolerance = 1e-12 * max(float(np.max(np.abs(eigenvalues))), 1e-300)
        if np.min(eigenvalues) < -tolerance:
            raise ValueError('mass_covariance must be positive semidefinite')
        sigma_fraction = float(np.sqrt(max(float(fraction_gradient @ covariance @ fraction_gradient), 0.0)))
    x, y = gt.keplerian_relative_orbit(t, *(orbit[key] for key in _ORBIT_KEYS), c_funcs)
    out = dict(t_ast_yr=t.copy(), orbit=orbit, m_inner_msun=m_inner, m3_msun=m3,
               mass_fraction=float(fraction), mass_fraction_sigma=sigma_fraction,
               mass_fraction_gradient=fraction_gradient, mass_covariance_msun2=covariance,
               x_rel=np.asarray(x), y_rel=np.asarray(y),
               x_reflex=-fraction * x, y_reflex=-fraction * y,
               x_neighbor=(1 - fraction) * x, y_neighbor=(1 - fraction) * y,
               reflex_mass_fraction_derivative=np.array([-x, -y]),
               reflex_sigma_xy_mas=None if sigma_fraction is None else np.abs(np.array([x, y])) * sigma_fraction,
               periastron_mas=orbit['a_rel_mas'] * (1 - orbit['ecc']),
               epoch_convention='t in TCB years and Tp in days from the same Gaia reference epoch',
               status='conditional_external_orbit', trajectory_uncertainty_included=False,
               mass_uncertainty_method=None if covariance is None else 'linear propagation conditional on the trajectory',
               hierarchical_stability='not_assessed', kepler_mass_msun=None)
    if parallax_mas is not None:
        parallax_mas = float(parallax_mas)
        if not np.isfinite(parallax_mas) or parallax_mas <= 0:
            raise ValueError('parallax_mas must be finite and positive')
        kepler_mass = (orbit['a_rel_mas'] / parallax_mas) ** 3 / (orbit['period'] / 365.25) ** 2
        out.update(parallax_mas=parallax_mas, kepler_mass_msun=float(kepler_mass),
                   supplied_total_mass_msun=total, kepler_to_supplied_mass_ratio=float(kepler_mass / total),
                   mass_consistency_note='compare with external mass and orbital/parallax uncertainties before a physical claim')
    return out

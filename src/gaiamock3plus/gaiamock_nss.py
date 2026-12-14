"""Read Gaia DR4 non-single-star (NSS) solutions and use them with gaiamock3+ conventions.

Schema: ESA public draft data model of 26 June 2026, Sects. 10.1 (nss_acceleration_astro),
10.4 (nss_multiple_orbits), 10.6 (nss_non_linear_spectro), 10.8 (nss_two_body_orbit) and
10.9 (nss_vim_fl). Check every column against the released documentation.

What this module does
* Keeps every row. One source can have rows in several tables, in a main and a _supp run, and
  from two pipelines; nothing is deduplicated by source_id.
* Converts each solution into gaiamock3+ terms: Orbit(P, e, T_p) with the photocentre
  Thiele-Innes constants (A, B, F, G in mas; DPAC and GaiaMock use the same convention), RV
  Keplerians (K, omega), RV trends and scan-angle terms, and AL acceleration and jerk.
* Predicts the published model at given epochs (AL orbital signal, RVs).
* Refits the published nonlinear elements to AL epoch data with fit_fixed, so a published
  solution can be compared with gaiamock3+ on the same transits.

Conventions (draft data model unless stated)
* t_periastron and eclipse times: days from gaia_source.ref_epoch. For DR4 this is J2017.5,
  JD 2457936.875 (TCB), the same origin as GaiaMock's DR4 AL times.
* RV epoch times (obs_time_rv): BJD(TCB) - 2455197.5; see gaiamock_rvs.
* JerkColour (Arenou et al. 2026, Eq. 4, draft): AL += (g/2)(dt^2 - T_A^2) + (gdot/6)(dt^2 - T_B^2) dt
  with T_A = 1.5 yr, T_B = 2.0 yr. GaiaMock uses g dt^2/2 + gdot dt^3/6, so g and gdot are the
  same and the offset and proper motion differ; see acceleration_terms.
* RV Keplerian: v = gamma + K [cos(nu + omega) + e cos(omega)] (Damerdji et al. 2026, Eq. 15).
* RV trends: the data model calls the n-th column "the coefficient of the n-th degree term"
  (km/s/day^n). Whether factorials (Hipparcos formalism) and which time origin apply is NOT
  verified; predict_rv takes trend_convention and the result is flagged.
* The order of parameters in the correlations vector follows bit_index. Only the orders the
  draft lists unambiguously are encoded here (CORRELATION_ORDER); others return None.
"""

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_orbits import DAYS_PER_YEAR, TAU, Orbit, _native_basis, fit_fixed

REFERENCE_EPOCH_JD_TCB = 2457936.875
JERK_T_A_YR = 1.5
JERK_T_B_YR = 2.0
_AU_KM = 149597870.700
_SECONDS_PER_DAY = 86400.0

FAMILY = {
    # astrometric one-Keplerian
    "Orbital": "astrometric_orbit", "OrbitalPoorlyConstrained": "astrometric_orbit",
    "OrbitalAlternative": "astrometric_orbit", "OrbitalAlternativeValidated": "astrometric_orbit",
    "OrbitalTargetedSearch": "astrometric_orbit", "OrbitalTargetedSearchValidated": "astrometric_orbit",
    "AstroSpectroSB1": "astro_spectro", "AstroSpectroSB2": "astro_spectro",
    # astrometric with trends or two Keplerians (exoplanet pipeline)
    "OrbitalAlternativeAcceleration": "astrometric_orbit_trend", "OrbitalAlternativeJerk": "astrometric_orbit_trend",
    "OrbitalAlternativeMultiple": "astrometric_two_orbits",
    # astrometric non-orbital
    "JerkColour": "acceleration",
    # spectroscopic
    "SB1": "rv_orbit", "SB2": "rv_orbit", "Pulsation": "rv_orbit",
    "SB1ScanAngleK1": "rv_orbit", "SB1ScanAngleK12": "rv_orbit", "SB2ScanAngleK1": "rv_orbit",
    "SB2ScanAngleK12": "rv_orbit", "PulsationScanAngleK1": "rv_orbit", "PulsationScanAngleK12": "rv_orbit",
    "TrendSB1": "rv_trend", "TrendSB2": "rv_trend", "TrendSB1ScanAngleK1": "rv_trend",
    "TrendSB1ScanAngleK12": "rv_trend",
    "SB1SB1": "rv_two_signals", "SB1TrendSB1": "rv_orbit_trend", "PulsationSB1": "rv_two_signals",
    "PulsationTrendSB1": "rv_orbit_trend", "SB2SB1": "rv_two_signals", "SB2TrendSB1": "rv_orbit_trend",
    # not converted here (kept as raw rows)
    "EclipsingBinary": "eclipsing", "EclipsingSpectroSB1": "eclipsing", "EclipsingSpectroSB2": "eclipsing",
    "VIMF": "vim", "VIML": "vim", "VIMO": "vim", "VIMA2": "vim", "VIMA4": "vim",
}

# Parameter order of the correlations vector, where the draft lists it explicitly.
CORRELATION_ORDER = {
    "AstroSpectroSB2": ("ra", "dec", "parallax", "pmra", "pmdec", "semi_major_axis", "arg_periastron",
                        "pos_ascending_node", "inclination", "semi_amplitude_primary", "center_of_mass_velocity",
                        "semi_amplitude_secondary", "eccentricity", "period", "t_periastron"),
    "OrbitalAlternativeAcceleration": ("ra", "dec", "parallax", "pmra", "pmdec", "acceleration_ra",
                                       "acceleration_dec", "a_thiele_innes", "b_thiele_innes", "f_thiele_innes",
                                       "g_thiele_innes", "eccentricity", "period", "t_periastron",
                                       "semi_major_axis", "arg_periastron", "pos_ascending_node", "inclination",
                                       "astrometric_jitter"),
    "OrbitalAlternativeJerk": ("ra", "dec", "parallax", "pmra", "pmdec", "acceleration_ra", "acceleration_dec",
                               "derivative_acceleration_ra", "derivative_acceleration_dec", "a_thiele_innes",
                               "b_thiele_innes", "f_thiele_innes", "g_thiele_innes", "eccentricity", "period",
                               "t_periastron", "semi_major_axis", "arg_periastron", "pos_ascending_node",
                               "inclination", "astrometric_jitter"),
    "OrbitalAlternativeMultiple": ("ra", "dec", "parallax", "pmra", "pmdec", "a_thiele_innes", "b_thiele_innes",
                                   "f_thiele_innes", "g_thiele_innes", "eccentricity", "period", "t_periastron",
                                   "semi_major_axis", "arg_periastron", "pos_ascending_node", "inclination",
                                   "a_thiele_innes2", "b_thiele_innes2", "f_thiele_innes2", "g_thiele_innes2",
                                   "eccentricity2", "period2", "t_periastron2", "semi_major_axis2",
                                   "arg_periastron2", "pos_ascending_node2", "inclination2", "astrometric_jitter"),
}


def thiele_innes_from_campbell(a0_mas, inclination_deg, node_deg, omega_deg):
    """Photocentre Thiele-Innes constants (A, B, F, G) in mas; DPAC and GaiaMock convention."""
    i, node, w = np.radians(inclination_deg), np.radians(node_deg), np.radians(omega_deg)
    a = a0_mas * (np.cos(w) * np.cos(node) - np.sin(w) * np.sin(node) * np.cos(i))
    b = a0_mas * (np.cos(w) * np.sin(node) + np.sin(w) * np.cos(node) * np.cos(i))
    f = -a0_mas * (np.sin(w) * np.cos(node) + np.cos(w) * np.sin(node) * np.cos(i))
    g = -a0_mas * (np.sin(w) * np.sin(node) - np.cos(w) * np.cos(node) * np.cos(i))
    return float(a), float(b), float(f), float(g)


@dataclass(frozen=True)
class OrbitTerm:
    """One Keplerian of a published solution, in gaiamock3+ units (days from J2017.5, mas, km/s)."""

    orbit: Orbit
    thiele_innes_mas: tuple = None          # photocentre (A, B, F, G); None if not astrometric
    a0_mas: float = np.nan
    inclination_deg: float = np.nan
    node_deg: float = np.nan
    omega_deg: float = np.nan               # also the RV argument of periastron when K is given
    k_primary_kms: float = np.nan
    k_secondary_kms: float = np.nan
    role: str = ""                          # 'astrometric', 'spectroscopic', 'astro_spectro', 'pulsation'


@dataclass(frozen=True)
class NssSolution:
    source_id: int
    solution_id: object
    table: str
    run: str                                # 'main' or 'supp'
    solution_type: str
    family: str
    orbits: tuple = ()
    astrometry: dict = field(default_factory=dict)   # parallax, pm, acceleration, jerk (published convention)
    rv: dict = field(default_factory=dict)           # gamma, trend coefficients, scan-angle terms
    row: dict = field(default_factory=dict)
    notes: tuple = ()

    @property
    def is_astrometric(self):
        return any(o.thiele_innes_mas is not None for o in self.orbits) or self.family == "acceleration"

    @property
    def is_spectroscopic(self):
        return self.family.startswith("rv_") or self.family == "astro_spectro"


def _value(row, key, default=np.nan):
    try:
        value = row[key]
    except (KeyError, IndexError, ValueError):
        return default
    if value is None or np.ma.is_masked(value):
        return default
    if isinstance(value, (bytes, np.bytes_)):
        value = value.decode()
    return value


def _float(row, key):
    value = _value(row, key)
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def _row_dict(row):
    if isinstance(row, dict):
        return dict(row)
    names = getattr(row, "colnames", None)                       # astropy Row
    if names is None and getattr(row, "dtype", None) is not None and row.dtype.names:
        names = row.dtype.names                                  # numpy structured row
    if names is None and hasattr(row, "keys"):
        names = list(row.keys())                                 # pandas Series, mappings
    if names is None:
        raise TypeError("rows must be dicts, astropy Rows, pandas Series or numpy structured rows")
    return {name: _value(row, name) for name in names}


def _orbit_term(row, suffix, family, solution_type):
    period = _float(row, "period" + suffix)
    if not np.isfinite(period):
        return None
    e = _float(row, "eccentricity" + suffix)
    e = 0.0 if not np.isfinite(e) else e
    tp = _float(row, "t_periastron" + suffix)
    tp = 0.0 if not np.isfinite(tp) else tp
    orbit = Orbit(period, e, tp)
    a0, inc, node, w = (_float(row, k + suffix) for k in ("semi_major_axis", "inclination",
                                                         "pos_ascending_node", "arg_periastron"))
    ti_cols = [_float(row, k + "_thiele_innes" + suffix) for k in "abfg"]
    astrometric = family in ("astrometric_orbit", "astro_spectro", "astrometric_orbit_trend", "astrometric_two_orbits")
    ti = None
    if astrometric:
        if np.all(np.isfinite(ti_cols)):
            ti = tuple(ti_cols)
        elif np.all(np.isfinite([a0, inc, node, w])):
            ti = thiele_innes_from_campbell(a0, inc, node, w)
    k1 = _float(row, "semi_amplitude_primary" + suffix)
    k2 = _float(row, "semi_amplitude_secondary" + suffix)
    if ti is not None and np.isfinite(k1):
        role = "astro_spectro"
    elif ti is not None:
        role = "astrometric"
    elif solution_type.startswith("Pulsation") and suffix == "":
        role = "pulsation"
    else:
        role = "spectroscopic"
    return OrbitTerm(orbit, ti, a0, inc, node, w, k1, k2, role)


def solution_from_row(row, *, table, run="main"):
    """Convert one archive row into an NssSolution. Unknown solution types keep the raw row."""
    data = _row_dict(row)
    solution_type = str(_value(data, "solution_type", ""))
    family = FAMILY.get(solution_type, "unknown")
    notes = []
    orbits = []
    if family not in ("acceleration", "rv_trend", "vim", "eclipsing", "unknown"):
        first = _orbit_term(data, "", family, solution_type)
        if first is not None:
            orbits.append(first)
        if family in ("astrometric_two_orbits", "rv_two_signals"):
            second = _orbit_term(data, "2", family, solution_type)
            if second is not None:
                orbits.append(second)
    if family == "eclipsing":
        notes.append("eclipsing solution kept as raw row; not converted")
    if family == "vim":
        notes.append("variability-induced-motion solution kept as raw row; gaiamock3+ has no VIM model yet")
    if family == "unknown":
        notes.append(f"solution type {solution_type!r} not in the draft data model mapping")
    astrometry = {k: _float(data, k) for k in (
        "parallax", "parallax_error", "pmra", "pmra_error", "pmdec", "pmdec_error",
        "acceleration_ra", "acceleration_ra_error", "acceleration_dec", "acceleration_dec_error",
        "derivative_acceleration_ra", "derivative_acceleration_ra_error",
        "derivative_acceleration_dec", "derivative_acceleration_dec_error",
        "astrometric_jitter", "pseudocolour") if k in data}
    if solution_type == "JerkColour":
        astrometry["parametrisation"] = dict(t_a_yr=JERK_T_A_YR, t_b_yr=JERK_T_B_YR, source="216 Eq. 4 (draft)")
    elif family == "astrometric_orbit_trend":
        notes.append("exoplanet-pipeline acceleration/jerk parametrisation not documented in the draft; "
                     "treated as d^2/dt^2 and d^3/dt^3 of position without decorrelation constants")
    rv = {}
    for k in ("center_of_mass_velocity", "mean_velocity", "first_derivative_velocity", "second_derivative_velocity",
              "third_derivative_velocity", "fourth_derivative_velocity", "velocity_scan_angle_sine1",
              "velocity_scan_angle_cosine1", "velocity_scan_angle_sine2", "velocity_scan_angle_cosine2",
              "degree_of_trend", "mass_function"):
        if k in data:
            rv[k] = _value(data, k)
    if any(k.endswith("derivative_velocity") and np.isfinite(_float(data, k)) for k in rv):
        notes.append("RV trend polynomial convention (factorials, time origin) not verified")
    return NssSolution(int(_value(data, "source_id", -1)), _value(data, "solution_id", None), table, run,
                       solution_type, family, tuple(orbits), astrometry, rv, data, tuple(notes))


def collect_solutions(tables):
    """Group rows from several tables by source_id, keeping all of them.

    tables: {table name: rows}; a name ending in '_supp' marks the supplementary run.
    Returns {source_id: [NssSolution, ...]}.
    """
    out = defaultdict(list)
    for name, rows in tables.items():
        run = "supp" if str(name).endswith("_supp") else "main"
        base = str(name)[:-5] if run == "supp" else str(name)
        for row in rows:
            solution = solution_from_row(row, table=base, run=run)
            out[solution.source_id].append(solution)
    return dict(out)


def correlation_matrix(solution):
    """Correlation matrix and parameter names, or None where the draft gives no explicit order."""
    names = CORRELATION_ORDER.get(solution.solution_type)
    vector = solution.row.get("correlations")
    if names is None or vector is None:
        return None
    vector = np.asarray(vector, float)
    m = len(names)
    if vector.size != m * (m - 1) // 2:
        raise ValueError(f"{solution.solution_type}: expected {m * (m - 1) // 2} correlations, got {vector.size}")
    matrix = np.eye(m)
    k = 0
    for j in range(1, m):           # column-major upper triangle
        for i in range(j):
            matrix[i, j] = matrix[j, i] = vector[k]
            k += 1
    return matrix, names


def acceleration_terms(solution):
    """Acceleration and jerk in GaiaMock's AL convention, with the offset and proper-motion shifts.

    For JerkColour, DPAC's (g/2)(dt^2 - T_A^2) + (gdot/6)(dt^2 - T_B^2) dt equals GaiaMock's
    g dt^2/2 + gdot dt^3/6 after shifting the position by -g T_A^2/2 and the proper motion by
    -gdot T_B^2/6 (mas, mas/yr).
    """
    a = solution.astrometry
    g = np.array([a.get("acceleration_ra", np.nan), a.get("acceleration_dec", np.nan)])
    gdot = np.array([a.get("derivative_acceleration_ra", np.nan), a.get("derivative_acceleration_dec", np.nan)])
    out = dict(acceleration_east_mas_yr2=g[0], acceleration_north_mas_yr2=g[1],
               jerk_east_mas_yr3=gdot[0], jerk_north_mas_yr3=gdot[1])
    if solution.solution_type == "JerkColour":
        gz, gdz = np.nan_to_num(g), np.nan_to_num(gdot)
        out.update(position_shift_east_mas=-gz[0] * JERK_T_A_YR ** 2 / 2,
                   position_shift_north_mas=-gz[1] * JERK_T_A_YR ** 2 / 2,
                   pm_shift_east_mas_yr=-gdz[0] * JERK_T_B_YR ** 2 / 6,
                   pm_shift_north_mas_yr=-gdz[1] * JERK_T_B_YR ** 2 / 6)
    return out


def orbital_signal_al(solution, t_ast_yr, psi, c_funcs=None):
    """AL displacement (mas) of the published photocentre orbit(s) at the given epochs."""
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    t_day = np.asarray(t_ast_yr, float) * DAYS_PER_YEAR
    s, c = np.sin(psi), np.cos(psi)
    total = np.zeros_like(t_day)
    for term in solution.orbits:
        if term.thiele_innes_mas is None:
            continue
        a, b, f, g = term.thiele_innes_mas
        x, y, _ = _native_basis(t_day, term.orbit, c_funcs)
        total += (b * x + g * y) * s + (a * x + f * y) * c
    return total


def predict_rv(solution, t_day, *, psi=None, trend_convention="coefficient", c_funcs=None):
    """Published RV model (km/s) at times t_day (days from J2017.5, TCB).

    trend_convention: 'coefficient' (v = sum c_n t^n, the draft's wording) or 'taylor'
    (v = sum c_n t^n / n!, the Hipparcos formalism). Verify on a released system.
    Scan-angle terms need psi (the RV epochs' scan angle) when they are present.
    """
    if c_funcs is None:
        c_funcs = gm.read_in_C_functions()
    t = np.asarray(t_day, float)
    rv = solution.rv
    gamma = rv.get("center_of_mass_velocity", np.nan)
    if not np.isfinite(_as_float(gamma)):
        gamma = rv.get("mean_velocity", np.nan)
    total = np.full(t.shape, _as_float(gamma) if np.isfinite(_as_float(gamma)) else 0.0)
    for term in solution.orbits:
        if not np.isfinite(term.k_primary_kms):
            continue
        _, _, anomaly = _native_basis(t, term.orbit, c_funcs)
        e = term.orbit.eccentricity
        d = 1 - e * np.cos(anomaly)
        nu = np.arctan2(np.sqrt(1 - e ** 2) * np.sin(anomaly) / d, (np.cos(anomaly) - e) / d)
        w = np.radians(term.omega_deg if np.isfinite(term.omega_deg) else 0.0)
        total += term.k_primary_kms * (np.cos(nu + w) + e * np.cos(w))
    factorial = (1, 1, 2, 6, 24)
    for n, name in enumerate(("first", "second", "third", "fourth"), start=1):
        coefficient = _as_float(rv.get(f"{name}_derivative_velocity", np.nan))
        if np.isfinite(coefficient):
            scale = 1.0 / factorial[n] if trend_convention == "taylor" else 1.0
            total += coefficient * scale * t ** n
    harmonic = {(k, fn): _as_float(rv.get(f"velocity_scan_angle_{name}{k}", np.nan))
                for k in (1, 2) for fn, name in ((np.sin, "sine"), (np.cos, "cosine"))}
    if any(np.isfinite(v) for v in harmonic.values()):
        if psi is None:
            raise ValueError("this solution has RV scan-angle terms: give the RV epochs' scan angles")
        for (k, fn), value in harmonic.items():
            if np.isfinite(value):
                total += value * fn(k * np.asarray(psi, float))
    return total


def _as_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def fit_triple_from_rv_solution(rv_solution, astrometry, rv, *, astrometric_solution=None, window=0.1,
                                motion_order=1, search_options=None, c_funcs=None):
    """Joint AL + RV fit of a two-signal RV solution (e.g. SB1SB1) with its astrometry.

    DR4 never combines composite RV solutions with astrometry. Here both RV periods seed a
    two-orbit search: each orbit is searched within +-window (fractional) of its published
    period; both orbits enter the RVs; only the orbit that moves the photocentre enters AL. That
    is the orbit whose period matches astrometric_solution (within window), else the longer one.
    rv: clean single-component RV dict (see gaiamock_rvs.as_clean_rv).
    Returns the search result and the bookkeeping needed to compare with the published rows.
    """
    from gaiamock3plus.gaiamock_orbits import search_orbits

    periods = [term.orbit.period_days for term in rv_solution.orbits]
    if len(periods) != 2:
        raise ValueError("the RV solution must have two Keplerians (SB1SB1-type)")
    al_index = int(np.argmax(periods))
    if astrometric_solution is not None and astrometric_solution.orbits:
        p_ast = astrometric_solution.orbits[0].orbit.period_days
        matches = [i for i, p in enumerate(periods) if abs(p_ast / p - 1) < window]
        if not matches:
            raise ValueError(f"astrometric period {p_ast:.2f} d matches neither RV period {periods}")
        al_index = matches[0]
    bounds = [(p * (1 - window), p * (1 + window)) for p in periods]
    result = search_orbits(astrometry, bounds, n_orbits=2, rv=dict(rv, orbit_indices=(0, 1)),
                           al_orbit_indices=(al_index,), motion_order=motion_order,
                           rv_trend_order=motion_order - 1, options=search_options, c_funcs=c_funcs)
    return dict(result=result, al_orbit_index=al_index, period_bounds_days=bounds, published_periods_days=periods,
                published_k_kms=[term.k_primary_kms for term in rv_solution.orbits])


def refit_published_elements(solution, data, *, c_funcs=None):
    """Fit AL epoch data with the published nonlinear elements held fixed (gaiamock3+ fit_fixed).

    The linear terms (position, parallax, proper motion, Thiele-Innes, acceleration) are refitted
    on the given transits. Returns the fit and a comparison with the published values.
    """
    orbits = tuple(term.orbit for term in solution.orbits if term.thiele_innes_mas is not None)
    motion_order = 1
    if solution.solution_type in ("OrbitalAlternativeAcceleration",):
        motion_order = 2
    elif solution.solution_type in ("OrbitalAlternativeJerk", "JerkColour"):
        motion_order = 3
    if not orbits and motion_order == 1:
        raise ValueError(f"{solution.solution_type} has no astrometric model to refit")
    fit = fit_fixed(data, orbits, motion_order=motion_order, c_funcs=c_funcs)
    comparison = {"parallax_mas": (fit.parameters.get("parallax_mas"), solution.astrometry.get("parallax"))}
    for index, term in enumerate(t for t in solution.orbits if t.thiele_innes_mas is not None):
        ours = fit.orbit_parameters[index]
        comparison[f"orbit{index}:a0_mas"] = (ours["a0_mas"], term.a0_mas)
        comparison[f"orbit{index}:thiele_innes_mas"] = (tuple(ours[k] for k in "ABFG"), term.thiele_innes_mas)
    if motion_order >= 2:
        published = acceleration_terms(solution)
        for key in ("acceleration_east_mas_yr2", "acceleration_north_mas_yr2", "jerk_east_mas_yr3",
                    "jerk_north_mas_yr3"):
            if key in fit.parameters:
                comparison[key] = (fit.parameters[key], published[key])
    return dict(fit=fit, comparison=comparison, published_elements_fixed=True,
                note="(gaiamock3+ refit, published) pairs; same nonlinear elements, refitted linear terms")

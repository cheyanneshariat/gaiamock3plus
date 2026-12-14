"""Profile GaiaMock's unresolved along-scan orbits with optional clean RVs.

AL follows GaiaMock: east (delta RA cos Dec) times sin(psi) plus north
times cos(psi). Input times are Julian years from the native Gaia reference
epoch. Periods, periastron times, eclipse epochs and RV times are in days
relative to the same origin where applicable. The caller supplies barycentric
times on a common scale. AL positions and errors are in mas. The supplied
parallax factor keeps its native sign.

The model assumes constant light outside eclipse and independent errors of
known size. Orbit amplitudes describe photocenter motion. Fits, score
differences and local covariance are conditional on the adopted model and
searched range. They do not supply calibrated false-alarm rates or intervals.
"""
from dataclasses import dataclass, replace
from functools import cached_property
from itertools import product
from math import factorial

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import chi2 as chi2_distribution

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_native import NativeRows, native_available, orbital_coordinates
from gaiamock3plus.sample_fit.joint_rv import validate_rvs, whiten_rvs


DAYS_PER_YEAR = 365.25
RV_TREND_NAMES = {1: "rv_trend_kms_yr", 2: "rv_curvature_kms_yr2", 3: "rv_jerk_kms_yr3", 4: "rv_snap_kms_yr4"}
TAU = 2 * np.pi
_PHOTOCENTRE_CHI2_95 = {dof: chi2_distribution.ppf(.95, dof) for dof in (2, 4)}


def _vector(value):
    result = np.asarray(value, dtype=float)
    if result.ndim != 1 or not np.all(np.isfinite(result)):
        raise ValueError("expected a finite one-dimensional array")
    return result


@dataclass(frozen=True)
class ALData:
    t_ast_yr: np.ndarray
    psi: np.ndarray
    plx_factor: np.ndarray
    ast_obs: np.ndarray
    ast_err: np.ndarray
    time_reference: dict | None = None
    # Optional model terms carried with the data (see gaiamock_vim): extra linear AL columns
    # {name: per-transit values in mas per unit}, and a per-transit factor that multiplies every
    # AL orbit column (variability-induced motion of an orbiting variable star).
    extra_columns: dict | None = None
    orbit_factor: np.ndarray | None = None

    def __post_init__(self):
        for name in ("t_ast_yr", "psi", "plx_factor", "ast_obs", "ast_err"):
            object.__setattr__(self, name, _vector(getattr(self, name)))
        if any(a.shape != self.t_ast_yr.shape for a in (
                self.psi, self.plx_factor, self.ast_obs, self.ast_err)):
            raise ValueError("AL arrays must have matching lengths")
        if not self.t_ast_yr.size or np.any(self.ast_err <= 0):
            raise ValueError("AL data must be nonempty with positive errors")
        _check_reference(self.time_reference, self.time_reference)
        if self.extra_columns is not None:
            columns = {str(k): _vector(v) for k, v in self.extra_columns.items()}
            if any(v.shape != self.t_ast_yr.shape or not np.all(np.isfinite(v)) for v in columns.values()):
                raise ValueError("extra AL columns must be finite and match the AL arrays")
            object.__setattr__(self, "extra_columns", columns)
        if self.orbit_factor is not None:
            factor = _vector(self.orbit_factor)
            if factor.shape != self.t_ast_yr.shape or not np.all(np.isfinite(factor)):
                raise ValueError("the AL orbit factor must be finite and match the AL arrays")
            object.__setattr__(self, "orbit_factor", factor)


def _reference_key(reference):
    if reference is None:
        return None
    try:
        epoch = float(reference["reference_epoch_jd"])
        scale = str(reference["time_scale"]).upper()
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("declare reference_epoch_jd and time_scale") from error
    if not np.isfinite(epoch) or scale not in ("TCB", "TDB"):
        raise ValueError("declare a finite reference epoch and a TCB or TDB time scale")
    return scale, epoch


def _check_reference(first, second):
    if _reference_key(first) != _reference_key(second):
        raise ValueError("data and ephemeris must have the same declared time reference")


@dataclass(frozen=True)
class Orbit:
    """Native GaiaMock Keplerian elements that specify the time basis."""

    period_days: float
    eccentricity: float = 0.0
    tp_days: float = 0.0

    def __post_init__(self):
        if (not np.all(np.isfinite([self.period_days, self.eccentricity, self.tp_days]))
                or self.period_days <= 0 or not 0 <= self.eccentricity < 1):
            raise ValueError("orbit requires finite elements, positive period and 0 <= e < 1")


@dataclass(frozen=True)
class EclipseEphemeris:
    """Circular orbit with primary and secondary eclipses half a period apart.

    Widths are full durations in days. Covariance is ordered as period and
    primary mid-eclipse epoch in day squared. Inclination, when supplied,
    fixes the projection geometry. T_p = T_primary - P/4 places the primary
    eclipse at u=pi/2 with w=0. The unknown photocenter sign is absorbed by
    the node. With inclination=None the four free sky coefficients make the
    circular phase a convention, even when timing is accurately known.
    """

    period_days: float
    primary_epoch_days: float
    primary_width_days: float
    secondary_width_days: float
    covariance: np.ndarray | None = None
    inclination_deg: float | None = None
    time_reference: dict | None = None

    def __post_init__(self):
        Orbit(self.period_days, tp_days=self.primary_epoch_days)
        widths = [self.primary_width_days, self.secondary_width_days]
        if (not np.all(np.isfinite(widths)) or min(widths) < 0
                or sum(widths) >= self.period_days):
            raise ValueError("eclipse widths must be finite, nonnegative and fit within a period")
        if self.inclination_deg is not None and not 0 <= self.inclination_deg <= 180:
            raise ValueError("inclination must be in [0, 180] degrees")
        if self.covariance is not None:
            covariance = np.asarray(self.covariance, dtype=float)
            if (covariance.shape != (2, 2) or not np.all(np.isfinite(covariance))
                    or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=0)):
                raise ValueError("ephemeris covariance must be a finite symmetric 2 by 2 matrix")
            eigenvalues = np.linalg.eigvalsh(covariance)
            if eigenvalues[0] < -1e-12 * abs(eigenvalues[-1]):
                raise ValueError("ephemeris covariance must be positive semidefinite")
            object.__setattr__(self, "covariance", covariance)
        _check_reference(self.time_reference, self.time_reference)

    def native_orbit(self):
        return Orbit(self.period_days, tp_days=self.primary_epoch_days - self.period_days / 4)


def eclipse_mask(data, ephemeris, *, exposure_days=0., timing_sigma=3.):
    """Keep visits outside either eclipse, including exposure and timing margins."""
    _check_reference(data.time_reference, ephemeris.time_reference)
    if not np.isfinite(timing_sigma) or timing_sigma < 0:
        raise ValueError("timing_sigma must be nonnegative")
    exposure = np.broadcast_to(np.asarray(exposure_days, float), data.t_ast_yr.shape)
    if not np.all(np.isfinite(exposure)) or np.any(exposure < 0):
        raise ValueError("exposure durations must be finite and nonnegative")
    t_day = data.t_ast_yr * DAYS_PER_YEAR
    periods_elapsed = (t_day - ephemeris.primary_epoch_days) / ephemeris.period_days
    keep = np.ones(t_day.size, dtype=bool)
    for offset, width in ((0., ephemeris.primary_width_days),
                          (0.5, ephemeris.secondary_width_days)):
        nearest_cycle = np.rint(periods_elapsed - offset) + offset
        # Include the adjacent cycles when ephemeris covariance is asymmetric
        # about this date. Further cycles have no effect if timing errors are
        # small enough to assign integer cycle counts.
        for cycle in (nearest_cycle - 1, nearest_cycle, nearest_cycle + 1):
            distance = abs((periods_elapsed - cycle) * ephemeris.period_days)
            uncertainty = np.zeros_like(distance)
            if ephemeris.covariance is not None:
                c = ephemeris.covariance
                variance = c[0, 0] * cycle**2 + 2 * c[1, 0] * cycle + c[1, 1]
                uncertainty = timing_sigma * np.sqrt(np.maximum(0., variance))
            keep &= distance > (width + exposure) / 2 + uncertainty
    return keep


def _native_basis(t_days, orbit, c_funcs):
    cycles = (t_days - orbit.tp_days) / orbit.period_days
    mean_anomaly = TAU * np.remainder(cycles, 1.)
    eccentricity = orbit.eccentricity
    anomaly = mean_anomaly
    if eccentricity:
        anomaly = gm.solve_kepler_eqn_on_array(mean_anomaly, eccentricity, c_funcs)
    return np.cos(anomaly) - eccentricity, np.sqrt(1 - eccentricity**2) * np.sin(anomaly), anomaly


def _baseline(data, motion_order):
    sin_psi, cos_psi = np.sin(data.psi), np.cos(data.psi)
    t = data.t_ast_yr
    columns = [sin_psi, t * sin_psi, cos_psi, t * cos_psi, data.plx_factor]
    names = ["delta_ra_mas", "pmra_mas_yr", "delta_dec_mas", "pmdec_mas_yr", "parallax_mas"]
    if motion_order >= 2:
        columns.extend([t**2 * sin_psi / 2, t**2 * cos_psi / 2])
        names.extend(["acceleration_east_mas_yr2", "acceleration_north_mas_yr2"])
    if motion_order == 3:
        columns.extend([t**3 * sin_psi / 6, t**3 * cos_psi / 6])
        names.extend(["jerk_east_mas_yr3", "jerk_north_mas_yr3"])
    return np.column_stack(columns), names


@dataclass(frozen=True)
class _Geometry:
    cos_inclination: float
    argument: float

    def transform(self):
        """Map signed a*cos(node), a*sin(node) to GaiaMock's A, B, F, G."""
        c, s = np.cos(self.argument), np.sin(self.argument)
        ci = self.cos_inclination
        return np.array([[c, -s * ci], [s * ci, c], [-s, -c * ci], [c * ci, -s]])


@dataclass(frozen=True)
class OrbitFit:
    """Fit and full-length predictions, with covariance at fixed nonlinear elements."""

    orbits: tuple
    parameters: dict
    orbit_parameters: tuple
    baseline_al_mas: np.ndarray
    orbit_al_mas: tuple
    predicted_al_mas: np.ndarray
    predicted_rv_kms: np.ndarray
    rv_parameters: dict
    orbit_rv_kms: tuple
    chi2_al: float
    chi2_rv: float
    chi2: float
    timing_penalty: float
    bic: float
    n_parameters: int
    rank: int
    covariance: np.ndarray
    covariance_names: tuple
    valid: bool
    mask: np.ndarray
    optimizer_success: bool
    boundary_parameters: tuple
    objective: float
    n_evaluations: int
    time_reference: dict | None


@dataclass(frozen=True)
class SearchOptions:
    """Control the budget and backend of a finite orbit search.

    The default "auto" compiles the period-grid evaluation when available.
    "python" runs the reference search, including all period assessments.
    "native" also uses compiled joint refinement and retains the full
    period checks for reportable candidates. It is a different finite search.
    """

    max_grid_size: int = 1800
    grid_oversampling: float = 5.
    n_period_starts: int = 6
    max_pair_starts: int = 16
    max_nfev: int = 130
    eccentricity_max: float = 0.85
    detection_delta_bic: float = 6.
    alias_delta_chi2: float = 9.
    tail_checks: int = 5
    backend: str = "auto"
    motion_pair_starts: int = 0

    def __post_init__(self):
        if not isinstance(self.backend, str) or self.backend not in ("auto", "python", "native"):
            raise ValueError("search backend must be 'auto', 'python' or 'native'")
        counts = (self.max_grid_size, self.n_period_starts, self.max_pair_starts,
                  self.max_nfev, self.tail_checks)
        if (any(not isinstance(x, (int, np.integer)) or x < 1 for x in counts)
                or self.max_grid_size < 12):
            raise ValueError("search limits must be positive integers and grid size at least 12")
        if (not isinstance(self.motion_pair_starts, (int, np.integer))
                or isinstance(self.motion_pair_starts, (bool, np.bool_)) or self.motion_pair_starts < 0):
            raise ValueError("motion_pair_starts must be a nonnegative integer")
        reals = (self.grid_oversampling, self.eccentricity_max, self.detection_delta_bic,
                 self.alias_delta_chi2)
        if (not all(np.isfinite(reals)) or self.grid_oversampling < 2
                or not 0 < self.eccentricity_max < 1 or min(reals[2:]) < 0):
            raise ValueError("invalid search resolution, eccentricity limit or score thresholds")


def _indices(values, size, name):
    if values is None:
        return tuple(range(size))
    indices = tuple(values)
    if (any(not isinstance(i, (int, np.integer)) or not 0 <= i < size for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError(f"{name} must contain distinct zero-based orbit indices")
    return indices


def _linear_fit(design, observed, sigma, covariance=False):
    """Scale weighted columns before an SVD least-squares solve."""
    matrix = design / sigma[:, None]
    y = observed / sigma
    if not matrix.shape[1]:
        return np.empty(0), y, 0, np.empty((0, 0))
    norm = np.linalg.norm(matrix, axis=0)
    scale = np.where(norm > 0, norm, 1.)
    matrix = matrix / scale
    if covariance:
        u, sv, vt = np.linalg.svd(matrix, full_matrices=False)
        rank = np.count_nonzero(sv > 1e-10 * sv[0])
        active = vt[:rank].T / sv[:rank]
        coefficients = (active @ (u[:, :rank].T @ y)) / scale
        errors = np.full((matrix.shape[1], matrix.shape[1]), np.nan)
        if rank == matrix.shape[1]:
            unscaled = active / scale[:, None]
            errors = unscaled @ unscaled.T
    else:
        scaled, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=1e-10)
        coefficients = scaled / scale
        errors = None
    residual = y - (design @ coefficients) / sigma
    return coefficients, residual, rank, errors


class _FitData:
    def __init__(self, data, rv, mask, motion_order, time_reference, c_funcs,
                 scan_harmonics=(), rv_trend_order=0, upstream_proposals=None):
        if data is None and rv is None:
            raise ValueError("supply AL observations, clean RVs, or both")
        if motion_order not in (1, 2, 3):
            raise ValueError("motion_order must be 1 (5p), 2 (acceleration) or 3 (jerk)")
        scan_harmonics = tuple(scan_harmonics)
        if (any(not isinstance(k, (int, np.integer)) or k < 3 or k % 2 == 0
                for k in scan_harmonics) or len(scan_harmonics) != len(set(scan_harmonics))):
            raise ValueError("scan harmonics must be distinct odd integers of at least three")
        if scan_harmonics and data is None:
            raise ValueError("scan-angle terms require AL data")
        if rv_trend_order not in RV_TREND_NAMES and rv_trend_order != 0 or (rv_trend_order and rv is None):
            raise ValueError("RV trend order must be 0 or, with RV measurements, 1 to 4")
        self.c_funcs = c_funcs
        self.data = data
        self.upstream_proposals = {} if upstream_proposals is None else upstream_proposals
        if data is not None:
            if time_reference is not None:
                _check_reference(data.time_reference, time_reference)
            time_reference = data.time_reference
        self.time_reference = time_reference
        self.n_design_evaluations = 0
        self.n_native_grid_evaluations = 0
        self.n_native_refinements = 0
        self.rv = None
        self.rv_has_shared_error = False
        if rv is not None:
            if "instrument" not in rv:
                raise ValueError("clean RV data require instrument labels")
            self.rv = validate_rvs(rv, time_reference, rv.get("jitter_kms", 0.))
            self.rv_provenance = {key: rv[key] for key in (
                "component", "source", "contamination_status", "calibration_status", "velocity_frame",
            )}
            self.rv_has_shared_error = bool(self.rv["shared_weight"])
            if self.rv_has_shared_error:
                self.rv_provenance["rv_covariance"] = "diagonal plus supplied rank-one shared error"
            _check_reference(time_reference, rv)
        self.mask = np.empty(0, dtype=bool)
        self.n_al = 0
        self.t_al = np.empty(0)
        self.al_base = np.empty((0, 0))
        self.al_names = []
        self.observed = np.empty(0)
        self.sigma = np.empty(0)
        if data is not None:
            self.mask = np.ones(data.t_ast_yr.size, bool) if mask is None else np.asarray(mask)
            if self.mask.shape != data.t_ast_yr.shape or self.mask.dtype != bool:
                raise ValueError("mask must be a boolean vector matching the AL arrays")
            self.n_al = int(self.mask.sum())
            self.t_al = data.t_ast_yr * DAYS_PER_YEAR
            self.al_base, self.al_names = _baseline(data, motion_order)
            for k in scan_harmonics:
                self.al_base = np.column_stack((self.al_base, np.sin(k * data.psi), np.cos(k * data.psi)))
                self.al_names.extend((f"scan_sin_{k}_mas", f"scan_cos_{k}_mas"))
            for name, column in (data.extra_columns or {}).items():
                self.al_base = np.column_stack((self.al_base, column))
                self.al_names.append(name)
            self.s, self.c = np.sin(data.psi), np.cos(data.psi)
            if data.orbit_factor is not None:
                # every AL orbit column is multiplied by this factor; folding it into the scan
                # projections keeps the compiled search exact
                self.s, self.c = self.s * data.orbit_factor, self.c * data.orbit_factor
            self.observed = data.ast_obs[self.mask]
            self.sigma = data.ast_err[self.mask]
        self.n_rv = 0
        self.t_rv = np.empty(0)
        self.rv_base = np.empty((0, 0))
        self.rv_names = []
        if self.rv is not None:
            self.t_rv = self.rv["t_day"]
            self.n_rv = self.t_rv.size
            self.rv_names = [f"gamma:{label}" for label in self.rv["labels"]]
            self.rv_base = np.eye(len(self.rv_names))[self.rv["inverse"]]
            years = self.t_rv / DAYS_PER_YEAR
            for order in range(1, rv_trend_order + 1):
                # Taylor form: d^n v / dt^n at the reference epoch, in km/s/yr^n
                self.rv_base = np.column_stack((self.rv_base, years**order / factorial(order)))
                self.rv_names.append(RV_TREND_NAMES[order])
            harmonics = tuple(rv.get("scan_harmonics", ()))
            if harmonics:
                if (any(not isinstance(k, (int, np.integer)) or k < 1 for k in harmonics)
                        or len(set(harmonics)) != len(harmonics)):
                    raise ValueError("RV scan harmonics must be distinct positive integers")
                psi = np.asarray(rv.get("psi", np.full(self.n_rv, np.nan)), float)
                if psi.shape != self.t_rv.shape or not np.all(np.isfinite(psi)):
                    raise ValueError("RV scan-angle terms need a finite scan angle 'psi' for every RV")
                for k in harmonics:
                    # RVS spectra shift with scan angle when a neighbour or companion is partly
                    # resolved (DR4 ScanAngleK1/K12 models, Damerdji et al. 2026, Sect. 4.5, draft)
                    self.rv_base = np.column_stack((self.rv_base, np.sin(k * psi), np.cos(k * psi)))
                    self.rv_names.extend((f"rv_scan_sin_{k}_kms", f"rv_scan_cos_{k}_kms"))
            velocities = self.rv["rv_kms"]
            errors = self.rv["sigma_effective_kms"]
            if self.rv_has_shared_error:
                velocities = whiten_rvs(velocities, self.rv)
                errors = np.ones_like(errors)
            self.observed = np.r_[self.observed, velocities]
            self.sigma = np.r_[self.sigma, errors]
        if data is not None and self.n_al <= len(self.al_names):
            raise ValueError("too few retained AL observations for the astrometric baseline")
        if self.n_rv and self.n_rv <= len(self.rv_names):
            if rv_trend_order:
                raise ValueError("too few RVs to distinguish the velocity trend")
            raise ValueError("too few RVs to distinguish instrument offsets")

    @cached_property
    def span(self):
        spans = [np.ptp(t) for t in (self.t_al[self.mask], self.t_rv) if t.size > 1]
        return max(spans, default=0.)

    @cached_property
    def native_rows(self):
        if self.rv_has_shared_error:
            return None
        if self.c_funcs is None:
            try:
                self.c_funcs = gm.read_in_C_functions()
            except (ValueError, OSError):
                return None
        if native_available(self.c_funcs):
            return NativeRows(self.c_funcs, self)
        return None

    def basis(self, t, orbit):
        if orbit.eccentricity and self.c_funcs is None:
            self.c_funcs = gm.read_in_C_functions()
        return _native_basis(t, orbit, self.c_funcs)

    def rv_likelihood_design(self, rv):
        return whiten_rvs(rv, self.rv) if self.rv_has_shared_error else rv

    def fit_linear(self, al, rv, *, covariance=False):
        design = np.vstack((al, self.rv_likelihood_design(rv)))
        return _linear_fit(design, self.observed, self.sigma, covariance=covariance)

    def design(self, orbits, geometry, al_indices, rv_indices, *, full=False, relaxed_rv=False):
        """Return separate unweighted AL and RV blocks and each orbit's slice."""
        self.n_design_evaluations += 1
        al_base = self.al_base if full else self.al_base[self.mask]
        al_blocks, rv_blocks = [al_base], [self.rv_base]
        names = self.al_names + self.rv_names
        al_slices, rv_slices = {}, {}
        n_al, n_rv = al_base.shape[0], self.n_rv
        n_base_al, n_base_rv = len(self.al_names), len(self.rv_names)
        al_blocks.append(np.zeros((n_al, n_base_rv)))
        rv_blocks.insert(0, np.zeros((n_rv, n_base_al)))
        for index, orbit in enumerate(orbits):
            projection = geometry[index]
            if index in al_indices and n_al:
                t, s, c = (self.t_al, self.s, self.c) if full else (
                    self.t_al[self.mask], self.s[self.mask], self.c[self.mask])
                x, y, _ = self.basis(t, orbit)
                al_orbit = np.column_stack((x * c, x * s, y * c, y * s))
                terms = ("A", "B", "F", "G")
                if projection is not None:
                    al_orbit = al_orbit @ projection.transform()
                    terms = ("a_cos_node", "a_sin_node")
                next_column = len(names) + len(terms)
                al_slices[index] = slice(len(names), next_column)
                names.extend(f"orbit{index}:{term}" for term in terms)
                al_blocks.append(al_orbit)
                rv_blocks.append(np.zeros((n_rv, len(terms))))
            if index in rv_indices:
                _, _, anomaly = self.basis(self.t_rv, orbit)
                e = orbit.eccentricity
                denominator = 1 - e * np.cos(anomaly)
                cos_nu = (np.cos(anomaly) - e) / denominator
                sin_nu = np.sqrt(1 - e**2) * np.sin(anomaly) / denominator
                if relaxed_rv:
                    rv_orbit = np.column_stack((cos_nu + e, -sin_nu))
                    terms = ("rv_cos_argument", "rv_sin_argument")
                else:
                    w = projection.argument
                    rv_orbit = ((cos_nu + e) * np.cos(w) - sin_nu * np.sin(w))[:, None]
                    terms = ("K_signed_kms",)
                next_column = len(names) + len(terms)
                rv_slices[index] = slice(len(names), next_column)
                names.extend(f"orbit{index}:{term}" for term in terms)
                al_blocks.append(np.zeros((n_al, len(terms))))
                rv_blocks.append(rv_orbit)
        return np.hstack(al_blocks), np.hstack(rv_blocks), names, al_slices, rv_slices


def _model_geometry(anchors, total):
    result = [None] * total
    for i, anchor in enumerate(anchors):
        if isinstance(anchor, EclipseEphemeris) and anchor.inclination_deg is not None:
            result[i] = _Geometry(np.cos(np.radians(anchor.inclination_deg)), 0.)
    return result


def _normalize_anchors(data, anchors):
    for anchor in anchors:
        if isinstance(anchor, EclipseEphemeris):
            _check_reference(data.time_reference, anchor.time_reference)
        elif not isinstance(anchor, Orbit):
            raise TypeError("anchored orbits must be Orbit or EclipseEphemeris")
    return tuple(a.native_orbit() if isinstance(a, EclipseEphemeris) else a for a in anchors)


def _photocenter_summary(linear, geometry):
    transform = np.eye(4) if geometry is None else geometry.transform()
    a, b, f, g = transform @ linear
    ti_matrix = np.array([[a, f], [b, g]])
    a0, projected_minor_axis = np.linalg.svd(ti_matrix, compute_uv=False)
    node, w, inclination = np.nan, np.nan, np.nan
    if a0:
        # GaiaMock's angle convention reduces the node into [0, pi). Use
        # these angle identities directly to avoid a roundoff-sensitive
        # square root in GaiaMock's separate semimajor axis calculation.
        plus = np.arctan2(b - f, a + g)
        minus = np.arctan2(-b - f, a - g)
        node = (plus - minus) / 2
        w = (plus + minus) / 2
        if node < 0:
            node += np.pi
            w += np.pi
        w %= TAU
        signed_ratio = np.sign(np.linalg.det(ti_matrix)) * projected_minor_axis / a0
        inclination = np.arccos(np.clip(signed_ratio, -1., 1.))
    return dict(A=a, B=b, F=f, G=g, a0_mas=a0, inclination_deg=np.degrees(inclination),
                node_radians=node, argument_periastron_radians=w)


def _finalize(data, orbits, geometry, al_indices, rv_indices, n_nonlin=0,
              success=True, boundary=(), timing_penalty=0., n_evaluations=0):
    al, rv, names, al_slices, rv_slices = data.design(
        orbits, geometry, al_indices, rv_indices, full=True)
    coeff, residual, rank, covariance = data.fit_linear(al[data.mask], rv, covariance=True)
    al_pred, rv_pred = al @ coeff, rv @ coeff
    n_parameters = len(coeff) + n_nonlin
    chi2_al = float(residual[:data.n_al] @ residual[:data.n_al])
    chi2_rv = float(residual[data.n_al:] @ residual[data.n_al:])
    chi2 = chi2_al + chi2_rv
    orbital, orbit_al, orbit_rv = [], [], []
    n_base_al = len(data.al_names)
    n_base = n_base_al + len(data.rv_names)
    rv_parameters = dict(zip(data.rv_names, coeff[n_base_al:n_base]))
    if data.rv is not None:
        rv_parameters.update(data.rv_provenance)
    for index, orbit in enumerate(orbits):
        a_slice, r_slice = al_slices.get(index), rv_slices.get(index)
        report = dict(period_days=orbit.period_days, eccentricity=orbit.eccentricity, tp_days=orbit.tp_days)
        if geometry[index] is not None:
            report.update(projection_cos_inclination=geometry[index].cos_inclination,
                          projection_argument_radians=geometry[index].argument)
        if a_slice is not None:
            report.update(_photocenter_summary(coeff[a_slice], geometry[index]))
            block = covariance[a_slice, a_slice]
            # The largest singular value of the TI matrix is the semimajor
            # axis. Its change is bounded by the Frobenius norm of the TI
            # coefficient changes, which yields a conservative local bound.
            if np.all(np.isfinite(block)):
                transform = np.eye(4) if geometry[index] is None else geometry[index].transform()
                error = np.linalg.eigvalsh(transform @ block @ transform.T)[-1]
                radius = np.sqrt(max(0., error) * _PHOTOCENTRE_CHI2_95[block.shape[0]])
                report["a0_upper_95_conditional_mas"] = float(report["a0_mas"] + radius)
            report["a0_constraint_basis"] = "fixed nonlinear elements and supplied Gaussian AL errors"
            orbit_al.append(al[:, a_slice] @ coeff[a_slice])
        else:
            orbit_al.append(np.zeros(al.shape[0]))
        if r_slice is not None:
            report.update(K_signed_kms=float(coeff[r_slice][0]), rv_argument_radians=geometry[index].argument)
            orbit_rv.append(rv[:, r_slice] @ coeff[r_slice])
        else:
            orbit_rv.append(np.zeros(rv.shape[0]))
        orbital.append(report)
    return OrbitFit(tuple(orbits), dict(zip(names, coeff)), tuple(orbital),
                    al[:, :n_base_al] @ coeff[:n_base_al], tuple(orbit_al), al_pred, rv_pred,
                    rv_parameters, tuple(orbit_rv), chi2_al, chi2_rv, chi2,
                    float(timing_penalty), chi2 + n_parameters * np.log(max(1, len(residual))),
                    n_parameters, int(rank), covariance, tuple(names),
                    bool(rank == len(coeff) and len(residual) > n_parameters),
                    data.mask, success, tuple(boundary), chi2 + timing_penalty, n_evaluations,
                    data.time_reference)


class _Problem:
    def __init__(self, data, anchors, bounds, al_indices, rv_indices, options):
        self.data = data
        self.anchors = tuple(anchors)
        self.native_anchors = _normalize_anchors(data, anchors)
        self.bounds = tuple(bounds)
        self.al_indices = al_indices
        self.rv_indices = rv_indices
        self.options = options
        self.size = len(anchors) + len(bounds)
        self.geometry = _model_geometry(anchors, self.size)
        self.timing_factors = {}
        for i, anchor in enumerate(anchors):
            if isinstance(anchor, EclipseEphemeris) and anchor.covariance is not None:
                eig, vec = np.linalg.eigh(anchor.covariance)
                positive = eig > 1e-13 * eig[-1]
                factor = vec[:, positive] * np.sqrt(eig[positive])
                # The standardized timing fit explores up to five sigma in each
                # eigenmode. Require those perturbations to preserve cycle counts
                # and a positive orbital period.
                if 5 * np.sum(np.abs(factor[0])) >= anchor.period_days:
                    raise ValueError("period uncertainty is too broad for a single timed ephemeris")
                if factor.shape[1]:
                    self.timing_factors[i] = factor

    def _projection(self, slots, free_indices):
        if self.options.backend == "python" or self.data.native_rows is None:
            return None
        held = tuple(i for i, orbit in enumerate(slots) if orbit is not None and i not in free_indices)
        al = tuple(j for j, i in enumerate(held) if i in self.al_indices)
        rv = tuple(j for j, i in enumerate(held) if i in self.rv_indices)
        fixed_al, fixed_rv, _, _, _ = self.data.design(
            tuple(slots[i] for i in held), [self.geometry[i] for i in held], al, rv, relaxed_rv=True)
        mode = tuple((i in self.al_indices) + 2 * (i in self.rv_indices) for i in free_indices)
        return self.data.native_rows.project(np.vstack((fixed_al, fixed_rv)), mode)

    @cached_property
    def _free_projection(self):
        indices = tuple(range(len(self.anchors), self.size))
        if not indices:
            return None
        return self._projection(self.native_anchors, indices)

    @cached_property
    def _all_projection(self):
        return self._projection((), tuple(range(self.size))) if self.size else None

    def _refine_native_al(self, seed, fixed_periods, budget):
        if self.rv_indices or self.timing_factors or self._free_projection is None:
            return None
        n_anchor = len(self.anchors)
        periods = [((fixed_periods[i],) * 2 if i in fixed_periods else bound)
                   for i, bound in enumerate(self.bounds, start=n_anchor)]
        elements, score, evaluations, success = self._free_projection.refine(
            orbital_coordinates(seed[n_anchor:]), periods, self.options.eccentricity_max, budget)
        if not success:
            return None
        orbits, boundary = list(self.native_anchors), []
        for index, (log_p, h, k) in enumerate(elements, start=n_anchor):
            period = fixed_periods[index] if index in fixed_periods else np.exp(log_p)
            eccentricity = np.hypot(h, k)
            epoch = period * np.arctan2(k, h) / TAU
            orbits.append(Orbit(period, eccentricity, epoch))
            lo, hi = np.log(periods[index - n_anchor])
            if index not in fixed_periods:
                if log_p - lo < .002:
                    boundary.append(f"orbit{index}:log_period:lower")
                if hi - log_p < .002:
                    boundary.append(f"orbit{index}:log_period:upper")
            if eccentricity >= .999 * self.options.eccentricity_max:
                boundary.append(f"orbit{index}:eccentricity:upper")
        fit = _finalize(self.data, tuple(orbits), self.geometry, self.al_indices, self.rv_indices,
                        3 * len(elements) - len(fixed_periods), True, boundary,
                        n_evaluations=evaluations)
        if fit.valid and abs(fit.chi2 - score) <= 1e-8 * max(1., score):
            self.data.n_native_refinements += 1
            return fit
        return None

    def refine(self, seed, *, fixed_periods=None, seed_geometry=None, max_nfev=None):
        fixed_periods = {} if fixed_periods is None else fixed_periods
        if self.options.backend == "native":
            native = self._refine_native_al(
                seed, fixed_periods, self.options.max_nfev if max_nfev is None else max_nfev)
            if native is not None:
                return native
        coordinates, lower, upper, start = [], [], [], []
        periodic = set()

        def add(index, name, value, lo, hi, wraps=False):
            if wraps:
                periodic.add(len(start))
            coordinates.append((index, name))
            lower.append(lo)
            upper.append(hi)
            start.append(np.clip(value, lo, hi))

        for i, orbit in enumerate(seed):
            if i >= len(self.anchors):
                if i not in fixed_periods:
                    lo, hi = np.log(self.bounds[i - len(self.anchors)])
                    add(i, "log_period", np.log(orbit.period_days), lo, hi)
                add(i, "eccentricity", orbit.eccentricity, 0., self.options.eccentricity_max)
                phase = orbit.tp_days / orbit.period_days
                add(i, "periastron_phase", phase, phase - .60, phase + .60, wraps=True)
            for j in range(self.timing_factors[i].shape[1] if i in self.timing_factors else 0):
                add(i, f"timing{j}", 0., -5., 5.)
            if i in self.rv_indices:
                if i < len(self.anchors) and isinstance(self.anchors[i], EclipseEphemeris):
                    # RV phase is fixed by the same geometric conjunction as AL.
                    if i in self.al_indices and self.anchors[i].inclination_deg is None:
                        add(i, "cos_inclination", 0., -1., 1.)
                    continue
                initial = None if seed_geometry is None else seed_geometry[i]
                w = 0. if initial is None else initial.argument
                add(i, "rv_argument", w, w - np.pi, w + np.pi, wraps=True)
                if i in self.al_indices:
                    cosi = 0. if initial is None else initial.cos_inclination
                    add(i, "cos_inclination", cosi, -1., 1.)

        def unpack(x):
            by_orbit = [dict() for _ in seed]
            for (index, key), value in zip(coordinates, x):
                by_orbit[index][key] = value
            orbits, geometry = [], self.geometry.copy()
            timing = []
            for i, (initial, p) in enumerate(zip(seed, by_orbit)):
                period = fixed_periods.get(i, np.exp(p["log_period"]) if "log_period" in p else initial.period_days)
                ecc = p.get("eccentricity", initial.eccentricity)
                phase = p.get("periastron_phase")
                tp = initial.tp_days if phase is None else phase * period
                if i in self.timing_factors:
                    factor = self.timing_factors[i]
                    z = np.array([p[f"timing{j}"] for j in range(factor.shape[1])])
                    dp, dt = factor @ z
                    period = self.anchors[i].period_days + dp
                    tp = self.anchors[i].primary_epoch_days + dt - period / 4
                    timing.extend(z)
                orbits.append(Orbit(period, ecc, tp))
                if "rv_argument" in p:
                    geometry[i] = _Geometry(p.get("cos_inclination", 0.), p["rv_argument"])
                elif i in self.rv_indices and geometry[i] is None:
                    geometry[i] = _Geometry(p.get("cos_inclination", 0.), 0.)
            return tuple(orbits), geometry, np.asarray(timing)

        n_call = 0
        fast = self.options.backend == "native"
        coupled = self._all_projection if fast and self.rv_indices and not self.timing_factors else None

        def projection_geometry(orbits, geometry):
            params = []
            for orbit, g in zip(orbits, geometry):
                phase = TAU * np.remainder(orbit.tp_days / orbit.period_days, 1.)
                params.append((np.nan, 0., phase) if g is None else (g.cos_inclination, g.argument, phase))
            return params

        def residual(x):
            nonlocal n_call
            n_call += 1
            orbits, geometry, timing = unpack(x)
            if coupled is not None:
                _, native, _ = coupled.profile(orbital_coordinates(orbits),
                                              geometry=projection_geometry(orbits, geometry),
                                              residual=True)
                if native is not None:
                    return native
            al, rv, _, _, _ = self.data.design(orbits, geometry, self.al_indices, self.rv_indices)
            _, r, _, _ = self.data.fit_linear(al, rv)
            return np.r_[r, timing] if timing.size else r

        previous = None
        cached = None

        def analytic(x):
            nonlocal previous, cached, n_call
            if previous is not None and np.array_equal(previous, x):
                return cached
            n_call += 1
            orbits, geometry, _ = unpack(x)
            n_anchor = len(self.anchors)
            if coupled is None:
                _, resid, jac = self._free_projection.profile(
                    orbital_coordinates(orbits[n_anchor:]), jacobian=True)
            else:
                _, resid, jac = coupled.profile(orbital_coordinates(orbits), jacobian=True,
                                               geometry=projection_geometry(orbits, geometry))
            if jac is None or not np.isfinite(jac).all():
                raise FloatingPointError("ill-conditioned native orbital derivative")
            if coupled is not None:
                indices = ("log_period", "eccentricity", "periastron_phase",
                           "cos_inclination", "rv_argument")
                jac = jac.reshape(-1, len(indices), len(resid))
                columns = [jac[index, indices.index(name)] * (TAU if name == "periastron_phase" else 1.)
                           for index, name in coordinates]
                previous, cached = np.copy(x), (resid, np.column_stack(columns))
                return cached
            jac = jac.reshape(-1, 3, len(resid))
            columns = []
            for index, name in coordinates:
                d_log_p, d_h, d_k = jac[index - n_anchor]
                orbit = orbits[index]
                angle = TAU*np.remainder(orbit.tp_days/orbit.period_days, 1.)
                if name == "log_period":
                    columns.append(d_log_p)
                elif name == "eccentricity":
                    columns.append(np.cos(angle)*d_h + np.sin(angle)*d_k)
                else:
                    columns.append(TAU*orbit.eccentricity*(-np.sin(angle)*d_h + np.cos(angle)*d_k))
            previous, cached = np.copy(x), (resid, np.column_stack(columns))
            return cached

        result_x = start
        success = True
        boundary = []
        n_rows = len(self.data.observed)
        if start and n_rows > len(start):
            controls = dict(bounds=(lower, upper), x_scale="jac", ftol=2e-7, xtol=2e-8, gtol=1e-7,
                            max_nfev=self.options.max_nfev if max_nfev is None else max_nfev)
            result = None
            if coupled is not None or (fast and not self.rv_indices and not self.timing_factors
                                       and self._free_projection is not None):
                try:
                    result = least_squares(lambda x: analytic(x)[0], start,
                                           jac=lambda x: analytic(x)[1], **controls)
                    self.data.n_native_refinements += int(result.success)
                except FloatingPointError:
                    pass
            if result is None:
                result = least_squares(residual, start, **controls)
            result_x = result.x
            success = bool(result.success)
            for j, (index, name) in enumerate(coordinates):
                if j in periodic:
                    continue
                lo, hi = lower[j], upper[j]
                x = result_x[j]
                proximity = .002 if name == "log_period" else .001 * (hi - lo)
                if hi - x < proximity:
                    boundary.append(f"orbit{index}:{name}:upper")
                if x - lo < proximity and name != "eccentricity":
                    boundary.append(f"orbit{index}:{name}:lower")
        elif start:
            success = False
        orbits, geometry, timing = unpack(result_x)
        return _finalize(self.data, orbits, geometry, self.al_indices, self.rv_indices, len(start),
                         success, boundary, timing @ timing, n_call)

    def coarse(self, orbits):
        if self.options.backend == "native" and len(orbits) == self.size and self._all_projection is not None:
            value, _, _ = self._all_projection.profile(orbital_coordinates(orbits))
            if np.isfinite(value):
                return value
        al, rv, _, _, _ = self.data.design(orbits, self.geometry, self.al_indices, self.rv_indices,
                                           relaxed_rv=True)
        _, residual, rank, _ = self.data.fit_linear(al, rv)
        if rank < al.shape[1] or residual.size <= al.shape[1]:
            return np.inf
        return float(residual @ residual)

    def initial_geometry(self, seed):
        if not self.rv_indices:
            return [None] * self.size
        al, rv, _, al_slices, rv_slices = self.data.design(
            seed, self.geometry, self.al_indices, self.rv_indices, relaxed_rv=True)
        coeff, _, _, _ = self.data.fit_linear(al, rv)
        geometry = [None] * self.size
        for i in self.rv_indices:
            w = float(np.arctan2(*coeff[rv_slices[i]][::-1]))
            cosi = 0.
            if i in al_slices and self.geometry[i] is None:
                a, b, f, g = coeff[al_slices[i]]
                if np.any([a, b, f, g]):
                    inclination = _photocenter_summary(coeff[al_slices[i]], None)["inclination_deg"]
                    cosi = np.clip(np.cos(np.radians(inclination)), -.96, .96)
            geometry[i] = _Geometry(cosi, w)
        return geometry


def _allocate_indices(data, n_orbits, al_orbit_indices, rv):
    if data.data is None and al_orbit_indices:
        raise ValueError("AL orbit indices require AL data")
    al = _indices(al_orbit_indices, n_orbits, "al_orbit_indices") if data.data is not None else ()
    velocities = _indices(rv.get("orbit_indices"), n_orbits, "RV orbit_indices") if rv is not None else ()
    if set(al + velocities) != set(range(n_orbits)):
        raise ValueError("every orbit needs an AL or RV measurement")
    return al, velocities


def _default_eclipse_mask(data, orbits, mask):
    if mask is not None or data is None:
        return mask
    masks = [eclipse_mask(data, orbit) for orbit in orbits if isinstance(orbit, EclipseEphemeris)]
    return np.logical_and.reduce(masks) if masks else None


def fit_fixed(data, orbits=(), *, motion_order=1, mask=None, c_funcs=None, rv=None,
              al_orbit_indices=None, time_reference=None, scan_harmonics=(), rv_trend_order=0):
    """Fit zero to two supplied orbits and the shared astrometric baseline.

    Fixed Orbit specifies period, periastron epoch and eccentricity. A timed
    EclipseEphemeris adds its measured covariance to the objective and fits
    allowed adjustments. The default mask excludes the eclipses and their
    timing margins. RVs fit one declared component's total velocity
    with one offset per instrument and a signed amplitude for each associated
    orbit. Signed amplitudes preserve the unresolved node and photocenter
    sign. For eclipsing stars, select clean out-of-eclipse RVs upstream.
    AL errors are independent. RV errors may include shared_error_kms.
    Optional odd scan harmonics add linear AL nuisance terms. Optional
    rv_trend_order (1 to 4) adds common Taylor terms d^n v/dt^n (km/s/yr^n).
    """
    orbits = tuple(orbits)
    if len(orbits) > 2:
        raise ValueError("at most two orbits can be fitted")
    mask = _default_eclipse_mask(data, orbits, mask)
    prepared = _FitData(data, rv, mask, motion_order, time_reference, c_funcs,
                        scan_harmonics=scan_harmonics, rv_trend_order=rv_trend_order)
    al, velocities = _allocate_indices(prepared, len(orbits), al_orbit_indices, rv)
    problem = _Problem(prepared, orbits, (), al, velocities, SearchOptions())
    seed = problem.native_anchors
    return problem.refine(seed, seed_geometry=problem.initial_geometry(seed))


def _delta_bic(baseline, fit):
    if baseline.valid and baseline.optimizer_success and fit.valid and fit.optimizer_success:
        return float(baseline.bic - fit.bic)
    return np.nan


def residual_quality(chi2, observations, parameters):
    """Screen gross mismatch using the supplied diagonal error model."""
    dof = int(observations) - int(parameters)
    probability = float(chi2_distribution.sf(chi2, dof)) if dof > 0 else None
    return dict(chi2=float(chi2), nominal_degrees_of_freedom=dof,
                gaussian_tail_probability=probability,
                excess_residuals=bool(probability is not None and probability < 1e-4))


def with_al_jitter(data, jitter_mas):
    """Return AL data whose errors include a per-transit jitter added in quadrature."""
    jitter = float(jitter_mas)
    if not np.isfinite(jitter) or jitter < 0:
        raise ValueError("AL jitter must be finite and nonnegative")
    return replace(data, ast_err=np.hypot(data.ast_err, jitter)) if jitter else data


def estimate_al_jitter(data, fit):
    """Per-transit AL jitter (mas) that brings the AL chi-square to its degrees of freedom.

    Uses the fit's retained AL residuals. The AL degrees of freedom are the
    retained transits minus the parameters that are not RV-only terms.
    Returns 0 when the fit already has chi-square at or below that value.
    """
    keep = fit.mask
    residual = (data.ast_obs - fit.predicted_al_mas)[keep]
    sigma = data.ast_err[keep]
    rv_only = sum(1 for name in fit.covariance_names
                  if name.startswith(("gamma:", "rv_trend", "rv_curvature", "rv_jerk", "rv_snap", "rv_scan"))
                  or name.endswith("K_signed_kms"))
    dof = residual.size - (fit.n_parameters - rv_only)
    if dof <= 0:
        raise ValueError("too few AL transits to estimate a jitter")

    def excess(jitter):
        return np.sum(residual**2 / (sigma**2 + jitter**2)) - dof

    if excess(0.) <= 0:
        return 0.
    upper = max(np.sqrt(np.mean(residual**2)), np.max(sigma))
    while excess(upper) > 0:
        upper *= 2
    lower = 0.
    for _ in range(80):
        middle = (lower + upper) / 2
        lower, upper = (middle, upper) if excess(middle) > 0 else (lower, middle)
    return (lower + upper) / 2


def _fit_quality(fit):
    return residual_quality(fit.chi2, np.count_nonzero(fit.mask) + len(fit.predicted_rv_kms),
                            fit.n_parameters)


def fit_known_eclipse(data, ephemeris, *, exposure_days=0., timing_sigma=3., motion_order=1, c_funcs=None):
    """Compare identically masked baseline, free geometry and timed circular geometry."""
    mask = eclipse_mask(data, ephemeris, exposure_days=exposure_days, timing_sigma=timing_sigma)
    baseline = fit_fixed(data, motion_order=motion_order, mask=mask, c_funcs=c_funcs)
    free_geometry = fit_fixed(data, (replace(ephemeris, inclination_deg=None),),
                              motion_order=motion_order, mask=mask, c_funcs=c_funcs)
    if ephemeris.inclination_deg is None:
        eclipse_geometry = None
        preferred = free_geometry
    else:
        eclipse_geometry = fit_fixed(data, (ephemeris,), motion_order=motion_order, mask=mask, c_funcs=c_funcs)
        preferred = eclipse_geometry
    evidence = _delta_bic(baseline, preferred)
    quality = _fit_quality(preferred)
    geometry_delta = None
    if eclipse_geometry is not None and eclipse_geometry.valid and free_geometry.valid:
        geometry_delta = max(0., eclipse_geometry.objective - free_geometry.objective)
    status = "numerical_failure"
    if preferred.valid and preferred.optimizer_success and baseline.valid:
        status = "photocenter_candidate" if evidence >= 6. else "photocenter_undetected"
        if geometry_delta is not None and geometry_delta >= 9.:
            status = "geometry_tension"
        if quality["excess_residuals"]:
            status = "fit_requires_review"
    # This diagnostic projects the fitted angular shape against the baseline.
    # It measures how much of the proposed orbit survives that projection.
    component = preferred.orbit_al_mas[0][mask]
    design, _ = _baseline(data, motion_order)
    _, perpendicular, rank, _ = _linear_fit(design[mask], component, data.ast_err[mask])
    retained = np.linalg.norm(component / data.ast_err[mask])
    if retained > 0 and rank == design.shape[1]:
        retained = float(np.linalg.norm(perpendicular) / retained)
    else:
        retained = np.nan
    return dict(mask=mask, baseline=baseline, free_geometry=free_geometry, residual_quality=quality,
                eclipse_geometry=eclipse_geometry, preferred=preferred, delta_bic=evidence,
                status=status, detection_rule="exploratory delta BIC >= 6",
                geometry_delta_objective=geometry_delta,
                signal_fraction_after_baseline=retained)


def _period_ranges(period_bounds, n_free):
    if not n_free and (period_bounds is None or np.size(period_bounds) == 0):
        return ()
    bounds = np.asarray(period_bounds, float)
    if bounds.shape == (2,):
        bounds = np.broadcast_to(bounds, (n_free, 2))
    if (bounds.shape != (n_free, 2) or not np.all(np.isfinite(bounds))
            or np.any(bounds[:, 0] <= 0) or np.any(bounds[:, 1] <= bounds[:, 0])):
        raise ValueError("give one positive increasing [minimum, maximum] range per free period")
    return tuple(tuple(row) for row in bounds)


def _period_grid(bounds, span, options):
    lo, hi = bounds
    f_lo, f_hi = 1 / hi, 1 / lo
    requested = max(12, int(np.ceil((f_hi - f_lo) * span * options.grid_oversampling)) + 1)
    n = min(requested, options.max_grid_size)
    log_count = min(40, max(12, n // 8))
    grid = np.unique(np.r_[1 / np.linspace(f_hi, f_lo, n), np.geomspace(lo, hi, log_count)])
    return np.clip(grid, lo, hi), (f_hi - f_lo) * span / (n - 1)


def _frequency_distance(period_left, period_right, span):
    return abs(1 / period_left - 1 / period_right) * span


def _grid_starts(problem, slots, index, grid):
    native = problem._projection(slots, (index,))
    scores = np.full(len(grid), np.nan) if native is None else native.grid(grid)
    # Re-evaluate suspect rank or conditioning with the reference SVD.
    fallback = np.flatnonzero(~np.isfinite(scores))
    problem.data.n_native_grid_evaluations += len(grid) - len(fallback)
    for j in fallback:
        slots[index] = Orbit(grid[j])
        orbits = tuple(orbit for orbit in slots if orbit is not None)
        scores[j] = problem.coarse(orbits)
    minima = np.flatnonzero(
        np.isfinite(scores) & (scores <= np.r_[np.inf, scores[:-1]])
        & (scores <= np.r_[scores[1:], np.inf])
    )
    order = minima[np.argsort(scores[minima])]
    chosen = []
    for j in order:
        period = grid[j]
        if all(_frequency_distance(period, old, problem.data.span) > .50 for old in chosen):
            chosen.append(period)
        if len(chosen) >= problem.options.n_period_starts:
            break
    return chosen, scores


def _noncircular_seeds(problem, seed, index, max_seeds):
    period = seed[index].period_days
    starts = [(problem.coarse(seed), seed)]
    for e, phase in product((.3, .62), (0., .25, .50, .75)):
        if e >= problem.options.eccentricity_max:
            continue
        updated = list(seed)
        updated[index] = Orbit(period, e, phase * period)
        starts.append((problem.coarse(tuple(updated)), tuple(updated)))
    return sorted(starts, key=lambda x: x[0])[:max_seeds]


def _upstream_proposal(problem):
    """Use v2 as an extra start for the original five-column AL model."""
    data = problem.data
    if (problem.options.backend != "native" or problem.anchors or problem.size != 1
            or problem.options.eccentricity_max > .99
            or data.n_rv or data.n_al <= 12 or len(data.al_names) != 5
            or data.native_rows is None or not hasattr(data.c_funcs, "run_astfit_periodogram_multistart_v2")):
        return None
    lo, hi = problem.bounds[0]
    key = (data.mask.tobytes(), lo, hi, problem.options.eccentricity_max)
    if key in data.upstream_proposals:
        return data.upstream_proposals[key]
    p, phi, e = gm.fit_orbital_solution_nonlinear(
        *(col[data.mask] for col in (data.data.t_ast_yr, data.data.psi, data.data.plx_factor,
                                     data.data.ast_obs, data.data.ast_err)),
        data.c_funcs, L=np.array([lo, 0., 0.]), U=np.array([hi, TAU, problem.options.eccentricity_max]),
        optimizer="periodogram_multistart_v2",
    )
    proposal = None
    if np.isfinite([p, phi, e]).all() and lo <= p <= hi and 0 <= e <= problem.options.eccentricity_max:
        proposal = Orbit(p, e, phi * p / TAU)
    data.upstream_proposals[key] = proposal
    return proposal


def _retry_poor_fit(problem, initial, trials, refined):
    """Try more eccentric phases around the measured period basin."""
    free_indices = range(len(problem.anchors), problem.size)
    # Keep the trial budget small. Rank the phase choices at the fitted
    # periods using the actual AL/RV measurements, then refit jointly.
    proposals = {}
    for i in free_indices:
        for score, seed in _noncircular_seeds(problem, initial.orbits, i, max_seeds=5):
            if seed != initial.orbits and np.isfinite(score):
                proposals[seed] = score
    order = tuple(free_indices)
    for seed in sorted(proposals, key=proposals.get)[:8]:
        try:
            fit = problem.refine(seed, seed_geometry=problem.initial_geometry(seed))
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            record = _trial(None, seed, order, str(error))
        else:
            record = _trial(fit, seed, order)
            if fit.valid and fit.optimizer_success:
                refined.append(fit)
        trials.append(dict(record, stage="retry_after_excess_residuals"))


def _make_seeds(problem, grids):
    n_anchor = len(problem.anchors)
    free_indices = tuple(range(n_anchor, problem.size))
    profiles = []
    seed_trials = []
    candidates = []
    single_fits = {}
    if len(free_indices) == 1:
        i = free_indices[0]
        slots = list(problem.native_anchors) + [None]
        periods, scores = _grid_starts(problem, slots, i, grids[0])
        profiles.append(dict(orbit_index=i, conditioning=(), periods_days=grids[0], score=scores))
        for period in periods:
            seed = (*problem.native_anchors, Orbit(period))
            for score, adjusted in _noncircular_seeds(problem, seed, i, max_seeds=2):
                candidates.append((score, adjusted, (i,)))
        upstream = _upstream_proposal(problem)
        if upstream is not None:
            seed = (upstream,)
            candidates.append((problem.coarse(seed), seed, (i,)))
        return candidates, profiles, seed_trials, single_fits

    # Search on each period range alone. Keep alternate first periods because
    # the strongest one-orbit solution can be an alias of the other signal.
    orders = (free_indices, free_indices[::-1])
    previous_first_pass = {}
    previous_conditional = {}
    for first, second in orders:
        al = (0,) if first in problem.al_indices else ()
        rv = (0,) if first in problem.rv_indices else ()
        native = problem.options.backend != "python" and problem.data.native_rows is not None
        cache_key = (problem.bounds[first], al, rv) if native else (first,)
        if cache_key not in previous_first_pass:
            single_problem = _Problem(problem.data, (), (problem.bounds[first],), al, rv, problem.options)
            periods, scores = _grid_starts(single_problem, [None], 0, grids[first])
            single_seeds = [_noncircular_seeds(single_problem, (Orbit(p),), 0, max_seeds=1)[0][1]
                            for p in periods]
            upstream = _upstream_proposal(single_problem)
            if upstream is not None and all(_frequency_distance(
                    upstream.period_days, p, problem.data.span) > .50 for p in periods):
                single_seeds.append((upstream,))
            first_starts, first_fits, first_trials = [], [], []
            for seed in single_seeds:
                try:
                    fit = single_problem.refine(seed, seed_geometry=single_problem.initial_geometry(seed))
                except (np.linalg.LinAlgError, FloatingPointError) as error:
                    first_trials.append(_trial(None, seed, (), str(error)))
                    first_starts.append(seed[0])
                else:
                    first_trials.append(_trial(fit, seed, ()))
                    first_fits.append(fit)
                    first_starts.append(fit.orbits[0] if fit.valid else seed[0])
            previous_first_pass[cache_key] = scores, first_starts, first_fits, first_trials
        scores, first_starts, single_fits[first], reports = previous_first_pass[cache_key]
        seed_trials.extend(dict(report, search_order=(first,)) for report in reports)
        profiles.append(dict(orbit_index=first, conditioning=(), periods_days=grids[first], score=scores))
        for first_orbit in first_starts:
            slots = [None, None]
            slots[first] = first_orbit
            second_mask = (second in problem.al_indices, second in problem.rv_indices)
            condition = (cache_key, problem.bounds[second], second_mask, first_orbit)
            if native and condition in previous_conditional:
                second_periods, scores = previous_conditional[condition]
            else:
                second_periods, scores = _grid_starts(problem, slots, second, grids[second])
                if native:
                    previous_conditional[condition] = second_periods, scores
            profiles.append(dict(orbit_index=second, conditioning=((first, first_orbit.period_days),),
                                 periods_days=grids[second], score=scores))
            for second_period in second_periods[:3]:
                slots[second] = Orbit(second_period)
                for score, seed in _noncircular_seeds(problem, tuple(slots), second, max_seeds=1):
                    candidates.append((score, seed, (first, second)))

    candidates.sort(key=lambda x: x[0])
    picked = []
    for order in orders:
        for candidate in candidates:
            if candidate[2] == order:
                picked.append(candidate)
                break
    if problem.options.max_pair_starts < 2:
        return candidates[:1], profiles, seed_trials, single_fits
    for candidate in candidates:
        if len(picked) >= problem.options.max_pair_starts:
            break
        if candidate not in picked:
            picked.append(candidate)
    return picked, profiles, seed_trials, single_fits


def _motion_pair_seeds(problem, grid, first_orbits):
    """Project out a proposed first orbit to search for a second signal."""
    candidates = []
    profiles = []
    anchors = []
    lo, hi = problem.bounds[0]
    for first in first_orbits:
        if (not lo <= first.period_days <= hi or first.eccentricity >= problem.options.eccentricity_max
                or any(_frequency_distance(first.period_days, p, problem.data.span) <= .5 for p in anchors)):
            continue
        anchors.append(first.period_days)
        periods, scores = _grid_starts(problem, [first, None], 1, grid)
        profiles.append(dict(orbit_index=1, conditioning=((0, first.period_days),),
                             periods_days=grid, score=scores, origin="one_orbit_with_motion"))
        for period in periods[:3]:
            if _frequency_distance(first.period_days, period, problem.data.span) <= .5:
                continue
            score, seed = _noncircular_seeds(problem, (first, Orbit(period)), 1, max_seeds=1)[0]
            candidates.append((score, seed, (0, 1)))
    candidates.sort(key=lambda candidate: candidate[0])
    return candidates[:problem.options.motion_pair_starts], profiles


def _distinct(first, second, span, interchangeable=False):
    left = [x.period_days for x in first.orbits]
    right = [x.period_days for x in second.orbits]
    max_distance = max((_frequency_distance(i, j, span) for i, j in zip(left, right)), default=0.)
    if interchangeable:
        reversed_distance = max(_frequency_distance(i, j, span) for i, j in zip(left, right[::-1]))
        max_distance = min(max_distance, reversed_distance)
    return max_distance > .50


def _trial(fit, seed, order, exception=None):
    result = dict(seed_periods_days=tuple(orbit.period_days for orbit in seed), search_order=order)
    if fit is None:
        result.update(status="numerical_failure", error=exception, n_evaluations=0)
    else:
        status = "fit"
        if not fit.valid:
            status = "rank_or_sample_failure"
        elif not fit.optimizer_success:
            status = "optimizer_failure"
        result.update(status=status, periods_days=tuple(o.period_days for o in fit.orbits),
                      objective=fit.objective, bic=fit.bic, chi2_al=fit.chi2_al, chi2_rv=fit.chi2_rv,
                      boundary_parameters=fit.boundary_parameters, n_evaluations=fit.n_evaluations)
    return result


def _without_orbit(problem, best, index, single_fits):
    kept = [i for i in range(problem.size) if i != index]
    n_anchor = len(problem.anchors)
    anchors = tuple(problem.anchors[i] for i in kept if i < n_anchor)
    bounds = tuple(problem.bounds[i - n_anchor] for i in kept if i >= n_anchor)
    al = tuple(j for j, i in enumerate(kept) if i in problem.al_indices)
    rv = tuple(j for j, i in enumerate(kept) if i in problem.rv_indices)
    reduced = _Problem(problem.data, anchors, bounds, al, rv, problem.options)
    seed = tuple(best.orbits[i] for i in kept)
    warm = reduced.refine(seed, seed_geometry=reduced.initial_geometry(seed))
    trials = [_trial(warm, seed, "retain_fitted_orbit")]
    if warm.valid and warm.optimizer_success:
        # This is the component-removal check conditioned on the surviving
        # orbit. A separately searched single-orbit mode may replace it with
        # the period that this check just removed.
        return warm, trials
    comparisons = [warm]
    if kept and kept[0] in single_fits:
        # The first pass of the blind search has already independently fit
        # the same data with only this orbit and its own observable assignment.
        comparisons.extend(single_fits[kept[0]])
        trials.extend(_trial(fit, fit.orbits, "earlier_independent_single_orbit")
                      for fit in single_fits[kept[0]])
    converged = [fit for fit in comparisons if fit.valid and fit.optimizer_success]
    if not converged and bounds:
        grid, _ = _period_grid(bounds[0], reduced.data.span, reduced.options)
        seeds, _, _, _ = _make_seeds(reduced, (grid,))
        for score, start, _ in sorted(seeds, key=lambda trial: trial[0])[:4]:
            if not np.isfinite(score):
                continue
            try:
                fit = reduced.refine(start, seed_geometry=reduced.initial_geometry(start))
            except (np.linalg.LinAlgError, FloatingPointError) as error:
                trials.append(_trial(None, start, "reduced_period_search", str(error)))
                continue
            trials.append(_trial(fit, start, "reduced_period_search"))
            if fit.valid and fit.optimizer_success:
                converged.append(fit)
    if not converged:
        # Preserve the warm attempt in the return type, but prevent downstream
        # comparisons from reading its objective as a fitted BIC.
        return replace(warm, valid=False), trials
    return min(converged, key=lambda fit: fit.objective), trials


def _phase_coverage(data, orbit, uses_al, uses_rv):
    coverage = {}
    arrays = []
    if uses_al:
        arrays.append(("al", data.t_al[data.mask]))
    if uses_rv:
        arrays.append(("rv", data.t_rv))
    for label, t in arrays:
        coverage[label] = _phase_sampling(t, orbit)
    return coverage


def _phase_sampling(t_days, orbit):
    phases = np.sort(np.remainder((t_days - orbit.tp_days) / orbit.period_days, 1.))
    return dict(cycles=float(np.ptp(t_days) / orbit.period_days),
                max_phase_gap=float(np.max(np.diff(np.r_[phases, phases[0] + 1]))))


def _phase_is_sampled(coverage):
    return coverage["cycles"] >= 1.15 and coverage["max_phase_gap"] <= .55


def _fit_geometry(fit):
    return [_Geometry(orbit["projection_cos_inclination"], orbit["projection_argument_radians"])
            if "projection_argument_radians" in orbit else None for orbit in fit.orbit_parameters]


def _component_assessments(problem, fit):
    """Drop one linear AL or RV amplitude at the fitted nonlinear elements."""
    geometry = _fit_geometry(fit)
    data = problem.data
    al, rv, _, al_slices, rv_slices = data.design(fit.orbits, geometry, problem.al_indices,
                                                   problem.rv_indices)
    assessments = [dict() for _ in fit.orbits]
    for label, design, slices, rows, full_chi2 in (
        ("al", al, al_slices, slice(0, data.n_al), fit.chi2_al),
        ("rv", rv, rv_slices, slice(data.n_al, None), fit.chi2_rv),
    ):
        y = data.observed[rows]
        sigma = data.sigma[rows]
        for i, report in enumerate(assessments):
            term = slices.get(i)
            report[f"{label}_support"] = "omitted"
            report[f"{label}_delta_chi2_conditional"] = None
            if term is None:
                continue
            keep = np.any(design != 0, axis=0)
            keep[term] = False
            reduced = design[:, keep]
            if label == "rv":
                reduced = data.rv_likelihood_design(reduced)
            _, residuals, rank, covariance = _linear_fit(reduced, y, sigma, covariance=True)
            if label == "al":
                j = fit.covariance_names.index("parallax_mas")
                reduced_j = int(keep[:j].sum())
                variance = fit.covariance[j, j]
                ratio = covariance[reduced_j, reduced_j] / variance if variance > 0 else np.nan
                report["al_parallax_overlap_conditional"] = float(np.sqrt(np.clip(1. - ratio, 0., 1.)))
            delta = float(residuals @ residuals - full_chi2)
            score = delta - (term.stop - term.start) * np.log(len(y))
            report[f"{label}_delta_chi2_conditional"] = delta
            if rank < np.sum(keep):
                report[f"{label}_support"] = "rank_failure"
            else:
                threshold = problem.options.detection_delta_bic
                report[f"{label}_support"] = "candidate" if score >= threshold else "weak_signal"
    return assessments


def _tail_point(problem, best, modes, index, fixed, previous, interchangeable):
    """Try fixed-period competitors and retain feasible unconverged trials."""
    attempts = []

    def attempt(seed, label, geometry=None, max_nfev=None):
        try:
            if geometry is None:
                geometry = problem.initial_geometry(seed)
            fit = problem.refine(seed, fixed_periods={index: fixed}, seed_geometry=geometry,
                                 max_nfev=max_nfev)
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            attempts.append((_trial(None, seed, label, str(error)), None, False))
            return
        exchanged = (interchangeable and not _distinct(best, fit, problem.data.span, True)
                     and _distinct(best, fit, problem.data.span))
        attempts.append((_trial(fit, seed, label), fit, exchanged))

    def fixed_seed(fit):
        orbits = list(fit.orbits)
        phase = np.remainder(orbits[index].tp_days / orbits[index].period_days, 1.)
        orbits[index] = Orbit(fixed, orbits[index].eccentricity, phase * fixed)
        return tuple(orbits)

    def nonexchanged_fits():
        return [fit for _, fit, exchanged in attempts if fit is not None and fit.valid and not exchanged]

    seed = fixed_seed(best)
    attempt(seed, "refit_at_fixed_period")
    if not any(fit.optimizer_success for fit in nonexchanged_fits()):
        if previous is not None:
            attempt(fixed_seed(previous), "continue_from_neighboring_period")
        for mode in modes[1:3]:
            attempt(fixed_seed(mode), "alternate_orbit_mode")
        circular = list(seed)
        circular[index] = Orbit(fixed)
        for score, start in _noncircular_seeds(problem, tuple(circular), index, max_seeds=3):
            if np.isfinite(score) and start != seed:
                attempt(start, "different_eccentricity_or_phase")
        trials = nonexchanged_fits()
        if trials and not any(fit.optimizer_success for fit in trials):
            lowest = min(trials, key=lambda fit: fit.objective)
            attempt(lowest.orbits, "continue_lowest_feasible_trial", _fit_geometry(lowest),
                    max_nfev=2 * problem.options.max_nfev)
    evaluated = nonexchanged_fits()
    converged = [fit for fit in evaluated if fit.optimizer_success]
    solution = min(converged, key=lambda fit: fit.objective, default=None)
    upper_bound = min((fit.objective - best.objective for fit in evaluated), default=None)
    point = dict(period_days=float(fixed), valid=solution is not None,
                 objective=None if solution is None else solution.objective,
                 delta_objective=None if solution is None else solution.objective - best.objective,
                 evaluated_delta_upper_bound=upper_bound,
                 exchanged_orbits=bool(attempts and all(exchanged for _, _, exchanged in attempts)),
                 boundary_parameters=() if solution is None else solution.boundary_parameters,
                 trials=[dict(report, exchanged_orbits=exchanged) for report, _, exchanged in attempts])
    return point, solution


def _period_assessment(problem, best, modes, grid_steps, interchangeable, single_fits, quality):
    assessment = []
    components = _component_assessments(problem, best)
    for i, orbit in enumerate(best.orbits):
        options = problem.options
        period = orbit.period_days
        removed, reduced_trials = _without_orbit(problem, best, i, single_fits)
        coverage = _phase_coverage(
            problem.data, orbit, i in problem.al_indices, i in problem.rv_indices)
        cycles = max(x["cycles"] for x in coverage.values())
        max_gap = min(x["max_phase_gap"] for x in coverage.values())
        # Phase coverage must come from an observable that supports this orbit.
        sampled = any(_phase_is_sampled(sampling) and components[i][f"{name}_support"] == "candidate"
                      for name, sampling in coverage.items())
        evidence = _delta_bic(removed, best)
        evaluated_evidence = min((entry["bic"] - best.bic for entry in reduced_trials
                                  if entry["status"] in ("fit", "optimizer_failure")
                                  and np.isfinite(entry["bic"])), default=None)
        reasons = []
        alternatives = []
        tail = []
        anchor = i < len(problem.anchors)
        free_index = i - len(problem.anchors)
        if not removed.valid or not removed.optimizer_success:
            reasons.append("reduced_fit_failed")
        # A feasible reduced fit with a sufficiently low BIC already weakens
        # the extra orbit, even if the reduced fit has not converged.
        if evaluated_evidence is not None and evaluated_evidence < options.detection_delta_bic:
            reasons.append("weak_signal")
        if anchor:
            status = "externally_anchored" if not reasons else "anchored_weak_signal"
        else:
            for mode in modes[1:]:
                if mode.objective - best.objective > options.alias_delta_chi2:
                    continue
                alternative = mode.orbits[i].period_days
                if interchangeable and _frequency_distance(period, alternative, problem.data.span) > .50:
                    alternative = min((o.period_days for o in mode.orbits),
                                      key=lambda p: abs(np.log(p / period)))
                if _frequency_distance(period, alternative, problem.data.span) > .50:
                    alternatives.append(alternative)
            if alternatives:
                reasons.append("competing_period")
            if any(_frequency_distance(period, other.period_days, problem.data.span) < .50
                   for j, other in enumerate(best.orbits) if j != i):
                reasons.append("near_coincident_periods")
            overlap = components[i].get("al_parallax_overlap_conditional", 0.)
            if overlap >= .95 and _frequency_distance(period, DAYS_PER_YEAR, problem.data.span) < 1.:
                reasons.append("annual_parallax_overlap")
            if any(b.startswith(f"orbit{i}:log_period") for b in best.boundary_parameters):
                reasons.append("period_bound")
            if any(b.startswith(f"orbit{i}:eccentricity") for b in best.boundary_parameters):
                reasons.append("eccentricity_bound")
            if not sampled:
                reasons.append("partial_phase_coverage")
            if grid_steps[free_index] > .45:
                reasons.append("coarse_frequency_grid")
            upper = problem.bounds[free_index][1]
            first_tail = max(problem.data.span, 1.5 * period)
            status_decided = (quality["excess_residuals"] or "weak_signal" in reasons
                              or "competing_period" in reasons or "near_coincident_periods" in reasons
                              or "partial_phase_coverage" in reasons)
            skip_tail = (options.backend == "native" and problem.data.native_rows is not None
                         and status_decided)
            if upper >= first_tail and not skip_tail:
                # Refit all other elements, including the other period, when
                # checking the long-period tail. The sampled nodes cannot
                # exclude other minima between them or outside the bounds.
                tail_periods = np.unique(np.geomspace(first_tail, upper, options.tail_checks))
                previous = None
                for fixed in tail_periods:
                    point, solution = _tail_point(problem, best, modes, i, fixed, previous, interchangeable)
                    tail.append(point)
                    if solution is not None:
                        previous = solution
                # A feasible small value already proves that this tail cannot
                # be ruled out, even when its optimizer has not converged.
                if any(t["evaluated_delta_upper_bound"] is not None
                       and t["evaluated_delta_upper_bound"] <= options.alias_delta_chi2 for t in tail):
                    reasons.append("long_period_tail_open")
                if any(not t["valid"] for t in tail):
                    reasons.append("tail_search_unresolved")
            if "weak_signal" in reasons:
                status = "weak_signal"
            elif "competing_period" in reasons or "near_coincident_periods" in reasons:
                status = "ambiguous_period"
            elif ("long_period_tail_open" in reasons or "partial_phase_coverage" in reasons
                  or "tail_search_unresolved" in reasons):
                status = "partial_orbit"
            else:
                status = "search_limited" if reasons else "candidate_localized"
        if quality["excess_residuals"]:
            reasons.append("excess_residuals")
            status = "fit_requires_review"
        assessment.append(dict(status=status, period_days=period, delta_bic=evidence,
                               evaluated_delta_bic_upper_bound=evaluated_evidence,
                               reported_period_days=period if status == "candidate_localized" else None,
                               alternatives_days=tuple(sorted(set(alternatives))), cycles=cycles,
                               max_phase_gap=max_gap, phase_coverage_by_observable=coverage,
                               reasons=tuple(reasons), long_period_tail=tail,
                               reduced_fit=removed, reduced_fit_trials=reduced_trials, **components[i]))
        if not anchor and upper >= first_tail and skip_tail:
            assessment[-1]["long_period_tail_status"] = "skipped_reporting_already_decided"
    return assessment


def search_orbits(data, period_bounds, *, n_orbits=1, anchors=(), mask=None, motion_order=1,
                  c_funcs=None, options=None, rv=None, al_orbit_indices=None, time_reference=None,
                  scan_harmonics=(), rv_trend_order=0, _upstream_proposals=None,
                  _motion_proposals=()):
    """Try distinct periods inferred from the input measurements.

    n_orbits is the total (one or two), including any supplied anchors. Give
    one increasing period range in days per free orbit, or share one range.
    Supply a common mask for comparisons. The default for a timed anchor
    omits eclipses with their timing margins. RV follows sample_fit's
    clean-component conventions.
    rv["orbit_indices"] and al_orbit_indices select zero-based terms in AL
    and RV. An omitted selector enables all orbits for that observable.
    For RV-only exploration use data=None and declare time_reference.

    A weighted circular search supplies starts. With two free periods the
    search fits and subtracts either slot first, then simultaneously refits
    both periods on the original epochs. Kept fit modes and failed attempts
    are available. The exploratory BIC and alias thresholds require null
    calibration, and the returned assessment does not give a confidence
    region or imply that each detected signal traces a particular star.
    """
    anchors = tuple(anchors)
    if n_orbits not in (1, 2) or len(anchors) > n_orbits:
        raise ValueError("choose one or two total orbits and no more anchors than orbits")
    mask = _default_eclipse_mask(data, anchors, mask)
    options = SearchOptions() if options is None else options
    if isinstance(options, dict):
        options = SearchOptions(**options)
    bounds = _period_ranges(period_bounds, n_orbits - len(anchors))
    prepared = _FitData(data, rv, mask, motion_order, time_reference, c_funcs,
                        scan_harmonics=scan_harmonics, rv_trend_order=rv_trend_order,
                        upstream_proposals=_upstream_proposals)
    al, velocities = _allocate_indices(prepared, n_orbits, al_orbit_indices, rv)
    problem = _Problem(prepared, anchors, bounds, al, velocities, options)
    null = _finalize(prepared, (), [], (), ())
    grids, steps = zip(*[_period_grid(r, prepared.span, options) for r in bounds]) if bounds else ((), ())
    profiles = []
    seed_trials = []
    single_fits = {}
    if not null.valid or (bounds and prepared.span <= 0):
        candidates = []
    elif bounds:
        candidates, profiles, seed_trials, single_fits = _make_seeds(problem, grids)
        if (_motion_proposals and options.motion_pair_starts and not anchors and len(bounds) == 2
                and bounds[0] == bounds[1] and al == (0, 1) and not velocities
                and motion_order == 1 and not scan_harmonics):
            extra, motion_profiles = _motion_pair_seeds(problem, grids[1], _motion_proposals)
            candidates.extend(extra)
            profiles.extend(motion_profiles)
    else:
        candidates = [(0., problem.native_anchors, ())]
    refined = []
    trials = []
    interchangeable = len(bounds) == 2 and bounds[0] == bounds[1] and len(al) != 1 and len(velocities) != 1
    unique_native = interchangeable and options.backend == "native" and prepared.native_rows is not None
    tested = set()
    for score, seed, order in candidates:
        if not np.isfinite(score):
            continue
        if unique_native:
            if seed in tested or seed[::-1] in tested:
                trials.append(dict(seed_periods_days=tuple(o.period_days for o in seed),
                                   search_order=order, status="interchangeable_seed", n_evaluations=0))
                continue
            tested.add(seed)
        try:
            fit = problem.refine(seed, seed_geometry=problem.initial_geometry(seed))
        except (np.linalg.LinAlgError, FloatingPointError) as error:
            trials.append(_trial(None, seed, order, str(error)))
            continue
        trials.append(_trial(fit, seed, order))
        if fit.valid and fit.optimizer_success:
            refined.append(fit)
    if bounds and refined:
        preferred = min(refined, key=lambda fit: fit.objective)
        if _fit_quality(preferred)["excess_residuals"]:
            _retry_poor_fit(problem, preferred, trials, refined)
    refined.sort(key=lambda fit: fit.objective)
    modes = []
    for fit in refined:
        if all(_distinct(fit, other, prepared.span, interchangeable) for other in modes):
            modes.append(fit)
    best = modes[0] if modes else None
    quality = _fit_quality(best) if best is not None else None
    assessment = (_period_assessment(problem, best, modes, steps, interchangeable, single_fits, quality)
                  if best is not None else [])
    return dict(best=best, modes=modes, trials=trials, seed_trials=seed_trials,
                period_assessment=assessment, baseline=null, residual_quality=quality,
                status="fit" if best else "numerical_failure", coarse_profiles=profiles,
                period_bounds=bounds, frequency_step_cycles=steps, mask=prepared.mask,
                n_evaluations=prepared.n_design_evaluations,
                backend=dict(requested=options.backend,
                             native_grid_evaluations=prepared.n_native_grid_evaluations,
                             native_refinements=prepared.n_native_refinements),
                score_provenance=("Supplied Gaussian error model. BIC and sampled mode checks are exploratory. "
                                  "Per-observable scores hold the fitted nonlinear elements fixed."))

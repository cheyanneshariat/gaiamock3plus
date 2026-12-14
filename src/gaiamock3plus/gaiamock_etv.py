"""Fit one outer orbit jointly to Gaia AL positions, eclipse times and RVs.

The target is an eclipsing binary that moves around a third body. The same
outer Keplerian (P, e, T_p, omega, i) moves

* the photocentre on the sky (Gaia along-scan positions, in mas),
* the inner binary along the line of sight, which delays its eclipses by the
  light-travel time (eclipse timing variations, ETVs, in seconds),
* the systemic velocity of the inner binary (RVs, km/s), if supplied.

Model (Irwin 1952; the constant e sin(omega) term is absorbed in the offset):

    O - C = dT0 + dP * cycle [+ q * cycle^2 / 2] + A_LTTE * (r/a) sin(nu + omega)

with (r/a) sin(nu + omega) = sin(omega) (cos E - e) + cos(omega) sqrt(1 - e^2) sin E
and A_LTTE = a_1 sin(i) / c, the light-travel time across the inner binary's
barycentric orbit. A positive line-of-sight coordinate is receding, so later
eclipses mean the binary is farther away. The RV of the inner barycentre is
the time derivative of the same displacement. With link_rv=True the ETV and
RV share A_LTTE:

    v = 2 pi A_LTTE c / (P sqrt(1 - e^2)) * [cos(nu + omega) + e cos(omega)].

The AL photocentre orbit uses GaiaMock's Thiele-Innes convention with the same
P, e, T_p, omega and inclination. Its size a0 (mas) is free. For a dark third
body and an unresolved inner binary whose own photocentre wobble is negligible,
a0 = parallax * a_1. The ratio a0 / (parallax * a_1) is reported as a test of
that assumption: a luminous third body makes it smaller than one.

Linear parameters (astrometric motion, a cos(node), a sin(node), ephemeris
corrections, A_LTTE, RV offsets) are solved exactly at each trial of the
nonlinear elements (variable projection). Times are days from the native Gaia
reference epoch on one barycentric scale. The caller converts eclipse times
(e.g. BJD_TDB) to that scale. A constant clock offset or rate is absorbed by
dT0 and dP. Dynamical (non-Keplerian) ETVs of compact triples, apsidal motion
and the light-travel time across the inner orbit are not modelled.

Uncertainties are local (Gaussian about the best fit, all parameters free).
They are not a posterior. Period aliases are reported as separate modes.
"""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_orbits import (DAYS_PER_YEAR, TAU, ALData, Orbit, _baseline, _check_reference,
                             _Geometry, _linear_fit, _native_basis, _photocenter_summary)

C_KM_S = 299792.458
AU_KM = 149597870.700
AU_LIGHT_SECONDS = AU_KM / C_KM_S        # 499.004784 s
SECONDS_PER_DAY = 86400.0


@dataclass(frozen=True)
class EclipseTimes:
    """Measured mid-eclipse times of the inner binary.

    t_day: times in days from the Gaia reference epoch, same scale as AL.
    cycle: cycle numbers relative to reference_epoch_days (secondaries x.5).
    sigma_s: timing errors in seconds.
    kind: optional labels (e.g. 'primary', 'secondary'). Each label gets its
    own timing offset, which absorbs a secondary-eclipse phase shift.
    reference_period_days, reference_epoch_days: the linear ephemeris that
    defines O - C. Any close values work, as the fit corrects both.
    """

    t_day: np.ndarray
    cycle: np.ndarray
    sigma_s: np.ndarray
    reference_period_days: float
    reference_epoch_days: float
    kind: np.ndarray = None
    time_reference: dict = None

    def __post_init__(self):
        t, n, s = (np.atleast_1d(np.asarray(getattr(self, k), float)) for k in ("t_day", "cycle", "sigma_s"))
        if not (t.ndim == 1 and t.shape == n.shape == s.shape and t.size >= 3):
            raise ValueError("eclipse times, cycles and errors must be matching vectors of at least three")
        if not (np.all(np.isfinite(t)) and np.all(np.isfinite(n)) and np.all(np.isfinite(s)) and np.all(s > 0)):
            raise ValueError("eclipse times and cycles must be finite and errors positive")
        if not (np.isfinite(self.reference_period_days) and self.reference_period_days > 0
                and np.isfinite(self.reference_epoch_days)):
            raise ValueError("give a finite positive reference period and a finite reference epoch")
        predicted = self.reference_epoch_days + self.reference_period_days * n
        if np.any(np.abs(t - predicted) > 0.25 * self.reference_period_days):
            raise ValueError("an eclipse time is more than a quarter period from its cycle; check cycle numbers")
        kind = np.full(t.size, "primary") if self.kind is None else np.asarray(self.kind).astype(str)
        if kind.shape != t.shape:
            raise ValueError("kind labels must match the eclipse times")
        for key, value in (("t_day", t), ("cycle", n), ("sigma_s", s), ("kind", kind)):
            object.__setattr__(self, key, value)

    @property
    def o_minus_c_s(self):
        return (self.t_day - self.reference_epoch_days - self.reference_period_days * self.cycle) * SECONDS_PER_DAY


def _rv_arrays(rv):
    t, y, s = (np.atleast_1d(np.asarray(rv[k], float)) for k in ("t_day", "rv_kms", "sigma_kms"))
    if not (t.shape == y.shape == s.shape and t.size >= 2 and np.all(np.isfinite(t + y + s)) and np.all(s > 0)):
        raise ValueError("RVs need matching finite t_day, rv_kms and positive sigma_kms")
    jitter = float(rv.get("jitter_kms", 0.0))
    instrument = np.asarray(rv.get("instrument", np.full(t.size, "rv"))).astype(str)
    labels, inverse = np.unique(instrument, return_inverse=True)
    return dict(t_day=t, rv_kms=y, sigma=np.hypot(s, jitter), labels=labels, inverse=inverse,
                time_reference=rv.get("time_reference"))


class _JointData:
    def __init__(self, astrometry, etv, rv, motion_order, quadratic_ephemeris, link_rv, c_funcs):
        if astrometry is None and etv is None:
            raise ValueError("supply AL astrometry, eclipse times or both")
        self.c_funcs = gm.read_in_C_functions() if c_funcs is None else c_funcs
        self.al = astrometry
        self.etv = etv
        self.rv = None if rv is None else _rv_arrays(rv)
        self.link_rv = bool(link_rv) and etv is not None
        refs = [x.time_reference for x in (astrometry, etv) if x is not None]
        if self.rv is not None:
            refs.append(self.rv["time_reference"])
        if any(r is not None for r in refs):
            if any(r is None for r in refs):
                raise ValueError("declare the same time_reference for every observable, or none")
            for r in refs[1:]:
                _check_reference(refs[0], r)
        blocks, y, sigma, names = [], [], [], []
        self.rows = {}
        start = 0
        if astrometry is not None:
            base, base_names = _baseline(astrometry, motion_order)
            self.al_t = astrometry.t_ast_yr * DAYS_PER_YEAR
            self.al_s, self.al_c = np.sin(astrometry.psi), np.cos(astrometry.psi)
            blocks.append(("al", base, base_names))
            y.append(astrometry.ast_obs)
            sigma.append(astrometry.ast_err)
            self.rows["al"] = slice(start, start + base.shape[0])
            start += base.shape[0]
        if etv is not None:
            kinds = np.unique(etv.kind)
            columns = [(etv.kind == k).astype(float) for k in kinds]
            base_names = [f"etv_offset_s:{k}" for k in kinds]
            columns.append(etv.cycle)
            base_names.append("etv_period_correction_s_per_cycle")
            if quadratic_ephemeris:
                columns.append(etv.cycle ** 2 / 2)
                base_names.append("etv_quadratic_s_per_cycle2")
            blocks.append(("etv", np.column_stack(columns), base_names))
            y.append(etv.o_minus_c_s)
            sigma.append(etv.sigma_s)
            self.rows["etv"] = slice(start, start + etv.t_day.size)
            start += etv.t_day.size
        if self.rv is not None:
            base = np.eye(len(self.rv["labels"]))[self.rv["inverse"]]
            blocks.append(("rv", base, [f"gamma_kms:{k}" for k in self.rv["labels"]]))
            y.append(self.rv["rv_kms"])
            sigma.append(self.rv["sigma"])
            self.rows["rv"] = slice(start, start + self.rv["t_day"].size)
            start += self.rv["t_day"].size
        self.n = start
        self.y = np.concatenate(y)
        self.sigma = np.concatenate(sigma)
        self.base = np.zeros((self.n, sum(b.shape[1] for _, b, _ in blocks)))
        column = 0
        for key, b, bn in blocks:
            self.base[self.rows[key], column:column + b.shape[1]] = b
            names.extend(bn)
            column += b.shape[1]
        self.base_names = names
        times = [t for t in (getattr(self, "al_t", None), None if etv is None else etv.t_day,
                             None if self.rv is None else self.rv["t_day"]) if t is not None]
        self.span = float(np.ptp(np.concatenate(times)))

    def orbit_columns(self, orbit, omega=None, cos_i=None, relaxed=False):
        """Orbit columns for every row. Relaxed: free TI (AL) and free LOS shapes."""
        cols, names = [], []
        if self.al is not None:
            x, yv, _ = _native_basis(self.al_t, orbit, self.c_funcs)
            ti = np.column_stack((x * self.al_c, x * self.al_s, yv * self.al_c, yv * self.al_s))
            if relaxed:
                block, block_names = ti, ["A", "B", "F", "G"]
            else:
                block = ti @ _Geometry(cos_i, omega).transform()
                block_names = ["a_cos_node_mas", "a_sin_node_mas"]
            full = np.zeros((self.n, block.shape[1]))
            full[self.rows["al"]] = block
            cols.append(full)
            names.extend(block_names)
        e = orbit.eccentricity
        root = np.sqrt(1 - e ** 2)
        if self.etv is not None:
            x, yv, _ = _native_basis(self.etv.t_day, orbit, self.c_funcs)
            shapes = np.column_stack((x, yv))          # coefficients A sin(w), A cos(w)
            block = shapes if relaxed else shapes @ np.array([np.sin(omega), np.cos(omega)])[:, None]
            full = np.zeros((self.n, block.shape[1]))
            full[self.rows["etv"]] = block
            cols.append(full)
            names.extend(["ltte_sin_w_s", "ltte_cos_w_s"] if relaxed else ["A_ltte_s"])
        if self.rv is not None:
            _, _, anomaly = _native_basis(self.rv["t_day"], orbit, self.c_funcs)
            d = 1 - e * np.cos(anomaly)
            cos_nu, sin_nu = (np.cos(anomaly) - e) / d, root * np.sin(anomaly) / d
            # velocity per unit LTTE amplitude (km/s per s): 2 pi c / (P sqrt(1-e^2))
            scale = TAU * C_KM_S / (orbit.period_days * SECONDS_PER_DAY * root)
            # v = A scale [cos(nu+w) + e cos w] = A cos(w) scale (cos nu + e) - A sin(w) scale sin nu
            shapes = np.column_stack(((cos_nu + e) * scale, -sin_nu * scale))
            if relaxed:
                block = shapes[:, [1, 0]]               # columns multiply (A sin w, A cos w)
            else:
                block = (shapes @ np.array([np.cos(omega), np.sin(omega)]))[:, None]
            if self.link_rv:
                cols[-1][self.rows["rv"]] = block
            else:
                full = np.zeros((self.n, block.shape[1]))
                full[self.rows["rv"]] = block
                cols.append(full)
                names.extend(["rv_sin_w_s", "rv_cos_w_s"] if relaxed else ["A_rv_s"])
        orbit_block = np.hstack(cols) if cols else np.zeros((self.n, 0))
        return np.hstack((self.base, orbit_block)), self.base_names + names


def _profile(data, orbit, omega=None, cos_i=None, relaxed=False, covariance=False):
    design, names = data.orbit_columns(orbit, omega, cos_i, relaxed)
    coeff, residual, rank, cov = _linear_fit(design, data.y, data.sigma, covariance=covariance)
    return coeff, residual, rank, cov, design, names


def _anomalies(t, periods, e, tp):
    """Eccentric anomaly for every (trial, time), vectorized; same convention as _native_basis."""
    mean = TAU * np.remainder((t[None, :] - tp[:, None]) / periods[:, None], 1.0)
    if not e:
        return mean
    anomaly = mean + e * np.sin(mean)
    for _ in range(50):
        step = (anomaly - e * np.sin(anomaly) - mean) / (1 - e * np.cos(anomaly))
        anomaly -= step
        if np.max(np.abs(step)) < 1e-13:
            break
    return anomaly


class _RelaxedGrid:
    """Chi-square of the relaxed model (free Thiele-Innes and line-of-sight shapes) for many periods at once.

    The baseline columns are projected out once. For each trial the orbit
    columns are projected and the chi-square drop is solved as a small
    k-by-k system, which equals a full least-squares fit of base + orbit.
    """

    def __init__(self, data):
        self.data = data
        weight = 1.0 / data.sigma
        self.weight = weight
        u, sv, _ = np.linalg.svd(data.base * weight[:, None], full_matrices=False)
        self.q = u[:, sv > 1e-10 * sv[0]] if sv.size else np.zeros((data.n, 0))
        yw = data.y * weight
        self.r0 = yw - self.q @ (self.q.T @ yw)
        self.chi2_0 = float(self.r0 @ self.r0)
        self.k = 4 * (data.al is not None) + 2 * (data.etv is not None) + 2 * (
            data.rv is not None and not data.link_rv)

    def columns(self, periods, e, phase):
        d = self.data
        tp = phase * periods
        out = np.zeros((periods.size, d.n, self.k))
        col = 0
        if d.al is not None:
            E = _anomalies(d.al_t, periods, e, tp)
            x, y = np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)
            rows = d.rows["al"]
            out[:, rows, 0], out[:, rows, 1] = x * d.al_c, x * d.al_s
            out[:, rows, 2], out[:, rows, 3] = y * d.al_c, y * d.al_s
            col = 4
        los = None
        if d.etv is not None:
            E = _anomalies(d.etv.t_day, periods, e, tp)
            rows = d.rows["etv"]
            out[:, rows, col], out[:, rows, col + 1] = np.cos(E) - e, np.sqrt(1 - e ** 2) * np.sin(E)
            los = col
            col += 2
        if d.rv is not None:
            E = _anomalies(d.rv["t_day"], periods, e, tp)
            root = np.sqrt(1 - e ** 2)
            denominator = 1 - e * np.cos(E)
            cos_nu, sin_nu = (np.cos(E) - e) / denominator, root * np.sin(E) / denominator
            scale = (TAU * C_KM_S / (SECONDS_PER_DAY * root)) / periods[:, None]
            target = los if d.link_rv else col
            rows = d.rows["rv"]
            out[:, rows, target], out[:, rows, target + 1] = -sin_nu * scale, (cos_nu + e) * scale
        return out

    def chi2(self, periods, e, phase, chunk=512):
        result = np.empty(periods.size)
        for start in range(0, periods.size, chunk):
            p = periods[start:start + chunk]
            ow = self.columns(p, e, phase) * self.weight[None, :, None]
            op = ow - np.einsum("nm,tmk->tnk", self.q, np.einsum("nm,tnk->tmk", self.q, ow))
            gram = np.einsum("tnk,tnl->tkl", op, op)
            rhs = np.einsum("tnk,n->tk", ow, self.r0)
            ridge = 1e-12 * np.trace(gram, axis1=1, axis2=2)[:, None, None] * np.eye(self.k)[None]
            solution = np.linalg.solve(gram + ridge, rhs[..., None])[..., 0]
            result[start:start + chunk] = self.chi2_0 - np.einsum("tk,tk->t", rhs, solution)
        return result


def _start_geometry(data, coeff, names):
    """omega and cos(i) starts from a relaxed fit (both omega branches)."""
    starts = []
    if data.al is not None:
        ti = np.array([coeff[names.index(k)] for k in ("A", "B", "F", "G")])
        summary = _photocenter_summary(ti, None)
        w, inc = summary["argument_periastron_radians"], np.radians(summary["inclination_deg"])
        if np.isfinite(w):
            starts += [(w, np.cos(inc)), ((w + np.pi) % TAU, np.cos(inc))]
    if data.etv is not None:
        sw, cw = coeff[names.index("ltte_sin_w_s")], coeff[names.index("ltte_cos_w_s")]
        w_los = np.arctan2(sw, cw) % TAU
        starts.append((w_los, starts[0][1] if starts else 0.0))
        starts.append(((w_los + np.pi) % TAU, starts[0][1] if starts else 0.0))
    return starts or [(0.0, 0.0)]


def _refine(data, seed, omega, cos_i, bounds, e_max, max_nfev):
    lo, hi = np.log(bounds)
    has_geometry = data.al is not None

    def unpack(x):
        period = np.exp(x[0])
        e = x[1]
        orbit = Orbit(period, e, x[2] * period)
        return orbit, x[3], (x[4] if has_geometry else 0.0)

    def residual(x):
        orbit, w, ci = unpack(x)
        return _profile(data, orbit, w, ci)[1]

    x0 = [np.clip(np.log(seed.period_days), lo, hi), min(seed.eccentricity, e_max * 0.99),
          seed.tp_days / seed.period_days, omega]
    lower = [lo, 0.0, x0[2] - 0.6, omega - np.pi]
    upper = [hi, e_max, x0[2] + 0.6, omega + np.pi]
    if has_geometry:
        x0.append(np.clip(cos_i, -0.999, 0.999))
        lower.append(-1.0)
        upper.append(1.0)
    solution = least_squares(residual, x0, bounds=(lower, upper), x_scale="jac", max_nfev=max_nfev)
    orbit, w, ci = unpack(solution.x)
    return orbit, w % TAU, ci, solution


def _full_covariance(data, orbit, omega, cos_i, coeff, design):
    """Local covariance of all parameters: nonlinear (log P, e, phase, omega[, cos i]) and linear."""
    def model(theta):
        o = Orbit(np.exp(theta[0]), theta[1], theta[2] * np.exp(theta[0]))
        d, _ = data.orbit_columns(o, theta[3], theta[4] if len(theta) > 4 else 0.0)
        return d @ coeff
    theta = [np.log(orbit.period_days), orbit.eccentricity, orbit.tp_days / orbit.period_days, omega]
    if data.al is not None:
        theta.append(cos_i)
    theta = np.array(theta)
    steps = np.array([1e-6, 1e-5, 1e-6, 1e-5, 1e-5][:len(theta)])
    jac_nl = np.empty((data.n, len(theta)))
    for k in range(len(theta)):
        up, dn = theta.copy(), theta.copy()
        up[k] += steps[k]
        dn[k] -= steps[k]
        if k == 1:
            dn[k] = max(dn[k], 0.0)
        jac_nl[:, k] = (model(up) - model(dn)) / (up[k] - dn[k])
    jac = np.hstack((jac_nl, design)) / data.sigma[:, None]
    try:
        cov = np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        cov = np.full((jac.shape[1],) * 2, np.nan)
    return cov, len(theta)


def fit_eclipse_timing_orbit(astrometry=None, eclipse_times=None, rv=None, *, period_bounds=(30.0, 4000.0),
                             motion_order=1, quadratic_ephemeris=False, link_rv=True, eccentricity_max=0.9,
                             grid_oversampling=5.0, max_grid_size=3000, n_refine=6, max_nfev=200,
                             parallax_mas=None, parallax_bias_mas=None, light_fraction=None,
                             c_funcs=None, rng=None):
    """Search and refine one outer orbit shared by AL positions, eclipse times and RVs.

    astrometry: ALData (or None). eclipse_times: EclipseTimes (or None).
    rv: dict(t_day, rv_kms, sigma_kms, [instrument], [jitter_kms], [time_reference])
    of the inner binary's systemic (centre-of-mass) velocity, or None.
    motion_order 2 or 3 adds an AL acceleration or jerk from a further body.
    parallax_bias_mas: DR4 tentative_parallax_bias of the source. The
    derived quantities then use parallax - bias with a 7 µas bias error
    (see gaiamock_companions.corrected_parallax). parallax_mas instead
    replaces the fitted parallax with an external, already corrected value.
    light_fraction: if given (1 for a dark third body), also fit the tied
    model a0 = light_fraction * parallax * a_1, with the parallax and node
    as nonlinear parameters. It is returned as 'tied', with its chi-square
    excess over the free fit, which tests the assumed light.
    Returns dict(best, modes, profile, derived[, tied]).
    """
    if isinstance(astrometry, dict):
        from gaiamock3plus import as_al_data
        astrometry = as_al_data(astrometry)
    if astrometry is not None and not isinstance(astrometry, ALData):
        raise TypeError("astrometry must be ALData, a GaiaMock epoch dictionary or None")
    if eclipse_times is not None and not isinstance(eclipse_times, EclipseTimes):
        raise TypeError("eclipse_times must be EclipseTimes")
    data = _JointData(astrometry, eclipse_times, rv, motion_order, quadratic_ephemeris, link_rv, c_funcs)
    bounds = tuple(float(b) for b in period_bounds)
    if not 0 < bounds[0] < bounds[1]:
        raise ValueError("give one increasing period range in days")
    # Relaxed grid: free Thiele-Innes and free line-of-sight shapes at each (P, e, phase).
    df = 1.0 / (grid_oversampling * max(data.span, bounds[0]))
    n_freq = int(np.clip((1 / bounds[0] - 1 / bounds[1]) / df, 50, max_grid_size))
    periods = 1.0 / np.linspace(1 / bounds[1], 1 / bounds[0], n_freq)
    shapes = [(0.0, 0.0)] + [(e, ph) for e in (0.3, 0.6) for ph in (0.0, 0.25, 0.5, 0.75)]
    grid = _RelaxedGrid(data)
    chi2 = np.column_stack([grid.chi2(periods, e, ph) for e, ph in shapes])
    best_by_period = chi2.min(axis=1)
    # Seeds: lowest local minima in frequency, at least a few grid steps apart.
    order = np.argsort(best_by_period)
    seeds = []
    for i in order:
        if all(abs(i - k) > 3 for k, _ in seeds):
            seeds.append((i, int(np.argmin(chi2[i]))))
        if len(seeds) >= n_refine:
            break
    modes = []
    for i, j in seeds:
        e, ph = shapes[j]
        seed = Orbit(periods[i], e, ph * periods[i])
        coeff, _, _, _, _, names = _profile(data, seed, relaxed=True)
        for w0, ci0 in _start_geometry(data, coeff, names):
            orbit, w, ci, sol = _refine(data, seed, w0, ci0, bounds, eccentricity_max, max_nfev)
            r = sol.fun
            modes.append(dict(orbit=orbit, omega=w, cos_i=ci, chi2=float(r @ r), success=bool(sol.success)))
    modes.sort(key=lambda m: m["chi2"])
    distinct = []
    for m in modes:
        if all(abs(1 / m["orbit"].period_days - 1 / d["orbit"].period_days) * data.span > 0.25 for d in distinct):
            distinct.append(m)
    best = distinct[0]
    coeff, residual, rank, _, design, names = _profile(data, best["orbit"], best["omega"], best["cos_i"],
                                                       covariance=True)
    cov, n_nl = _full_covariance(data, best["orbit"], best["omega"], best["cos_i"], coeff, design)
    nl_names = ["log_period", "eccentricity", "periastron_phase", "omega_rad"] + (
        ["cos_inclination"] if data.al is not None else [])
    all_names = nl_names + names
    values = np.r_[[np.log(best["orbit"].period_days), best["orbit"].eccentricity,
                    best["orbit"].tp_days / best["orbit"].period_days, best["omega"]]
                   + ([best["cos_i"]] if data.al is not None else []), coeff]
    # (omega, node, A) and (omega + pi, node + pi, -A) give the same model. a_1 sin(i) / c is
    # positive, so report the branch with a positive line-of-sight amplitude.
    amplitude = next((k for k in ("A_ltte_s", "A_rv_s") if k in all_names), None)
    if amplitude is not None and values[all_names.index(amplitude)] < 0:
        flip = np.ones(len(values))
        for k in ("A_ltte_s", "A_rv_s", "a_cos_node_mas", "a_sin_node_mas"):
            if k in all_names:
                flip[all_names.index(k)] = -1.0
        values = values * flip
        cov = cov * np.outer(flip, flip)
        values[all_names.index("omega_rad")] = (values[all_names.index("omega_rad")] + np.pi) % TAU
        best = dict(best, omega=values[all_names.index("omega_rad")])
    errors = np.sqrt(np.clip(np.diag(cov), 0, None))
    chi2_parts = {k: float(residual[s] @ residual[s]) for k, s in data.rows.items()}
    n_par = len(values)
    fit = dict(period_days=best["orbit"].period_days, eccentricity=best["orbit"].eccentricity,
               tp_days=best["orbit"].tp_days, omega_rad=best["omega"],
               cos_inclination=best["cos_i"] if data.al is not None else None,
               parameters=dict(zip(all_names, values)), errors=dict(zip(all_names, errors)),
               covariance=cov, names=tuple(all_names), chi2=float(residual @ residual), chi2_by_observable=chi2_parts,
               n_obs=int(data.n), n_parameters=int(n_par),
               bic=float(residual @ residual + n_par * np.log(data.n)), rank=int(rank))
    fit["errors"]["period_days"] = fit["period_days"] * fit["errors"]["log_period"]
    derived = _derived(data, fit, parallax_mas, rng, parallax_bias_mas=parallax_bias_mas)
    profile = dict(periods_days=periods, chi2_relaxed=best_by_period)
    result = dict(best=fit, modes=[dict(period_days=m["orbit"].period_days, eccentricity=m["orbit"].eccentricity,
                                       chi2=m["chi2"], delta_chi2=m["chi2"] - distinct[0]["chi2"])
                                  for m in distinct],
                  profile=profile, derived=derived)
    if light_fraction is not None:
        result["tied"] = _tied_fit(data, fit, float(light_fraction), parallax_bias_mas, eccentricity_max,
                                   bounds, max_nfev)
    return result


def _tied_columns(data, theta, light_fraction, parallax_bias):
    """Design and fixed offset of the tied model; theta = (log P, e, phase, omega, cos i, node, parallax)."""
    log_p, e, phase, omega, cos_i, node, plx = theta
    period = np.exp(log_p)
    orbit = Orbit(period, e, phase * period)
    design, names = data.orbit_columns(orbit, omega, cos_i)
    # the line-of-sight amplitude tied to a_1: eclipse delays (with linked RVs), else the RVs
    los = "A_ltte_s" if "A_ltte_s" in names else "A_rv_s"
    keep = [k for k, n in enumerate(names) if n not in ("parallax_mas", "a_cos_node_mas", "a_sin_node_mas", los)]
    base = design[:, keep]
    column = np.zeros(data.n)
    sin_i = np.sqrt(max(0.0, 1 - cos_i ** 2))
    # AL: a0 = f * parallax * a_1 along (cos node, sin node)
    al = data.rows["al"]
    column[al] = light_fraction * plx * (design[al, names.index("a_cos_node_mas")] * np.cos(node)
                                         + design[al, names.index("a_sin_node_mas")] * np.sin(node))
    # line of sight: A = a_1 sin(i) / c (the column is zero on AL rows)
    column += design[:, names.index(los)] * sin_i * AU_LIGHT_SECONDS
    offset = np.zeros(data.n)
    offset[al] = (plx + parallax_bias) * data.al.plx_factor
    return np.column_stack((base, column)), [names[k] for k in keep] + ["a1_au"], offset


def _tied_fit(data, free, light_fraction, parallax_bias_mas, e_max, bounds, max_nfev):
    if data.al is None or (data.etv is None and data.rv is None):
        raise ValueError("the tied fit needs AL positions and eclipse times or RVs")
    if not 0 < light_fraction <= 1:
        raise ValueError("light_fraction must be in (0, 1]")
    bias = 0.0 if parallax_bias_mas is None else float(parallax_bias_mas)
    par = free["parameters"]
    node = np.arctan2(par["a_sin_node_mas"], par["a_cos_node_mas"])
    theta0 = np.array([par["log_period"], par["eccentricity"], par["periastron_phase"], par["omega_rad"],
                       par["cos_inclination"], node, max(par["parallax_mas"] - bias, 1e-3)])

    def solve(theta):
        design, names, offset = _tied_columns(data, theta, light_fraction, bias)
        coeff, residual, rank, cov = _linear_fit(design, data.y - offset, data.sigma, covariance=True)
        return coeff, residual, rank, cov, design, names, offset

    lo, hi = np.log(bounds)
    lower = [lo, 0.0, theta0[2] - 0.6, theta0[3] - np.pi, -1.0, node - np.pi, 1e-4]
    upper = [hi, e_max, theta0[2] + 0.6, theta0[3] + np.pi, 1.0, node + np.pi, max(10 * theta0[6], 1.0)]
    theta0 = np.clip(theta0, np.array(lower) + 1e-9, np.array(upper) - 1e-9)
    sol = least_squares(lambda t: solve(t)[1], theta0, bounds=(lower, upper), x_scale="jac", max_nfev=max_nfev)
    theta = sol.x
    coeff, residual, rank, _, design, names, offset = solve(theta)
    # numeric local covariance of all parameters
    steps = np.array([1e-6, 1e-5, 1e-6, 1e-5, 1e-5, 1e-5, 1e-5])
    jac_nl = np.empty((data.n, theta.size))
    for k in range(theta.size):
        up, dn = theta.copy(), theta.copy()
        up[k] += steps[k]
        dn[k] -= steps[k]
        dn[1] = max(dn[1], 0.0)
        d_up, _, o_up = _tied_columns(data, up, light_fraction, bias)
        d_dn, _, o_dn = _tied_columns(data, dn, light_fraction, bias)
        jac_nl[:, k] = ((d_up @ coeff + o_up) - (d_dn @ coeff + o_dn)) / (up[k] - dn[k])
    jac = np.hstack((jac_nl, design)) / data.sigma[:, None]
    try:
        cov = np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        cov = np.full((jac.shape[1],) * 2, np.nan)
    nl = ["log_period", "eccentricity", "periastron_phase", "omega_rad", "cos_inclination", "node_rad",
          "parallax_true_mas"]
    all_names = nl + names
    values = np.r_[theta, coeff]
    errors = np.sqrt(np.clip(np.diag(cov), 0, None))
    i_plx, i_a1 = all_names.index("parallax_true_mas"), all_names.index("a1_au")
    if parallax_bias_mas is not None:
        # the bias error scales the parallax and, through a0 = f * parallax * a_1, a_1
        extra = np.zeros(len(values))
        extra[i_plx] = 1.0
        extra[i_a1] = -values[i_a1] / values[i_plx]
        cov = cov + np.outer(extra, extra) * (0.007 ** 2)
        errors = np.sqrt(np.clip(np.diag(cov), 0, None))
    chi2 = float(residual @ residual)
    period_yr = np.exp(values[0]) / DAYS_PER_YEAR
    a1, a1_err = values[i_a1], errors[i_a1]
    mf = a1 ** 3 / period_yr ** 2
    mf_err = mf * np.hypot(3 * a1_err / a1, 2 * errors[0])
    return dict(light_fraction=light_fraction, parallax_bias_mas=parallax_bias_mas,
                parameters=dict(zip(all_names, values)), errors=dict(zip(all_names, errors)), covariance=cov,
                names=tuple(all_names), chi2=chi2, n_parameters=len(values),
                delta_chi2_vs_free=chi2 - free["chi2"],
                delta_chi2_note="one fewer parameter than the free fit; large values reject the assumed light",
                period_days=float(np.exp(values[0])), a1_au=float(a1), a1_au_error=float(a1_err),
                inclination_deg=float(np.degrees(np.arccos(np.clip(values[4], -1, 1)))),
                mass_function_msun=float(mf), mass_function_error_msun=float(mf_err),
                success=bool(sol.success), basis="local Gaussian at the tied best fit; not a posterior")


def _derived(data, fit, parallax_mas, rng, n_draws=4000, parallax_bias_mas=None):
    """Physical quantities by Monte Carlo over the local Gaussian of all parameters."""
    names = list(fit["names"])
    mean = np.array([fit["parameters"][k] for k in names])
    cov = fit["covariance"]
    rng = np.random.default_rng(1) if rng is None else rng
    if not np.all(np.isfinite(cov)):
        return dict(status="covariance_unavailable")
    draws = rng.multivariate_normal(mean, cov, size=n_draws, check_valid="ignore")
    get = {k: draws[:, i] for i, k in enumerate(names)}
    out = {}
    period_yr = np.exp(get["log_period"]) / DAYS_PER_YEAR

    def summary(x):
        x = x[np.isfinite(x)]
        if not x.size:
            return None
        q = np.percentile(x, [16, 50, 84])
        return dict(median=float(q[1]), lo=float(q[0]), hi=float(q[2]))

    if "a_cos_node_mas" in get:
        a0 = np.hypot(get["a_cos_node_mas"], get["a_sin_node_mas"])
        out["a0_mas"] = summary(a0)
        ci = np.clip(get["cos_inclination"], -1, 1)
        out["inclination_deg"] = summary(np.degrees(np.arccos(ci)))
    los = "A_ltte_s" if "A_ltte_s" in get else "A_rv_s" if "A_rv_s" in get else None
    if los is not None:
        a1sini = get[los] / AU_LIGHT_SECONDS
        out[los] = summary(get[los])
        out["a1_sin_i_au"] = summary(np.abs(a1sini))
        if "cos_inclination" in get:
            sini = np.sqrt(np.clip(1 - get["cos_inclination"] ** 2, 1e-12, None))
            a1 = np.abs(a1sini) / sini
            out["a1_au"] = summary(a1)
            out["mass_function_msun"] = summary(a1 ** 3 / period_yr ** 2)
            if parallax_mas is not None:
                plx = np.full(n_draws, float(parallax_mas))
            elif parallax_bias_mas is not None:
                plx = get["parallax_mas"] - float(parallax_bias_mas) + rng.normal(0, 0.007, n_draws)
            else:
                plx = get["parallax_mas"]
            if "a_cos_node_mas" in get:
                out["photocentre_to_barycentre_ratio"] = summary(a0 / (plx * a1))
                out["ratio_note"] = ("1 for a dark third body and an unresolved inner binary; below 1 if the "
                                     "third body adds light")
        else:
            out["mass_function_sin3i_msun"] = summary(np.abs(a1sini) ** 3 / period_yr ** 2)
    out["basis"] = "local Gaussian of all parameters at the best fit; not a posterior"
    return out

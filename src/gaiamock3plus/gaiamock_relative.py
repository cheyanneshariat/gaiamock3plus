"""Anchor an unresolved Gaia orbit with independent relative imaging.

Offsets are the second component minus the first in a fixed east/north
tangent plane. They may instead be a star relative to a measured inner
barycenter when that is exactly the pair described by the orbit. Supply
independent imaging epochs on the AL time scale and reference epoch.
Accompany offsets with their measurement covariance in mas squared.

A constant signed ratio between light-center and relative orbit size ties
their orientations. The relative and photocenter semimajor axes are inferred
separately. Real data require the pair identification, frame alignment,
constant light, and independent errors assumed here. No mass, binding test,
node resolution, or calibrated interval follows automatically.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.linalg import block_diag, solve_triangular
from scipy.optimize import least_squares

from gaiamock3plus import gaiamock as gm
from gaiamock3plus.gaiamock_orbits import (
    ALData,
    DAYS_PER_YEAR,
    Orbit,
    SearchOptions,
    _baseline,
    _check_reference,
    _frequency_distance,
    _linear_fit,
    _native_basis,
    _period_grid,
    _period_ranges,
    _photocenter_summary,
    residual_quality,
    search_orbits,
)


@dataclass(frozen=True)
class RelativeAstrometry:
    """Dated relative offsets and verified provenance for an identified pair.

    Times are Julian years from the same barycentric TCB or TDB reference
    as the Gaia epochs. Covariance is either one east/north block per epoch
    or one array for all interleaved east/north measurements. Supply a
    source identifier and the measured imaging passband.
    """

    t_rel_yr: np.ndarray
    east_mas: np.ndarray
    north_mas: np.ndarray
    covariance_mas2: np.ndarray
    pair: tuple
    source: str
    band: str
    time_reference: dict

    def __post_init__(self):
        names = ("t_rel_yr", "east_mas", "north_mas")
        arrays = tuple(np.asarray(getattr(self, name), float) for name in names)
        times = arrays[0]
        if times.ndim != 1 or len(times) < 4 or np.unique(times).size < 4:
            raise ValueError("relative astrometry requires at least four distinct epochs")
        if any(a.shape != times.shape or not np.all(np.isfinite(a)) for a in arrays):
            raise ValueError("relative times and offsets must be finite matching vectors")
        for name, array in zip(names, arrays):
            object.__setattr__(self, name, array)
        if isinstance(self.pair, str) or len(self.pair) != 2 or self.pair[0] == self.pair[1]:
            raise ValueError("supply ordered identifiers for two distinct components")
        if any(not str(value).strip() for value in (*self.pair, self.source, self.band)):
            raise ValueError("relative astrometry needs component IDs, source and passband")
        if self.time_reference is None:
            raise ValueError("relative astrometry requires a declared barycentric time reference")
        _check_reference(self.time_reference, self.time_reference)
        covariance = np.asarray(self.covariance_mas2, float)
        full_shape = (2 * len(times), 2 * len(times))
        if covariance.shape == (len(times), 2, 2):
            covariance = block_diag(*covariance)
        if (covariance.shape != full_shape or not np.all(np.isfinite(covariance))
                or not np.allclose(covariance, covariance.T, rtol=1e-12, atol=1e-15)):
            raise ValueError("relative covariance must be finite and symmetric in east/north order")
        try:
            np.linalg.cholesky(covariance)
        except np.linalg.LinAlgError as error:
            raise ValueError("relative covariance must be positive definite") from error
        object.__setattr__(self, "covariance_mas2", covariance)
        object.__setattr__(self, "pair", tuple(self.pair))


@dataclass(frozen=True)
class RelativeOrbitFit:
    relative_orbit: Orbit
    other_orbit: Orbit | None
    relative_elements: dict
    photocenter_elements: dict
    other_elements: dict | None
    signed_photocenter_ratio: float | None
    signed_photocenter_ratio_sigma: float | None
    parameters: dict
    covariance: np.ndarray
    covariance_names: tuple
    local_rank: int
    valid: bool
    optimizer_success: bool
    boundary: tuple
    chi2_al: float
    chi2_relative: float
    chi2: float
    bic: float
    n_parameters: int
    predicted_relative_mas: np.ndarray
    predicted_al_mas: np.ndarray
    baseline_al_mas: np.ndarray
    relative_orbit_al_mas: np.ndarray
    other_orbit_al_mas: np.ndarray
    mask: np.ndarray
    n_evaluations: int


_TERMS = ("A", "B", "F", "G")


class _Observations:
    def __init__(self, data, relative, mask, c_funcs):
        self.data = data
        self.relative = relative
        self.c_funcs = c_funcs
        self.t_rel = relative.t_rel_yr * DAYS_PER_YEAR
        offsets = np.column_stack((relative.east_mas, relative.north_mas))
        chol = np.linalg.cholesky(relative.covariance_mas2)
        self.rel_whitener = solve_triangular(chol, np.eye(2 * len(self.t_rel)), lower=True)
        self.rel_y = self.rel_whitener @ offsets.ravel()
        self.mask = np.empty(0, bool)
        self.t_al = np.empty(0)
        self.al_baseline = np.empty((0, 0))
        self.al_names = []
        self.al_sigma = np.empty(0)
        self.al_y = np.empty(0)
        self.s, self.c = np.empty(0), np.empty(0)
        if data is not None:
            _check_reference(data.time_reference, relative.time_reference)
            self.mask = np.ones(data.t_ast_yr.size, bool) if mask is None else np.asarray(mask)
            if self.mask.shape != data.t_ast_yr.shape or self.mask.dtype != bool:
                raise ValueError("mask must be a boolean vector matching the AL arrays")
            if self.mask.sum() <= 5:
                raise ValueError("too few retained AL measurements")
            self.t_al = data.t_ast_yr * DAYS_PER_YEAR
            self.al_baseline, self.al_names = _baseline(data, 1)
            self.al_sigma = data.ast_err[self.mask]
            self.al_y = data.ast_obs[self.mask] / self.al_sigma
            self.s, self.c = np.sin(data.psi), np.cos(data.psi)

    def orbit_columns(self, t, orbit):
        if orbit.eccentricity and self.c_funcs is None:
            self.c_funcs = gm.read_in_C_functions()
        return _native_basis(t, orbit, self.c_funcs)[:2]

    def design(self, orbit, scale, other=None):
        x, y = self.orbit_columns(self.t_rel, orbit)
        zero = np.zeros_like(x)
        # Relative east, north rows use the same A, B, F, G ordering as GaiaMock.
        rel_orbit = np.column_stack((zero, x, zero, y, x, zero, y, zero)).reshape(-1, 4)
        n_al_base = len(self.al_names)
        rel = np.hstack((rel_orbit, np.zeros((rel_orbit.shape[0], n_al_base + 4 * (other is not None)))))
        al = np.empty((0, rel.shape[1]))
        if self.data is not None:
            x, y = self.orbit_columns(self.t_al, orbit)
            al_orbit = np.column_stack((x * self.c, x * self.s, y * self.c, y * self.s))
            blocks = [scale * al_orbit, self.al_baseline]
            if other is not None:
                x, y = self.orbit_columns(self.t_al, other)
                blocks.append(np.column_stack((x * self.c, x * self.s, y * self.c, y * self.s)))
            al = np.hstack(blocks)
        return rel, al

    def whiten(self, rel, al):
        return np.vstack((self.rel_whitener @ rel, al[self.mask] / self.al_sigma[:, None]))

    @property
    def observed(self):
        return np.r_[self.rel_y, self.al_y]

    def initial_ratio(self, orbit, orbital_coefficients, other):
        # Obtain a linear start with the measured visual geometry held fixed.
        _, sky = self.design(orbit, 1., other)
        design = np.column_stack((sky[:, :4] @ orbital_coefficients, sky[:, 4:]))
        design = design[self.mask] / self.al_sigma[:, None]
        coeff, _, _, _ = _linear_fit(design, self.al_y, np.ones_like(self.al_y))
        return np.clip(coeff[0], -.95, .95)


def _orbit_seed(orbit, bounds, options):
    period = np.clip(orbit.period_days, *bounds)
    phase = orbit.tp_days / orbit.period_days
    coords = [np.log(period), min(orbit.eccentricity, options.eccentricity_max), phase]
    lo = [np.log(bounds[0]), 0., phase - .60]
    hi = [np.log(bounds[1]), options.eccentricity_max, phase + .60]
    return coords, lo, hi


def _as_orbit(coords):
    period = np.exp(coords[0])
    return Orbit(period, coords[1], period * coords[2])


def _fit(obs, seed, bounds, options, *, ratio_start=0., other_seed=None, other_bounds=None):
    start, lower, upper = _orbit_seed(seed, bounds, options)
    nonlinear_names = ["relative:log_period", "relative:eccentricity", "relative:periastron_phase_cycles"]
    if obs.data is not None:
        start.append(ratio_start)
        lower.append(-1.)
        upper.append(1.)
        nonlinear_names.append("signed_photocenter_ratio")
    if other_seed is not None:
        x, lo, hi = _orbit_seed(other_seed, other_bounds, options)
        start.extend(x)
        lower.extend(lo)
        upper.extend(hi)
        nonlinear_names.extend(["other:log_period", "other:eccentricity", "other:periastron_phase_cycles"])
    lower, upper = np.asarray(lower), np.asarray(upper)

    def design(x):
        orbit = _as_orbit(x[:3])
        ratio = x[3] if obs.data is not None else None
        other_orbit = _as_orbit(x[4:]) if other_seed is not None else None
        rel, al = obs.design(orbit, ratio, other_orbit)
        return obs.whiten(rel, al), rel, al, orbit, ratio, other_orbit

    y = obs.observed
    unit_error = np.ones_like(y)
    n_calls = 0

    def residual(x):
        nonlocal n_calls
        n_calls += 1
        return _linear_fit(design(x)[0], y, unit_error)[1]

    opt = least_squares(residual, start, bounds=(lower, upper), x_scale="jac",
                        ftol=2e-7, xtol=2e-8, max_nfev=options.max_nfev)
    matrix, rel, al, orbit, ratio, other_orbit = design(opt.x)
    coeff, resid, rank, _ = _linear_fit(matrix, y, unit_error)
    n_parameters = len(coeff) + len(opt.x)
    n_rel = obs.rel_y.size
    chi2_relative = float(resid[:n_rel] @ resid[:n_rel])
    chi2_al = float(resid[n_rel:] @ resid[n_rel:])
    chi2 = chi2_relative + chi2_al

    # Joint local covariance for fitted linear and nonlinear coordinates.
    # Hold the linear coefficients fixed while differentiating each nonlinear
    # direction. At a bound or an unresolved circular phase use NaN errors.
    jac = np.empty((len(y), len(opt.x)))
    boundary = []
    for j, name in enumerate(nonlinear_names):
        x_lo, x_hi = opt.x.copy(), opt.x.copy()
        step = 1e-5 * max(1., abs(opt.x[j]))
        x_lo[j] = max(opt.x[j] - step, lower[j])
        x_hi[j] = min(opt.x[j] + step, upper[j])
        jac[:, j] = ((design(x_hi)[0] - design(x_lo)[0]) @ coeff) / (x_hi[j] - x_lo[j])
        if name.endswith("phase_cycles"):
            continue
        if upper[j] - opt.x[j] < .002 or opt.x[j] - lower[j] < .002:
            boundary.append(name)
    combined = np.column_stack((matrix, jac))
    _, _, local_rank, covariance = _linear_fit(combined, np.zeros_like(y), unit_error, covariance=True)
    if boundary:
        covariance[:] = np.nan
    linear_names = [f"relative:{term}" for term in _TERMS] + obs.al_names
    if other_orbit is not None:
        linear_names += [f"other:{term}" for term in _TERMS]
    covariance_names = (*linear_names, *nonlinear_names)
    ratio_sigma = None
    if ratio is not None:
        i = covariance_names.index("signed_photocenter_ratio")
        if np.isfinite(covariance[i, i]):
            ratio_sigma = float(np.sqrt(covariance[i, i]))
    n_base = len(obs.al_names)
    result_al = al @ coeff if obs.data is not None else np.empty(0)
    base_al = al[:, 4:4 + n_base] @ coeff[4:4 + n_base]
    close_al = al[:, :4] @ coeff[:4]
    other_al = al[:, 4 + n_base:] @ coeff[4 + n_base:]
    adjusted = coeff[:4] * ratio if ratio is not None else np.zeros(4)
    return RelativeOrbitFit(
        orbit, other_orbit, _photocenter_summary(coeff[:4], None),
        _photocenter_summary(adjusted, None), _photocenter_summary(coeff[-4:], None) if other_orbit else None,
        ratio, ratio_sigma, dict(zip(linear_names, coeff)), covariance, covariance_names, int(local_rank),
        bool(rank == len(coeff) and len(y) > n_parameters), bool(opt.success), tuple(boundary),
        chi2_al, chi2_relative, chi2, chi2 + n_parameters * np.log(len(y)), n_parameters,
        (rel @ coeff).reshape(-1, 2), result_al, base_al, close_al, other_al, obs.mask, n_calls,
    )


def _distinct(first, second, span):
    def differs(left, right):
        if _frequency_distance(left.period_days, right.period_days, span) > .5:
            return True
        return abs(left.eccentricity - right.eccentricity) > .12

    if differs(first.relative_orbit, second.relative_orbit):
        return True
    if first.other_orbit is not None:
        return differs(first.other_orbit, second.other_orbit)
    return False


def _modes(fits, span, limit):
    modes = []
    usable = (fit for fit in fits if fit.valid and fit.optimizer_success)
    for fit in sorted(usable, key=lambda row: row.chi2):
        if all(_distinct(fit, existing, span) for existing in modes):
            modes.append(fit)
        if len(modes) >= limit:
            break
    return modes


def _relative_seeds(obs, bounds, options, starts):
    span = np.ptp(obs.t_rel)
    grid, grid_step = _period_grid(bounds, span, options)
    sigma = np.ones_like(obs.rel_y)

    def score(orbit):
        rel, al = obs.design(orbit, None)
        residual = _linear_fit(obs.whiten(rel, al), obs.rel_y, sigma)[1]
        return residual @ residual

    scores = np.array([score(Orbit(p)) for p in grid])
    peaks = np.flatnonzero((scores <= np.r_[np.inf, scores[:-1]]) & (scores <= np.r_[scores[1:], np.inf]))
    periods = []
    for j in peaks[np.argsort(scores[peaks])]:
        period = grid[j]
        if all(_frequency_distance(period, p, span) > .5 for p in periods):
            periods.append(period)
        if len(periods) >= options.n_period_starts:
            break
    candidates = list(starts)
    for period in periods:
        variants = [Orbit(period)]
        for ecc, phase in product((.25, .60), (0., .25, .50, .75)):
            if ecc < options.eccentricity_max:
                variants.append(Orbit(period, ecc, phase * period))
        candidates.extend(sorted(variants, key=score)[:2])
    return candidates, grid_step


def _trial(fit, orbit, other, *, stage, error=None):
    row = dict(seed_period_days=orbit.period_days,
               seed_other_days=None if other is None else other.period_days, stage=stage)
    if fit is None:
        row.update(status="numerical_failure", error=error)
    else:
        row.update(status="fit" if fit.valid and fit.optimizer_success else "numerical_failure",
                   period_days=fit.relative_orbit.period_days,
                   other_period_days=None if fit.other_orbit is None else fit.other_orbit.period_days,
                   chi2_al=fit.chi2_al, chi2_relative=fit.chi2_relative, boundary=fit.boundary,
                   n_evaluations=fit.n_evaluations)
    return row


def _run_trial(obs, orbit, bounds, options, trials, stage, **kwargs):
    other = kwargs.get("other_seed")
    try:
        fit = _fit(obs, orbit, bounds, options, **kwargs)
    except (np.linalg.LinAlgError, FloatingPointError) as error:
        trials.append(_trial(None, orbit, other, stage=stage, error=str(error)))
        return None
    trials.append(_trial(fit, orbit, other, stage=stage))
    return fit


def _al_evidence(obs, best):
    _, al = obs.design(best.relative_orbit, 0., best.other_orbit)
    baseline = al[obs.mask, 4:] / obs.al_sigma[:, None]
    _, residual, _, _ = _linear_fit(baseline, obs.al_y, np.ones_like(obs.al_y))
    return float(residual @ residual - best.chi2_al)


def _assess(best, modes, single, joint, grid_step, options, al_search):
    anchor = best.relative_orbit
    photocenter_delta = _al_evidence(joint, best)
    photocenter_score = photocenter_delta - np.log(joint.mask.sum())
    photo_status = "candidate" if photocenter_score >= options.detection_delta_bic else "weak_signal"
    time_span = max(np.ptp(joint.t_rel), np.ptp(joint.t_al[joint.mask]))

    def assess_period(orbit, alternatives, dates, prefix, extra_reasons):
        reasons = list(extra_reasons)
        competing = [
            item.period_days for item in alternatives
            if _frequency_distance(orbit.period_days, item.period_days, time_span) > .5
        ]
        if competing:
            reasons.append("competing_period")
        cycles = np.ptp(dates) / orbit.period_days
        phases = np.sort(np.remainder((dates - orbit.tp_days) / orbit.period_days, 1.))
        gap = float(np.max(np.diff(np.r_[phases, phases[0] + 1.])))
        if cycles < 1.15 or gap > .55:
            reasons.append("partial_phase_coverage")
        if f"{prefix}:log_period" in best.boundary:
            reasons.append("period_boundary")
        if options.eccentricity_max - orbit.eccentricity < .002:
            reasons.append("eccentricity_boundary")
        return dict(status="search_limited" if reasons else "candidate_localized",
                    period_days=orbit.period_days, cycles=cycles, max_phase_gap=gap,
                    reported_period_days=None if reasons else orbit.period_days,
                    alternatives_days=tuple(sorted(set(competing))), reasons=tuple(reasons))

    quality = residual_quality(best.chi2, 2*len(joint.t_rel) + np.count_nonzero(joint.mask),
                               best.n_parameters)
    close_modes = [m for m in modes[1:] if m.chi2 - best.chi2 <= options.alias_delta_chi2]
    anchor_reasons = ["coarse_frequency_grid"] if grid_step > .45 else []
    anchored = assess_period(anchor, [m.relative_orbit for m in close_modes], joint.t_rel,
                             "relative", anchor_reasons)
    other = None
    if best.other_orbit is not None:
        other_reasons = []
        if single.bic - best.bic < options.detection_delta_bic:
            other_reasons.append("weak_signal")
        if _frequency_distance(best.other_orbit.period_days, anchor.period_days, time_span) < .5:
            other_reasons.append("near_coincident_periods")
        tail_reasons = {"long_period_tail_open", "tail_search_unresolved"}
        if any(
            tail_reasons.intersection(trial["period_assessment"][1]["reasons"])
            for trial in al_search if len(trial["period_assessment"]) == 2
        ):
            other_reasons.append("long_period_tail_in_al_search")
        other = assess_period(best.other_orbit, [m.other_orbit for m in close_modes],
                              joint.t_al[joint.mask], "other", other_reasons)
    if quality["excess_residuals"]:
        for assessment in (anchored, other):
            if assessment is not None:
                assessment.update(status="fit_requires_review", reported_period_days=None,
                                  reasons=(*assessment["reasons"], "excess_residuals"))
    return dict(relative=anchored, other=other, al_photocenter_status=photo_status,
                residual_quality=quality,
                al_photocenter_delta_chi2_conditional=photocenter_delta,
                other_delta_bic=None if other is None else single.bic - best.bic)


def fit_relative_astrometry(data, relative, period_bounds, *, starts=(), other_period_bounds=None,
                            other_starts=(), mask=None, c_funcs=None, options=None):
    """Fit the original AL and independent relative positions together.

    `period_bounds` limits the visual orbit period in days. Optionally give
    `other_period_bounds` for a second signal seen only in AL. Starts are
    optional Orbit sequences and do not contribute measurement penalties.
    Relative-only fits and the native AL search provide additional starts.
    Both paths end in joint fits using every independent observation once.

    Results keep competing found modes, attempted fits and separate chi2
    contributions. The shared orbital phase is native GaiaMock's periastron
    convention. The joint covariance is a local normal approximation in the
    listed coordinates. The scores and period screen remain exploratory.
    """
    if not isinstance(data, ALData) or not isinstance(relative, RelativeAstrometry):
        raise TypeError("supply ALData and independent RelativeAstrometry")
    starts, other_starts = tuple(starts), tuple(other_starts)
    if not all(isinstance(orbit, Orbit) for orbit in (*starts, *other_starts)):
        raise TypeError("starts and other_starts must contain Orbit values")
    if other_starts and other_period_bounds is None:
        raise ValueError("other starts require bounds for the additional period")
    options = SearchOptions() if options is None else options
    if isinstance(options, dict):
        options = SearchOptions(**options)
    bounds = _period_ranges(period_bounds, 1)[0]
    other_bounds = _period_ranges(other_period_bounds, 1)[0] if other_period_bounds is not None else None
    independent = _Observations(None, relative, None, c_funcs)
    joint = _Observations(data, relative, mask, c_funcs)
    trials, other_attempts, al_search = [], [], []
    seeds, grid_step = _relative_seeds(independent, bounds, options, starts)
    rel_trials = [_run_trial(independent, s, bounds, options, trials, "relative") for s in seeds]
    relative_modes = _modes(filter(None, rel_trials), np.ptp(independent.t_rel), options.n_period_starts)
    time_span = max(np.ptp(joint.t_rel), np.ptp(joint.t_al[joint.mask]))
    single_attempts = []
    for trial in relative_modes:
        orbit = trial.relative_orbit
        elements = trial.relative_elements
        coeff = np.array([elements[k] for k in _TERMS])
        fit = _run_trial(joint, orbit, bounds, options, trials, "joint_one",
                         ratio_start=joint.initial_ratio(orbit, coeff, None))
        if fit is not None:
            single_attempts.append(fit)
    one_modes = _modes(single_attempts, time_span, options.n_period_starts)
    single = one_modes[0] if one_modes else None
    if single is not None and other_bounds is not None:
        anchor_modes = [f for f in one_modes if f.chi2 - single.chi2 <= options.alias_delta_chi2][:3]
        for anchored in anchor_modes:
            orbit = anchored.relative_orbit
            elements = anchored.relative_elements
            coeff = np.array([elements[k] for k in _TERMS])
            al_starts = search_orbits(data, other_bounds, n_orbits=2, anchors=(orbit,), mask=joint.mask,
                                      c_funcs=c_funcs, options=options)
            al_search.append(al_starts)
            choices = [*other_starts, *(m.orbits[1] for m in al_starts["modes"][:4])]
            for other in choices[:options.max_pair_starts]:
                fit = _run_trial(joint, orbit, bounds, options, trials, "joint_two",
                                 ratio_start=joint.initial_ratio(orbit, coeff, other),
                                 other_seed=other, other_bounds=other_bounds)
                if fit is not None:
                    other_attempts.append(fit)
    modes = one_modes if other_bounds is None else _modes(other_attempts, time_span, options.n_period_starts)
    best = modes[0] if modes else None
    assessments = _assess(best, modes, single, joint, grid_step, options, al_search) if best else None
    provenance = dict(pair=relative.pair, source=relative.source, band=relative.band,
                      time_reference=relative.time_reference, frame="east, north tangent plane",
                      covariance_order="east, north interleaved per visit")
    return dict(best=best, modes=modes, trials=trials, relative_modes=relative_modes, one_orbit=single,
                al_search=al_search, period_assessment=assessments, status="fit" if best else "numerical_failure",
                mask=joint.mask, provenance=provenance, frequency_step_cycles=grid_step,
                score_provenance="Independent Gaussian inputs and exploratory BIC and alias thresholds.")

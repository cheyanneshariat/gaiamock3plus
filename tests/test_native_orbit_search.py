"""Check the compiled objective, analytic derivatives, and reporting."""

import numpy as np
import pytest

from gaiamock3plus import gaiamock as gm
from gaiamock3plus import fit_system, screen_astrometry
from gaiamock3plus.gaiamock_native import native_available, orbital_coordinates
from gaiamock3plus.gaiamock_orbits import ALData, Orbit, SearchOptions, _FitData, _Geometry, _Problem
from gaiamock3plus.orbit_examples import TIME_REFERENCE, compact_example


@pytest.fixture
def library():
    c = gm.read_in_C_functions()
    if not native_available(c):
        pytest.skip("compile the native orbit library to check this backend")
    return c


def observations(with_rv):
    rng = np.random.default_rng(22)
    times = rng.uniform(-900, 1000, 82)
    data = ALData(times/365.25, rng.uniform(0, 2*np.pi, len(times)), rng.normal(size=len(times)),
                  rng.normal(size=len(times)), rng.uniform(.30, .40, len(times)), TIME_REFERENCE)
    mask = np.arange(len(times)) % 5 != 1
    vtime = rng.uniform(-1100, 950, 34)
    rv = dict(t_day=vtime, rv_kms=rng.normal(10, 3, len(vtime)),
              sigma_kms=rng.uniform(.9, 1.1, len(vtime)), instrument=np.where(vtime > 0, "A", "B"),
              component="star", source="simulation", contamination_status="clean",
              calibration_status="declared_simulation", velocity_frame="barycentric", **TIME_REFERENCE)
    return data, rv if with_rv else None, mask


@pytest.mark.parametrize("with_rv", [False, True])
def test_native_grid_and_fixed_orbit_agree_for_arbitrary_columns(library, with_rv):
    al, rv, keep = observations(with_rv)
    d = _FitData(al, rv, keep, 3, None, library, scan_harmonics=(3, 5),
                 rv_trend_order=2 if with_rv else 0)
    fixed = Orbit(197., .63, -103.4)
    p = _Problem(d, (fixed,), ((30., 5000.),), (0, 1), (0, 1) if with_rv else (), SearchOptions())
    periods = np.array([30., 71., 305., 1400., 4610.])
    projection = p._projection((fixed, None), (1,))
    np.testing.assert_allclose(projection.grid(periods),
                               [p.coarse((fixed, Orbit(value))) for value in periods], atol=1e-10, rtol=0.)
    orbit = Orbit(323., .42, 85.)
    score, _, _ = projection.profile(orbital_coordinates((orbit,)))
    assert score == pytest.approx(p.coarse((fixed, orbit)), abs=1e-10, rel=0.)
    singular = np.repeat(d.al_base[keep, :1], 2, axis=1)
    if not with_rv:
        assert d.native_rows.project(singular, (1,)) is None


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("ecc", [0., .25, .8])
def test_compiled_jacobian_matches_differenced_residual(library, coupled, ecc):
    al, rv, keep = observations(True)
    d = _FitData(al, rv, keep, 1, None, library)
    p = _Problem(d, (), ((30., 5000.),)*2, (0, 1), (0, 1), SearchOptions())
    projection = p._all_projection
    seed = (Orbit(133., ecc, -47.), Orbit(985., .35, 82.))
    q = orbital_coordinates(seed)
    geometry = [_Geometry(.35, .71), _Geometry(-.14, -2.1)]
    params = np.array([(g.cos_inclination, g.argument, 2*np.pi*o.tp_days/o.period_days)
                       for o, g in zip(seed, geometry)])
    a, b, *_ = d.design(seed, geometry if coupled else [None]*2, (0, 1), (0, 1),
                        relaxed_rv=not coupled)
    _, residual, _, _ = d.fit_linear(a, b)
    score, estimate, jac = projection.profile(q, geometry=params if coupled else None, jacobian=True)
    np.testing.assert_allclose(estimate, residual, atol=2e-11, rtol=0.)
    assert score == pytest.approx(residual @ residual, abs=1e-10, rel=0.)
    delta = 2e-7
    if not coupled:
        numeric = []
        for offset in (np.eye(q.size)*delta).reshape(-1, *q.shape):
            plus = projection.profile(q+offset, residual=True)[1]
            minus = projection.profile(q-offset, residual=True)[1]
            numeric.append((plus-minus)/(2*delta))
    else:
        polar = np.array([[np.log(o.period_days), o.eccentricity, phase, ci, w]
                          for o, (ci, w, phase) in zip(seed, params)])

        def curve(state):
            lp, e, phase, ci, w = state.T
            q = np.column_stack((lp, e*np.cos(phase), e*np.sin(phase)))
            return projection.profile(q, geometry=np.column_stack((ci, w, phase)), residual=True)[1]

        numeric = []
        for offset in (np.eye(polar.size)*delta).reshape(-1, *polar.shape):
            if ecc == 0. and offset[0, 1]:
                numeric.append((curve(polar+offset)-curve(polar))/delta)
            else:
                numeric.append((curve(polar+offset)-curve(polar-offset))/(2*delta))
    np.testing.assert_allclose(jac, numeric, atol=2e-5, rtol=1e-5)


def test_v2_screen_and_compiled_double_fit(library, monkeypatch):
    al, _, _ = compact_example((83., 1040.), (1.2, 2.4), (.2, .3))
    screen = screen_astrometry(al, period_bounds=(25., 1400.), c_funcs=library)
    assert screen["status"] == "screening_candidate"
    assert screen["delta_bic"] > 0
    calls = []
    upstream_fit = gm.fit_orbital_solution_nonlinear

    def counted_upstream(*args, **kwargs):
        calls.append(kwargs["optimizer"])
        return upstream_fit(*args, **kwargs)

    monkeypatch.setattr(gm, "fit_orbital_solution_nonlinear", counted_upstream)
    opts = dict(max_grid_size=330, n_period_starts=4, tail_checks=3)
    kwargs = dict(max_orbits=2, period_bounds=(25., 1400.), c_funcs=library)
    native = fit_system(al, search_options=opts | {"backend": "native"}, **kwargs)
    assert calls == ["periodogram_multistart_v2"]
    reference = fit_system(al, search_options=opts | {"backend": "python"}, **kwargs)
    assert native["orbit_status"] == reference["orbit_status"] == "two_orbits_supported"
    np.testing.assert_allclose(sorted(native["supported_periods_days"]),
                               sorted(reference["supported_periods_days"]), rtol=1e-4)
    assert native["fit"].chi2 == pytest.approx(reference["fit"].chi2, abs=1e-4)
    projected = fit_system(al, search_options=opts, **kwargs)
    assert projected["orbit_status"] == reference["orbit_status"]
    np.testing.assert_allclose(projected["supported_periods_days"],
                               reference["supported_periods_days"], rtol=1e-7)
    backend = projected["models"]["two_orbits"]["search"]["backend"]
    assert backend["native_grid_evaluations"] > 0
    assert backend["native_refinements"] == 0


def test_v2_clipping_is_explicit_and_returns_the_epoch_mask(library):
    al, _, _ = compact_example((83.,), (1.2,), (.2,))
    observed = al.ast_obs.copy()
    observed[10] += 10.
    args = (al.t_ast_yr, al.psi, al.plx_factor, observed, al.ast_err, library)
    kwargs = dict(L=np.array([52., 0., 0.]), U=np.array([130., 2*np.pi, .7]),
                  optimizer="periodogram_multistart_v2", return_mask=True)
    _, uncut = gm.fit_orbital_solution_nonlinear(*args, **kwargs)
    fit, keep = gm.fit_orbital_solution_nonlinear(*args, reject_outlier="clip", **kwargs)
    assert uncut.all() and not keep[10]
    assert fit[0] == pytest.approx(83., rel=.02)


@pytest.mark.parametrize("fixed", [{}, {1: 1040.}])
def test_same_basin_chi2_with_and_without_a_fixed_period(library, fixed):
    al, _, _ = compact_example((83., 1040.), (1.2, 2.4), (.2, .3))
    data = _FitData(al, None, None, 1, None, library)
    trial = (Orbit(82.99, .21), Orbit(1035., .29))
    fits = [_Problem(data, (), ((25., 1400.),)*2, (0, 1), (),
                     SearchOptions(backend=mode)).refine(trial, fixed_periods=fixed)
            for mode in ("python", "native")]
    assert all(fit.valid and fit.optimizer_success for fit in fits)
    assert data.n_native_refinements == 1
    assert fits[0].chi2 == pytest.approx(fits[1].chi2, abs=1e-8, rel=0.)
    if fixed:
        assert fits[1].orbits[1].period_days == fixed[1]

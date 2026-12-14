"""Bindings for the optional compiled variable-projection search."""

import ctypes

import numpy as np


P = ctypes.c_void_p
I = ctypes.c_int
F = ctypes.c_double


def _pointer(array):
    return None if array is None else P(array.ctypes.data)


def _bind(library, name, types):
    function = getattr(library, name)
    function.argtypes = types
    function.restype = I
    return function


def native_available(library):
    version = getattr(library, "gm3_orbit_backend_version", None)
    if version is None:
        return False
    version.argtypes, version.restype = [], I
    return version() == 1


def orbital_coordinates(orbits):
    period, eccentricity, epoch = np.array([
        (o.period_days, o.eccentricity, o.tp_days) for o in orbits
    ]).T
    phase = 2 * np.pi * np.remainder(epoch / period, 1.)
    return np.column_stack((np.log(period), eccentricity * np.cos(phase),
                            eccentricity * np.sin(phase)))


class NativeRows:
    """Shared times and weights for projected searches of a single source."""

    def __init__(self, library, data):
        self.n_al, self.n_rv = data.n_al, data.n_rv
        n = self.n_al + self.n_rv
        self.rows = np.zeros((4, n))
        self.rows[0] = 2 * np.pi * np.r_[data.t_al[data.mask], data.t_rv]
        self.sigma = data.sigma
        self.y = data.observed / self.sigma
        if self.n_al:
            self.rows[1, :self.n_al] = data.c[data.mask] / self.sigma[:self.n_al]
            self.rows[2, :self.n_al] = data.s[data.mask] / self.sigma[:self.n_al]
        self.rows[3, self.n_al:] = 1. / self.sigma[self.n_al:]
        self.grid = _bind(library, "gm3_orbit_grid", [I, I, I, I, P, P, P, I, P, P])
        self.profile = _bind(library, "gm3_orbit_profile", [I]*4 + [P]*9)
        self.refine = _bind(library, "gm3_orbit_refine", [I, I, I, I, P, P, P, P, P, P, P, F, I, P, P])

    def project(self, fixed, mode):
        """Remove any well-conditioned fixed design, including an orbit."""
        if not all(mode):
            return None
        n_fixed = fixed.shape[1]
        n_dynamic = sum(4 * bool(x & 1) + 2 * bool(x & 2) for x in mode)
        if self.y.size <= n_fixed + n_dynamic:
            return None
        a = fixed / self.sigma[:, None]
        norms = np.linalg.norm(a, axis=0)
        if not np.isfinite(a).all() or not np.isfinite(norms).all() or np.any(norms <= 0):
            return None
        u, s, _ = np.linalg.svd(a / norms, full_matrices=False)
        # The rank tolerance in the reference SVD is much smaller. Let that
        # solver decide when cancellation would degrade the projected design.
        if s.size and s[-1] < 1e-5 * s[0]:
            return None
        q = np.ascontiguousarray(u.T)
        y = np.ascontiguousarray(self.y - q.T @ (q @ self.y))
        return _Projection(self, mode, q, y)


class _Projection:
    def __init__(self, rows, mode, q, y):
        self.rows = rows
        self.mode = np.asarray(mode, dtype=np.intc)
        self.q, self.y = q, y
        self.base = (rows.n_al, rows.n_rv, len(q))
        self.arrays = tuple(map(_pointer, (q, y, rows.rows)))
        self.args = (*self.base, len(mode), _pointer(self.mode), *self.arrays)

    def grid(self, periods):
        assert len(self.mode) == 1
        periods = np.ascontiguousarray(periods, dtype=float)
        scores = np.full(periods.size, np.nan)
        self.rows.grid(*self.base, int(self.mode[0]), *self.arrays, len(periods),
                       _pointer(periods), _pointer(scores))
        return scores

    def profile(self, elements, *, jacobian=False, geometry=None, residual=False):
        elements = np.ascontiguousarray(elements, dtype=float)
        if geometry is not None:
            geometry = np.ascontiguousarray(geometry, dtype=float)
        score = F()
        residual = np.empty(self.y.size) if jacobian or residual else None
        n_coords = 3 if geometry is None else 5
        jac = np.empty((n_coords * len(self.mode), self.y.size)) if jacobian else None
        ok = self.rows.profile(*self.args, _pointer(elements), _pointer(geometry), ctypes.byref(score),
                               _pointer(residual), _pointer(jac))
        return (score.value, residual, jac) if ok else (np.nan, None, None)

    def refine(self, elements, bounds, eccentricity_max, budget):
        elements = np.array(elements, dtype=float, order="C", copy=True)
        lower, upper = np.ascontiguousarray(np.log(bounds).T)
        score = F()
        evaluations = I()
        ok = self.rows.refine(*self.args, _pointer(elements), _pointer(lower), _pointer(upper),
                              eccentricity_max, budget, ctypes.byref(score),
                              ctypes.byref(evaluations))
        return elements, score.value, evaluations.value, bool(ok)

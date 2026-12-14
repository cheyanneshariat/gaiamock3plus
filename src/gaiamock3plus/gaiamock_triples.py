"""Mutual inclinations and dynamical stability for two-orbit (triple) fits.

Mutual inclination J of two orbits with inclinations i_k and ascending nodes Omega_k:
    cos J = cos i1 cos i2 + sin i1 sin i2 cos(Omega1 - Omega2).
Astrometry alone does not tell which node is ascending, so each orbit's Omega is known modulo
pi and there are two solutions, J and J' (one node flipped). RVs of the moving star fix the
ascending node of the orbits they cover (assuming the photocentre is on that star's side);
when both orbits are fixed this way J is resolved. DR4 publishes both astrometric solutions'
nodes and a population-informed posterior for K2A0 systems (Segransan et al. 2026, Sect. 5.2,
draft, after Delisle 2026); this module gives the per-system values only.

Stability: Mardling & Aarseth (2001) criterion for a hierarchical triple,
    a_out (1 - e_out) / a_in > 2.8 [(1 + q_out)(1 + e_out) / sqrt(1 - e_out)]^(2/5) (1 - 0.3 J/pi),
q_out = m3 / m_in, J in radians. The ratio left/right > 1 means stable by this criterion. DR4's
hill_ratio uses the Hill criterion of Marchal & Bozis (1982); compare with the archive column.
"""

import numpy as np

from gaiamock3plus.gaiamock_light import joint_covariance


def angles_from_thiele_innes(a, b, f, g):
    """(a0, inclination_deg, node_deg in [0, 180), omega_deg) from Thiele-Innes constants; vectorised."""
    a, b, f, g = (np.asarray(x, float) for x in (a, b, f, g))
    plus = np.arctan2(b - f, a + g)
    minus = np.arctan2(-b - f, a - g)
    node = (plus - minus) / 2
    w = (plus + minus) / 2
    flip = node < 0
    node = np.where(flip, node + np.pi, node)
    w = np.where(flip, w + np.pi, w) % (2 * np.pi)
    k = (a * a + b * b + f * f + g * g) / 2
    j = a * g - b * f
    a0 = np.sqrt(k + np.sqrt(np.maximum(k * k - j * j, 0)))
    cos_i = np.clip(j / np.where(a0 > 0, a0 * a0, np.nan), -1, 1)
    return a0, np.degrees(np.arccos(cos_i)), np.degrees(node), np.degrees(w)


def mutual_inclinations(i1_deg, node1_deg, i2_deg, node2_deg):
    """The two mutual inclinations (deg): with the nodes as given, and with one node flipped by 180 deg."""
    i1, i2, n1, n2 = (np.radians(np.asarray(x, float)) for x in (i1_deg, i2_deg, node1_deg, node2_deg))
    c = np.cos(i1) * np.cos(i2)
    s = np.sin(i1) * np.sin(i2) * np.cos(n1 - n2)
    return np.degrees(np.arccos(np.clip(c + s, -1, 1))), np.degrees(np.arccos(np.clip(c - s, -1, 1)))


def mardling_aarseth_ratio(p_in_days, p_out_days, e_out, m_in_msun, m3_msun, mutual_inclination_deg=0.0):
    """Stability ratio of Mardling & Aarseth (2001); > 1 is stable. Masses in solar masses."""
    p_in, p_out, e, m_in, m3 = (np.asarray(x, float) for x in (p_in_days, p_out_days, e_out, m_in_msun, m3_msun))
    a_ratio = (p_out / p_in) ** (2 / 3) * ((m_in + m3) / m_in) ** (1 / 3)
    critical = 2.8 * ((1 + m3 / m_in) * (1 + e) / np.sqrt(1 - e)) ** 0.4 * (
        1 - 0.3 * np.radians(np.asarray(mutual_inclination_deg, float)) / np.pi)
    return a_ratio * (1 - e) / critical


def _orbit_samples(col, k):
    """Per-draw inclination and node (deg) of orbit k, and whether its node is RV-resolved."""
    if f"orbit{k}:A" in col:
        _, inc, node, _ = angles_from_thiele_innes(col[f"orbit{k}:A"], col[f"orbit{k}:B"],
                                                   col[f"orbit{k}:F"], col[f"orbit{k}:G"])
        return inc, node, False
    if f"orbit{k}:cos_inclination" in col:
        inc = np.degrees(np.arccos(np.clip(col[f"orbit{k}:cos_inclination"], -1, 1)))
        node = np.degrees(np.arctan2(col[f"orbit{k}:a_sin_node"], col[f"orbit{k}:a_cos_node"])) % 360
        return inc, node, True
    raise ValueError(f"orbit {k} has no astrometric geometry")


def mutual_inclination_from_fit(fit, astrometry, rv=None, *, orbits=(0, 1), n_draws=20000, rng=None,
                                c_funcs=None):
    """Mutual inclination of two fitted orbits with local-Gaussian uncertainties (all parameters free).

    Returns percentiles of J (nodes as fitted) and J' (one node flipped) and whether J is resolved
    (both nodes fixed by RVs). Not a posterior; no population prior.
    """
    cov = joint_covariance(fit, astrometry, rv, c_funcs=c_funcs)
    if not np.all(np.isfinite(cov["covariance"])):
        raise ValueError("the joint covariance is singular")
    rng = np.random.default_rng(2) if rng is None else rng
    draws = rng.multivariate_normal(cov["values"], cov["covariance"], size=n_draws, check_valid="ignore")
    col = {n: draws[:, i] for i, n in enumerate(cov["names"])}
    i1, n1, r1 = _orbit_samples(col, orbits[0])
    i2, n2, r2 = _orbit_samples(col, orbits[1])
    j, j_flip = mutual_inclinations(i1, n1, i2, n2)

    def pct(x):
        q = np.percentile(x, [16, 50, 84])
        return dict(median=float(q[1]), lo=float(q[0]), hi=float(q[2]))

    return dict(J_deg=pct(j), J_flipped_deg=pct(j_flip), resolved=bool(r1 and r2),
                inclinations_deg=(pct(i1), pct(i2)),
                note=("J resolved by RV-fixed nodes (photocentre assumed on the RV star's side)" if r1 and r2
                      else "two solutions: astrometry fixes each node only modulo 180 deg"),
                basis="local Gaussian of all parameters; not a posterior")

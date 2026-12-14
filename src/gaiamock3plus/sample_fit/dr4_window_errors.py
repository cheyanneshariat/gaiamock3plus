"""Empirical marginal prediction intervals for native Gaia DR4 AF window samples."""
import json
from pathlib import Path

import numpy as np

from .dr4_motion_psf import TEXP


BRIGHT_GATES = (0, 4, 7, 8, 9, 10, 11, 12)


def bright_interval_features(g, nu, gate, ac_rate):
    """Predictors for the isolated-star WC0 predictive error intervals."""
    colour = (nu - 1.45) / .2
    drift = abs(ac_rate) * TEXP[gate] / TEXP[0]
    return np.stack((np.ones_like(g), g - 10., colour, colour**2, drift,
                     *(gate == k for k in BRIGHT_GATES)), axis=-1)


class MotionPSFPixelIntervals:
    """Marginal predictive widths for full, unsaturated WC0 pixels."""

    def __init__(self, path=None):
        path = Path(path) if path else Path(__file__).resolve().parents[1] / "data/dr4_motion_pixel_intervals_v1.json"
        config = json.loads(path.read_text())
        if config["format_version"] != 1:
            raise ValueError("Unsupported motion PSF prediction interval format")
        self.support = config["support"]
        self.models = config["models"]

    def half_width(self, sigma_prediction, *, g_mag, nu_eff, gate, ac_rate, relative_peak,
                   coverage=.68, extrapolate=False):
        """Half-width in the units of sigma_prediction, including fitted flux and sky variance."""
        sg, g, nu, gt, ac, pk = np.broadcast_arrays(
            *map(lambda x: np.asarray(x, float), (sigma_prediction,g_mag,nu_eff,gate,ac_rate,relative_peak))
        )
        if (not np.isfinite(sg+g+nu+gt+ac+pk).all() or not np.isin(gt, BRIGHT_GATES).all()
                or (sg <= 0).any() or (nu <= 0).any() or not np.logical_and(pk >= 0, pk <= 1).all()):
            raise ValueError("Expected positive finite prediction noise, measured metadata and relative pixel response")
        if coverage not in (.68, .95):
            raise ValueError("Only central 68% and 95% intervals were calibrated")
        gt = gt.astype(int)
        for v in np.unique(gt):
            k = gt == v
            support = self.support.get(str(v))
            if support is None:
                raise ValueError("No uncertainty calibration for the requested gate")
            if extrapolate:
                continue
            hull = np.asarray(support["hull"])
            inside = (np.column_stack([g[k], nu[k]]) @ hull[:, :2].T + hull[:, 2] <= 1e-8).all()
            if not inside or (abs(ac[k]) > support["max_abs_ac_rate"]).any():
                raise ValueError("Outside the measured colour, magnitude or AC rate support for this gate")
        features = bright_interval_features(g, nu, gt, ac)
        zone = np.select([pk >= .1, pk >= .005], [0, 1], default=2)
        widths = np.empty(g.shape)
        for j in np.unique(zone):
            k = zone == j
            record = self.models[f"zone{j}_{coverage:g}"]
            widths[k] = sg[k] * record["development_factor"] * np.exp(
                features[k] @ np.asarray(record["log_coefficients"])
            )
        return widths


def dispersion(x, nu, kind, parameters):
    """Central residual scale; x is log relative charge and nu is in inverse micrometres."""
    x, nu = np.broadcast_arrays(np.asarray(x, float), np.asarray(nu, float))
    if kind == "formal":
        return np.ones_like(x)
    if kind == "constant":
        return np.full_like(x, np.exp(parameters[0]))
    if kind not in ("brightness", "brightness_colour", "fitted_brightness", "fitted_brightness_colour"):
        raise ValueError("Unknown DR4 dispersion law")
    power = parameters[1] if kind.startswith("fitted_") else 1.0
    colour = parameters[-1] * (nu - 1.45) / 0.2 if kind.endswith("_colour") else 0.0
    return np.sqrt(1 + np.exp(np.clip(parameters[0] + power * x + colour, -50, 50)))


class DR4WindowErrors:
    """The input baseline sigma includes photon, read and fitted-parameter prediction variance.

    For WC0 pass the gate, nominal source electrons for that detector, and the
    predicted pixel response as a fraction of the peak of the CCD window. The
    WC0 calibration fixes the supplied Gaia position. For WC1/WC2 supply the
    signed AL sample offset from the fitted centre for region-specific intervals.
    Arrays of observing quantities must be broadcast-compatible.
    """

    def __init__(self, window_class, path=None):
        if window_class not in ("wc0", "wc1", "wc2"):
            raise ValueError("Unknown window class")
        path = (
            Path(path)
            if path
            else Path(__file__).resolve().parents[1] / "data" / "dr4_window_errors_v1.json"
        )
        config = json.loads(path.read_text())
        if config["format_version"] != 1:
            raise ValueError("Unsupported DR4 window uncertainty format")
        self.wc = window_class
        self.models = config["models"][window_class]

    def _factors(self, g_mag, nu_eff, gate, source_electrons, relative_peak, offset_al_mas, extrapolate):
        if self.wc == "wc0":
            if (
                any(v is None for v in (gate, source_electrons, relative_peak))
                or offset_al_mas is not None
            ):
                raise ValueError(
                    "WC0 requires the actual gate, nominal charge and relative peak response"
                )
            g, nu, gt, charge, peak = np.broadcast_arrays(
                g_mag, nu_eff, gate, source_electrons, relative_peak
            )
            if not np.all(
                np.isfinite(charge) & (charge > 0) & np.isfinite(peak) & (peak >= 0) & (peak <= 1 + 1e-12)
            ):
                raise ValueError("Invalid charge or relative peak response")
            x = (np.log10(charge) - 5.5) * np.log(10.0)
            zone = np.select([peak >= 0.1, peak >= 0.005], ["core", "inner_wing"], default="outer_wing")
        else:
            g, nu, gt, offset = np.broadcast_arrays(
                g_mag,
                nu_eff,
                0 if gate is None else gate,
                0.0 if offset_al_mas is None else offset_al_mas,
            )
            if not (gt == 0).all() or source_electrons is not None or relative_peak is not None:
                raise ValueError("WC1/WC2 require ungated 1D windows")
            x = -0.4 * np.log(10.0) * (g - {"wc1": 14.5, "wc2": 17.5}[self.wc])
            if not np.isfinite(offset).all():
                raise ValueError("Expected finite AL offsets")
            zone = (
                np.full(g.shape, "all")
                if offset_al_mas is None
                else np.where(np.abs(offset) <= 1.5 * 58.933, "core", "wings")
            )
        if not np.all(np.isfinite(g) & np.isfinite(nu) & np.isfinite(gt) & (gt == np.floor(gt))):
            raise ValueError("Invalid magnitude, colour or gate")
        scale = np.empty(g.shape)
        tail = np.empty(g.shape)
        for reg in np.unique(zone):
            chosen = zone == reg
            model = self.models[str(reg)]
            scale[chosen] = dispersion(x[chosen], nu[chosen], model["formula"], model["parameters"])
            tail[chosen] = model["tail95"]
            for gate_value in np.unique(gt[chosen]):
                gs = chosen & (gt == gate_value)
                gate_id = int(gate_value)
                if gate_id not in model["gates"]:
                    raise ValueError("Uncalibrated gate")
                if extrapolate:
                    continue
                support = model["per_gate"].get(str(gate_id))
                if support is None:
                    raise ValueError("Insufficient measured support for this gate")
                eq = np.asarray(support["hull"])
                points = np.column_stack([g[gs], nu[gs]])
                inside = (points @ eq[:, :2].T + eq[:, 2] <= 1e-8).all(axis=1)
                if not inside.all():
                    raise ValueError("Outside measured colour-magnitude support for this gate")
                if self.wc == "wc0":
                    minimum, maximum = support["x_range"]
                    if np.any((x[gs] < minimum - 1e-8) | (x[gs] > maximum + 1e-8)):
                        raise ValueError("Outside measured source-charge support for this gate")
        return scale, tail

    def half_width(
        self,
        sigma_prediction,
        g_mag,
        nu_eff,
        *,
        coverage=0.68,
        gate=None,
        source_electrons=None,
        relative_peak=None,
        offset_al_mas=None,
        extrapolate=False
    ):
        """Half-width in the input units; 68% uses the central scale, 95% uses observed tails."""
        sd = np.asarray(sigma_prediction, float)
        if not np.isfinite(sd).all() or (sd <= 0).any():
            raise ValueError("Expected positive finite prediction errors")
        k, tail = self._factors(
            g_mag, nu_eff, gate, source_electrons, relative_peak, offset_al_mas, extrapolate
        )
        if coverage == 0.68:
            return sd * k
        if coverage == 0.95:
            return sd * k * tail
        raise ValueError("Only central 68% and 95% intervals were calibrated")

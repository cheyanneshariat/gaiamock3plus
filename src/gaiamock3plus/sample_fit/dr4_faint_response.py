"""Opt-in empirical single-star response for Gaia DR4 WC1 and WC2 windows."""
from pathlib import Path

import numpy as np

from .dr4_line_response import DetectorLines, DetectorLineLSF, interpolate, phase_normalize

DATA = Path(__file__).resolve().parents[1] / "data/dr4_faint_20261205"
_FROZEN = object()

LAYERS = ("colour_g", "focal_plane", "device", "ac", "ac_device")
STAGES = {
    "baseline": (),
    "colour_g": ("colour_g",),
    "focal_plane": ("colour_g", "focal_plane", "device"),
    "ac": LAYERS[:-1],
    "ac_device": LAYERS,
}



def _measured_values(values, name):
    a = np.ma.asarray(values, dtype=float)
    if np.ma.getmaskarray(a).any() or not np.isfinite(a.data).all():
        raise ValueError(f"Supply finite unmasked {name}")
    return np.asarray(a)


def metadata_arrays(row, ccd, fov, year, mu, nu, g, ac_offset=0., rate=0.):
    keys = ("row", "ccd", "fov", "year", "mu", "nu", "g", "ac_offset", "rate")
    values = np.broadcast_arrays(row, ccd, fov, year, mu, nu, g, ac_offset, rate)
    return {key: np.asarray(value).ravel() for key, value in zip(keys, values)}


def group_index(name, meta):
    fov = meta["fov"].astype(int) - 1
    if name in ("device", "ac_device"):
        return (meta["row"].astype(int) - 1) * 16 + (meta["ccd"].astype(int) - 2) * 2 + fov
    return fov


def covariates(name, q, reference_g, bounds):
    lo, hi = bounds
    colour = (np.clip(q["nu"], lo[1], hi[1]) - 1.43) / 0.2
    mag = (np.clip(q["g"], lo[0], hi[0]) - reference_g) / 1.5
    ac_col = np.clip((q["mu"] - 983) / 983, -1.1, 1.1)
    one = np.ones(len(colour))
    if name == "colour_g":
        return np.column_stack([one, colour, colour**2, mag, mag**2, colour * mag])
    if name == "device":
        return np.column_stack([one, colour, ac_col])
    if name == "focal_plane":
        year = np.clip(q["year"], lo[2], hi[2])
        knots = np.arange(2014.5, 2020.51, .75)
        weight = np.maximum(1. - np.abs(year[:, None] - knots[None, :]) / .75, 0.)
        return np.column_stack([ac_col, ac_col**2 - .3, colour * ac_col,
                                weight[:, 1:]])
    if name in ("ac", "ac_device"):
        # The finite window can change its LSF with AC location. A constant
        # common reference corresponds to a source at the window center.
        if not np.isfinite(q["ac_offset"]).all() or not np.isfinite(q["rate"]).all():
            raise ValueError("Active AC terms require explicit finite source offsets and native scan rates")
        offset = q["ac_offset"].clip(-.6, .6) / .3
        if name == "ac_device":
            return offset[:, None]
        rate = q["rate"].clip(-1.25, 1.25)
        return np.column_stack([offset, offset**2, rate, np.abs(rate), offset * rate, rate * ac_col])
    raise ValueError(f"Unknown LSF term {name}")


class FaintLineResponse:
    """Pixel-integrated profile tabulated versus native AL offset in mas.

    Instantiate for the *recorded* WC1 or WC2 and provide actual detector
    geometry. Stages with AC terms require explicit offsets and scan rates.
    All supported windows are ungated, nominal wide geometry AF2–AF9.
    """

    window = "1d"

    def __init__(self, wc, fit_path=_FROZEN, *, reference_dir=None):
        if wc not in ("wc1", "wc2"):
            raise ValueError("Expected 'wc1' or 'wc2'")
        self.wc = wc
        self.n_samples = 18 if wc == "wc1" else 12
        self.reference_g = 14.5 if wc == "wc1" else 17.5
        reference = DATA if reference_dir is None else Path(reference_dir)
        self.reference_dir = reference
        if fit_path is _FROZEN:
            fit_path = reference / f"{wc}_faint_lsf.npz"
        self.base = DetectorLines(wc, reference / "bright_al.npz", reference / (wc + ".npz"))
        self.grid = self.base.grid
        self.fit_path = fit_path
        self.corrections = {}
        self.stage = "baseline"
        self.donor = None
        self.bounds = np.array([[13, 1.1, 2014.7], [19, 1.9, 2020.1]], dtype=float)
        if fit_path is not None:
            with np.load(fit_path, allow_pickle=False) as z:
                if z["window_class"].item() != wc or not np.array_equal(z["grid"], self.grid):
                    raise ValueError("Fitted correction has a different window class or sample grid")
                self.corrections = {name: z[name] for name in LAYERS if name in z.files}
                self.bounds = z["bounds"]
                self.stage = str(z["stage"].item())
            if self.stage == "wc1_transfer":
                if self.wc != "wc2":
                    raise ValueError("The WC1 response can only be transferred to WC2")
                self.donor = FaintLineResponse("wc1", Path(fit_path).with_name("wc1_faint_lsf.npz"),
                                              reference_dir=reference)

    def requires_ac_geometry(self, stage=None):
        choice = self.stage if stage is None else stage
        if choice == "wc1_transfer":
            return self.donor.requires_ac_geometry()
        return "ac" in STAGES[choice]

    def curves(self, *, row, ccd, fov, year, mu, nu, g, ac_offset=None, rate=None, gate=0, stage=None):
        if np.any(np.asarray(gate) != 0):
            raise ValueError("There is no calibrated gated WC1/WC2 response")
        nu = _measured_values(nu, "effective wavenumbers")
        g = _measured_values(g, "apparent magnitudes")
        if np.any(nu <= 0.):
            raise ValueError("Effective wavenumbers must be positive")
        if self.requires_ac_geometry(stage):
            if ac_offset is None or rate is None:
                raise ValueError("Supply AC offsets and scan rates for this profile")
            ac_offset = _measured_values(ac_offset, "AC offsets")
            rate = _measured_values(rate, "native AC scan rates")
        q = metadata_arrays(row, ccd, fov, year, mu, nu, g,
                            0. if ac_offset is None else ac_offset, 0. if rate is None else rate)
        base = self.base.curves(**{name: q[name] for name in ("row", "ccd", "fov", "year", "mu", "nu", "g")})
        return self.correct(base, q, stage)

    def correct(self, base, q, stage=None):
        """Internal method for reusing known base curves in an iterative shape fit."""
        stage = self.stage if stage is None else stage
        if stage == "wc1_transfer":
            return self.donor.curves(**q)
        profile = base.copy()
        for name in STAGES[stage]:
            if name in self.corrections:
                features = covariates(name, q, self.reference_g, self.bounds)
                index = group_index(name, q)
                profile += np.einsum("ni,nij->nj", features, self.corrections[name][index])
        return phase_normalize(profile)

    def evaluate(self, x, **metadata):
        """Fraction of total AL source flux in each sample. Keep native AL crop losses."""
        x = np.atleast_2d(np.asarray(x, dtype=float))
        h = self.curves(**metadata)
        if h.shape[0] == 1 and x.shape[0] > 1:
            h = np.broadcast_to(h, (len(x), h.shape[1]))
        if len(h) != len(x):
            raise ValueError("Metadata and sample offsets have different numbers of exposures")
        return interpolate(self.grid, h, x)

    def expected_counts(self, pixel_al, optical_al, flux_e, sky_e, **metadata):
        """Expected native samples using a supplied optical AL position in mas."""
        x = np.atleast_2d(np.asarray(pixel_al, dtype=float))
        flux, sky, c = (np.broadcast_to(value, (len(x),)) for value in (flux_e, sky_e, optical_al))
        if x.shape[1] != self.n_samples or not np.isfinite(x).all() or not np.isfinite(c).all():
            raise ValueError("Expected one native window and position per observation")
        if not np.isfinite(flux + sky).all() or np.any((flux < 0) | (sky < 0)):
            raise ValueError("Flux and sky must be finite nonnegative electrons")
        return flux[:, None] * self.evaluate(x - c[:, None], **metadata) + sky[:, None]

    def attach(self, data, detector, colours, magnitudes):
        """Attach optical profiles with fixed, explicitly sourced AC geometry.

        If AC terms are active, give fixed offset for each component from a
        geometry determined before fitting or opening held-out data.
        Trial-dependent footprint throughput is handled by the scene evaluator.
        """
        colours = _measured_values(colours, "component effective wavenumbers")
        magnitudes = _measured_values(magnitudes, "component apparent magnitudes")
        if colours.shape != (2,) or np.any(colours <= 0.):
            raise ValueError("Supply two positive component effective wavenumbers")
        if magnitudes.shape != (2,):
            raise ValueError("Supply two component apparent magnitudes")
        if not self.requires_ac_geometry():
            return DetectorLineLSF.attach(self, data, detector, colours, magnitudes)
        provenance = detector.get("ac_geometry_provenance")
        if not isinstance(provenance, str) or not provenance.strip():
            raise ValueError("Supply the provenance of the fixed training-only component AC geometry")
        if "ac_offset" not in detector or not {"rate", "ac_rate"}.intersection(detector):
            raise ValueError("Supply fixed component AC offsets and the native AC scan rate")
        rate_value = detector["ac_rate"] if "ac_rate" in detector else detector["rate"]
        rate_value = _measured_values(rate_value, "native per-CCD AC scan rates")
        ac = _measured_values(detector["ac_offset"], "component AC offsets")
        from .dr4_psf import _instrument

        if data.get("window", "1d") != "1d" or data["x"].shape[-1] != self.n_samples:
            raise ValueError("Window dimensions must match the line profile")
        if not {"row", "ccd", "fov", "mu", "gate"} <= detector.keys():
            raise ValueError("Supply the actual detector row, AF strip, field, AC column and gate")
        det = _instrument(detector, data["t"], "1d")
        if det.shape != data["x"].shape[:2]:
            raise ValueError("Detector dimensions do not match the windows")

        def per_ccd(value):
            a = np.asarray(value)
            if a.ndim == 1:
                a = a[:, None]
            return np.broadcast_to(a, det.shape).ravel()

        if ac.shape != (*det.shape, 2):
            raise ValueError("AC offsets must be finite epoch-by-CCD values for each component")
        offsets = [per_ccd(ac[..., i]) for i in range(2)]
        rate = per_ccd(rate_value)
        geometry = {key: det[key].ravel() for key in ("row", "ccd", "fov", "year", "mu", "gate")}
        n = det.size
        curves = np.empty((n, 2, len(self.grid)), dtype=np.float32)
        for i in range(2):
            for start in range(0, n, 256):
                sl = slice(start, start + 256)
                kw = {key: a[sl] for key, a in geometry.items()}
                curves[sl,i] = self.curves(**kw, ac_offset=offsets[i][sl], rate=rate[sl],
                                           nu=colours[i], g=magnitudes[i])
        return dict(data, dr4_line_response=self,
                    dr4_line_curves=curves.reshape(*det.shape, 2, len(self.grid)),
                    dr4_instrument=det, fov=det["fov"][:,0], nu=tuple(colours),
                    dr4_component_g=tuple(magnitudes),
                    dr4_line_ac_geometry=dict(provenance=provenance, fixed_through_fit=True))

    def in_marginal_range(self, g, nu, year):
        """Return marginal feature support. See the cell ledger for joint support."""
        a = np.stack(np.broadcast_arrays(g, nu, year), axis=-1)
        return ((a >= self.bounds[0]) & (a <= self.bounds[1])).all(axis=-1)

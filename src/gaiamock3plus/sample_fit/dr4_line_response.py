"""Measured, pixel-integrated 1D responses on Gaia's ungated AF2–AF9 CCDs."""
from pathlib import Path

import numpy as np

PITCH = 58.933


def phase_normalize(curves):
    curves = np.maximum(curves, 0).copy()
    for phase in range(16):
        block = curves[:, phase::16]
        block /= np.maximum(block.sum(axis=1, keepdims=True), 1e-20)
    return curves


def interpolate(grid, curves, x):
    x = np.asarray(x, dtype=float)
    index = (x - grid[0]) / (grid[1] - grid[0])
    left = np.clip(np.floor(index).astype(int), 0, len(grid) - 2)
    weight = np.clip(index - left, 0, 1)
    active = (x >= grid[0]) & (x <= grid[-1])
    return active * (
        (1 - weight) * np.take_along_axis(curves, left, axis=1)
        + weight * np.take_along_axis(curves, left + 1, axis=1)
    )


def features(nu, g, ref_mag):
    return np.column_stack([np.ones_like(nu), (nu - 1.45) / 0.2, (g - ref_mag) / 1.2])


class DetectorLines:
    """One normalized response per observation. Pass pixel offsets relative to the star in mas."""

    def __init__(self, wc, bright, corrections=None):
        if wc not in ("wc1", "wc2"):
            raise ValueError("Expected wc1 or wc2")
        self.wc = wc
        self.ref_mag = {"wc1": 14.6, "wc2": 17.7}[wc]
        with np.load(bright, allow_pickle=False) as z:
            self.grid = z["along_grid"]
            self.along = z["along"]
            self.trained = z["n_train"] > 0
        self.correction = np.zeros((2, 3, len(self.grid)))
        self.bounds = None
        if corrections is not None:
            with np.load(corrections, allow_pickle=False) as z:
                if z["window_class"].item() != wc or not np.array_equal(self.grid, z["grid"]):
                    raise ValueError("Wrong grid or window class")
                self.correction = z["correction"]
                self.bounds = z["bounds"]

    def curves(self, *, row, ccd, fov, year, mu, nu, g, correction=True, magnitude=True):
        row, ccd, fov, year, mu, nu, g = [
            a.ravel() for a in np.broadcast_arrays(row, ccd, fov, year, mu, nu, g)
        ]
        if not np.isfinite(np.stack((row, ccd, fov, year, mu, nu, g))).all():
            raise ValueError("Missing detector, epoch, magnitude or colour")
        if not (
            np.isin(row, np.arange(1, 8)).all()
            and np.isin(ccd, np.arange(2, 10)).all()
            and np.isin(fov, [1, 2]).all()
        ):
            raise ValueError("Unsupported CCD or field")
        unit = ((row.astype(int) - 1) * 8 + ccd.astype(int) - 2) * 2 + fov.astype(int) - 1
        if not self.trained[unit].all():
            raise ValueError("CCD does not exist")
        cov = np.column_stack(
            [
                np.ones(len(unit)),
                np.clip((nu - 1.45) / 0.15, -3, 3),
                np.clip((mu - 983) / 600, -3, 3),
                year < 2016.0,
                (year >= 2016.0) & (year < 2017.5),
                year >= 2019.0,
                np.ones(len(unit)),
                np.zeros(len(unit)),
            ]
        )
        base = phase_normalize(np.einsum("ni,nij->nj", cov, self.along[unit]))
        if not correction:
            return base
        g_fit, nu_fit = g, nu
        if self.bounds is not None:
            g_fit = np.clip(g, *self.bounds[0])
            nu_fit = np.clip(nu, *self.bounds[1])
        fx = features(nu_fit, g_fit, self.ref_mag)
        if not magnitude:
            fx[:, 2] = 0.0
        addition = np.einsum("ni,nij->nj", fx, self.correction[fov.astype(int) - 1])
        return phase_normalize(base + addition)

    def evaluate(self, x, **metadata):
        return interpolate(self.grid, self.curves(**metadata), x)


class DetectorLineLSF(DetectorLines):
    """Frozen 18- or 12-sample response. Each observation uses its own ungated AF detector."""

    window = "1d"

    def __init__(self, wc, *, version=1):
        data = Path(__file__).resolve().parents[1] / "data"
        if version not in (1, 2):
            raise ValueError("Unknown detector LSF calibration version")
        # The expanded WC1 colour fit tied the first calibration on development stars.
        table_version = 1 if wc == "wc1" else version
        super().__init__(
            wc, data / "dr4_bright_psf_v1.npz", data / f"dr4_{wc}_detector_lsf_v{table_version}.npz"
        )
        self.version = version
        self.n_samples = {"wc1": 18, "wc2": 12}[wc]

    def unmasked_centroid_pull(
        self,
        al_separation_mas,
        *,
        primary_g,
        primary_nu,
        companion_nu,
        flux_ratio,
        source_electrons,
        background_e,
        row,
        ccd,
        fov,
        year,
        mu,
        phases=None,
        read_noise_e=4.4,
    ):
        """Noiseless centroid bias (mas) after fitting the two-star window with the primary LSF.

        Output axes are signed separation then subpixel phase. The G-band flux ratio
        is companion over primary. Both components have the same AC transmission.
        Gaia masking and peak assignment are separate.
        The single-star flux, constant background and along-scan centre are fitted.
        """
        if not all(
            np.isscalar(v) and np.isfinite(v)
            for v in (
                primary_g,
                primary_nu,
                companion_nu,
                flux_ratio,
                source_electrons,
                background_e,
                row,
                ccd,
                fov,
                year,
                mu,
                read_noise_e,
            )
        ):
            raise ValueError("Supply finite scalar component and detector parameters")
        if not (0 <= flux_ratio < 1 and source_electrons > 0 and background_e >= 0 and read_noise_e > 0):
            raise ValueError("Expected a fainter companion and physical electron counts")
        sep = np.atleast_1d(np.asarray(al_separation_mas, float))
        phases = (
            (np.arange(16) + 0.5) / 16 - 0.5
            if phases is None
            else np.atleast_1d(np.asarray(phases, float))
        )
        if (
            sep.ndim != 1
            or phases.ndim != 1
            or not len(sep)
            or not len(phases)
            or not np.isfinite(sep).all()
            or not np.all((phases >= -0.5) & (phases <= 0.5))
        ):
            raise ValueError("Expected finite separations and fractional phases between -0.5 and 0.5")
        if flux_ratio == 0:
            return np.zeros((len(sep), len(phases)))
        ctx = dict(row=row, ccd=ccd, fov=fov, year=year, mu=mu)
        pri = self.curves(**ctx, g=primary_g, nu=primary_nu)[0]
        sec = self.curves(**ctx, g=primary_g - 2.5 * np.log10(flux_ratio), nu=companion_nu)[0]
        phase_grid = (np.arange(self.n_samples) - (self.n_samples - 1) / 2 + phases[:, None]) * PITCH

        def sample(curve, x):
            return np.interp(x, self.grid, curve, left=0.0, right=0.0)

        primary = sample(pri, phase_grid)
        output = np.empty((len(sep), len(phases)))
        for i, separation in enumerate(sep):
            y = (
                source_electrons * (primary + flux_ratio * sample(sec, phase_grid - separation))
                + background_e
            )
            weight = 1 / (np.maximum(y, background_e) + read_noise_e**2)
            total = weight.sum(1)
            ym = (weight * y).sum(1) / total

            def cost(centre):
                h = sample(pri, phase_grid - centre[:, None])
                hm = (weight * h).sum(1) / total
                dh = h - hm[:, None]
                f = np.maximum(
                    0.0,
                    (weight * dh * (y - ym[:, None])).sum(1)
                    / np.maximum((weight * dh**2).sum(1), 1.0e-30),
                )
                return (weight * ((y - ym[:, None]) - f[:, None] * dh) ** 2).sum(1)

            # Find the lowest sampled minimum across the window. Resolve equal costs
            # toward the primary by testing small absolute displacements first.
            trial = np.arange(-self.n_samples * 2, self.n_samples * 2 + 1) * PITCH / 4
            trial = trial[np.argsort(abs(trial), kind="stable")]
            coarse = np.column_stack([cost(np.full(len(phases), v)) for v in trial])
            centre = trial[np.argmin(coarse, axis=1)]
            lo, hi = centre - PITCH / 4, centre + PITCH / 4
            for _ in range(32):
                left = (2 * lo + hi) / 3
                right = (lo + 2 * hi) / 3
                keep = cost(left) <= cost(right)
                lo, hi = np.where(keep, lo, left), np.where(keep, right, hi)
            output[i] = (lo + hi) / 2
        return output

    def attach(self, data, detector, colours, magnitudes):
        """Attach to a 1D observation dictionary. Supply electron weights separately."""
        from gaiamock3plus.sample_fit.dr4_psf import _instrument

        if data.get("window", "1d") != "1d" or data["x"].shape[-1] != self.n_samples:
            raise ValueError("Window dimensions must match the line profile")
        if not {"row", "ccd", "fov", "mu", "gate"} <= detector.keys():
            raise ValueError("Supply the actual detector row, AF strip, field, AC coordinate and gate")
        det = _instrument(detector, data["t"], "1d")
        if det.shape != data["x"].shape[:2]:
            raise ValueError("Detector dimensions must match the windows")
        colours = np.ma.asarray(colours, dtype=float).filled(np.nan)
        if colours.shape != (2,) or not np.isfinite(colours).all() or np.any(colours <= 0):
            raise ValueError("Supply two positive finite effective wavenumbers for the component LSFs")
        magnitudes = np.ma.asarray(magnitudes, dtype=float).filled(np.nan)
        if magnitudes.shape != (2,) or not np.isfinite(magnitudes).all():
            raise ValueError("Supply two finite component reference G magnitudes")
        curves = np.empty((*det.shape, 2, len(self.grid)), dtype=np.float32)
        flat = det.ravel()
        for star in (0, 1):
            output = curves.reshape(-1, 2, len(self.grid))[:, star, :]
            for start in range(0, len(flat), 256):
                arm = flat[start : start + 256]
                kw = {key: arm[key] for key in ("row", "ccd", "fov", "year", "mu")}
                output[start : start + len(arm)] = self.curves(**kw, nu=colours[star], g=magnitudes[star])
        return dict(
            data,
            dr4_line_response=self,
            dr4_line_curves=curves,
            dr4_instrument=det,
            fov=det["fov"][:, 0],
            nu=tuple(colours),
            dr4_component_g=tuple(magnitudes),
        )


def line_profile(data, x, u, star, fov=None):
    """Direct per-CCD evaluation or an exposure-averaged seed for the coarse scene search."""
    response = data["dr4_line_response"]
    curves = data["dr4_line_curves"][:, :, star, :]
    offsets = np.asarray(x - u, dtype=float)
    if fov is not None:
        rows = data["fov"] == fov
        pool = curves[rows] if rows.any() else curves
        return np.interp(offsets, response.grid, pool.mean(axis=(0, 1)), left=0, right=0)
    if offsets.ndim != 3 or offsets.shape[:2] != curves.shape[:2]:
        raise ValueError("A line profile needs the AL pixel centres for the selected CCDs")
    shape = offsets.shape
    return interpolate(
        response.grid, curves.reshape(-1, len(response.grid)), offsets.reshape(-1, shape[-1])
    ).reshape(shape)

"""Empirical, pixel-integrated DR4 responses. Pixel positions and offsets are in mas."""
from pathlib import Path
import numpy as np

AL_PITCH = 58.933
AC_PITCH = 176.8
DATA = Path(__file__).resolve().parents[1] / "data"


class BrightWindowPSF:
    """WC0 AF2–9, including the dependence of across-scan light on along-scan offset.

    Load a frozen calibration with BrightWindowPSF(path). evaluate() takes matching
    (n_windows, ...samples) arrays of signed pixel-centre offsets relative to a
    component. Instrument quantities are scalar or length n_windows. Returned values
    are unit-flux pixel weights. Cropping or moving the source changes enclosed flux.
    """

    window = "2d"
    n_samples = 18

    def __init__(self, path=None):
        path = DATA / "dr4_bright_psf_v1.npz" if path is None else path
        with np.load(Path(path), allow_pickle=False) as z:
            if int(z["format_version"]) != 1:
                raise ValueError("Unsupported DR4 PSF calibration format")
            for k in (
                "along",
                "along_grid",
                "conditional",
                "al_pixels",
                "ac_pixels",
                "colour_nodes",
                "mag_residual_nodes",
                "gates",
                "gate_g",
                "n_train",
                "support",
                "train_nu",
                "train_g",
                "year_range",
            ):
                setattr(self, k, z[k])
            if "flux_logzero" in z:
                self.flux_logzero = z["flux_logzero"]
            self.use_magnitude = bool(z["use_magnitude"]) if "use_magnitude" in z else True
        self.gate_centres = np.full(16, np.nan)
        self.gate_centres[self.gates] = self.gate_g
        self.marginal = np.empty(self.conditional.shape[:-1], dtype=np.float32)
        # Same fitted joint profile marginalized at the reference epoch and AC position.
        for j, gate in enumerate((0, 4, 12, -1)):
            for c, nu in enumerate(self.colour_nodes):
                cov = np.array([1, np.clip((nu - 1.45) / 0.15, -3, 3), 0, 0, 0, 0, gate == 0, gate == 12])
                al = np.maximum(0, np.einsum("uif,i->uf", self.along, cov))
                weights = np.array([np.interp(self.al_pixels * AL_PITCH, self.along_grid, a) for a in al])
                weights /= np.maximum(weights.sum(1, keepdims=True), 1e-20)
                self.marginal[:, j, c] = np.einsum("umzx,ux->umz", self.conditional[:, j, c], weights)

    def attach(self, data, detector, colours, magnitudes):
        """Attach the response to existing WC0 samples and actual CCD metadata."""
        counts = np.asarray(data["counts"])
        if counts.ndim != 4 or counts.shape[-2:] != (12, self.n_samples) or data.get("window") != "2d":
            raise ValueError("The WC0 PSF needs full 12 by 18 CCD stamps")
        colours, magnitudes = np.asarray(colours, float), np.asarray(magnitudes, float)
        if (colours.shape != (2,) or magnitudes.shape != (2,) or not np.isfinite(colours + magnitudes).all()
                or (colours <= 0).any()):
            raise ValueError("Supply two positive finite component wavenumbers and finite G magnitudes")
        instrument = _instrument(detector, data["t"], self.window)
        if instrument.shape != counts.shape[:2]:
            raise ValueError("CCD metadata and observed stamps must describe the same windows")
        if getattr(self, "requires_ac_rate", False) and "ac_rate" not in instrument.dtype.names:
            raise ValueError("The motion-dependent PSF needs the measured AC rate in pixels per second")
        result = dict(data, dr4_response=self, dr4_instrument=instrument,
                      fov=instrument["fov"][:, 0], nu=tuple(colours),
                      dr4_component_g=tuple(magnitudes))
        check_native_pixel_grid(result)
        return result

    def evaluate(
        self, al, ac, *, row, ccd, fov, gate, mu, year, nu, g_mag, separable=False, magnitude_term=None
    ):
        """row 1–7; ccd 2–9; fov 1/2; gate is the actual exposure gate, mu the AC pixel.

        Continuous colour and within-gate brightness are bounded at the fitted
        nodes. This empirical continuation does not establish performance outside
        the local ranges recorded in support[unit, gate]. Missing detectors
        and uncalibrated gates are rejected. year is a Julian year.
        """
        x, z = np.broadcast_arrays(np.asarray(al, float), np.asarray(ac, float))
        if x.ndim < 2:
            raise ValueError("Expected (n_windows, ...samples) pixel offsets")
        shape = x.shape
        n = shape[0]
        x = x.reshape(n, -1)
        z = z.reshape(n, -1)

        def vector(v):
            return np.broadcast_to(np.asarray(v), (n,))

        row, ccd, fov, gate = [vector(v) for v in (row, ccd, fov, gate)]
        if any(not np.all(np.isfinite(v) & (v == np.floor(v))) for v in (row, ccd, fov, gate)):
            raise ValueError("Detector IDs and gates must be finite integers")
        row, ccd, fov, gate = [v.astype(int) for v in (row, ccd, fov, gate)]
        if not (
            np.isin(row, np.arange(1, 8)).all()
            and np.isin(ccd, np.arange(2, 10)).all()
            and np.isin(fov, [1, 2]).all()
            and np.isin(gate, self.gates).all()
        ):
            raise ValueError("Uncalibrated AF detector, field or gate")
        unit = ((row - 1) * 8 + ccd - 2) * 2 + fov - 1
        if np.any(self.n_train[unit] == 0) or np.any(~np.isfinite(self.support[unit, gate, 0])):
            raise ValueError("No training windows for this AF detector and gate")
        nu, mu, year, g_mag = [vector(v) for v in (nu, mu, year, g_mag)]
        if (
            not np.isfinite(nu + mu + year + g_mag).all()
            or not np.isfinite(x).all()
            or not np.isfinite(z).all()
        ):
            raise ValueError("Profile coordinates and covariates must be finite")
        gi = np.select([gate == 0, gate == 4, gate == 12], [0, 1, 2], default=3)
        cov = np.column_stack(
            [
                np.ones(n),
                np.clip((nu - 1.45) / 0.15, -3, 3),
                np.clip((mu - 983) / 600, -3, 3),
                year < 2016.0,
                (year >= 2016.0) & (year < 2017.5),
                year >= 2019.0,
                gate == 0,
                gate == 12,
            ]
        )
        al_curve = np.maximum(0.0, np.einsum("ni,nij->nj", cov, self.along[unit]))
        # Conserve flux for every subpixel phase before cropping to a CCD window.
        for phase in range(16):
            part = al_curve[:, phase::16]
            part /= np.maximum(part.sum(axis=1, keepdims=True), 1e-20)
        u = np.arange(n)[:, None]

        def indices(axis, delta):
            at = (delta - axis[0]) / (axis[1] - axis[0])
            i = np.clip(np.floor(at), 0, len(axis) - 2).astype(np.intp)
            return i, np.clip(at - i, 0, 1), (at >= 0) & (at <= len(axis) - 1)

        ai, aw, ok = indices(self.along_grid, x)
        A = ((1 - aw) * al_curve[u, ai] + aw * al_curve[u, ai + 1]) * ok
        ix, fx, inside_x = indices(self.al_pixels, x / AL_PITCH)
        iz, fz, inside_z = indices(self.ac_pixels, z / AC_PITCH)
        frac_n = np.clip((nu - self.colour_nodes[0]) / np.ptp(self.colour_nodes), 0, 1)
        dm = g_mag - self.gate_centres[gate]
        if not (self.use_magnitude if magnitude_term is None else magnitude_term):
            dm = np.zeros(n)
        frac_m = np.clip((dm - self.mag_residual_nodes[0]) / np.ptp(self.mag_residual_nodes), 0, 1)
        C = np.zeros_like(x)
        unit = unit[:, None]
        gi = gi[:, None]
        for c, cn in enumerate((1 - frac_n, frac_n)):
            for m, cm in enumerate((1 - frac_m, frac_m)):
                weights = (cn * cm)[:, None]
                if separable:
                    t = self.marginal
                    section = (1 - fz) * t[unit, gi, c, m, iz] + fz * t[unit, gi, c, m, iz + 1]
                else:
                    t = self.conditional
                    section = (1 - fz) * (
                        (1 - fx) * t[unit, gi, c, m, iz, ix] + fx * t[unit, gi, c, m, iz, ix + 1]
                    ) + fz * (
                        (1 - fx) * t[unit, gi, c, m, iz + 1, ix] + fx * t[unit, gi, c, m, iz + 1, ix + 1]
                    )
                C += weights * section
        # At the extreme AL edges hold the last conditional AC profile fixed;
        # the along-scan spline supplies the wing amplitude up to its own support.
        return (A * C * inside_z).reshape(shape)


class LineWindowLSF:
    """Empirical effective line profile for ungated 18- or 12-sample windows."""

    window = "1d"

    def __init__(self, window_class, path=None):
        path = DATA / "dr4_line_profiles_v1.npz" if path is None else path
        if window_class not in ("wc1", "wc2"):
            raise ValueError("Expected wc1 or wc2")
        with np.load(path, allow_pickle=False) as z:
            self.grid = z[window_class + "_grid"]
            self.profiles = z[window_class + "_profiles"]
            self.colours = z[window_class + "_nu"]
            self.colour_limits = z[window_class + "_limits"]
        self.n_samples = {"wc1": 18, "wc2": 12}[window_class]

    def evaluate(self, al, *, fov, nu):
        x = np.asarray(al, float)
        n = len(x)
        shape = x.shape
        x = x.reshape(n, -1)
        field = np.broadcast_to(fov, (n,))
        colour = np.broadcast_to(nu, (n,))
        if not np.isin(field, (1, 2)).all() or not np.isfinite(x).all() or not np.isfinite(colour).all():
            raise ValueError("Invalid field, pixel coordinates or colour")
        if np.any((colour < self.colour_limits[0]) | (colour > self.colour_limits[1])):
            raise ValueError("Colour is outside this measured line-profile calibration")
        out = np.empty_like(x)
        for i in range(n):
            rows = self.profiles[int(field[i]) - 1]
            if len(self.colours) > 1:
                j = np.clip(np.searchsorted(self.colours, colour[i]) - 1, 0, len(self.colours) - 2)
                w = np.clip((colour[i] - self.colours[j]) / (self.colours[j + 1] - self.colours[j]), 0, 1)
                profile = (1 - w) * rows[j] + w * rows[j + 1]
            else:
                profile = rows[0]
            out[i] = np.interp(x[i], self.grid, profile, left=0.0, right=0.0)
        return out.reshape(shape)


def _instrument(detector, t, window):
    """One structured record per epoch/CCD, so held-out slices preserve the geometry."""
    t = np.asarray(t)
    if detector is None or "fov" not in detector:
        raise ValueError("Supply the actual Gaia field of view for the empirical response")
    ccd = np.asarray(detector.get("ccd", np.arange(2, 10)))
    if ccd.ndim == 0:
        ccd = ccd.reshape(1, 1)
    if ccd.ndim == 1:
        ccd = ccd[None, :]
    if ccd.ndim != 2:
        raise ValueError("ccd must give AF strips along the last axis")
    shape = (len(t), ccd.shape[1])
    float_fields = ["mu", "year"]
    if "ac_rate" in detector:
        float_fields.append("ac_rate")
    out = np.empty(
        shape, dtype=[(k, "i4") for k in ("row", "ccd", "fov", "gate")] + [(k, "f8") for k in float_fields]
    )
    if window == "2d" and not {"row", "ccd", "gate", "mu"} <= detector.keys():
        raise ValueError("A bright PSF requires CCD row, AF strip, gate and across-scan pixel mu")
    values = dict(
        row=detector.get("row", 1),
        ccd=ccd,
        fov=detector["fov"],
        gate=detector.get("gate", 0),
        mu=detector.get("mu", 983.0),
        year=detector.get("year", 2017.5 + t),
    )
    if "ac_rate" in detector:
        values["ac_rate"] = detector["ac_rate"]
    for name, value in values.items():
        a = np.asarray(value)
        if a.ndim == 1:
            a = a[:, None]  # All one-dimensional entries except ccd index epochs.
        if not np.isfinite(a).all() or (out.dtype[name].kind == "i" and not np.equal(a, np.floor(a)).all()):
            raise ValueError(f"Invalid instrument coordinate {name}")
        out[name] = np.broadcast_to(a, shape)
    if not np.all(np.isin(out["fov"], [1, 2])) or not np.equal(out["fov"], out["fov"][:, :1]).all():
        raise ValueError("Each transit must have a single physical field of view")
    if window == "1d" and np.any(out["gate"] != 0):
        raise ValueError("The empirical WC1 and WC2 line profiles were calibrated on ungated windows")
    return out


def window_profile_2d(data, u, v, star):
    """Evaluate a full empirical stamp for source or fitted per-CCD positions."""
    det = data["dr4_instrument"]
    n, k = det.shape

    def centres(a):
        a = np.asarray(a, float)
        return np.broadcast_to(a[:, None] if a.ndim == 1 else a, (n, k))

    base_x = data.get("pixel_al_coordinates", data["x"][:, :, None, :])
    base_z = data.get("pixel_ac_coordinates", data["z"][:, :, :, None])
    x = base_x - centres(u)[..., None, None]
    z = base_z - centres(v)[..., None, None]
    x, z = np.broadcast_arrays(x, z)
    dims = x.shape
    response = data["dr4_response"]
    fields = ("row", "ccd", "fov", "gate", "mu", "year")
    if getattr(response, "requires_ac_rate", False):
        if "ac_rate" not in det.dtype.names:
            raise ValueError("The motion-dependent PSF requires the measured AC rate in pixels per second")
        fields += ("ac_rate",)
    return response.evaluate(
        x.reshape(n * k, *dims[2:]),
        z.reshape(n * k, *dims[2:]),
        **{key: det[key].reshape(-1) for key in fields},
        nu=data["nu"][star],
        g_mag=data["dr4_component_g"][star],
    ).reshape(dims)


def check_native_pixel_grid(data):
    fields = ("pixel_al_coordinates", "pixel_ac_coordinates")
    if not any(k in data for k in fields):
        return
    if not all(k in data for k in fields) or data.get("window") != "2d" or data.get("dr4_response") is None:
        raise ValueError("Supply both native coordinate grids with a two-dimensional empirical response")
    shape = np.shape(data["counts"])
    for key, axis in zip(fields, (-1, -2)):
        coords = np.asarray(data[key], float)
        if coords.shape != shape or not np.isfinite(coords).all() or (np.diff(coords, axis=axis) <= 0).any():
            raise ValueError(f"{key} must be finite and increasing along its pixel axis with the counts shape")


def simulate(
    response,
    detector,
    t,
    psi,
    pf,
    astro,
    photocenter_xy,
    neighbor,
    g_mag,
    rng,
    background,
    centring_mas,
    colours,
    pf_ac,
    centring_ac_mas,
    source_electrons,
):
    """Simulator implementation shared with gaiamock_samples.model_counts."""
    from gaiamock3plus import gaiamock_samples as gs

    if colours is None or len(colours) != 2 or not np.isfinite(colours).all():
        raise ValueError("Supply component effective wavenumbers in inverse micrometres")
    instrument = _instrument(detector, t, response.window)
    shape = instrument.shape
    ratio = 0.0 if neighbor is None else float(neighbor["flux_ratio"])
    if not np.isfinite(ratio) or ratio < 0:
        raise ValueError("Flux ratio must be finite and nonnegative")
    g2 = g_mag - 2.5 * np.log10(ratio) if ratio > 0 else g_mag
    u1, u2 = gs._positions(t, psi, pf, astro, *photocenter_xy, neighbor)
    x = (u1[:, None] + centring_mas * rng.normal(size=shape))[..., None] + (
        np.arange(response.n_samples) - (response.n_samples - 1) / 2
    ) * gs.PIX
    data = dict(
        x=x,
        t=t,
        psi=psi,
        plx_factor=pf,
        window=response.window,
        nu=tuple(colours),
        nu_true=tuple(colours),
        g_mag=float(g_mag),
        n_samples=response.n_samples,
        fov=instrument["fov"][:, 0],
        dr4_instrument=instrument,
        dr4_component_g=(float(g_mag), float(g2)),
    )
    if response.window == "2d":
        if pf_ac is None or np.shape(pf_ac) != np.shape(t):
            raise ValueError("2D windows require the across-scan parallax factor per transit")
        v1, v2 = gs._ac_positions(t, psi, pf_ac, astro, *photocenter_xy, neighbor)
        z = (v1[:, None] + centring_ac_mas * rng.normal(size=shape))[..., None] + (
            np.arange(gs.N_AC) - (gs.N_AC - 1) / 2
        ) * gs.AC_PIX
        data.update(z=z, plx_factor_ac=np.asarray(pf_ac, float), dr4_response=response)
        profile = window_profile_2d(data, u1, v1, 0)
        if ratio > 0:
            profile += ratio * window_profile_2d(data, u2, v2, 1)
        background = float(background) / gs.N_AC
    elif hasattr(response, "attach"):
        from gaiamock3plus.sample_fit.dr4_line_response import line_profile
        data = response.attach(data, detector, colours, (g_mag, g2))
        profile = line_profile(data, x, u1[:, None, None], 0)
        if ratio > 0:
            profile += ratio * line_profile(data, x, u2[:, None, None], 1)
    else:
        # The fitter already supports fixed, field-dependent one-dimensional response tables.
        native_grid = gs._GRID01
        native = np.array(
            [
                [np.interp(native_grid, response.grid, h, left=0, right=0) for h in family]
                for family in response.profiles
            ]
        )
        nus = response.colours
        if len(nus) == 1:
            nus = response.colour_limits
            native = np.repeat(native, 2, axis=1)
        data["lsf_model"] = dict(
            kind="table",
            nu=nus,
            nominal_fov=native,
            nominal=native.mean(0),
            n_modes=0,
            modes=np.empty((0, len(native_grid))),
            strict_colour_support=True,
            fov_shift=True,
            fov_shape=False,
            prior_sigma=1.0,
        )

        def profile_for(u, star):
            dx = x - u[:, None, None]
            return response.evaluate(
                dx.reshape(-1, dx.shape[-1]), fov=instrument["fov"].ravel(), nu=colours[star]
            ).reshape(dx.shape)

        profile = profile_for(u1, 0)
        if ratio > 0:
            profile += ratio * profile_for(u2, 1)
    if source_electrons is None and response.window == "2d" and hasattr(response, "flux_logzero"):
        unit = ((instrument["row"] - 1) * 8 + instrument["ccd"] - 2) * 2 + instrument["fov"] - 1
        photons = 10.0 ** (response.flux_logzero[unit, instrument["gate"]] - 0.4 * g_mag)
        budget = "DR4 isolated-star gate and detector photometry"
    elif source_electrons is None:
        photons = np.full(
            shape, gs.counts_for_g(g_mag, background, window=response.window, n_samples=response.n_samples)
        )
        budget = "finite_reference_profile_CRB_matched_to_gaiamock"
    else:
        photons = np.broadcast_to(np.asarray(source_electrons, float), shape)
        budget = "supplied electrons per CCD"
    if not np.isfinite(photons).all() or np.any(photons <= 0):
        raise ValueError("Expected positive finite electrons per CCD")
    reference = float(np.median(photons))
    scale = photons / reference
    dims = (...,) + (None,) * (profile.ndim - 2)
    expectation = photons[dims] * profile + background
    if np.any(expectation < 0) or not np.isfinite(expectation).all():
        raise ValueError("Nonphysical expected pixel counts")
    data.update(
        counts=rng.poisson(expectation) + gs.READ_NOISE * rng.normal(size=expectation.shape),
        sigma=np.sqrt(np.maximum(expectation, 1) + gs.READ_NOISE**2),
        background=background,
        n_counts=reference,
        dr4_exposure_scale=scale,
        photon_budget_model=budget,
    )
    return data

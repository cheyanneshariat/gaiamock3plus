"""Small reproducible gaiamock3+ examples and validation injections.

The scan angles and cadences are from the cached Gaia DR4 forecast. The
measurements and system properties generated here are simulations. The truth
and observational inputs have separate return values for blind tests.
"""

from pathlib import Path

import numpy as np

from gaiamock3plus import gaiamock as gm


TIME_REFERENCE = {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}
YEAR_DAYS = 365.25
ROOT = Path(__file__).resolve().parent
SCAN_FILE = ROOT / "examples" / "orbit_suite_scans.csv"


def forecast_scans(schedule="north", seed=None):
    """Return native times, scan angles and AL parallax factors for one field.

    A supplied seed independently drops about 10 percent of the visits.
    """
    rows = np.genfromtxt(SCAN_FILE, delimiter=",", names=True, dtype=None, encoding="utf-8")
    rows = rows[rows["schedule"] == schedule]
    if len(rows) == 0:
        raise ValueError(f"unknown scan schedule {schedule!r}")
    if seed is not None:
        rows = rows[np.random.default_rng(seed).random(len(rows)) > 0.10]
    return rows["t_yr"], rows["psi_rad"], rows["parallax_factor_al"]


def sky_and_velocity(t_days, period, eccentricity, epoch, node, inclination, argument, axis):
    """Independent orbit calculation. Sky axes are east and north.

    Angles are radians. A positive line-of-sight coordinate is receding.
    Positions and velocities have units of axis and axis per day.
    """
    t_days = np.asarray(t_days, float)
    mean = (2 * np.pi * ((t_days - epoch) / period) + np.pi) % (2 * np.pi) - np.pi
    anomaly = mean + 0.85 * eccentricity * np.sign(np.sin(mean))
    for _ in range(24):
        step = (anomaly - eccentricity * np.sin(anomaly) - mean) / (1 - eccentricity * np.cos(anomaly))
        anomaly -= step
        if np.all(np.abs(step) < 2e-14):
            break
    else:
        raise RuntimeError("independent eccentric anomaly calculation did not converge")
    in_plane = axis * (np.cos(anomaly) - eccentricity)
    perpendicular = axis * np.sqrt(1 - eccentricity**2) * np.sin(anomaly)
    along_node = np.cos(argument) * in_plane - np.sin(argument) * perpendicular
    off_node = np.sin(argument) * in_plane + np.cos(argument) * perpendicular
    east = np.sin(node) * along_node + np.cos(node) * np.cos(inclination) * off_node
    north = np.cos(node) * along_node - np.sin(node) * np.cos(inclination) * off_node
    depth = off_node * np.sin(inclination)
    derivative = (2 * np.pi / period) / (1 - eccentricity * np.cos(anomaly))
    depth_rate = axis * derivative * np.sin(inclination) * (
        -np.sin(argument) * np.sin(anomaly)
        + np.cos(argument) * np.sqrt(1 - eccentricity**2) * np.cos(anomaly))
    return east, north, depth, depth_rate


def _al(t, psi, pf, x, y, *, parallax=10.):
    base = (2.0 + 3.8*t) * np.sin(psi) + (-1.4 - 4.7*t) * np.cos(psi) + parallax*pf
    return base + x*np.sin(psi) + y*np.cos(psi)


def _noise(g, n, rng, extra_mas=0.018):
    formal = gm.al_uncertainty_per_ccd_interp(G=g) / np.sqrt(8)
    sigma = np.hypot(formal, extra_mas) * np.ones(n)
    return rng.normal(0.0, sigma), sigma


def _overlap(radius1, radius2, separation):
    r1, r2 = float(radius1), float(radius2)
    d = np.clip(separation, abs(r1 - r2) + 1e-15, r1 + r2 - 1e-15)
    a = np.arccos(np.clip((d*d + r1*r1 - r2*r2) / (2*d*r1), -1, 1))
    b = np.arccos(np.clip((d*d + r2*r2 - r1*r1) / (2*d*r2), -1, 1))
    triangle = np.sqrt(np.maximum((-d+r1+r2)*(d+r1-r2)*(d-r1+r2)*(d+r1+r2), 0)) / 2
    area = r1*r1*a + r2*r2*b - triangle
    area = np.where(separation < abs(r1 - r2), np.pi*min(r1, r2)**2, area)
    return np.where(separation >= r1 + r2, 0.0, area)


def eclipsing_example(seed=21701, schedule="north", *, cancel=False, outer=False):
    """A detached circular EB with measured-like independent eclipse timing.

    Eclipses use two uniform disks with no intrinsic variability. The visible
    flux of each disk is placed at its star's center for the centroid test.
    The default fit masks all such phases. The outer companion is dark.
    """
    from gaiamock3plus.gaiamock_orbits import ALData, EclipseEphemeris

    t, psi, pf = forecast_scans(schedule, seed)
    rng = np.random.default_rng(seed)
    parallax = 10.0
    masses = (0.90, 0.55)
    radii_au = np.array([0.88, 0.52]) * 0.00465047
    b = masses[1] / sum(masses)
    f = b / (1-b) if cancel else 10.0**(-0.4*2.5)
    period = 8.643
    primary = 43.12
    inclination = np.deg2rad(88.8)
    separation_au = (sum(masses) * (period/YEAR_DAYS)**2)**(1/3)
    relative_mas = separation_au * parallax
    tp = primary + period/4
    node = 0.95
    x, y, z, _ = sky_and_velocity(
        t*YEAR_DAYS, period, 0.0, tp, node, inclination, 0.0, relative_mas)
    ox = np.zeros_like(t)
    oy = np.zeros_like(t)
    if outer:
        outer_period = 920.0
        m3 = 0.52
        a_outer = (sum(masses+(m3,)) * (outer_period/YEAR_DAYS)**2)**(1/3) * parallax
        ox, oy, _, _ = sky_and_velocity(
            t*YEAR_DAYS, outer_period, 0.27, 215.0, 1.8, 1.1, 0.8,
            -m3/sum(masses+(m3,)) * a_outer)
    frac = f / (1+f)
    radii_mas = radii_au * parallax

    def eclipse_flux(dx, dy, depth):
        occ = _overlap(*radii_mas, np.hypot(dx, dy))
        f1 = np.where(depth < 0, 1 - occ/(np.pi*radii_mas[0]**2), 1.0)
        f2 = f * np.where(depth > 0, 1 - occ/(np.pi*radii_mas[1]**2), 1.0)
        return f1, f2

    f1, f2 = eclipse_flux(x, y, z)
    g = 10.8
    noise, sigma = _noise(g, len(t), rng)
    instant = f2 / (f1+f2) - b
    observed = _al(t, psi, pf, instant*x+ox, instant*y+oy) + noise
    primary_sigma = 0.0008
    period_sigma = 0.000004
    limb = radii_au.sum()/separation_au
    width = period/np.pi * np.arcsin(
        np.sqrt((limb**2 - np.cos(inclination)**2)/np.sin(inclination)**2))
    timing = np.random.default_rng(seed+381)
    ephemeris = EclipseEphemeris(period + timing.normal(0, period_sigma),
                                 primary + timing.normal(0, primary_sigma),
                                 width, width,
                                 covariance=np.diag([period_sigma**2, primary_sigma**2]),
                                 inclination_deg=np.rad2deg(inclination),
                                 time_reference=TIME_REFERENCE)
    phase = np.linspace(-0.25, 0.75, 2400)
    cx, cy, cz, _ = sky_and_velocity(
        primary + period*phase, period, 0.0, tp, node, inclination, 0.0, relative_mas)
    flux1, flux2 = eclipse_flux(cx, cy, cz)
    truth = dict(period_days=period, a0_mas=abs(frac-b)*relative_mas, tp_days=tp,
                 inner_x=(frac-b)*x, inner_y=(frac-b)*y, primary_days=primary,
                 phase=phase, relative_flux=(flux1+flux2)/(1+f),
                 gaia_phase=((t*YEAR_DAYS-primary)/period+0.25)%1-0.25,
                 gaia_flux=(f1+f2)/(1+f), outer_period_days=920.0 if outer else None,
                 in_eclipse=(f1+f2)<(1+f-1e-12))
    return ALData(t, psi, pf, observed, sigma, time_reference=TIME_REFERENCE), ephemeris, truth


def compact_example(periods=(83.0, 1040.0), amplitudes=(0.80, 4.9), ecc=(0.29, 0.23),
                    *, seed=21801, schedule="north", g=12.0, include_rv=False,
                    partial_phase=False):
    """Independent controlled compact photocenter orbits and optional clean RVs.

    Angular amplitudes are inputs. RV draws represent one identified star at
    independent times and use a separate velocity amplitude in each orbit.
    No mass estimate is implied by an angular amplitude and an RV amplitude.
    """
    from gaiamock3plus.gaiamock_orbits import ALData

    if not len(periods) == len(amplitudes) == len(ecc) or len(periods) > 2:
        raise ValueError("supply corresponding elements of up to two orbits")
    t, psi, pf = forecast_scans(schedule, seed)
    rng = np.random.default_rng(seed)
    angles = rng.uniform(0.1, 3.0, (len(periods), 2))
    phases = np.full(len(periods), 0.62) if partial_phase else rng.uniform(0.12, 0.89, len(periods))
    inc = rng.uniform(0.75, 1.45, len(periods))
    elements = [dict(period=float(p), eccentricity=float(e), epoch=float(p*phase),
                     node=float(an[0]), inclination=float(i), argument=float(an[1]), axis=float(a))
                for p, a, e, phase, an, i in zip(periods, amplitudes, ecc, phases, angles, inc)]
    components = [sky_and_velocity(t*YEAR_DAYS, **element)[:2] for element in elements]
    sx, sy = np.sum(components, axis=0) if components else (np.zeros_like(t), np.zeros_like(t))
    noise, sigma = _noise(g, len(t), rng)
    observed = _al(t, psi, pf, sx, sy) + noise
    rv = None
    if include_rv:
        velocity_rng = np.random.default_rng(seed+701)
        rv_days = np.sort(velocity_rng.uniform(-1200, 1180, 66))
        instrument = np.where(velocity_rng.random(len(rv_days)) < 0.63, "A", "B")
        value = np.where(instrument == "A", 31.9, 30.7)
        error = np.where(instrument == "A", 0.27, 0.43)
        for index, element in enumerate(elements):
            # Positive axis for the measured star is independent of the AL
            # amplitude, so a zero photocenter can still carry a real RV.
            _, _, _, zdot = sky_and_velocity(rv_days, **(element | {"axis": 1.0}))
            norm = (2 * np.pi/element["period"] * np.sin(element["inclination"])
                    / np.sqrt(1-element["eccentricity"]**2))
            value += (16.0, 6.8)[index] * zdot / norm
        rv = dict(t_day=rv_days, rv_kms=value+velocity_rng.normal(0, error), sigma_kms=error,
                  instrument=instrument, component="star 1", source="simulation",
                  contamination_status="clean", calibration_status="declared_simulation",
                  velocity_frame="barycentric", **TIME_REFERENCE)
    truth = {"orbits": elements, "al_orbit_mas": sx*np.sin(psi)+sy*np.cos(psi), "g": g}
    return ALData(t, psi, pf, observed, sigma, time_reference=TIME_REFERENCE), rv, truth


def window_example(seed=21901, schedule="north", *, separation=128.0, flux_ratio=0.35,
                   host=1, period=475.2, amplitude=1.45, third=False, omit_third=False,
                   n_samples=18, g=14.5, n_ccd=8, lsf_stress=False, shared_mas=0.0):
    """Synthetic CCD samples and a matched one-star centroid measurement.

    Generate the profiles directly from non-Gaussian digitized EDR3 curves.
    The optional LSF stress changes width with time and introduces asymmetry.
    The fixture uses all listed stars at each epoch and assumes full AC light.
    Supply the returned catalog only in the independent-imaging experiment.
    """
    from gaiamock3plus import gaiamock_samples as gs
    from gaiamock3plus.gaiamock_orbits import ALData

    t, psi, pf = forecast_scans(schedule, seed)
    rng = np.random.default_rng(seed)
    relatives = [[separation, 0.0, 2.4, -1.3, -1.1, np.log10(flux_ratio)]]
    if third:
        relatives.append([-101.0, 179.0, -1.5, 1.0, 2.0, np.log10(0.23)])
    relatives = np.asarray(relatives, float)
    position_angle = rng.uniform(0.1, 2.3)
    relatives[0, :2] = separation * np.array([np.sin(position_angle), np.cos(position_angle)])
    colors = np.array([1.49, 1.32, 1.57])[:len(relatives)+1]
    ids = [f"star {i}" for i in range(len(colors))]
    periodic_x = np.zeros_like(t)
    periodic_y = np.zeros_like(t)
    if host is not None:
        periodic_x, periodic_y, _, _ = sky_and_velocity(
            t*YEAR_DAYS, period, 0.27, 0.41*period, 1.3, 1.18, 2.25, amplitude)
    sp, cp = np.sin(psi), np.cos(psi)
    base = _al(t, psi, pf, 0, 0)
    pos = [base]
    for x0, y0, pmx, pmy, plx, _ in relatives:
        pos.append(base+(x0+pmx*t)*sp+(y0+pmy*t)*cp+plx*pf)
    pos = np.asarray(pos)
    if host is not None:
        pos[host] += periodic_x*sp+periodic_y*cp
    flux = np.r_[1., 10.0**relatives[:, -1]]
    # Apply the common pointing error to all sources in a transit. Leave its
    # effect in the target measurements so the fit must diagnose it.
    pointing = rng.normal(0.0, shared_mas, len(t))
    pos += pointing
    centring_light = flux[:, None] * (abs(pos-pos[0]) < 155.0)
    centers = np.sum(centring_light*pos, axis=0)/centring_light.sum(axis=0)
    centers = centers[:, None] + rng.normal(0.0, 20.0, (len(t), n_ccd))
    x = centers[:, :, None] + gs.PIX*(np.arange(n_samples)-(n_samples-1)/2)
    fov = gs.fov_from_times(t)
    background = 20.0
    n_charge = gs.counts_for_g(g, background, n_samples=n_samples)
    components = []
    for color, star_position, fraction in zip(colors, pos, flux):
        scale = 1.0 + (0.014*np.sin(1.9*t)+0.009*t/np.ptp(t)) if lsf_stress else np.ones(len(t))
        sample_x = star_position[:, None, None]+(x-star_position[:, None, None])/scale[:, None, None]
        profile = np.zeros_like(x)
        for field in (1, 2):
            here = fov == field
            p = gs.gaia_profile(sample_x[here], star_position[here, None, None], color, field)
            if lsf_stress:
                wing = gs.gaia_profile(
                    sample_x[here], star_position[here, None, None]+28.0, color, field)
                p = 0.977*p + 0.023*wing
            profile[here] = p/scale[here, None, None]
        components.append(n_charge*fraction*profile)
    expected = np.sum(components, axis=0) + background
    counts = rng.poisson(expected) + rng.normal(0.0, gs.READ_NOISE, expected.shape)
    # Use the simulator's Poisson/read variance. The actual DR4 sample
    # variances have to come from the instrument calibration and its flags.
    sigma = np.sqrt(expected + gs.READ_NOISE**2)
    data = dict(t=t, psi=psi, plx_factor=pf, fov=fov, x=x, counts=counts, sigma=sigma,
                g_mag=g, n_samples=n_samples, n_counts=n_charge, window="1d",
                ccd_indices=np.arange(n_ccd)+2, background=background,
                lsf_model=gs.lsf_model("gaia_edr3"), nu=tuple(colors),
                shared_transit_sigma_mas=shared_mas, data_origin="simulation", **TIME_REFERENCE)
    observed = ALData(*gs.window_centroids(data), time_reference=TIME_REFERENCE)
    errors = np.array([7., 7., 1.6, 1.6, 1.0, 0.13])
    ext = np.random.default_rng(seed+413)
    if omit_third:
        relatives = relatives[:1]
        colors = colors[:2]
    external = dict(label="independent imaging", source_ids=ids[:len(colors)], nu=colors,
                    mean=relatives+ext.normal(0.0, errors, relatives.shape),
                    covariance=np.diag(np.tile(errors, len(relatives))**2))
    truth = dict(period_days=period if host is not None else None,
                 a0_mas=amplitude if host is not None else None, host=ids[host] if host is not None else None,
                 separation_mas=separation, flux_ratio=flux_ratio, x=pos,
                 counts_by_source=np.array(components), al_orbit_mas=periodic_x*sp+periodic_y*cp,
                 shared_mas=shared_mas)
    return data, observed, external, truth


def relative_example(seed=22217):
    """A visual pair and two AL signals with an independent measured clock."""
    from gaiamock3plus.gaiamock_orbits import ALData
    from gaiamock3plus.gaiamock_relative import RelativeAstrometry

    t, psi, pf = forecast_scans("north", seed)
    rng = np.random.default_rng(seed)
    visual = dict(period=156.67, eccentricity=.29, epoch=32.8, node=1.2,
                  inclination=1.17, argument=1.55, axis=6.4)
    other = dict(period=926.1, eccentricity=.2, epoch=105.8, node=2.4,
                 inclination=1.31, argument=2.16, axis=3.8)
    ratio = -.27
    x, y, _, _ = sky_and_velocity(t*YEAR_DAYS, **visual)
    ox, oy, _, _ = sky_and_velocity(t*YEAR_DAYS, **other)
    noise, sigma = _noise(11.6, len(t), rng)
    al = ALData(t, psi, pf, _al(t, psi, pf, ratio*x+ox, ratio*y+oy)+noise, sigma, TIME_REFERENCE)
    tm = np.sort(rng.uniform(-3.6, 4.4, 34))
    ex, ny, _, _ = sky_and_velocity(tm*YEAR_DAYS, **visual)
    cov = np.array([[.055**2, .0006], [.0006, .07**2]])
    dx, dy = rng.multivariate_normal([0., 0.], cov, len(tm)).T
    relative = RelativeAstrometry(
        tm, ex+dx, ny+dy, np.broadcast_to(cov, (len(tm), 2, 2)), ("A", "B"),
        "Simulated independent relative positions", "H", TIME_REFERENCE)
    return al, relative, dict(visual=visual, other=other, signed_ratio=ratio)


def bound_sb2_example(seed=1807, n_samples=18):
    """Three luminous stars on two Keplerians, with clean ground-based RV pairs.

    One simulated CCD per forecast transit. The inner stars have equal mass,
    light and color. Render their two profiles individually. Pair covariance and
    pixel errors are the generating measurement variances. The returned targets
    use a fixed empirical response trained on separate simulated stars.
    """
    from gaiamock3plus import gaiamock_samples as gs
    from gaiamock3plus.sample_fit.empirical_lsf import load_calibration

    if n_samples not in (12, 18):
        raise ValueError("choose 12 or 18 along-scan samples")
    sky_rng, rv_rng = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2)]
    t, psi, pf = forecast_scans("north")
    parallax = 18.
    masses = np.array([.20, .20, .13])
    mu = masses[2] / masses.sum()
    inner_period, outer_period = 11., 810.
    inner_axis = (masses[:2].sum() * (inner_period / YEAR_DAYS)**2)**(1/3)
    outer_axis = (masses.sum() * (outer_period / YEAR_DAYS)**2)**(1/3)
    inner = dict(period=inner_period, eccentricity=0., epoch=3., node=.35,
                 inclination=1.12, argument=0., axis=inner_axis)
    outer = dict(period=outer_period, eccentricity=.27, epoch=36., node=.74,
                 inclination=1.04, argument=.87, axis=outer_axis)
    x_inner, y_inner, _, _ = sky_and_velocity(t * YEAR_DAYS, **inner)
    x_outer, y_outer, _, _ = sky_and_velocity(t * YEAR_DAYS, **outer)

    def along_scan(x, y):
        return parallax * (x * np.sin(psi) + y * np.cos(psi))

    reference_al = 2.5*t*np.sin(psi) - 1.4*t*np.cos(psi) + parallax*pf
    binary_al = reference_al - mu * along_scan(x_outer, y_outer)
    inner_al = along_scan(x_inner, y_inner)
    stars_al = (binary_al - .5*inner_al, binary_al + .5*inner_al,
                reference_al + (1-mu)*along_scan(x_outer, y_outer))
    fov = gs.fov_from_times(t)
    centers = reference_al + sky_rng.normal(0., 19., len(t))
    sample_al = centers[:, None, None] + gs.PIX*(np.arange(n_samples) - (n_samples-1)/2)
    background = 22.
    charges = gs.counts_for_g(14.5, background, n_samples=n_samples)
    expected = np.full_like(sample_al, background)
    for center, flux, color in zip(stars_al, (.5, .5, .12), (1.36, 1.36, 1.30)):
        for field in (1, 2):
            rows = fov == field
            profile = gs.gaia_profile(sample_al[rows], center[rows, None, None], color, field)
            expected[rows] += flux * charges * profile
    counts = sky_rng.poisson(expected) + sky_rng.normal(0., gs.READ_NOISE, expected.shape)
    calibration = load_calibration(ROOT / "examples" / "isolated_star_calibration_simulation_v1.npz")
    windows = dict(t=t, psi=psi, plx_factor=pf, fov=fov, x=sample_al, counts=counts,
                   sigma=np.sqrt(expected + gs.READ_NOISE**2), background=background,
                   nu=(1.36, 1.30), lsf_model=calibration["model"], window="1d",
                   n_samples=n_samples, data_origin="simulation", shared_transit_sigma_mas=0.,
                   **TIME_REFERENCE)

    days = np.sort(rv_rng.uniform(t[0]*YEAR_DAYS, t[-1]*YEAR_DAYS, 90))
    au_per_day_to_kms = 149597870.7 / 86400.
    separation = sky_and_velocity(days, **inner)[3] * au_per_day_to_kms
    # Represent spectra whose two sets of lines can be measured independently.
    clean = np.abs(separation) > 15.
    days = days[clean]
    separation = separation[clean]
    common = 17. - mu * sky_and_velocity(days, **outer)[3] * au_per_day_to_kms
    block = np.array([[.28**2, -.3*.28*.35], [-.3*.28*.35, .35**2]])
    velocities = common[:, None] + separation[:, None] * np.array([-.5, .5])
    velocities += rv_rng.multivariate_normal(np.zeros(2), block, size=len(days))
    pairs = dict(t_day=days, rv_kms=velocities, covariance_kms2=np.tile(block, (len(days), 1, 1)),
                 instrument=np.full(len(days), "spectrograph"), components=("A", "B"),
                 source="simulation", contamination_status="clean", calibration_status="declared_simulation",
                 velocity_frame="barycentric", **TIME_REFERENCE)
    truth = dict(outer_period_days=outer_period, inner_period_days=inner_period,
                 outer_relative_axis_mas=parallax*outer_axis, inner_relative_axis_mas=parallax*inner_axis,
                 outer_mass_fraction=mu, inner_mass_fraction=.5)
    return windows, pairs, truth


def faint_companion_example(seed=23109):
    """K+K barycenter with one faint outer body and independent simulated spectra."""
    from gaiamock3plus.gaiamock_orbits import ALData
    from gaiamock3plus.gaiamock_tertiary import main_sequence_MG

    rng = np.random.default_rng(seed)
    t, psi, parallax_factor = forecast_scans("north", seed)
    reference_mass = .70 + .64
    companion_mass = .53
    fraction = .0047
    reference_g = -2.5*np.log10(np.sum(10**(-.4*main_sequence_MG([.70, .64]))))
    parallax = 5.0
    period, eccentricity = 700., .26
    relative_a = (1.3271244e20*(reference_mass+companion_mass)
                  * (period*86400/(2*np.pi))**2)**(1/3) / 149597870700.
    elements = dict(period=period, eccentricity=eccentricity, epoch=73., node=.7,
                    inclination=np.deg2rad(68.), argument=1.4, axis=relative_a)
    mass_fraction = companion_mass/(reference_mass+companion_mass)
    east, north, _, _ = sky_and_velocity(t*YEAR_DAYS, **elements)
    photo_factor = parallax*(fraction-mass_fraction)
    sigma = np.full(t.size, .075)
    al = _al(t, psi, parallax_factor, photo_factor*east, photo_factor*north, parallax=parallax)
    al += rng.normal(0., sigma)
    data = ALData(t, psi, parallax_factor, al, sigma, TIME_REFERENCE)
    days = np.sort(rng.uniform(t.min()*YEAR_DAYS, t.max()*YEAR_DAYS, 38))
    vz = sky_and_velocity(days, **elements)[3]
    error = np.full(days.size, .20)
    rv = dict(t_day=days, rv_kms=18.-mass_fraction*vz*149597870.7/86400+rng.normal(0., error),
              sigma_kms=error, instrument=np.repeat("follow-up", days.size),
              component="K pair barycentre", source="simulation", contamination_status="clean",
              calibration_status="declared_simulation", velocity_frame="barycentric", **TIME_REFERENCE)
    truth = dict(period_days=period, reference_mass_msun=reference_mass,
                 companion_mass_msun=companion_mass, reference_absolute_g_mag=reference_g,
                 g_light_fraction=fraction, parallax_mas=parallax)
    return data, rv, truth

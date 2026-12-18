"""Three-row orbit page for fit_eclipsing_sb1 results."""
import numpy as np
from scipy.optimize import least_squares

from . import gaiamock_etv as et
from .eclipsing_sb1 import _problem
from .gaiamock_orbits import _Geometry, _native_basis, _baseline, Orbit
from .gaiamock_companions import primary_rv_companion_mass
from .gaiamock_resolved import _identifier

BLUE = "#1f78b4"
RED = "#b2182b"


def _elements(fit):
    p = fit["parameters"]
    return (fit["outer"], p["omega_rad"], p["cos_inclination"],
            p["a_cos_node_mas"], p["a_sin_node_mas"], p["A_ltte_s"], p["parallax_mas"])


def _sky(elements, t, lib):
    orbit, w, ci, ac, asi, _, _ = elements
    X, Y, _ = _native_basis(t, orbit, lib)
    A, B, F, G = _Geometry(ci, w).transform() @ [ac, asi]
    return B*X + G*Y, A*X + F*Y


def _delay_rate(elements, t, lib):
    orbit, w, _, _, _, amp, _ = elements
    X, Y, E = _native_basis(t, orbit, lib)
    delay = amp * (X*np.sin(w) + Y*np.cos(w))
    rate = (-np.sin(E)*np.sin(w) + np.sqrt(1-orbit.eccentricity**2)*np.cos(E)*np.cos(w))
    return delay, rate * amp * et.TAU * et.C_KM_S / (
        orbit.period_days * et.SECONDS_PER_DAY * (1-orbit.eccentricity*np.cos(E)))


def _refits(result, data, count, seed):
    """Local parametric refits. Perturb all whitened rows before profiling RV offsets."""
    cfg = result["settings"]
    rng = np.random.default_rng(seed)
    al = data.al
    evaluate, _, lower, upper = _problem(
        data, result["observations"]["velocities"], result["astrometry_timing"]["best"],
        cfg["period_bounds"], cfg["eccentricity_max"])
    x = result["solution"]
    center = evaluate(x)
    base, _ = _baseline(al, 1)

    def orbit_from_solution(z):
        return Orbit(np.exp(z[0]), z[1], z[2]*np.exp(z[0]))

    def sky_fit(start, y):
        def residual(z, full=False):
            orbit = orbit_from_solution(z)
            X, Y, _ = _native_basis(data.al_t, orbit, data.c_funcs)
            A = np.column_stack((base, X*data.al_c, X*data.al_s, Y*data.al_c, Y*data.al_s))
            b, _, rank, _ = np.linalg.lstsq(A/al.ast_err[:, None], y/al.ast_err, rcond=None)
            if full:
                return b, A @ b, rank
            return (y-A @ b)/al.ast_err
        sol = least_squares(residual, start, bounds=(lower[:3], upper[:3]),
                            max_nfev=cfg["max_nfev"], x_scale="jac")
        b, prediction, rank = residual(sol.x, True)
        if not sol.success or rank != 9:
            return None
        A, B, F, G = b[-4:]
        axis = (np.hypot(A+G, B-F) + np.hypot(A-G, B+F))/2
        return sol.x, prediction, (np.exp(sol.x[0]), sol.x[1], axis, b[4], orbit_from_solution(sol.x), b[-4:])

    ast = sky_fit(x[:3], al.ast_obs)
    sky, joint = [], []
    for _ in range(count):
        noise = rng.standard_normal(center.size)
        if ast is not None:
            trial = sky_fit(ast[0], ast[1] + noise[:len(al.psi)]*al.ast_err)
            if trial is not None:
                sky.append(trial[2])
        sol = least_squares(evaluate, x, kwargs={"noise": center + noise}, bounds=(lower, upper),
                            x_scale="jac", max_nfev=cfg["max_nfev"])
        if sol.success:
            joint.append(_elements(evaluate(sol.x, report=True, noise=center + noise)))
    return sky, joint


def _vectors(table, *keys):
    arrays = [np.asarray(table[k], float) for k in keys]
    if (not arrays[0].size or any(a.ndim != 1 or a.shape != arrays[0].shape or
                                not np.all(np.isfinite(a)) for a in arrays)):
        raise ValueError(f"expected matching finite vectors for {keys}")
    return arrays


def plot_eclipsing_sb1(result, *, source_id=None, photometry=None, timing_labels=None,
                       excluded_rv=None, cmd=None, parallax_bias_mas=0., inner_mass_msun=None,
                       n_refits=300, seed=42, output=None, c_funcs=None):
    """Return a Matplotlib figure and optionally save it to output (PDF or PNG).

    Pass a fresh fit_eclipsing_sb1 result. Extra times are days on the fit clock.
    photometry: t_day and g_mag, optionally model_phase and model_mag.
    excluded_rv: t_day, rv_kms, sigma_kms and instrument for display only.
    cmd: bp_rp and g_mag scalars, optionally reference_color and reference_mg.
    See docs/eclipsing_sb1.md for assumptions and examples.
    """
    import matplotlib.pyplot as plt

    if "observations" not in result:
        raise ValueError("rerun fit_eclipsing_sb1 to retain the observations")
    if not isinstance(n_refits, (int, np.integer)) or n_refits < 0:
        raise ValueError("n_refits must be a nonnegative integer")
    if source_id is not None:
        source_id = _identifier(source_id)
    if not np.isfinite(parallax_bias_mas):
        raise ValueError("give a finite parallax bias")
    if inner_mass_msun is not None and (not np.isfinite(inner_mass_msun) or inner_mass_msun <= 0):
        raise ValueError("inner_mass_msun must be finite and positive")
    obs = result["observations"]
    al, times, rv = obs["al"], obs["times"], obs["velocities"]
    labels = np.asarray(times.kind if timing_labels is None else timing_labels, str)
    if labels.shape != times.t_day.shape:
        raise ValueError("supply one label per eclipse")
    if photometry is not None:
        _vectors(photometry, "t_day", "g_mag")
        if "model_mag" in photometry.keys() or "model_phase" in photometry.keys():
            _vectors(photometry, "model_phase", "model_mag")
    if cmd is not None:
        if not np.isfinite([float(cmd["bp_rp"]), float(cmd["g_mag"])]).all():
            raise ValueError("supply a finite target color and magnitude")
        if "reference_color" in cmd or "reference_mg" in cmd:
            _vectors(cmd, "reference_color", "reference_mg")
    if excluded_rv is not None:
        t, _, s = _vectors(excluded_rv, "t_day", "rv_kms", "sigma_kms")
        inst = np.asarray(excluded_rv["instrument"], str)
        if inst.shape != t.shape or not set(inst) <= set(rv["labels"]) or np.any(s <= 0):
            raise ValueError("excluded RVs need fitted instruments and positive errors")
    data = et._JointData(al, times, None, 1, result["settings"]["quadratic_ephemeris"], True, c_funcs)
    sky, joint = _refits(result, data, n_refits, seed) if n_refits else ([], [])
    with plt.rc_context({"font.family": "serif", "mathtext.fontset": "dejavuserif",
                         "font.size": 11, "axes.labelsize": 12, "axes.titlesize": 12,
                         "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "legend.fontsize": 9}):
        fig = plt.figure(figsize=(22.5, 14.8))
        grid = fig.add_gridspec(3, 4, wspace=.315, hspace=.245, top=.90, bottom=.065,
                                left=.065, right=.975, height_ratios=[1, 1, .93])
        axes = [[fig.add_subplot(grid[i, j]) for j in range(4)] for i in (0, 1)]
        axes.append([fig.add_subplot(grid[2, :2]), fig.add_subplot(grid[2, 2]),
                     fig.add_subplot(grid[2, 3])])
        _draw(fig, axes, result["best"], data, rv, labels, excluded_rv, photometry,
              cmd, source_id, parallax_bias_mas, inner_mass_msun, sky, joint, n_refits)
        if output is not None:
            fig.savefig(output, dpi=220, bbox_inches="tight")
    return fig


def _draw(fig, axes, fit, data, rv, labels, excluded, phot, cmd, sid, bias, mass,
          sky, joint, count):
    from matplotlib.ticker import MaxNLocator

    al, times, lib = data.al, data.etv, data.c_funcs
    orbit, residual, mass_plot, light = axes[0]
    color, velocity, ecc_plot, timing = axes[1]
    inner_plot, rv_res, oc_res = axes[2]
    elements = _elements(fit)
    outer, omega, ci, ac, asi, amp, plx = elements
    p = fit["parameters"]
    inner = fit["inner"]
    P, e, a0 = outer.period_days, outer.eccentricity, np.hypot(ac, asi)
    inc = np.degrees(np.arccos(ci))
    pi = plx - bias
    K = et.TAU*amp*et.C_KM_S/(P*86400*np.sqrt(1-e*e))
    title = "Eclipsing binary" if sid is None else f"Gaia DR4 {sid}"
    fig.text(.065, .963, title, size=18, weight="bold")
    fig.text(.975, .963, "Joint fit to astrometry, radial velocities and eclipse timings",
             ha="right", size=16)
    fig.text(.065, .936, f"$P_1$ = {inner.period_days:.6f} d     $e_1$ = {inner.eccentricity:.3f}     "
             f"$K_1$ = {fit['inner_K_kms']:.2f} km/s     $P_2$ = {P:.2f} d     $e_2$ = {e:.3f}     "
             f"$K_{{AB}}$ = {K:.2f} km/s     $A_{{LTTE}}$ = {amp:.1f} s", size=13)
    warning = "  (boundary)" if fit["boundary"] else ""
    fig.text(.975, .936, f"$χ^2_ν$ = {fit['reduced_chi2']:.2f} ({fit['degrees_of_freedom']} dof){warning}",
             ha="right", size=13)

    ref = al.time_reference
    year0 = 2000 + (ref["reference_epoch_jd"]-2451545.)/365.25
    year_label = f"Year ({ref['time_scale']})"
    t = data.al_t
    phase = np.linspace(0., 1., 401)
    for _, _, _, _, trial, (A, B, F, G) in sky[:42]:
        X, Y, _ = _native_basis(phase*trial.period_days, trial, lib)
        orbit.plot(B*X+G*Y, A*X+F*Y, color=".84", lw=.65)
    xb, yb = _sky(elements, phase*P, lib)
    orbit.plot(xb, yb, color=BLUE, lw=2)
    east, north = _sky(elements, t, lib)
    diff = al.ast_obs - fit["predicted_al_mas"]
    x = east + diff*np.sin(al.psi)
    y = north + diff*np.cos(al.psi)
    orbit.plot(x, y, "ko", ms=3.5)
    orbit.plot(0, 0, "+", color="k", ms=12)
    xx, yy = np.r_[x, xb, 0], np.r_[y, yb, 0]
    pad = .12*max(np.ptp(xx), np.ptp(yy))
    orbit.set_xlim(xx.max()+pad, xx.min()-pad)
    orbit.set_ylim(yy.min()-3*pad, yy.max()+pad)
    orbit.set_aspect("equal", adjustable="datalim")
    orbit.set(xlabel=r"$\Delta\alpha^*$ [mas]", ylabel=r"$\Delta\delta$ [mas]",
              title="Joint fit to the photocenter orbit")
    orbit.text(.03, .035, f"$P_2$ = {P:.0f} d,   $e_2$ = {e:.3f}\n"
               f"$a_0$ = {a0:.3f} mas,   $i_2$ = {inc:.1f}°", transform=orbit.transAxes)

    sub = residual.get_subplotspec().subgridspec(2, 1, hspace=.09)
    residual.remove()
    D, _ = _baseline(al, 1)
    coef = np.linalg.lstsq(D/al.ast_err[:, None], al.ast_obs/al.ast_err, rcond=None)[0]
    for j, (name, r) in enumerate([("5 parameters", al.ast_obs-D@coef), ("Joint fit", diff)]):
        ax = fig.add_subplot(sub[j])
        ax.errorbar(year0 + al.t_ast_yr, r, al.ast_err, fmt="ko", ms=3, lw=.8)
        ax.axhline(0, color=".5", lw=.8, ls="--")
        ax.set_ylabel("AL residual [mas]")
        ax.margins(y=.28)
        reduced = fit["reduced_chi2_al"] if j else np.sum((r/al.ast_err)**2)/(len(t)-5)
        ax.text(.02, .96, f"{name}   $χ^2_ν$ = {reduced:.2f}",
                va="top", transform=ax.transAxes)
        if j == 0:
            ax.set_title(f"Astrometry ({len(t)} scans)")
            ax.tick_params(labelbottom=False)
        else:
            ax.set_xlabel(year_label)

    if cmd is not None and pi > 0:
        if "reference_color" in cmd:
            color.scatter(cmd["reference_color"], cmd["reference_mg"], s=.25, c=".75", rasterized=True)
        color.plot(cmd["bp_rp"], cmd["g_mag"]+5*np.log10(pi/100), "*", ms=18, mfc=RED, mec="k")
        color.invert_yaxis()
        color.set(xlabel=r"$G_{\rm BP}-G_{\rm RP}$ [mag]", ylabel="$M_G$ [mag]",
                  title=f"$G$ = {cmd['g_mag']:.2f}, parallax = {pi:.3f} mas")
    else:
        color.plot(np.degrees(al.psi) % 180, diff/al.ast_err, "ko", ms=4)
        color.axhline(0, color=BLUE, lw=1)
        color.set(xlabel="Scan angle [deg]", ylabel="AL residual [σ]", title="Scan dependence")

    for group, is_joint in [(sky, False), (joint, True)]:
        if not group:
            continue
        rows = [(o.period_days, o.eccentricity, np.hypot(x, y), par)
                for o, _, _, x, y, _, par in group] if is_joint else [r[:4] for r in group]
        periods, ecc, axis, parallax = np.asarray(rows).T
        style = dict(s=4, rasterized=True, edgecolors="none")
        if pi > 0:
            valid = (parallax > bias) & (axis > 0)
            periods, ecc = periods[valid], ecc[valid]
            height = (axis[valid]/(parallax[valid]-bias))**3/(periods/365.25)**2
            shade = np.log10(height)
        else:
            height = shade = axis
        if is_joint and len(periods):
            sc = mass_plot.scatter(periods, height, c=ecc, cmap="viridis", vmin=0, vmax=1, **style)
            fig.colorbar(sc, ax=mass_plot, pad=.02).set_label("$e_2$")
            sc = ecc_plot.scatter(periods, ecc, c=shade, cmap="plasma", **style)
            fig.colorbar(sc, ax=ecc_plot, pad=.02).set_label(
                r"$\log_{10}(f_{\rm phot}/M_\odot)$" if pi > 0 else "$a_0$ [mas]")
        elif not is_joint:
            mass_plot.scatter(periods, height, color=".78", **style)
            ecc_plot.scatter(periods, ecc, color=".78", **style)
    fm = (a0/pi)**3/(P/365.25)**2 if pi > 0 else None
    mass_plot.plot(P, fm if fm is not None else a0, "kx", ms=10, mew=1.8)
    ecc_plot.plot(P, e, "kx", ms=10, mew=1.8)
    for ax in (mass_plot, ecc_plot):
        ax.set_xlabel("$P_2$ [d]")
        ax.xaxis.set_major_locator(MaxNLocator(4))
    mass_plot.set_ylabel(r"$f_{\rm phot}$ [$M_\odot$]" if pi > 0 else "$a_0$ [mas]")
    mass_plot.set_title(f"Joint mass function = {fm:.4g} $M_\\odot$" if pi > 0 else "Photocenter size")
    ecc_plot.set(ylabel="$e_2$", ylim=(0, 1), title="Local refits (gray = astrometry only)")
    if mass is not None and pi > 0:
        dark = primary_rv_companion_mass(P, 0., 90., et.TAU*a0*et.AU_KM/(pi*P*86400), mass)
        ecc_plot.set_title(f"$M_3$ = {dark:.2f} $M_\\odot$ if dark ($M_{{12}}$ = {mass:g})")
    if mass is not None and 0 < inc < 180:
        mt = primary_rv_companion_mass(P, e, inc, K, mass)
        timing.text(.035, .04, f"Timing $M_3$ = {mt:.2f} $M_\\odot$", transform=timing.transAxes,
                    bbox=dict(facecolor="white", edgecolor="none", alpha=.8))
    _clocks(axes, fit, data, rv, labels, excluded, phot, elements, joint, year0, year_label)


def _clocks(axes, fit, data, rv, labels, excluded, phot, elements, joint, year0, year_label):
    light = axes[0][3]
    velocity, timing = axes[1][1], axes[1][3]
    inner_plot, rv_res, oc_res = axes[2]
    times, lib = data.etv, data.c_funcs
    p, inner = fit["parameters"], fit["inner"]
    q = p.get("etv_quadratic_s_per_cycle2", 0.)
    origin = times.reference_epoch_days
    key = "primary" if "primary" in times.kind else times.kind[0]
    epoch = origin + p["etv_offset_s:"+key]/86400

    def phase(t):
        delay, _ = _delay_rate(elements, t, lib)
        cycles = (t-origin)/inner.period_days
        return ((t-epoch-(delay+.5*q*cycles**2)/86400)/inner.period_days+.25) % 1-.25

    def predict(t):
        return et.gm.predict_radial_velocities(np.ascontiguousarray(t), inner.period_days,
            inner.tp_days, inner.eccentricity, fit["inner_omega_rad"], fit["inner_K_kms"], 0., lib)

    def year(t):
        return year0+t/365.25

    t = times.t_day
    residual = times.o_minus_c_s-fit["predicted_oc_s"]
    oc = residual + _delay_rate(elements, t, lib)[0]
    for j, label in enumerate(np.unique(labels)):
        mask = labels == label
        for ax, y in [(timing, oc), (oc_res, residual)]:
            ax.errorbar(year(t[mask]), y[mask]/60, times.sigma_s[mask]/60,
                        fmt="os^Dv"[j % 5], ms=4, color=("k", RED, "#008673", "#9956ab")[j % 4],
                        lw=.9, label=label)
    timing.legend(frameon=False, ncol=2)
    timing.set(title=f"Eclipse timings ({len(t)})", xlabel=year_label, ylabel="O − C [min]")
    oc_res.set(title=f"Timing residuals   $χ^2_ν$ = {fit['reduced_chi2_etv']:.2f}",
               xlabel=year_label, ylabel="O − C after fit [min]")
    oc_res.axhline(0, color=BLUE, lw=1)
    for ax, dates, i in [(timing, t, 0), (velocity, rv["t_day"], 1)]:
        grid = np.linspace(min(dates), max(dates), 1001)
        scale = 60 if i == 0 else 1
        for draw in joint[:40]:
            ax.plot(year(grid), _delay_rate(draw, grid, lib)[i]/scale, color=".83", lw=.6, zorder=0)
        ax.plot(year(grid), _delay_rate(elements, grid, lib)[i]/scale, color=BLUE, lw=1.8)
    if phot is None:
        light.errorbar(t % elements[0].period_days/elements[0].period_days,
                       oc/60, times.sigma_s/60, fmt="ko", ms=4)
        grid = np.linspace(0, 1, 501)
        light.plot(grid, _delay_rate(elements, grid*elements[0].period_days, lib)[0]/60, color=BLUE)
        light.set(title="Light travel time", xlabel="Orbit 2 phase", ylabel="O − C [min]")
    else:
        t, mag = _vectors(phot, "t_day", "g_mag")
        light.plot(phase(t), mag, "ko", ms=3)
        if "model_mag" in phot.keys():
            light.plot(phot["model_phase"], phot["model_mag"], color=RED, lw=1)
        light.invert_yaxis()
        light.set(title=f"Photometry ({len(t)})", xlabel="Orbit 1 phase", ylabel="$G$ [mag]")

    grid = np.linspace(-.25, .75, 801)
    inner_plot.plot(grid, predict(epoch+grid*inner.period_days), color=BLUE, lw=1.8)
    rv_res.axhline(0, color=BLUE, lw=1)
    for table in (rv, excluded):
        if table is None:
            continue
        t, y, err = _vectors(table, "t_day", "rv_kms", "sigma_kms")
        y = y - np.array([fit["offsets_kms"][str(k)] for k in table["instrument"]])
        outer = _delay_rate(elements, t, lib)[1]
        x = phase(t)
        v = predict(epoch+x*inner.period_days)
        style = dict(fmt="o", color="k", ms=4, lw=.9, label=f"Used ({len(t)})")
        if table is excluded:
            style.update(fmt="s", color=RED, mfc="white", label=f"Flagged ({len(t)})")
        else:
            err = rv["sigma_effective_kms"]
        inner_plot.errorbar(x, y-outer, err, **style)
        velocity.errorbar(year(t), y-v, err, **style)
        rv_res.errorbar(x, y-v-outer, err, **style)
    if excluded is not None:
        inner_plot.legend(frameon=False, ncol=2, loc="lower center")
    inner_plot.set(title=f"Inner orbit ({len(rv['t_day'])} fitted RVs)",
                   xlabel="Orbit 1 phase", ylabel="RV − γ − outer RV [km/s]")
    velocity.set(title="Outer orbit", xlabel=year_label, ylabel="RV − γ − inner RV [km/s]")
    rv_res.set(title=f"RV residuals   $χ^2_ν$ = {fit['reduced_chi2_rv']:.2f}",
               xlabel="Orbit 1 phase", ylabel="O − C [km/s]")
    from matplotlib.ticker import MaxNLocator
    for ax in (timing, oc_res, velocity):
        ax.xaxis.set_major_locator(MaxNLocator(5))

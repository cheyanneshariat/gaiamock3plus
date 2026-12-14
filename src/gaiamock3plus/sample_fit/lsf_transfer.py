"""Optional isolated-star LSF transfer with color, time and CCD support.

All instrument coefficients are inferred from isolated-star samples.  Time
origins use a cubic spline, CCD origins use a centered linear detector index,
and every calibration star has independent five-parameter astrometry. Optional
color origins shift each component's own color table. A
coordinate adapter applies the learned origins to existing sample likelihoods.
The two-stage covariance omits shape/origin cross terms and is deliberately not
advertised as a complete calibration covariance.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time
import traceback

import numpy as np
from scipy.interpolate import BSpline, PchipInterpolator
from scipy.optimize import least_squares, minimize_scalar

from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as el


def _ccd(data):
    ccd = np.asarray(data.get("ccd_indices"), float)
    if ccd.shape != (np.asarray(data["counts"]).shape[1],):
        raise ValueError("explicit CCD indices are required, one per CCD window")
    if not np.all(np.isfinite(ccd)):
        raise ValueError("CCD indices must be finite")
    return ccd


def origin_design(data, specification):
    """Shared origin design [dimensionless], observations by CCD by coefficient."""
    t = np.asarray(data["t"], float)
    ccd = _ccd(data)
    lo, hi = specification["time_support"]
    if np.any(~np.isfinite(t)) or np.any((t < lo) | (t > hi)):
        raise ValueError("time origin cannot extrapolate outside calibration support")
    clo, chi = specification["ccd_support"]
    if np.any((ccd < clo) | (ccd > chi)) or np.any(~np.isin(ccd, specification["ccd_values"])):
        raise ValueError("CCD origin cannot extrapolate outside calibration support")
    columns = []
    knots = specification.get("spline_knots")
    if knots is not None:
        basis = BSpline.design_matrix(t, np.asarray(knots), 3).toarray()
        basis = basis[:, :-1] - np.asarray(specification["spline_mean"])[None, :-1]
        columns.append(np.broadcast_to(basis[:, None, :], (len(t), len(ccd), basis.shape[1])))
    if specification["ccd_enabled"]:
        columns.append(np.broadcast_to((ccd-specification["ccd_center"])[None, :, None],
                                       (len(t), len(ccd), 1)))
    color_grid = specification.get("color_origin_grid")
    if color_grid is not None:
        if len(color_grid)<2:
            raise ValueError("color origins require at least two calibration colors")
        weights = el._colour_weights(float(data["nu"][0]),np.asarray(color_grid))
        for field in (1,2):
            basis = (weights[:-1]-np.asarray(specification["color_origin_mean"])[field-1,:-1])
            basis = (np.asarray(data["fov"])==field)[:,None]*basis[None,:]
            columns.append(np.broadcast_to(basis[:,None,:],(len(t),len(ccd),len(basis[0]))))
    return np.concatenate(columns, axis=-1) if columns else np.empty((len(t), len(ccd), 0))


def apply_transfer(data, transfer):
    """Return a fresh likelihood dictionary using measured time/CCD origins.

    x has mas units.  A positive fitted origin places the profile at positive
    offset, hence the adapter subtracts that origin from sample coordinates.
    Counts, errors and original sample arrays are preserved.
    """
    if data.get("lsf_transfer_id") is not None:
        raise ValueError("origin correction has already been applied")
    color = np.asarray(data.get("nu"),float)
    grid = transfer["calibration"]["nu_grid"]
    if color.shape != (2,) or np.any(~np.isfinite(color)) or np.any((color < grid[0]) | (color > grid[-1])):
        raise ValueError("both source colors must lie inside the calibration color support")
    spec = transfer["origin"]["specification"]
    design = origin_design(data, spec)
    n_color = 2*(len(spec["color_origin_grid"])-1) if spec.get("color_origin_grid") is not None else 0
    n_common = design.shape[-1]-n_color
    shift = design[...,:n_common] @ np.asarray(transfer["origin"]["coefficients_mas"])[:n_common]
    model = _color_origin_model(transfer["calibration"],transfer["origin"])
    model = observed_color_model(model,color,transfer["metadata"].get("color_interpolation","linear"))
    return dict(data, x_raw=np.asarray(data["x"]), x=np.asarray(data["x"])-shift[..., None],
                lsf_model=model,
                lsf_transfer_id=transfer["metadata"]["transfer_id"],
                calibration_uncertainty_complete=False,
                lsf_origin_correction_mas=shift)


def _specification(calibrators, time_spacing, ccd, time_support, color_grid=None):
    times = np.concatenate([np.asarray(v["data"]["t"]) for v in calibrators])
    detectors = np.concatenate([_ccd(v["data"]) for v in calibrators])
    if time_support is None:
        time_support = [float(times.min()), float(times.max())]
    lo, hi = map(float, time_support)
    if not hi > lo or times.min() < lo or times.max() > hi:
        raise ValueError("declared time support must cover calibration observations")
    spec = dict(time_support=[lo, hi], ccd_support=[float(detectors.min()), float(detectors.max())],
                ccd_values=np.unique(detectors).tolist(),
                ccd_enabled=bool(ccd), ccd_center=float(np.mean(np.unique(detectors))), spline_knots=None)
    if ccd and len(np.unique(detectors)) < 2:
        raise ValueError("CCD slope needs at least two distinct detectors")
    if time_spacing is not None:
        if time_spacing <= 0:
            raise ValueError("time knot spacing must be positive")
        interior = np.arange(lo+time_spacing, hi-1e-10, time_spacing)
        knots = np.r_[[lo]*4, interior, [hi]*4]
        spec.update(spline_knots=knots.tolist(),
                    spline_mean=BSpline.design_matrix(times, knots, 3).toarray().mean(axis=0).tolist())
    if color_grid is not None:
        means=[]
        for field in (1,2):
            weights=[el._colour_weights(float(v["nu_eff"]),np.asarray(color_grid)) for v in calibrators]
            count=[int(np.sum(np.asarray(v["data"]["fov"])==field)) for v in calibrators]
            means.append(np.average(weights,axis=0,weights=count).tolist())
        spec.update(color_origin_grid=list(map(float,color_grid)),color_origin_mean=means)
    return spec


def _color_origin_model(calibration, origin):
    """Encode component-specific learned color origins in a fresh static table."""
    spec = origin["specification"]
    if spec.get("color_origin_grid") is None:
        return calibration["model"]
    grid = np.asarray(spec["color_origin_grid"])
    n = len(grid)-1
    coefficient = np.asarray(origin["coefficients_mas"])[-2*n:].reshape(2,n)
    model = calibration["model"]
    curves = np.empty_like(model["nominal_fov"])
    for field in (1,2):
        for j,nu in enumerate(model["nu"]):
            weight = el._colour_weights(nu,grid)[:-1]-np.asarray(spec["color_origin_mean"])[field-1,:-1]
            shift = weight@coefficient[field-1]
            curves[field-1,j] = np.interp(gs._GRID01-shift,gs._GRID01,model["nominal_fov"][field-1,j],left=0.,right=0.)
    return dict(model,nominal_fov=curves,nominal=curves.mean(axis=0),
                calibration_id=str(model.get("calibration_id",""))+"_color_origin")


def observed_color_model(model, colors, interpolation="linear"):
    """Positive PCHIP interpolation at actual component colors, with unit area.

    The GS adapter stores only the one or two colors used in this likelihood.
    It adds no fitted shape amplitudes and never extrapolates in color.
    """
    if interpolation=="linear":
        return model
    if interpolation!="pchip":
        raise ValueError("unknown color interpolation")
    nu=np.unique(np.asarray(colors,float))
    grid=np.asarray(model["nu"])
    if len(grid)<2:
        raise ValueError("PCHIP color interpolation requires at least two knots")
    if np.any((nu<grid[0])|(nu>grid[-1])):
        raise ValueError("color interpolation cannot extrapolate")
    curves=PchipInterpolator(grid,model["nominal_fov"],axis=1,extrapolate=False)(nu)
    if np.any(~np.isfinite(curves)) or np.any(curves<0):
        raise ValueError("color interpolation produced invalid profiles")
    curves/=np.sum(curves,axis=-1,keepdims=True)*.1/gs.PIX
    return dict(model,nu=nu,nominal_fov=curves,nominal=curves.mean(axis=0),
                calibration_id=str(model.get("calibration_id",""))+"_pchip")


def isolated_window_positions(calibrators, calibration):
    """Measure one position per window, profiling counts and background.

    Local measurement errors condition on the supplied profile and diagonal
    errors. They only weight the origin regression, not a final orbit interval.
    """
    rows = []
    for star in el._prepare(calibrators, calibration["nu_grid"], training=False):
        d = star["data"]
        x = np.asarray(d["x"])
        center = star["matrix"] @ star["start"]
        y, error = np.empty(x.shape[:2]), np.empty(x.shape[:2])
        for i in range(x.shape[0]):
            field = int(star["fov"][i])
            curve = gs._table_nominal(calibration["model"], star["nu"], field)
            for j in range(x.shape[1]):
                def residual(u):
                    profile = np.interp(x[i, j]-u, gs._GRID01, curve, left=0., right=0.)
                    return el._linear_photometry(profile, d["counts"][i, j], d["sigma"][i, j])[0]
                opt = minimize_scalar(lambda u: np.sum(residual(u)**2),
                                      bounds=(center[i]-20., center[i]+20.), method="bounded",
                                      options={"xatol": 1e-7})
                if not opt.success or abs(opt.x-center[i]) > 19.9:
                    raise ValueError("isolated-window position failed or reached search boundary")
                derivative = (residual(opt.x+.001)-residual(opt.x-.001))/.002
                information = float(derivative @ derivative)
                if not np.isfinite(information) or information <= 0:
                    raise ValueError("isolated-window position has no information")
                y[i, j], error[i, j] = opt.x, information**-.5
        rows.append(dict(label=star["label"], matrix=star["matrix"], positions=y,
                         errors=error, data=d, nu_eff=star["nu"]))
    return rows


def fit_origins(calibrators, calibration, specification, smoothness_sigma_mas=.5):
    """Fit shared origins with every calibrator's astrometry as a nuisance."""
    if not np.isfinite(smoothness_sigma_mas) or smoothness_sigma_mas <= 0:
        raise ValueError("origin smoothness prior width must be positive")
    measurements = isolated_window_positions(calibrators, calibration)
    designs = [origin_design(v["data"], specification) for v in measurements]
    n_origin = designs[0].shape[-1]
    n_parameter = n_origin + 5*len(measurements)
    matrices, observed, errors = [], [], []
    for i, (v, design) in enumerate(zip(measurements, designs)):
        mat = np.zeros((v["positions"].size, n_parameter))
        mat[:, :n_origin] = design.reshape(-1, n_origin) if n_origin else np.empty((v["positions"].size, 0))
        mat[:, n_origin+5*i:n_origin+5*(i+1)] = np.repeat(v["matrix"], v["positions"].shape[1], axis=0)
        matrices.append(mat)
        observed.append(v["positions"].ravel())
        errors.append(v["errors"].ravel())
    matrix, y, sigma = np.vstack(matrices), np.concatenate(observed), np.concatenate(errors)
    weighted, value = matrix/sigma[:, None], y/sigma
    n_color = 2*(len(specification["color_origin_grid"])-1) if specification.get("color_origin_grid") is not None else 0
    n_spline = n_origin-int(specification["ccd_enabled"])-n_color
    # The omitted final spline coefficient is a gauge. Penalize second
    # differences of the complete vector, with that coefficient fixed at zero.
    if n_spline:
        difference = np.diff(np.eye(n_spline+1), n=2, axis=0)[:, :-1]
        penalty = np.zeros((len(difference), n_parameter))
        penalty[:, :n_spline] = difference/smoothness_sigma_mas
        augmented, augmented_y = np.vstack([weighted, penalty]), np.r_[value, np.zeros(len(penalty))]
    else:
        augmented, augmented_y = weighted, value
    q, _, rank, _ = np.linalg.lstsq(augmented, augmented_y, rcond=1e-10)
    data_rank = int(np.linalg.matrix_rank(weighted))
    if data_rank != n_parameter:
        raise ValueError("isolated-star data do not identify origin and astrometric terms")
    r = (y-matrix@q)/sigma
    covariance = np.linalg.inv(augmented.T@augmented)
    return dict(specification=specification, coefficients_mas=q[:n_origin].tolist(),
                conditional_covariance_mas2=covariance[:n_origin, :n_origin].tolist(),
                astrometry=q[n_origin:].reshape(-1, 5).tolist(),
                n_parameters=n_parameter, data_rank=data_rank, rank=int(rank),
                chi2=float(r@r), degrees_of_freedom=len(r)-n_parameter,
                smoothness_sigma_mas=smoothness_sigma_mas,
                uncertainty_status="conditional_origin_regression_only")


def fit_transfer(calibrators, nu_grid, time_spacing=None, ccd=False, time_support=None,
                 max_nfev=100, rounds=1, provenance=None, color_origins=False,color_interpolation="linear"):
    """Fit optional color-table and time/CCD-origin corrections from samples.

    Additional color knots require actual off-knot isolated calibrators.
    No simulation truth, target sample or target fit enters this function.
    """
    if rounds < 1:
        raise ValueError("at least one calibration round is required")
    if color_interpolation not in ("linear","pchip"):
        raise ValueError("unknown color interpolation")
    spec = _specification(calibrators, time_spacing, ccd, time_support,nu_grid if color_origins else None)
    cal = el.fit_calibration(calibrators, nu_grid=nu_grid, max_nfev=max_nfev, provenance=provenance)
    origin = fit_origins(calibrators, cal, spec)
    transfer = dict(calibration=cal, origin=origin,
                    metadata=dict(transfer_id="fitting", uncertainty_status="calibration_uncertainty_not_propagated"))
    if color_origins and rounds>1:
        raise ValueError("color-origin tables currently support one frozen-shape regression round")
    for _ in range(rounds-1):
        adjusted = [dict(v, data=apply_transfer(v["data"], transfer)) for v in calibrators]
        cal = el.fit_calibration(adjusted, nu_grid=nu_grid, max_nfev=max_nfev, provenance=provenance)
        # Re-estimate total origins against original coordinates and updated shape.
        origin = fit_origins(calibrators, cal, spec)
        transfer.update(calibration=cal, origin=origin)
    digest = hashlib.sha256()
    digest.update(cal["metadata"]["data_sha256"].encode())
    digest.update(json.dumps(origin, sort_keys=True).encode())
    transfer["metadata"].update(transfer_id=digest.hexdigest(), source_labels=[v["label"] for v in calibrators],
        time_spacing_years=time_spacing, ccd_enabled=bool(ccd), color_knots=list(map(float, nu_grid)),
        iterations=rounds, provenance=dict(provenance or {}), success=cal["metadata"]["success"],
        color_interpolation=color_interpolation,
        calibration_uncertainty_complete=False,
        uncertainty_reason="alternating shape/origin fit omits cross covariance and model-family error")
    return transfer


def save_transfer(directory, transfer):
    """Write a new reusable transfer bundle, preserving any previous bundle."""
    out = Path(directory)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    el.save_calibration(out/"calibration.npz",transfer["calibration"])
    (out/"transfer.json").write_text(json.dumps(dict(origin=transfer["origin"],metadata=transfer["metadata"]),indent=2)+"\n")


def load_transfer(directory):
    out = Path(directory)
    transfer = json.loads((out/"transfer.json").read_text())
    transfer["calibration"] = el.load_calibration(out/"calibration.npz")
    return transfer


def evaluate_transfer(stars, transfer, excluded_labels=(), max_nfev=100):
    """Freeze instrument terms, refit test-star astrometry and retain residuals."""
    forbidden = set(transfer["metadata"]["source_labels"]) | set(excluded_labels)
    if forbidden & {v["label"] for v in stars}:
        raise ValueError("evaluation identities overlap calibration or model-selection stars")
    adapted = [dict(v, data=apply_transfer(v["data"], transfer)) for v in stars]
    rows=[]
    for item in adapted:
        evaluated_calibration=dict(transfer["calibration"],model=item["data"]["lsf_model"])
        rows.extend(el.evaluate_isolated([item],evaluated_calibration,max_nfev=max_nfev))
    for item, row in zip(adapted, rows):
        d = dict(item["data"], nu=(item["nu_eff"], item["nu_eff"]))
        mat = np.column_stack((np.sin(d["psi"]), np.cos(d["psi"]), d["plx_factor"],
                              d["t"]*np.sin(d["psi"]), d["t"]*np.cos(d["psi"])))
        u = mat@np.asarray(row["astrometry"])
        p = gs._profile(d, d["x"], u[:, None, None], 0)
        residual, _, _ = el._linear_photometry(p, d["counts"], d["sigma"])
        row["ccd_chi2_per_sample"] = np.mean(residual**2, axis=(0, 2)).tolist()
        edges = np.linspace(*transfer["origin"]["specification"]["time_support"], 6)
        row["time_bin_chi2_per_sample"] = [float(np.mean(residual[(d["t"] >= a)&(d["t"] < b)]**2))
                                           if np.any((d["t"] >= a)&(d["t"] < b)) else None
                                           for a, b in zip(edges[:-1], edges[1:])]
    return rows


def choose_candidate(screen_rows, tolerance=.02, improvement=.05, valid_names=None):
    """Use independent screening residuals only, choosing adequate simplicity.

    Candidate ordering is declared in advance from simplest to most complex.
    An extension needs mean chi2/dof improvement >=0.05 and no screen star
    worsening by >0.10. Among eligible candidates choose the first within 0.02
    of the minimum. These are exploratory screening thresholds, not a calibrated
    test of a real instrument or a rule derived from target orbit truth.
    """
    names = list(screen_rows)
    if not names or not screen_rows[names[0]]:
        raise ValueError("nonempty independent screening stars are required")
    identities = [v.get("label", i) for i,v in enumerate(screen_rows[names[0]])]
    if any([v.get("label", i) for i,v in enumerate(screen_rows[name])] != identities for name in names):
        raise ValueError("candidate screening identities must match in order")
    valid_names = set(names) if valid_names is None else set(valid_names)
    if names[0] not in valid_names:
        raise ValueError("baseline calibration failed; model selection cannot proceed")
    if not all(v["success"] and np.isfinite(v["chi2_per_dof"]) for v in screen_rows[names[0]]):
        raise ValueError("baseline screening fit failed; model selection cannot proceed")
    baseline = np.asarray([v["chi2_per_dof"] for v in screen_rows[names[0]]])
    eligible = [names[0]]
    for name in names[1:]:
        if name not in valid_names or not all(v["success"] and np.isfinite(v["chi2_per_dof"]) for v in screen_rows[name]):
            continue
        values = np.asarray([v["chi2_per_dof"] for v in screen_rows[name]])
        if np.mean(baseline-values) >= improvement and np.max(values-baseline) <= .10:
            eligible.append(name)
    score = {name: float(np.mean([v["chi2_per_dof"] for v in screen_rows[name]])) for name in names}
    best = min(score[name] for name in eligible)
    selected = next(name for name in eligible if score[name] <= best+tolerance)
    return dict(selected=selected, scores=score, eligible=eligible,
                thresholds=dict(mean_improvement=improvement, maximum_star_worsening=.10, simplicity_tolerance=tolerance))


def run(output, domains=("control", "colour", "time", "ccd", "phase", "combined"),
        n_transits=24, targets=4, max_nfev=100, test_seed_base=163000,target_seed_base=164000,
        interpolation_choices=("linear",)):
    """New-stream simulated comparison with training/screen/test identities."""
    from gaiamock3plus import gaiamock as gm
    from gaiamock3plus.sample_fit.lsf_domain_validation import make_star, jsonable
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    if (out/"design.json").exists():
        raise FileExistsError("new output required; previous attempts are preserved")
    colors = np.linspace(1.24, 1.72, 9)
    screening_colors = np.arange(1.27, 1.70, .06)
    test_colors = np.arange(1.285, 1.72, .06)
    design = dict(simulation_only=True, domains=list(domains), n_transits=n_transits, targets=targets,
                  max_nfev=max_nfev, color_knots=colors.tolist(), calibration_seeds=list(range(161000,161018)),
                  screening_seeds=list(range(162000,162008)), test_seeds=list(range(test_seed_base,test_seed_base+8)),
                  target_seeds=list(range(target_seed_base,target_seed_base+targets)),
                  interpolation_choices=list(interpolation_choices),isolated_star_max_nfev=max_nfev,
                  source_sha256={str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                 [Path(__file__), Path(el.__file__), Path(__file__).with_name("lsf_domain_validation.py")]},
                  input_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                [Path(gs.__file__).parent/"data"/"gaia_edr3_lsf_digitized.csv",
                                 Path(gs.__file__).parent/"data"/"gaia_edr3_lsf_basis_digitized.csv"]},
                  truth="unchanged independent analytic perturbations in lsf_domain_validation; imposed sensitivity amplitudes",
                  selection="screen isolated stars only; choose_candidate thresholds frozen in source; targets unused",
                  target_fit="local injected basin with independent noisy imaging priors, conditional fixed-calibration errors",
                  uncertainty="shape/origin cross covariance and model-family error omitted; no total errors or coverage claim")
    (out/"design.json").write_text(json.dumps(design, indent=2)+"\n")
    (out/"executed_lsf_transfer.py").write_text(Path(__file__).read_text())
    def star(nu, seed, label, domain, target=False):
        item, truth = make_star(nu, seed, label, domain, max(32,n_transits) if target else n_transits, target=target)
        # Observable detector metadata is supplied explicitly by the simulator.
        # No fitted coefficient is copied from simulation truth.
        item["data"]["ccd_indices"] = np.array([0,7])
        return item, truth
    for domain in domains:
        start = time.monotonic()
        row = dict(domain=domain, status="started")
        try:
            training = [star(nu,161000+i,f"training_{i}",domain)[0] for i,nu in enumerate(np.repeat(colors,2))]
            screening = [star(nu,162000+i,f"screening_{i}",domain)[0] for i,nu in enumerate(screening_colors)]
            testing = [star(nu,test_seed_base+i,f"test_{i}",domain)[0] for i,nu in enumerate(test_colors)]
            cal_static = el.fit_calibration(training, nu_grid=np.array([1.24,1.48,1.72]),max_nfev=max_nfev,
                                            provenance=dict(kind="SIMULATION", new_seed_streams=True))
            cal_dense = el.fit_calibration(training, nu_grid=colors,max_nfev=max_nfev,
                                           provenance=dict(kind="SIMULATION", new_seed_streams=True, off_knot_training=True))
            for name, cal in [("static",cal_static),("dense",cal_dense)]:
                el.save_calibration(out/f"{domain}_{name}.npz",cal)
            candidates = {}
            settings = [("static",cal_static,None,False,False), ("dense",cal_dense,None,False,False),
                        ("dense_color_origin",cal_dense,None,False,True),
                        ("dense_color_origin_ccd",cal_dense,None,True,True),
                        ("dense_color_origin_ccd_time_0.4",cal_dense,.4,True,True),
                        ("dense_color_origin_ccd_time_0.2",cal_dense,.2,True,True)]
            for name,cal,spacing,ccd,color_origins in settings:
                specification = _specification(training, spacing, ccd, [-2.65,2.65],colors if color_origins else None)
                origin = fit_origins(training,cal,specification)
                for interpolation in interpolation_choices:
                    key=name if interpolation=="linear" else name+"_"+interpolation
                    candidates[key] = dict(calibration=cal,origin=origin,
                        metadata=dict(transfer_id=f"{domain}_{key}",source_labels=[v["label"] for v in training],
                                      color_interpolation=interpolation,
                                      uncertainty_status="calibration_uncertainty_not_propagated",
                                      calibration_uncertainty_complete=False))
            row["calibration"] = {name:cal["metadata"] for name,cal in [("static",cal_static),("dense",cal_dense)]}
            row["origins"] = {name:v["origin"] for name,v in candidates.items()}
            row["screening"] = {name:evaluate_transfer(screening,transfer,max_nfev=max_nfev) for name,transfer in candidates.items()}
            valid_names = [name for name,v in candidates.items() if v["calibration"]["metadata"]["success"]
                           and not v["calibration"]["metadata"].get("active_bounds")
                           and v["calibration"]["metadata"]["data_rank"] == v["calibration"]["metadata"]["data_parameters"]]
            selection = choose_candidate(row["screening"],valid_names=valid_names)
            row["selection"] = selection
            selected = candidates[selection["selected"]]
            save_transfer(out/f"{domain}_selected_transfer",selected)
            row["test"] = {name:evaluate_transfer(testing,candidates[name],excluded_labels=[v["label"] for v in screening],max_nfev=max_nfev)
                           for name in dict.fromkeys(["static",selection["selected"]])}
            row["targets"] = []
            for j in range(targets):
                target, truth = star([1.30,1.42,1.54,1.66][j%4],target_seed_base+j,f"target_{j}",domain,True)
                comparisons = []
                for name in dict.fromkeys(["static",selection["selected"]]):
                    data = apply_transfer(target["data"],candidates[name])
                    fit = gs.fit_samples(data,target["start_target"],gm.read_in_C_functions(), prior=target["prior"],
                                         period_bounds=(250.,650.),window_photometry=True,max_nfev=250)
                    comparisons.append(dict(model=name,success=fit["success"],P=fit["p"][5],a0=fit.get("a0_mas"),
                        bias_a0_mas=fit.get("a0_mas",np.nan)-truth["a0"],
                        sigma_a0_stat=fit.get("sigma_a0_mas"),sigma_a0_total=None,
                        uncertainty_status="fixed_calibration_only_no_total_uncertainty",
                        chi2_per_dof=fit.get("chi2_per_dof"),active_bounds=fit["active_bounds"]))
                row["targets"].append(dict(truth=truth,comparisons=comparisons))
            row["status"] = "completed"
        except Exception as error:
            row.update(status="exception",error=repr(error),traceback=traceback.format_exc())
        row["elapsed_seconds"] = time.monotonic()-start
        with (out/"results.jsonl").open("a") as stream:
            stream.write(json.dumps(jsonable(row),allow_nan=False)+"\n")
        print(domain,row["status"],round(row["elapsed_seconds"],2),row.get("selection",{}),flush=True)
    plot(out)


def plot(output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(output)
    rows = [json.loads(s) for s in (out/"results.jsonl").read_text().splitlines()]
    rows = [v for v in rows if v["status"] == "completed"]
    if not rows:
        return
    plt.style.use(Path(__file__).with_name("validation.mplstyle"))
    fig, axes = plt.subplots(1,2,figsize=(11,4.5),layout="constrained")
    for i,row in enumerate(rows):
        for j,name in enumerate(["static",row["selection"]["selected"]]):
            offset = -.12 if j==0 else .12
            color, marker = (".6","s") if j==0 else ("k","o")
            axes[0].plot(np.full(len(row["test"][name]),i+offset),
                         [v["chi2_per_dof"] for v in row["test"][name]],marker,ms=4,color=color,ls="none")
            for target in row["targets"]:
                match = next(v for v in target["comparisons"] if v["model"]==name)
                axes[1].plot(i+offset,match["bias_a0_mas"],marker if match["success"] else "x",ms=4,color=color)
    axes[0].axhline(1.,lw=1,color="#b2182b")
    axes[0].set_ylabel(r"Untouched stars $\chi^2/\mathrm{dof}$")
    axes[1].axhline(0.,lw=1,color="#b2182b")
    axes[1].set_ylabel(r"$a_{0,\mathrm{fit}}-a_{0,\mathrm{true}}$ (mas)")
    for ax in axes:
        ax.set_xticks(range(len(rows)),[v["domain"] for v in rows],rotation=35,ha="right")
        ax.set_xlabel("Injected LSF dependence")
    axes[0].plot([],[],"s",color=".6",label="Static three-color table")
    axes[0].plot([],[],"ko",label="Screen-selected extension")
    axes[0].legend(loc="lower left",bbox_to_anchor=(0.,1.02),ncol=2,fontsize=9)
    for suffix in ("png","pdf"):
        fig.savefig(out/f"lsf_transfer.{suffix}",dpi=250)
    plt.close(fig)
    (out/"lsf_transfer.caption.txt").write_text(
        "SIMULATION. Eighteen isolated training stars span nine color knots. Eight independent screening stars select among a three-knot static table, nine-knot table, per-FoV color origins, linear CCD origins, and cubic-spline time origins. Eight untouched test stars measure predictive residuals. The target comparison uses independent streams per domain and starts near the injected orbit. Calibration, screening, test and target identities and random streams are disjoint. The same streams are reused across domains for paired sensitivities. Points show conditional point-estimate errors. No total calibration uncertainty is available for the extended model. Origin/shape covariance and model-family errors remain unpropagated. Sensitivity amplitudes are imposed, not measured Gaia uncertainties. Phase-dependent origins remain unmodeled. Sample counts and seeds are retained in design.json.\n")


def compare_interpolation(source, output):
    """Screen interpolation choices, then evaluate entirely fresh test streams."""
    from gaiamock3plus import gaiamock as gm
    from gaiamock3plus.sample_fit.lsf_domain_validation import make_star,jsonable
    source,out=Path(source),Path(output)
    out.mkdir(parents=True,exist_ok=False)
    old_design=json.loads((source/"design.json").read_text())
    rows=[json.loads(s) for s in (source/"results.jsonl").read_text().splitlines()]
    n_transits,targets=old_design["n_transits"],old_design["targets"]
    config=dict(old_design,source_campaign=str(source.resolve()),
                test_seeds=list(range(173000,173008)),target_seeds=list(range(174000,174000+targets)),
                interpolation=["linear","pchip"],
                interpolation_selection="same untouched screening stars; no target/test residuals in selection",
                previous_test_use="previous test led to interpolation hypothesis; new test and target streams here",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                source_ledger_sha256=hashlib.sha256((source/"results.jsonl").read_bytes()).hexdigest())
    (out/"design.json").write_text(json.dumps(config,indent=2)+"\n")
    (out/"executed_lsf_transfer.py").write_text(Path(__file__).read_text())
    def star(nu,seed,label,domain,target=False):
        item,truth=make_star(nu,seed,label,domain,max(32,n_transits) if target else n_transits,target=target)
        item["data"]["ccd_indices"]=np.array([0,7])
        return item,truth
    for old in rows:
        domain=old["domain"]
        start=time.monotonic()
        row=dict(domain=domain,status="started")
        try:
            if old["status"]!="completed":
                row.update(status="retained_previous_failure",error=old.get("error"),
                           source_status=old["status"],calibration=old.get("calibration"))
            else:
                cals={name:el.load_calibration(source/f"{domain}_{name}.npz") for name in ("static","dense")}
                candidates={}
                for name,origin in old["origins"].items():
                    for interpolation in ("linear","pchip"):
                        key=name if interpolation=="linear" else name+"_pchip"
                        candidates[key]=dict(calibration=cals["static" if name=="static" else "dense"],
                            origin=origin,metadata=dict(transfer_id=f"{domain}_{key}",
                                source_labels=cals["static"]["metadata"]["source_labels"],
                                color_interpolation=interpolation,calibration_uncertainty_complete=False,
                                uncertainty_status="calibration_uncertainty_not_propagated"))
                screening=[star(nu,162000+i,f"screening_{i}",domain)[0]
                           for i,nu in enumerate(np.arange(1.27,1.70,.06))]
                row["screening"]={name:evaluate_transfer(screening,transfer) for name,transfer in candidates.items()}
                row["selection"]=choose_candidate(row["screening"])
                selected_name=row["selection"]["selected"]
                save_transfer(out/f"{domain}_selected_transfer",candidates[selected_name])
                testing=[star(nu,173000+i,f"test_v3_{i}",domain)[0]
                         for i,nu in enumerate(np.arange(1.285,1.72,.06))]
                baseline_linear=old["selection"]["selected"]
                names=list(dict.fromkeys(["static",baseline_linear,selected_name]))
                row["test"]={name:evaluate_transfer(testing,candidates[name],excluded_labels=[v["label"] for v in screening])
                             for name in names}
                row["targets"]=[]
                for j in range(targets):
                    target,truth=star([1.30,1.42,1.54,1.66][j%4],174000+j,f"target_v3_{j}",domain,True)
                    comparisons=[]
                    for name in names:
                        data=apply_transfer(target["data"],candidates[name])
                        fit=gs.fit_samples(data,target["start_target"],gm.read_in_C_functions(),prior=target["prior"],
                                           period_bounds=(250.,650.),window_photometry=True,max_nfev=250)
                        comparisons.append(dict(model=name,success=fit["success"],P=fit["p"][5],a0=fit.get("a0_mas"),
                            bias_a0_mas=fit.get("a0_mas",np.nan)-truth["a0"],sigma_a0_stat=fit.get("sigma_a0_mas"),
                            sigma_a0_total=None,uncertainty_status="fixed_calibration_only_no_total_uncertainty",
                            chi2_per_dof=fit.get("chi2_per_dof"),active_bounds=fit["active_bounds"]))
                    row["targets"].append(dict(truth=truth,comparisons=comparisons))
                row["status"]="completed"
        except Exception as error:
            row.update(status="exception",error=repr(error),traceback=traceback.format_exc())
        row["elapsed_seconds"]=time.monotonic()-start
        with (out/"results.jsonl").open("a") as stream:
            stream.write(json.dumps(jsonable(row),allow_nan=False)+"\n")
        print(domain,row["status"],row.get("selection",{}).get("selected"),round(row["elapsed_seconds"],2),flush=True)
    plot(out)
    with (out/"lsf_transfer.caption.txt").open("a") as stream:
        stream.write("This final comparison also screens positive, unit-area PCHIP interpolation through the same learned profiles. It creates only the component colors used in each likelihood. Fresh test and target streams replace all previously inspected outcomes. Linear-model comparisons remain in the ledger. The previously failed combined domain stays explicit and receives no new predictive result.\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",required=True)
    parser.add_argument("--domains",nargs="+",default=["control","colour","time","ccd","phase","combined"])
    parser.add_argument("--n-transits",type=int,default=24)
    parser.add_argument("--targets",type=int,default=4)
    parser.add_argument("--max-nfev",type=int,default=100)
    parser.add_argument("--compare-interpolation")
    args = parser.parse_args()
    if args.compare_interpolation:
        compare_interpolation(args.compare_interpolation,args.out)
    else:
        run(args.out,args.domains,args.n_transits,args.targets,args.max_nfev)

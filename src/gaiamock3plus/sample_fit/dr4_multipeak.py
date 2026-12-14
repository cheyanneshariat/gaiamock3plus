"""Conditional two-star centroids for native Gaia DR4 WC2 visits."""

from numbers import Integral

import numpy as np

from gaiamock3plus.gaiamock_observations import _identifier_column, _source_identifier
from .dr4_ac_aperture import AC_PITCH_MAS, _frozen_throughput
from .dr4_faint_response import FaintLineResponse, _measured_values
from .dr4_isolated_window import IsolatedWindowDR4
from .dr4_line_response import interpolate
from .robust_al_centroid import fit_fixed_sky_centroids
from .window_holdout import select_windows


def _measure(windows, primary_g, secondary_g, secondary_nu, secondary_motion, response,
             registration, *, multipeak):
    x = windows["x"][:, 0]
    ac = windows["dr4_calculated_ac"]
    lo = windows["ac_aperture_lower_mas"][:, 0]
    hi = windows["ac_aperture_upper_mas"][:, 0]
    mid = windows["sample_ac_coordinates"][:, 0].mean(axis=1)
    instrument = dict(row=windows["ccd_row"], ccd=windows["ccd_index"], fov=windows["fov"])
    common = dict(instrument, mu=windows["dr4_ac_pixel"], year=windows["t"] + 2017.5)
    nu = windows["dr4_nu_eff"]
    primary = response.curves(**common, nu=nu, g=primary_g)
    baseline = response.curves(**common, nu=nu, g=primary_g, stage="baseline")
    secondary = response.curves(**common, nu=secondary_nu, g=secondary_g)
    throughput = _frozen_throughput()
    primary_ac = throughput.prepare(**instrument, nu=nu)
    secondary_ac = throughput.prepare(**instrument, nu=secondary_nu)
    sin, cos = np.sin(windows["psi"]), np.cos(windows["psi"])
    east, north, pmra, pmdec, parallax = secondary_motion
    east = east + pmra * windows["t"]
    north = north + pmdec * windows["t"]
    al2 = east*sin + north*cos + parallax*windows["plx_factor"]
    ac2 = -east*cos + north*sin + parallax*windows["plx_factor_ac"]
    al_offset = x - al2[:, None]
    light = (10.**(-.4*(secondary_g-primary_g)) * interpolate(response.grid, secondary, al_offset)
             * secondary_ac.fraction(al_offset, lo-ac2[:, None], hi-ac2[:, None]))

    def render(position, curves):
        al = x - position
        return (interpolate(response.grid, curves, al)
                * primary_ac.fraction(al, lo-ac[:, None], hi-ac[:, None]))

    sky = windows["background"][:, 0]
    pack = dict(data=windows["counts"][:, 0], sky=sky, area=(hi-lo)/(12*AC_PITCH_MAS),
                anchor=windows["dr4_centroid_al"][:, None], g=primary_g, fixed_sky=True,
                variance=windows["sigma"][:, 0]**2,
                fitting=lambda pos, g: render(pos, primary))
    df = 5. if multipeak else np.inf
    projected = []
    diagnostics = None
    for companion in ((light,) if multipeak else (light, np.zeros_like(light))):
        fit = fit_fixed_sky_centroids(pack, companion, df=df)
        # Transform the primary-only noiseless profile to the baseline
        # optical origin before applying the matching AL registration.
        prediction = fit["flux"][:, None]*render(fit["centre"], primary) + sky
        origin = dict(pack, data=prediction, anchor=fit["centre"], read_noise=4.4,
                      fitting=lambda pos, g: render(pos, baseline))
        del origin["variance"]
        baseline_fit = fit_fixed_sky_centroids(origin, np.zeros_like(light), df=np.inf)
        registered = registration.register(
            x, baseline_fit["centre"][:, 0], **common, nu=nu, g_mag=primary_g,
            rate=windows["dr4_ac_rate"], ac_offset=(ac-mid)/(6*AC_PITCH_MAS),
            ci=windows["dr4_ci_distance"], pitch=x[:, 1]-x[:, 0])
        projected.append(np.where(fit["converged"] & baseline_fit["converged"], registered, np.nan))
        if diagnostics is None:
            diagnostics = fit
    al = projected[0] if multipeak else windows["dr4_centroid_al"] + projected[0] - projected[1]
    return al, diagnostics


def measure_wc2_multipeak(astrometry, windows, *, neighbor, primary_g, min_ccds=4,
                          visit_errors="formal", include_multipeak=True):
    """Build one along-scan position per visit for a specified two-star scene.

    The neighbor supplies a Gaia source_id, G, nu_eff, east_mas, north_mas,
    pmra_mas_yr, pmdec_mas_yr, parallax_mas and provenance. Its position is in
    the target's native tangent plane at J2017.5 TCB. Scene parameters stay fixed.
    Set include_multipeak=False to fit only the matched clean visits.
    """
    source_id = _source_identifier(astrometry["source_id"])
    if (not astrometry.get("binned") or not windows.get("native_epoch_image")
            or windows.get("metadata", {}).get("window_class") != "wc2"
            or not windows["metadata"].get("native_apertures")
            or _source_identifier(windows["source_id"]) != source_id):
        raise ValueError("Multipeak fitting needs one source with binned astrometry and native WC2 apertures")
    if (astrometry["ra0"], astrometry["dec0"]) != (windows["ra0"], windows["dec0"]):
        raise ValueError("Astrometry and windows must share the native tangent point")
    if not isinstance(min_ccds, Integral) or isinstance(min_ccds, bool) or not 1 <= min_ccds <= 8:
        raise ValueError("min_ccds must be an integer from one to eight")
    if visit_errors not in ("formal", "isolated_wc2_floor"):
        raise ValueError("visit_errors must be formal or isolated_wc2_floor")
    if not isinstance(include_multipeak, (bool, np.bool_)):
        raise ValueError("include_multipeak must be a boolean")
    if _source_identifier(neighbor["source_id"]) == source_id:
        raise ValueError("The neighbor must have a different Gaia source ID")
    provenance = neighbor["provenance"]
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("Supply the provenance of the fixed neighbor's astrometry and photometry")
    primary_g, secondary_g, secondary_nu, *secondary_motion = _measured_values(
        [primary_g, *(neighbor[field] for field in ("g", "nu_eff", "east_mas", "north_mas",
                                                  "pmra_mas_yr", "pmdec_mas_yr", "parallax_mas"))],
        "component magnitudes, neighbor color, and neighbor astrometry")
    if secondary_nu <= 0:
        raise ValueError("Neighbor effective wavenumber must be positive")

    visit_ids = _identifier_column(windows, "transit_id")
    ccd = windows["ccd_index"]
    keys = list(zip(visit_ids, ccd))
    if len(set(keys)) != len(keys):
        raise ValueError("Repeated native transit and CCD key")
    outcomes = {entry["transit_id"]: entry for entry in astrometry["outcomes"]}
    if not any("multipeak" in item and "blended" in item for item in outcomes.values()):
        raise ValueError("Supply native DR4 multipeak and blended flags")
    response = FaintLineResponse("wc2")
    registration = IsolatedWindowDR4.from_faint_response(response)
    candidates = {False: [], True: []}
    ledger = {}
    for tid, item in outcomes.items():
        flag, blend = item.get("multipeak"), item.get("blended")
        ledger[tid] = dict(transit_id=str(tid), multipeak=flag, status="unusable",
                           reason="missing_scene_flags" if flag is None or blend is None else
                           "blended_peak_association" if blend else
                           "excluded_from_clean_comparison" if flag and not include_multipeak else
                           "no_eligible_ccds",
                           ccds=[])
    for item in windows.get("adapter_outcomes", ()):
        tid = item["transit_id"]
        if tid in ledger and item["status"] != "accepted":
            ledger[tid]["ccds"].append(dict(ccd_index=item["ccd_index"], reason=item["reason"]))
    for i, (tid, strip) in enumerate(keys):
        item = outcomes[tid]
        flag, blend = item.get("multipeak"), item.get("blended")
        if flag is None or blend is None or blend or (flag and not include_multipeak):
            continue
        reason = None
        finite = all(np.isfinite(windows[name][i]) for name in (
            "dr4_centroid_al", "dr4_calculated_ac", "dr4_centroid_sigma", "dr4_nu_eff",
            "dr4_ac_pixel", "dr4_ac_rate"))
        if not windows["dr4_astrometric_interval"][i]:
            reason = "outside_dr4_astrometric_interval"
        elif not finite or windows["dr4_centroid_sigma"][i] <= 0 or windows["dr4_nu_eff"][i] <= 0:
            reason = "missing_astrometric_geometry_or_error"
        elif not windows["dr4_used_by_agis"][i] or (not flag and strip not in item["ccd_accepted"]):
            reason = "ccd_not_selected_for_astrometry"
        elif not response.in_marginal_range(primary_g, windows["dr4_nu_eff"][i], windows["t"][i]+2017.5):
            reason = "primary_outside_faint_response_support"
        entry = dict(ccd_index=int(strip), reason=reason)
        ledger[tid]["ccds"].append(entry)
        if reason is None:
            candidates[flag].append((i, entry))

    values = np.full(len(keys), np.nan)
    for flag, selected in candidates.items():
        if not selected:
            continue
        index, entries = zip(*selected)
        config = primary_g, secondary_g, secondary_nu, secondary_motion, response, registration

        def measure_rows(rows, log):
            mask = np.isin(np.arange(len(keys)), rows)
            subset = select_windows(windows, mask)
            try:
                position, fit = _measure(subset, *config, multipeak=flag)
            except (ValueError, np.linalg.LinAlgError) as error:
                return str(error)
            values[rows] = position
            for entry, al, pull, scale in zip(log, position, fit["sample_chi2"].max(axis=1), fit["scale_mas"]):
                entry.update(reason="accepted" if np.isfinite(al) else "centroid_not_converged",
                             maximum_abs_sample_pull=float(np.sqrt(pull)),
                             conditional_al_scale_mas=float(scale) if np.isfinite(scale) else None)
            return None

        if measure_rows(np.array(index), entries) is not None:
            for i, entry in selected:
                failure = measure_rows(np.array([i]), (entry,))
                if failure is not None:
                    entry.update(reason="centroid_fit_failed", detail=failure)

    index_by_visit = {}
    for i in np.flatnonzero(np.isfinite(values)):
        index_by_visit.setdefault(visit_ids[i], []).append(i)
    rows = []
    for tid, item in ledger.items():
        use = index_by_visit.get(tid, [])
        if len(use) < min_ccds:
            if use:
                item["reason"] = "too_few_measured_ccds"
            continue
        weights = windows["dr4_centroid_sigma"][use]**-2
        mean = lambda key: np.average(windows[key][use], weights=weights)
        error = float(weights.sum()**-.5)
        floor = None
        if item["multipeak"] and visit_errors == "isolated_wc2_floor":
            if not registration.within_fitted_range(primary_g, mean("dr4_nu_eff"),
                                                     mean("t")+2017.5, uncertainties=True):
                item.update(reason="outside_isolated_wc2_error_support", ccds_measured=len(use))
                continue
            floor = float(registration.visit_halfwidth(primary_g, mean("dr4_nu_eff")))
            error = max(error, floor)
        sin, cos = np.sin(windows["psi"][use]), np.cos(windows["psi"][use])
        rows.append((tid, mean("t"), np.arctan2(weights @ sin, weights @ cos),
                     mean("plx_factor"), np.average(values[use], weights=weights), error))
        item.update(status="used", reason="direct_two_star" if item["multipeak"] else "differential_correction",
                    formal_visit_error_mas=float(weights.sum()**-.5), visit_error_mas=error,
                    isolated_star_floor_mas=floor, ccds_used=len(use))

    names = ("transit_id", "t_ast_yr", "psi", "plx_factor", "ast_obs", "ast_err")
    rows = sorted(rows, key=lambda row: row[1])
    positions = {key: np.array([row[i] for row in rows], dtype=np.int64 if i == 0 else float)
                 for i, key in enumerate(names)}
    metadata = {key: astrometry["metadata"][key]
                for key in ("coordinate_kind", "reference_epoch_jd_tcb", "time_scale", "time_unit")}
    metadata["error_model"] = visit_errors
    positions.update(source_id=source_id, binned=True, metadata=metadata)
    report = dict(
        method="wc2_robust_ccd_centroids", scene_status="conditional_on_fixed_neighbor",
        neighbor=dict(source_id=str(_source_identifier(neighbor["source_id"])), g=float(secondary_g),
                      nu_eff=float(secondary_nu), provenance=provenance, **{
                          name: float(value) for name, value in zip(
                              ("east_mas", "north_mas", "pmra_mas_yr", "pmdec_mas_yr", "parallax_mas"),
                              secondary_motion)}),
        visit_errors=visit_errors, min_ccds=int(min_ccds), include_multipeak=bool(include_multipeak),
        calibration="dr4_faint_20261205",
        neighbor_outside_marginal_lsf_support=bool(not np.all(response.in_marginal_range(
            secondary_g, secondary_nu, 2017.5))),
        clean_visits=sum(v["status"] == "used" and not v["multipeak"] for v in ledger.values()),
        multipeak_visits=sum(v["status"] == "used" and v["multipeak"] for v in ledger.values()),
        visits=list(ledger.values()))
    return positions, report

"""Score CCD scene predictions on complete transits excluded from the search."""

from numbers import Integral

import numpy as np

from gaiamock3plus.gaiamock_observations import _identifier_column, _source_identifier
from gaiamock3plus.gaiamock_orbits import residual_quality
from gaiamock3plus.sample_fit.multi_source import profile_photometry


_WINDOW_ROW_FIELDS = ("t", "psi", "plx_factor", "plx_factor_ac", "x", "z", "counts", "sigma",
                      "pixel_al_coordinates", "pixel_ac_coordinates",
                      "background", "source_id", "fov", "transit_id", "ccd_index", "ccd_row",
                      "dr4_instrument", "dr4_exposure_scale", "dr4_line_curves", "native_geometry", "exposure_s", "sample_pos_al", "sample_pos_ac",
                      "sample_ac_coordinates", "obs_time_tcb_ns", "obs_time_bary_corr_ns", "offset_mas",
                      "ac_aperture_lower_mas", "ac_aperture_upper_mas", "dr4_ac_pixel", "dr4_ac_rate")
_WINDOW_ROW_FIELDS += ("dr4_centroid_al", "dr4_calculated_ac", "dr4_centroid_sigma",
                       "dr4_used_by_agis", "dr4_nu_eff", "dr4_ci_distance",
                       "dr4_astrometric_interval")


def select_windows(windows, keep):
    """Subset the window row axis without slicing colors or calibration tables."""
    selected = dict(windows)
    for name in _WINDOW_ROW_FIELDS:
        if name in selected:
            value = np.asanyarray(selected[name])
            if value.ndim and len(value) == len(keep):
                selected[name] = value[keep]
    if windows.get("transit_noise") is not None:
        noise = windows["transit_noise"]
        selected["transit_noise"] = dict(noise, direction_e_per_mas=np.ma.asarray(noise["direction_e_per_mas"])[keep])
    return selected


def _exact_ids(values):
    if isinstance(values, (str, bytes)):
        raise ValueError("provide a sequence of exact transit IDs")
    return np.asarray([_source_identifier(item) for item in values], dtype=np.int64)


def separate_measurement_visits(measurement, data):
    """Record disjoint Gaia exposures before splitting fit and validation windows."""
    if measurement.get("relationship") != "disjoint_gaia_visits" and "gaia_transit_ids" not in measurement:
        return measurement
    supplied = measurement.get("gaia_transit_ids")
    if supplied is None:
        raise ValueError("a position from separate Gaia visits requires its gaia_transit_ids")
    visits = _exact_ids(supplied)
    if not len(visits) or len(np.unique(visits)) != len(visits):
        raise ValueError("gaia_transit_ids must list distinct nonempty measurement visits")
    if data is None or "transit_id" not in data:
        raise ValueError("a Gaia position constraint requires the exact transit IDs of the fitted windows")
    fitted = _identifier_column(data, "transit_id")
    if fitted.shape != np.shape(data["t"]):
        raise ValueError("a Gaia position constraint needs one transit ID per window row")
    if np.intersect1d(visits, fitted).size:
        raise ValueError("position measurement overlaps fitted or reserved Gaia window visits")
    return dict(measurement, gaia_transit_ids=tuple(map(str, sorted(visits))))


def split_transits(data, *, provenance, heldout_transit_ids=None, holdout_every=None, min_delta_chi2=0.):
    """Split with time and exact transit IDs only. This function never reads flux."""
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("record how scene starts, clocks and calibrations excluded held-out samples")
    if not np.isfinite(min_delta_chi2) or min_delta_chi2 < 0:
        raise ValueError("min_delta_chi2 must be nonnegative and finite")
    if "transit_id" not in data:
        raise ValueError("CCD predictive validation needs exact transit IDs")
    ids = _identifier_column(data, "transit_id")
    times = np.asarray(data["t"], dtype=float)
    if ids.shape != times.shape or not np.all(np.isfinite(times)):
        raise ValueError("holdout needs one finite time and exact transit ID per window row")
    visits, group = np.unique(ids, return_inverse=True)
    if heldout_transit_ids is None:
        step = 4 if holdout_every is None else holdout_every
        if not isinstance(step, Integral) or isinstance(step, bool) or step < 2:
            raise ValueError("holdout_every must be an integer of at least two")
        earliest = np.full(len(visits), np.inf)
        np.minimum.at(earliest, group, times)
        heldout = visits[np.argsort(earliest, kind="stable")[::step]]
    else:
        if holdout_every is not None:
            raise ValueError("choose heldout_transit_ids or holdout_every")
        heldout = _exact_ids(heldout_transit_ids)
        if len(np.unique(heldout)) != len(heldout) or not np.all(np.isin(heldout, visits)):
            raise ValueError("held-out IDs must be distinct retained transits")
    train = visits[~np.isin(visits, heldout)]
    if len(train) < 10 or len(heldout) < 4:
        raise ValueError("predictive validation needs at least ten training and four held-out transits")
    test = np.isin(ids, heldout)
    report = dict(provenance=provenance, min_delta_chi2=float(min_delta_chi2),
                  training_transit_ids=tuple(map(str, train)), heldout_transit_ids=tuple(map(str, sorted(heldout))))
    return test, report


def validate_scene_provenance(scenes, report):
    training = set(report["training_transit_ids"])
    for scene in scenes:
        provenance = scene["proposal_provenance"] or {}
        if provenance.get("origin") != "scanlib_same_windows":
            continue
        ids = set(map(str, _exact_ids(provenance.get("transit_ids", ()))))
        if not ids or not ids <= training:
            raise ValueError("scanlib scene proposals must come from the training transits only")


def _score_mode(mode, data, group, c_funcs, catalogs):
    photo = profile_photometry(mode["fit"]["p"], data, c_funcs, catalogs[mode["scene_label"]], mode["host"])
    if np.any(photo["rank"] < 2) or np.any(photo["counts"] <= 0):
        raise ValueError("rank-deficient or nonpositive held-out CCD flux fit")
    residual = photo.get("whitened_residual")
    if residual is None:
        residual = (data["counts"] - photo["model"]) / data["sigma"]
    cost = np.bincount(group, weights=np.sum(residual**2, axis=(1, 2)))
    if not np.all(np.isfinite(cost)):
        raise ValueError("nonfinite held-out CCD score")
    return cost


def assess_predictions(member, data, c_funcs, catalogs, min_delta_chi2):
    """Check the frozen training winner against every distinct searched mode."""
    _, group = np.unique(data["transit_id"], return_inverse=True)
    record = dict(label=member["label"], status="unresolved")
    best, *rivals = member["modes"]
    if not any(mode["host"] is None for mode in rivals):
        return dict(record, reason="no_static_scene_prediction")
    try:
        selected = _score_mode(best, data, group, c_funcs, catalogs)
        comparisons = []
        for mode in rivals:
            cost = _score_mode(mode, data, group, c_funcs, catalogs)
            gain = cost - selected
            comparisons.append(dict(scene_label=mode["scene_label"], host=mode["host"],
                                    period_days=mode["period_days"], delta_chi2=float(gain.sum()),
                                    min_delta_chi2_without_one_visit=float(gain.sum() - gain.max()),
                                    delta_chi2_by_transit=tuple(gain)))
    except (KeyError, ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
        return dict(record, reason=str(error))
    minimum = min(comparisons, key=lambda rival: rival["delta_chi2"])
    minimum_without_one = min(rival["min_delta_chi2_without_one_visit"] for rival in comparisons)
    static = min(rival["delta_chi2"] for rival in comparisons if rival["host"] is None)
    n_samples = np.size(data["counts"])
    n_photometry_terms = 2 * int(np.prod(np.shape(data["counts"])[:2]))
    quality = residual_quality(float(selected.sum()), n_samples, n_photometry_terms)
    if minimum["delta_chi2"] <= min_delta_chi2:
        reason = "rival_predicts_heldout_visits_as_well"
    elif minimum_without_one <= 0:
        reason = "preference_depends_on_one_visit"
    elif quality["excess_residuals"]:
        reason = "excess_heldout_residuals"
    else:
        reason = None
    return dict(label=member["label"], status="passed" if reason is None else "failed", reason=reason,
                host=best["host"], period_days=best["period_days"], chi2=float(selected.sum()),
                nominal_degrees_of_freedom=n_samples-n_photometry_terms,
                delta_chi2_vs_static=static, delta_chi2_vs_closest_rival=minimum["delta_chi2"],
                min_delta_chi2_without_one_visit=minimum_without_one, comparisons=comparisons)

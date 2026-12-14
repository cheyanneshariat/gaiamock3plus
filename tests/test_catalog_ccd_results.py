"""Check the conditional CCD measurements delivered by the catalog."""

import json

import numpy as np
import pytest

from gaiamock3plus.examples import dr4_catalog_demo
from gaiamock3plus.gaiamock_catalog import export_catalog, run_catalog
from gaiamock3plus.gaiamock_catalog_fit import _ccd_scene_mode, _ccd_scene_parameters
from gaiamock3plus.sample_fit.multi_source import BASE_NAMES, RELATIVE_NAMES


@pytest.mark.parametrize("is_static", [False, True])
def test_catalog_exports_conditional_ccd_deblending(tmp_path, monkeypatch, is_static):
    if is_static:
        simulate = dr4_catalog_demo.window_example
        monkeypatch.setattr(dr4_catalog_demo, "window_example", lambda: simulate(host=None))
    spec = dr4_catalog_demo.target(6, "ccd", blend_suspected=True)
    dr4_catalog_demo.add_ccd_case(tmp_path, spec)
    if not is_static:
        spec["window_options"]["predictive_validation"] = dict(
            provenance="independent simulated positions and fixed synthetic response")
    manifest = tmp_path / "targets.jsonl"
    dr4_catalog_demo.write_json_lines(manifest, [spec])
    state = tmp_path / "state.sqlite"
    assert run_catalog(manifest, state)["counts"] == {"fitted": 1}
    exported = tmp_path / "result.jsonl"
    export_catalog(state, exported)
    row = json.loads(exported.read_text())
    scene = row["ccd_deblending"]
    assert row["used_products"] == ["epoch_image"]
    assert row["supported_periods_days"] == []
    assert row["window_evidence"]["light_status"] == "ccd_conditional"
    assert row["ccd_candidate"]["host"] == (None if is_static else "star 1")
    assert scene["status"] == "conditional_scene_fit"
    assert scene["scene_model"] == ("static" if is_static else "one_photocentre_orbit")
    assert scene["sample_scope"] == ("all_usable_transits" if is_static else "training_transits")
    if not is_static:
        assert row["ccd_prediction"]["status"] == "passed"
    assert scene["reference_source"] == "star 0"
    assert scene["response_label"] == "supplied_lsf"
    assert scene["independent_measurement_id"] == "separate simulated positions"
    assert scene["frame"]["time_reference"] == {"time_scale": "TCB", "reference_epoch_jd": 2457936.875}
    assert scene["frame"]["axes"] == "east (RA*), north (Dec)"
    assert scene["frame"]["tangent_point_ra_deg"] == 0.
    assert scene["frame"]["tangent_point_dec_deg"] == 0.
    parameters = {(p["component"], p["quantity"]): p for p in scene["parameters"]}
    assert all(p["status"] == "estimated" for p in parameters.values())
    assert parameters["star 0", "parallax"]["value"] == pytest.approx(10., abs=.09)
    assert parameters["star 0", "parallax"]["relative_to"] is None
    separation = [parameters["star 1", axis]["value"] for axis in ("east_offset", "north_offset")]
    assert np.linalg.norm(separation) == pytest.approx(128., abs=.3)
    assert parameters["star 1", "pm_east"]["value"] == pytest.approx(2.4, abs=.15)
    assert parameters["star 1", "pm_north"]["value"] == pytest.approx(-1.3, abs=.13)
    assert parameters["star 1", "parallax"]["value"] == pytest.approx(-1.1, abs=.24)
    contrast = parameters["star 1", "delta_g"]
    assert contrast["relative_to"] == "star 0"
    assert contrast["unit"] == "mag"
    assert contrast["value"] == pytest.approx(-2.5*np.log10(.35), abs=.004)
    covariance = scene["covariance"]
    assert covariance["parameter_indices"] == list(range(len(parameters)))
    matrix = np.array(covariance["matrix"])
    np.testing.assert_allclose(np.diag(matrix), [p["sigma"]**2 for p in parameters.values()])
    np.linalg.cholesky(matrix)


def test_ccd_export_uses_marginal_covariance_and_withholds_unidentified_parameters():
    # Deliberately correlate RA*, orbital amplitude and contrast, so fixing
    # the unreported orbit before taking the inverse gives a different answer.
    names = BASE_NAMES + tuple(f"B.{key}" for key in RELATIVE_NAMES)
    correlated = np.zeros(len(names))
    correlated[[0, 8, 17]] = [1., 2., 3.]
    full = np.eye(len(names)) + np.outer(correlated, correlated)
    estimates = np.arange(len(names), dtype=float)
    estimates[17] = np.log10(.25)
    fit = dict(names=names, p=estimates, covariance=full, errors=np.sqrt(np.diag(full)),
               source_ids=["A", "B"], active_bounds={"B.pmra_rel": 1})
    full[16, :] = full[:, 16] = np.nan
    parameters, covariance = _ccd_scene_parameters(fit)
    assert parameters[10]["value"] == pytest.approx(-2.5*np.log10(.25))
    assert covariance["parameter_indices"] == [0, 1, 2, 3, 4, 5, 6, 8, 10]
    for index in (7, 9):
        assert parameters[index]["status"] == "withheld"
        assert parameters[index]["value"] is None and parameters[index]["sigma"] is None
    matrix = covariance["matrix"]
    assert matrix[0, 0] == 2.
    assert matrix[0, -1] == -2.5*3.
    assert matrix[-1, -1] == 2.5**2*10.


def test_ccd_static_scene_requires_unambiguous_adequate_response_members():
    static = dict(scene_label="pair", source_ids=("A", "B"), host=None,
                  fit=dict(success=True, flags=[]))
    members = [dict(label=label, retained_modes=[static]) for label in ("first", "second")]
    details = dict(fit=None, response_members=members, status="orbit_not_preferred_by_diagnostic_score")
    assert _ccd_scene_mode(details, details["status"]) == (("first", static), None)
    members[1]["retained_modes"] = [static, dict(static, host="B")]
    assert _ccd_scene_mode(details, details["status"]) == (None, "static_scene_ambiguous")
    members[1]["retained_modes"] = [dict(static, source_ids=("A", "C"))]
    assert _ccd_scene_mode(details, details["status"]) == (None, "static_scene_ambiguous")
    members[1]["retained_modes"] = [dict(static, fit=dict(success=True, flags=["rank_deficient"]))]
    assert _ccd_scene_mode(details, details["status"]) == (None, "static_scene_requires_review")


def test_catalog_ccd_deblending_preserves_withholding(tmp_path):
    spec = dr4_catalog_demo.target(6, "missing_image", blend_suspected=True)
    manifest = tmp_path / "targets.jsonl"
    dr4_catalog_demo.write_json_lines(manifest, [spec])
    state = tmp_path / "state.sqlite"
    assert run_catalog(manifest, state)["counts"] == {"withheld": 1}
    exported = tmp_path / "result.jsonl"
    export_catalog(state, exported)
    row = json.loads(exported.read_text())
    assert row["ccd_deblending"] == {"status": "withheld", "reason": "image_product_unavailable"}
    native = dict(fit=None, status="heldout_prediction_failed", response_members=[],
                  predictive_validation=dict(status="failed"))
    assert _ccd_scene_mode(native, native["status"]) == (None, "heldout_prediction_failed")

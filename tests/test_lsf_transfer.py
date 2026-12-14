from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pytest
from gaiamock3plus import gaiamock_samples as gs
from gaiamock3plus.sample_fit import empirical_lsf as el
from gaiamock3plus.sample_fit import lsf_transfer as lt
from gaiamock3plus.sample_fit.lsf_domain_validation import make_star


def fixture_star(seed=150001, nu=1.48):
    star, truth = make_star(nu, seed, str(seed), "control", 8)
    star["data"]["ccd_indices"] = np.array([0, 7])
    return star


def identity_transfer(stars, ccd=True, spacing=None):
    specification = lt._specification(stars, spacing, ccd, [-2.65, 2.65])
    n = lt.origin_design(stars[0]["data"], specification).shape[-1]
    return dict(origin=dict(specification=specification, coefficients_mas=[0.]*n),
                calibration=dict(model=el._table_from_parameters(np.array([1.48]), np.zeros((2,1,6)), np.zeros(2)),
                                 nu_grid=np.array([1.48]), metadata=dict(source_labels=[])),
                metadata=dict(transfer_id="test", source_labels=[]))


def test_adapter_sign_raw_preservation_and_no_double_application():
    star = fixture_star()
    transfer = identity_transfer([star])
    transfer["origin"]["coefficients_mas"] = [.2]
    old = star["data"]["x"].copy()
    adjusted = lt.apply_transfer(star["data"], transfer)
    np.testing.assert_allclose(adjusted["x"]-old, np.broadcast_to(np.array([.7, -.7])[None,:,None], old.shape))
    np.testing.assert_array_equal(adjusted["x_raw"], old)
    np.testing.assert_array_equal(star["data"]["x"], old)
    assert adjusted["counts"] is star["data"]["counts"]
    assert adjusted["calibration_uncertainty_complete"] is False
    with pytest.raises(ValueError, match="already"):
        lt.apply_transfer(adjusted, transfer)


def test_no_extrapolation_or_missing_detector_metadata():
    star = fixture_star()
    transfer = identity_transfer([star], spacing=.5)
    for change, message in [(dict(t=np.full(8,3.)), "time"),
                            (dict(ccd_indices=[0, 8]), "CCD"),
                            (dict(ccd_indices=[0, 1]), "CCD"),
                            (dict(ccd_indices=None), "CCD")]:
        with pytest.raises(ValueError, match=message):
            lt.apply_transfer(dict(star["data"], **change), transfer)
    with pytest.raises(ValueError, match="color"):
        lt.evaluate_transfer([fixture_star(150002, 1.7)], transfer)


def test_spline_has_no_shared_constant_and_ccd_is_centered():
    stars = [fixture_star(i) for i in range(150001,150005)]
    spec = lt._specification(stars, .5, True, [-2.65, 2.65])
    design = np.concatenate([lt.origin_design(v["data"], spec).reshape(-1, len(spec["spline_mean"])) for v in stars])
    np.testing.assert_allclose(design.mean(axis=0), 0., atol=2e-16)
    assert np.linalg.matrix_rank(design) == design.shape[-1]


def test_identity_leakage_is_rejected():
    star = fixture_star()
    transfer = identity_transfer([star])
    with pytest.raises(ValueError, match="identities"):
        lt.evaluate_transfer([star], transfer, excluded_labels=[star["label"]])
    transfer["metadata"]["source_labels"] = [star["label"]]
    with pytest.raises(ValueError, match="identities"):
        lt.evaluate_transfer([star], transfer)


def test_selection_uses_screening_residuals_and_preserves_failed_extension():
    rows = {"static":[dict(chi2_per_dof=v,success=True) for v in [1.4, 1.4]],
            "dense":[dict(chi2_per_dof=v,success=True) for v in [1.15, 1.15]],
            "drift":[dict(chi2_per_dof=v,success=True) for v in [1.14, 1.14]],
            "unstable":[dict(chi2_per_dof=v,success=True) for v in [.5, 1.7]]}
    result = lt.choose_candidate(rows)
    assert result["selected"] == "dense"
    assert "unstable" not in result["eligible"]
    assert "unstable" in result["scores"]
    result = lt.choose_candidate(rows,valid_names=["static"])
    assert result["selected"] == "static"
    with pytest.raises(ValueError,match="baseline"):
        lt.choose_candidate(rows,valid_names=["dense"])


def test_origin_regression_identifies_data_driven_ccd_slope():
    # Truth is used solely to generate a test. The regression receives samples.
    stars = []
    for i in range(3):
        star, _ = make_star(1.48, 150100+i, f"ccd_{i}", "ccd", 12)
        star["data"]["ccd_indices"] = np.array([0,7])
        stars.append(star)
    transfer = identity_transfer(stars)
    origin = lt.fit_origins(stars, transfer["calibration"], transfer["origin"]["specification"])
    assert abs(origin["coefficients_mas"][0]-.22) < .06
    assert origin["data_rank"] == origin["n_parameters"]


def test_color_origins_act_on_each_component_profile_and_preserve_coordinates():
    stars = [fixture_star(150201,1.24),fixture_star(150202,1.72)]
    specification = lt._specification(stars,None,False,[-2.65,2.65],np.array([1.24,1.72]))
    calibration = dict(nu_grid=np.array([1.24,1.72]),
        model=el._table_from_parameters(np.array([1.24,1.72]),np.zeros((2,2,6)),np.zeros(2)))
    transfer = dict(calibration=calibration,
                    origin=dict(specification=specification,coefficients_mas=[.5,-.5]),
                    metadata=dict(transfer_id="color_test"))
    data = dict(stars[0]["data"],nu=(1.24,1.72))
    adjusted = lt.apply_transfer(data,transfer)
    np.testing.assert_array_equal(adjusted["x"],data["x"])
    shift=.5*(1.-specification["color_origin_mean"][0][0])
    expected = np.interp(gs._GRID01-shift,gs._GRID01,calibration["model"]["nominal_fov"][0,0],left=0.,right=0.)
    np.testing.assert_allclose(adjusted["lsf_model"]["nominal_fov"][0,0],expected)
    assert adjusted["lsf_model"]["calibration_id"].endswith("_color_origin")


def test_pchip_is_positive_unit_area_and_only_materializes_observed_colors():
    grid=np.array([1.24,1.48,1.72])
    model=el._table_from_parameters(grid,np.zeros((2,3,6)),np.zeros(2))
    interpolated=lt.observed_color_model(model,[1.30,1.65],"pchip")
    np.testing.assert_array_equal(interpolated["nu"],[1.30,1.65])
    assert interpolated["nominal_fov"].shape[:2]==(2,2)
    assert np.all(interpolated["nominal_fov"]>=0)
    np.testing.assert_allclose(interpolated["nominal_fov"].sum(axis=-1)*.1/gs.PIX,1.,atol=1e-12)
    at_knot=lt.observed_color_model(model,[1.48,1.48],"pchip")
    np.testing.assert_allclose(at_knot["nominal_fov"][:,0],model["nominal_fov"][:,1],atol=1e-12)
    with pytest.raises(ValueError,match="color"):
        lt.observed_color_model(model,[1.1,1.48],"pchip")

"""Unit tests for OpenCV calibration, stereo triangulation, PnP, sparse BA, Kabsch, and ICP."""

from __future__ import annotations

from geo_med_vision.geometric_vision import (
    run_camera_calibration_benchmark,
    run_kabsch_and_icp_benchmark,
    run_sparse_bundle_adjustment,
    run_stereo_and_pnp_benchmark,
)


def test_opencv_camera_calibration_accuracy() -> None:
    res = run_camera_calibration_benchmark(seed=42)
    for key in ("left_camera", "right_camera"):
        cam = res[key]
        assert cam["rms_reprojection_error_px"] < 0.45
        assert cam["fx_error_px"] < 5.0
        assert cam["fy_error_px"] < 5.0
        assert cam["k1_error"] < 0.02


def test_stereo_triangulation_and_pnp_ransac() -> None:
    res = run_stereo_and_pnp_benchmark(seed=42)
    assert res["triangulation_rmse_mm"] < 5.0
    pnp = res["pnp_ransac"]
    assert pnp["false_positive_inliers"] == 0
    assert pnp["recovered_true_inliers"] >= 65
    assert pnp["rotation_error_deg"] < 0.3
    assert pnp["translation_error_mm"] < 3.0


def test_sparse_bundle_adjustment_reduces_errors() -> None:
    res = run_sparse_bundle_adjustment(seed=42)
    assert res["converged"] is True
    assert res["jacobian_nnz_fraction"] < 0.15
    assert res["reprojection_rms_before_px"] > 10.0
    assert res["reprojection_rms_after_px"] < 0.65
    assert res["point_3d_rmse_after_mm"] < res["point_3d_rmse_before_mm"] * 0.25
    assert res["point_3d_rmse_after_mm"] < 2.5
    assert res["camera_rot_rmse_after_deg"] < 0.25


def test_kabsch_and_icp_recover_se3_transform() -> None:
    res = run_kabsch_and_icp_benchmark(seed=42)
    assert res["kabsch"]["rotation_error_deg"] < 0.15
    assert res["kabsch"]["translation_error_mm"] < 0.15
    assert res["icp"]["rotation_error_deg"] < 0.25
    assert res["icp"]["translation_error_mm"] < 0.25

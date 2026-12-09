"""End-to-end integration test for geo_med_vision.run_verification."""

from __future__ import annotations

from geo_med_vision.run_verification import run_all_verifications


def test_end_to_end_verification_summary() -> None:
    summary = run_all_verifications()
    assert summary["medical_imaging"]["nifti_roundtrip"]["bit_exact_simpleitk"] is True
    assert summary["medical_imaging"]["dicom_roundtrip"]["bit_exact_simpleitk"] is True
    assert summary["medical_imaging"]["simpleitk_rigid_registration"]["lesion_dice_after"] > 0.90
    assert (
        summary["medical_imaging"]["pytorch_3d_unet_detector"]["isotropic_resampled_eval"][
            "physical_dice"
        ]
        > 0.90
    )
    assert summary["geometric_vision"]["sparse_bundle_adjustment"]["converged"] is True
    assert (
        summary["geometric_vision"]["rigid_point_cloud_registration"]["icp"]["rotation_error_deg"]
        < 0.25
    )

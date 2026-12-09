"""Unit tests for anisotropic failure mode and 3D PyTorch U-Net volumetric evaluation."""

from __future__ import annotations

from geo_med_vision.medical_imaging import PhantomConfig, generate_synthetic_phantom
from geo_med_vision.volumetric_eval import (
    evaluate_anisotropic_failure_mode,
    run_3d_unet_detection,
)


def test_anisotropic_failure_mode_shows_clear_bias() -> None:
    phantom = generate_synthetic_phantom(PhantomConfig())
    res = evaluate_anisotropic_failure_mode(phantom)

    # Ignoring 0.8x0.8x2.0 mm spacing introduces >15% unit-voxel volume error
    assert res["naive_unit_voxel_volume_error_pct"] > 15.0
    assert res["physical_spacing_volume_error_pct"] < 5.0

    # Isotropic-resampled morphology preserves lesion geometry much better than naive voxel-space
    assert (
        res["isotropic_resampled_morphology"]["dice"]
        > res["naive_aniso_morphology"]["dice"] + 0.08
    )
    assert (
        res["isotropic_resampled_morphology"]["hd95_mm"] < res["naive_aniso_morphology"]["hd95_mm"]
    )


def test_pytorch_3d_unet_recovers_physical_lesion() -> None:
    phantom = generate_synthetic_phantom(PhantomConfig())
    res = run_3d_unet_detection(phantom, seed=42)

    iso_eval = res["isotropic_resampled_eval"]
    naive_eval = res["naive_anisotropic_eval"]

    assert iso_eval["physical_dice"] > 0.90
    assert iso_eval["hd95_mm"] < 2.0
    assert iso_eval["volume_error_pct"] < 10.0
    assert naive_eval["naive_volume_error_pct"] > iso_eval["volume_error_pct"] + 10.0

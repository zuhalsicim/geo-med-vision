"""End-to-end verification runner writing results/verification_summary.json."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Any

import SimpleITK as sitk

from geo_med_vision.geometric_vision import (
    run_camera_calibration_benchmark,
    run_kabsch_and_icp_benchmark,
    run_sparse_bundle_adjustment,
    run_stereo_and_pnp_benchmark,
)
from geo_med_vision.medical_imaging import (
    PhantomConfig,
    generate_synthetic_phantom,
    physical_mask_centroid_lps,
    resample_to_isotropic,
    roundtrip_dicom_series,
    roundtrip_nifti,
    run_rigid_registration_benchmark,
)
from geo_med_vision.volumetric_eval import (
    compute_volume_mm3,
    evaluate_anisotropic_failure_mode,
    run_3d_unet_detection,
)


def _round_floats(obj: Any, digits: int = 6) -> Any:
    if isinstance(obj, float):
        return round(obj, digits)
    if isinstance(obj, dict):
        return {k: _round_floats(v, digits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, digits) for v in obj]
    return obj


def run_all_verifications() -> dict[str, Any]:
    """Execute all 3D medical imaging and 3D geometric vision benchmarks."""
    t0 = time.perf_counter()

    # 1. 3D Medical Imaging Pipeline
    cfg = PhantomConfig()
    phantom = generate_synthetic_phantom(cfg)

    with tempfile.TemporaryDirectory(prefix="geo_med_vision_") as tmp:
        tmp_path = Path(tmp)
        nifti_rt = roundtrip_nifti(phantom.image, tmp_path / "phantom.nii.gz")
        dicom_rt = roundtrip_dicom_series(phantom.image, tmp_path / "dicom_series")

    iso_img = resample_to_isotropic(phantom.image, target_spacing=(1.0, 1.0, 1.0), is_label=False)
    iso_lesion = resample_to_isotropic(
        phantom.lesion_mask, target_spacing=(1.0, 1.0, 1.0), is_label=True
    )
    iso_centroid = physical_mask_centroid_lps(iso_lesion)
    aniso_centroid = physical_mask_centroid_lps(phantom.lesion_mask)
    centroid_shift_mm = float(
        sum((a - b) ** 2 for a, b in zip(iso_centroid, aniso_centroid, strict=True)) ** 0.5
    )
    iso_vol_mm3 = compute_volume_mm3(sitk.GetArrayFromImage(iso_lesion) > 0, (1.0, 1.0, 1.0))

    rigid_reg = run_rigid_registration_benchmark(iso_img, iso_lesion)
    aniso_failure = evaluate_anisotropic_failure_mode(phantom)
    unet_3d = run_3d_unet_detection(phantom)

    # 2. 3D Geometric Computer Vision Pipeline
    calibration = run_camera_calibration_benchmark()
    stereo_pnp = run_stereo_and_pnp_benchmark()
    bundle_adjustment = run_sparse_bundle_adjustment()
    kabsch_icp = run_kabsch_and_icp_benchmark()

    elapsed_s = time.perf_counter() - t0

    summary: dict[str, Any] = {
        "medical_imaging": {
            "phantom_size_voxels": list(cfg.size),
            "anisotropic_spacing_mm": list(cfg.spacing),
            "analytical_lesion_volume_mm3": phantom.analytical_lesion_volume_mm3,
            "nifti_roundtrip": nifti_rt,
            "dicom_roundtrip": dicom_rt,
            "isotropic_resampling": {
                "target_spacing_mm": [1.0, 1.0, 1.0],
                "resampled_size_voxels": list(iso_img.GetSize()),
                "lesion_volume_mm3": iso_vol_mm3,
                "lesion_centroid_shift_mm": centroid_shift_mm,
            },
            "simpleitk_rigid_registration": rigid_reg,
            "anisotropic_spacing_failure_mode": aniso_failure,
            "pytorch_3d_unet_detector": unet_3d,
        },
        "geometric_vision": {
            "camera_calibration": calibration,
            "stereo_and_pnp": stereo_pnp,
            "sparse_bundle_adjustment": bundle_adjustment,
            "rigid_point_cloud_registration": kabsch_icp,
        },
        "runtime_seconds": elapsed_s,
    }
    return _round_floats(summary, digits=6)


def main() -> None:
    """Run verification suite and write results/verification_summary.json."""
    summary = run_all_verifications()
    out_path = Path("results") / "verification_summary.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Write with explicit LF line endings and single trailing newline
    payload = json.dumps(summary, indent=2) + "\n"
    out_path.write_bytes(payload.encode("utf-8"))

    med = summary["medical_imaging"]
    geo = summary["geometric_vision"]
    print("=== geo-med-vision verification summary ===")
    print(
        f"NIfTI round-trip: bit_exact={med['nifti_roundtrip']['bit_exact_simpleitk']}, "
        f"origin_err={med['nifti_roundtrip']['origin_max_err_mm']:.2e} mm"
    )
    print(
        f"DICOM round-trip ({med['dicom_roundtrip']['num_slices']} slices): "
        f"bit_exact={med['dicom_roundtrip']['bit_exact_simpleitk']}, "
        f"origin_err={med['dicom_roundtrip']['origin_max_err_mm']:.2e} mm"
    )
    reg = med["simpleitk_rigid_registration"]
    print(
        f"SimpleITK rigid reg: rot_err={reg['rotation_error_deg']:.4f} deg, "
        f"trans_err={reg['translation_error_mm']:.4f} mm, "
        f"lesion Dice {reg['lesion_dice_before']:.4f} -> {reg['lesion_dice_after']:.4f}"
    )
    fail = med["anisotropic_spacing_failure_mode"]
    print(
        "Anisotropic failure mode: "
        f"naive unit-voxel vol err={fail['naive_unit_voxel_volume_error_pct']:.2f}% "
        f"vs physical={fail['physical_spacing_volume_error_pct']:.2f}%; "
        f"morph Dice naive={fail['naive_aniso_morphology']['dice']:.4f} "
        f"vs isotropic={fail['isotropic_resampled_morphology']['dice']:.4f}"
    )
    unet = med["pytorch_3d_unet_detector"]
    iso_u = unet["isotropic_resampled_eval"]
    naive_u = unet["naive_anisotropic_eval"]
    print(
        f"3D PyTorch U-Net: isotropic physical Dice={iso_u['physical_dice']:.4f}, "
        f"vol err={iso_u['volume_error_pct']:.2f}%, "
        f"HD95={iso_u['hd95_mm']:.3f} mm "
        f"(vs naive anisotropic vol err={naive_u['naive_volume_error_pct']:.2f}%)"
    )
    cal = geo["camera_calibration"]
    print(
        f"OpenCV calibration: left RMS={cal['left_camera']['rms_reprojection_error_px']:.4f} px, "
        f"right RMS={cal['right_camera']['rms_reprojection_error_px']:.4f} px"
    )
    sp = geo["stereo_and_pnp"]
    print(
        f"Stereo triangulation RMSE={sp['triangulation_rmse_mm']:.4f} mm; "
        f"PnP-RANSAC rot_err={sp['pnp_ransac']['rotation_error_deg']:.4f} deg, "
        f"trans_err={sp['pnp_ransac']['translation_error_mm']:.4f} mm"
    )
    ba = geo["sparse_bundle_adjustment"]
    print(
        f"Sparse BA: reproj RMS {ba['reprojection_rms_before_px']:.4f} -> "
        f"{ba['reprojection_rms_after_px']:.4f} px; "
        f"3D RMSE {ba['point_3d_rmse_before_mm']:.4f} -> {ba['point_3d_rmse_after_mm']:.4f} mm"
    )
    reg3d = geo["rigid_point_cloud_registration"]
    print(
        f"Kabsch: rot_err={reg3d['kabsch']['rotation_error_deg']:.4f} deg, "
        f"trans_err={reg3d['kabsch']['translation_error_mm']:.4f} mm"
    )
    icp_res = reg3d["icp"]
    print(
        f"ICP ({icp_res['iterations']} iters): "
        f"rot_err={icp_res['rotation_error_deg']:.4f} deg, "
        f"trans_err={icp_res['translation_error_mm']:.4f} mm"
    )
    print(f"Total runtime: {summary['runtime_seconds']:.2f} s -> wrote {out_path}")


if __name__ == "__main__":
    main()

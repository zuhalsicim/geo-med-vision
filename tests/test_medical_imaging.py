"""Unit tests for 3D phantom, NIfTI/DICOM round-trip, resampling, and rigid registration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import SimpleITK as sitk

from geo_med_vision.medical_imaging import (
    PhantomConfig,
    generate_synthetic_phantom,
    physical_mask_centroid_lps,
    resample_to_isotropic,
    roundtrip_dicom_series,
    roundtrip_nifti,
    run_rigid_registration_benchmark,
)


def test_phantom_geometry_and_lesion_volume() -> None:
    cfg = PhantomConfig()
    phantom = generate_synthetic_phantom(cfg)

    assert phantom.image.GetSize() == cfg.size
    assert np.allclose(phantom.image.GetSpacing(), cfg.spacing)
    assert np.allclose(phantom.image.GetOrigin(), cfg.origin)

    direction = np.asarray(phantom.image.GetDirection()).reshape(3, 3)
    assert np.allclose(direction.T @ direction, np.eye(3), atol=1e-10)
    assert np.isclose(np.linalg.det(direction), 1.0, atol=1e-10)

    # Physical voxel volume of discrete lesion should match analytical sphere within 5%
    mask_arr = sitk.GetArrayFromImage(phantom.lesion_mask) > 0
    sx, sy, sz = cfg.spacing
    discrete_vol = float(np.sum(mask_arr) * sx * sy * sz)
    rel_err = (
        abs(discrete_vol - phantom.analytical_lesion_volume_mm3)
        / phantom.analytical_lesion_volume_mm3
    )
    assert rel_err < 0.05


def test_nifti_and_dicom_roundtrip_bit_exact(tmp_path: Path) -> None:
    phantom = generate_synthetic_phantom(PhantomConfig())

    nifti_res = roundtrip_nifti(phantom.image, tmp_path / "phantom.nii.gz")
    assert nifti_res["bit_exact_nibabel"] is True
    assert nifti_res["bit_exact_simpleitk"] is True
    assert nifti_res["max_voxel_diff"] == 0
    assert nifti_res["origin_max_err_mm"] < 1e-4
    assert nifti_res["spacing_max_err_mm"] < 1e-5
    assert nifti_res["direction_max_err"] < 1e-5

    dicom_res = roundtrip_dicom_series(phantom.image, tmp_path / "dicom")
    assert dicom_res["num_slices"] == 32
    assert dicom_res["bit_exact_pydicom"] is True
    assert dicom_res["bit_exact_simpleitk"] is True
    assert dicom_res["max_voxel_diff"] == 0
    assert dicom_res["origin_max_err_mm"] < 1e-4
    assert dicom_res["spacing_max_err_mm"] < 1e-5
    assert dicom_res["direction_max_err"] < 1e-5


def test_isotropic_resampling_preserves_physical_geometry() -> None:
    phantom = generate_synthetic_phantom(PhantomConfig())
    iso_img = resample_to_isotropic(phantom.image, target_spacing=(1.0, 1.0, 1.0), is_label=False)
    iso_msk = resample_to_isotropic(
        phantom.lesion_mask, target_spacing=(1.0, 1.0, 1.0), is_label=True
    )

    assert np.allclose(iso_img.GetSpacing(), (1.0, 1.0, 1.0))
    assert np.allclose(iso_img.GetOrigin(), phantom.image.GetOrigin())
    assert np.allclose(iso_img.GetDirection(), phantom.image.GetDirection())

    c_aniso = physical_mask_centroid_lps(phantom.lesion_mask)
    c_iso = physical_mask_centroid_lps(iso_msk)
    assert float(np.linalg.norm(c_iso - c_aniso)) < 0.75


def test_simpleitk_rigid_registration_recovery() -> None:
    phantom = generate_synthetic_phantom(PhantomConfig())
    iso_img = resample_to_isotropic(phantom.image, (1.0, 1.0, 1.0), is_label=False)
    iso_msk = resample_to_isotropic(phantom.lesion_mask, (1.0, 1.0, 1.0), is_label=True)

    res = run_rigid_registration_benchmark(iso_img, iso_msk)
    assert res["rotation_error_deg"] < 0.5
    assert res["translation_error_mm"] < 0.5
    assert res["lesion_dice_after"] > 0.90
    assert res["lesion_dice_after"] > res["lesion_dice_before"]

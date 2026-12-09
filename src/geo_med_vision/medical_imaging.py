"""3D medical imaging phantom generation, NIfTI/DICOM round-trip, resampling, and registration."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class PhantomConfig:
    """Configuration for the deterministic 3D anisotropic multi-organ CT phantom."""

    size: tuple[int, int, int] = (64, 64, 32)  # (nx, ny, nz)
    spacing: tuple[float, float, float] = (0.8, 0.8, 2.0)  # (sx, sy, sz) in mm
    origin: tuple[float, float, float] = (-25.0, -24.0, -30.0)  # LPS mm
    euler_deg: tuple[float, float, float] = (8.0, 0.0, 12.0)  # oblique XYZ rotation
    lesion_center_local_mm: tuple[float, float, float] = (-6.5, 1.0, -8.0)
    lesion_radius_mm: float = 6.0
    noise_std_hu: float = 12.0
    seed: int = 42


@dataclass
class SyntheticPhantom:
    """Synthetic 3D phantom with known physical geometry and ground-truth masks."""

    image: sitk.Image
    lesion_mask: sitk.Image
    organ_mask: sitk.Image
    lesion_center_lps: tuple[float, float, float]
    lesion_radius_mm: float
    analytical_lesion_volume_mm3: float


def make_direction_matrix(euler_deg: tuple[float, float, float]) -> np.ndarray:
    """Return a 3x3 right-handed orthonormal direction cosine matrix."""
    return Rotation.from_euler("xyz", euler_deg, degrees=True).as_matrix()


def build_lps_affine(
    origin: tuple[float, float, float],
    spacing: tuple[float, float, float],
    direction: np.ndarray,
) -> np.ndarray:
    """Build 4x4 voxel-index (i, j, k) -> LPS physical coordinates affine matrix."""
    affine = np.eye(4, dtype=np.float64)
    affine[:3, :3] = direction @ np.diag(np.asarray(spacing, dtype=np.float64))
    affine[:3, 3] = np.asarray(origin, dtype=np.float64)
    return affine


def lps_to_ras_affine(affine_lps: np.ndarray) -> np.ndarray:
    """Convert a 4x4 LPS affine matrix to NIfTI RAS+ convention."""
    flip = np.diag([-1.0, -1.0, 1.0, 1.0])
    return flip @ affine_lps


def image_to_lps_affine(image: sitk.Image) -> np.ndarray:
    """Extract the 4x4 LPS affine matrix from a SimpleITK image."""
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)
    return build_lps_affine(image.GetOrigin(), image.GetSpacing(), direction)


def generate_synthetic_phantom(cfg: PhantomConfig | None = None) -> SyntheticPhantom:
    """Generate a deterministic 3D anisotropic multi-organ CT phantom with a spherical lesion."""
    if cfg is None:
        cfg = PhantomConfig()

    rng = np.random.default_rng(cfg.seed)
    nx, ny, nz = cfg.size
    sx, sy, sz = cfg.spacing
    direction = make_direction_matrix(cfg.euler_deg)

    # Local physical coordinates centered on the grid center (mm)
    ix = (np.arange(nx, dtype=np.float64) - (nx - 1) / 2.0) * sx
    iy = (np.arange(ny, dtype=np.float64) - (ny - 1) / 2.0) * sy
    iz = (np.arange(nz, dtype=np.float64) - (nz - 1) / 2.0) * sz
    # SimpleITK array order is (nz, ny, nx)
    zz, yy, xx = np.meshgrid(iz, iy, ix, indexing="ij")

    hu = np.full((nz, ny, nx), -1000.0, dtype=np.float64)
    organ = np.zeros((nz, ny, nx), dtype=np.uint8)

    # 1. Body torso ellipsoid
    body = (xx / 22.0) ** 2 + (yy / 18.0) ** 2 + (zz / 28.0) ** 2 <= 1.0
    hu[body] = 40.0
    organ[body] = 1

    # 2. Left and right lungs (low-density cavities)
    lung_l = ((xx + 9.0) / 5.5) ** 2 + ((yy + 2.0) / 7.5) ** 2 + ((zz - 8.0) / 10.0) ** 2 <= 1.0
    lung_r = ((xx - 9.0) / 5.5) ** 2 + ((yy + 2.0) / 7.5) ** 2 + ((zz - 8.0) / 10.0) ** 2 <= 1.0
    lungs = (lung_l | lung_r) & body
    hu[lungs] = -700.0
    organ[lungs] = 2

    # 3. Spine cylinder (dense bone)
    spine = ((xx / 4.0) ** 2 + ((yy - 9.5) / 4.0) ** 2 <= 1.0) & (np.abs(zz) <= 24.0) & body
    hu[spine] = 450.0
    organ[spine] = 3

    # 4. Liver soft-tissue ellipsoid
    liver = ((xx + 6.5) / 11.5) ** 2 + ((yy - 1.0) / 10.0) ** 2 + ((zz + 8.0) / 11.5) ** 2 <= 1.0
    liver = liver & body & (~spine)
    hu[liver] = 85.0
    organ[liver] = 4

    # 5. Ground-truth spherical lesion inside liver
    lx, ly, lz = cfg.lesion_center_local_mm
    dist_sq = (xx - lx) ** 2 + (yy - ly) ** 2 + (zz - lz) ** 2
    lesion = dist_sq <= cfg.lesion_radius_mm**2
    hu[lesion] = 240.0
    organ[lesion] = 5

    # Deterministic Gaussian noise in Hounsfield units
    if cfg.noise_std_hu > 0.0:
        hu = hu + rng.normal(0.0, cfg.noise_std_hu, size=hu.shape)

    hu_int16 = np.rint(np.clip(hu, -1024.0, 3071.0)).astype(np.int16)
    lesion_u8 = lesion.astype(np.uint8)

    def _wrap_sitk(arr: np.ndarray) -> sitk.Image:
        img = sitk.GetImageFromArray(arr)
        img.SetOrigin(cfg.origin)
        img.SetSpacing(cfg.spacing)
        img.SetDirection(tuple(direction.ravel().tolist()))
        return img

    image = _wrap_sitk(hu_int16)
    lesion_mask = _wrap_sitk(lesion_u8)
    organ_mask = _wrap_sitk(organ)

    # Exact lesion center in LPS physical coordinates
    center_idx = np.array(
        [
            (nx - 1) / 2.0 + lx / sx,
            (ny - 1) / 2.0 + ly / sy,
            (nz - 1) / 2.0 + lz / sz,
        ],
        dtype=np.float64,
    )
    affine_lps = build_lps_affine(cfg.origin, cfg.spacing, direction)
    lesion_center_lps_vec = affine_lps[:3, :3] @ center_idx + affine_lps[:3, 3]
    analytical_vol = float((4.0 / 3.0) * np.pi * (cfg.lesion_radius_mm**3))

    return SyntheticPhantom(
        image=image,
        lesion_mask=lesion_mask,
        organ_mask=organ_mask,
        lesion_center_lps=tuple(float(v) for v in lesion_center_lps_vec),
        lesion_radius_mm=cfg.lesion_radius_mm,
        analytical_lesion_volume_mm3=analytical_vol,
    )


def roundtrip_nifti(image: sitk.Image, out_path: Path) -> dict[str, Any]:
    """Write a SimpleITK image to NIfTI (.nii.gz) via nibabel and verify round-trip fidelity."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vol_zyx = sitk.GetArrayFromImage(image)
    vol_xyz = np.transpose(vol_zyx, (2, 1, 0)).copy()

    affine_lps = image_to_lps_affine(image)
    affine_ras = lps_to_ras_affine(affine_lps)

    nii = nib.Nifti1Image(vol_xyz, affine_ras)
    nii.set_sform(affine_ras, code=1)
    nii.set_qform(affine_ras, code=1)
    nib.save(nii, str(out_path))

    # Reload via nibabel
    nii_loaded = nib.load(str(out_path))
    vol_xyz_nib = np.asarray(nii_loaded.dataobj, dtype=vol_xyz.dtype)
    nib_max_voxel_diff = int(
        np.max(np.abs(vol_xyz_nib.astype(np.int32) - vol_xyz.astype(np.int32)))
    )
    nib_affine_max_err = float(np.max(np.abs(nii_loaded.affine - affine_ras)))

    # Reload via SimpleITK (verifies RAS -> LPS conversion and geometry preservation)
    sitk_loaded = sitk.ReadImage(str(out_path))
    vol_zyx_sitk = sitk.GetArrayFromImage(sitk_loaded)
    sitk_max_voxel_diff = int(
        np.max(np.abs(vol_zyx_sitk.astype(np.int32) - vol_zyx.astype(np.int32)))
    )
    origin_err = float(
        np.max(np.abs(np.array(sitk_loaded.GetOrigin()) - np.array(image.GetOrigin())))
    )
    spacing_err = float(
        np.max(np.abs(np.array(sitk_loaded.GetSpacing()) - np.array(image.GetSpacing())))
    )
    direction_err = float(
        np.max(np.abs(np.array(sitk_loaded.GetDirection()) - np.array(image.GetDirection())))
    )

    return {
        "bit_exact_nibabel": nib_max_voxel_diff == 0,
        "bit_exact_simpleitk": sitk_max_voxel_diff == 0,
        "max_voxel_diff": max(nib_max_voxel_diff, sitk_max_voxel_diff),
        "nibabel_affine_max_err": nib_affine_max_err,
        "origin_max_err_mm": origin_err,
        "spacing_max_err_mm": spacing_err,
        "direction_max_err": direction_err,
    }


def write_dicom_series(image: sitk.Image, out_dir: Path) -> list[Path]:
    """Serialize a 3D SimpleITK int16 image to a multi-slice DICOM series using pydicom."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vol_zyx = sitk.GetArrayFromImage(image).astype(np.int16)
    nz, ny, nx = vol_zyx.shape

    sx, sy, sz = image.GetSpacing()
    origin = np.asarray(image.GetOrigin(), dtype=np.float64)
    direction = np.asarray(image.GetDirection(), dtype=np.float64).reshape(3, 3)

    # DICOM ImageOrientationPatient: [col_dir (x), row_dir (y)] in LPS
    col_dir = direction[:, 0]
    row_dir = direction[:, 1]
    slice_dir = direction[:, 2]

    study_uid = generate_uid()
    series_uid = generate_uid()
    frame_uid = generate_uid()

    paths: list[Path] = []
    for k in range(nz):
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = CTImageStorage
        sop_uid = generate_uid()
        file_meta.MediaStorageSOPInstanceUID = sop_uid
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
        file_meta.ImplementationClassUID = generate_uid()

        ds = FileDataset(
            str(out_dir / f"slice_{k:03d}.dcm"), {}, file_meta=file_meta, preamble=b"\0" * 128
        )

        ds.PatientName = "Synthetic^Phantom"
        ds.PatientID = "GEO-MED-001"
        ds.Modality = "CT"
        ds.StudyInstanceUID = study_uid
        ds.SeriesInstanceUID = series_uid
        ds.FrameOfReferenceUID = frame_uid
        ds.SOPClassUID = CTImageStorage
        ds.SOPInstanceUID = sop_uid
        ds.SeriesNumber = 1
        ds.InstanceNumber = k + 1

        ds.Rows = ny
        ds.Columns = nx
        ds.SamplesPerPixel = 1
        ds.PhotometricInterpretation = "MONOCHROME2"
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1  # signed int16
        ds.RescaleIntercept = "0"
        ds.RescaleSlope = "1"

        # DICOM PixelSpacing is [row_spacing (Y), column_spacing (X)]
        ds.PixelSpacing = [f"{sy:.8f}", f"{sx:.8f}"]
        ds.SliceThickness = f"{sz:.8f}"
        ds.SpacingBetweenSlices = f"{sz:.8f}"
        ds.ImageOrientationPatient = [
            f"{col_dir[0]:.10f}",
            f"{col_dir[1]:.10f}",
            f"{col_dir[2]:.10f}",
            f"{row_dir[0]:.10f}",
            f"{row_dir[1]:.10f}",
            f"{row_dir[2]:.10f}",
        ]

        ipp = origin + k * sz * slice_dir
        ds.ImagePositionPatient = [f"{ipp[0]:.8f}", f"{ipp[1]:.8f}", f"{ipp[2]:.8f}"]
        ds.SliceLocation = f"{k * sz:.8f}"
        ds.PixelData = vol_zyx[k].astype("<i2").tobytes()

        # Satisfy basic DICOM dataset metadata
        _ = Dataset()
        out_file = out_dir / f"slice_{k:03d}.dcm"
        ds.save_as(str(out_file), enforce_file_format=True)
        paths.append(out_file)

    return paths


def roundtrip_dicom_series(image: sitk.Image, out_dir: Path) -> dict[str, Any]:
    """Write a multi-slice DICOM series via pydicom and verify round-trip fidelity."""
    written_paths = write_dicom_series(image, out_dir)
    vol_zyx_ref = sitk.GetArrayFromImage(image).astype(np.int16)

    # Verify raw pydicom read on all slices
    pydicom_slices = [pydicom.dcmread(str(p)) for p in written_paths]
    pydicom_slices.sort(key=lambda d: int(d.InstanceNumber))
    vol_zyx_pydicom = np.stack([d.pixel_array.astype(np.int16) for d in pydicom_slices], axis=0)
    pydicom_max_voxel_diff = int(
        np.max(np.abs(vol_zyx_pydicom.astype(np.int32) - vol_zyx_ref.astype(np.int32)))
    )

    # Reload full 3D volume via SimpleITK GDCM series reader
    series_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(out_dir))
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(series_names)
    sitk_loaded = reader.Execute()
    vol_zyx_sitk = sitk.GetArrayFromImage(sitk_loaded)
    sitk_max_voxel_diff = int(
        np.max(np.abs(vol_zyx_sitk.astype(np.int32) - vol_zyx_ref.astype(np.int32)))
    )

    origin_err = float(
        np.max(np.abs(np.array(sitk_loaded.GetOrigin()) - np.array(image.GetOrigin())))
    )
    spacing_err = float(
        np.max(np.abs(np.array(sitk_loaded.GetSpacing()) - np.array(image.GetSpacing())))
    )
    direction_err = float(
        np.max(np.abs(np.array(sitk_loaded.GetDirection()) - np.array(image.GetDirection())))
    )

    return {
        "num_slices": len(written_paths),
        "bit_exact_pydicom": pydicom_max_voxel_diff == 0,
        "bit_exact_simpleitk": sitk_max_voxel_diff == 0,
        "max_voxel_diff": max(pydicom_max_voxel_diff, sitk_max_voxel_diff),
        "origin_max_err_mm": origin_err,
        "spacing_max_err_mm": spacing_err,
        "direction_max_err": direction_err,
    }


def resample_to_isotropic(
    image: sitk.Image,
    target_spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
    is_label: bool = False,
) -> sitk.Image:
    """Resample a SimpleITK 3D image to isotropic spacing preserving physical geometry."""
    orig_size = np.array(image.GetSize(), dtype=np.float64)
    orig_spacing = np.array(image.GetSpacing(), dtype=np.float64)
    new_spacing = np.array(target_spacing, dtype=np.float64)
    new_size = np.rint(orig_size * orig_spacing / new_spacing).astype(int).tolist()

    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing(tuple(float(v) for v in new_spacing))
    resampler.SetSize([int(v) for v in new_size])
    resampler.SetOutputDirection(image.GetDirection())
    resampler.SetOutputOrigin(image.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    if is_label:
        resampler.SetInterpolator(sitk.sitkNearestNeighbor)
        resampler.SetDefaultPixelValue(0)
    else:
        resampler.SetInterpolator(sitk.sitkLinear)
        resampler.SetDefaultPixelValue(-1000.0)
    return resampler.Execute(image)


def physical_mask_centroid_lps(mask: sitk.Image) -> np.ndarray:
    """Return the physical LPS centroid (mm) of foreground voxels in a binary SimpleITK mask."""
    arr = sitk.GetArrayFromImage(mask) > 0
    if not np.any(arr):
        raise ValueError("Mask contains no foreground voxels.")
    zz, yy, xx = np.nonzero(arr)
    mean_idx = np.array([float(np.mean(xx)), float(np.mean(yy)), float(np.mean(zz))])
    return np.asarray(
        mask.TransformContinuousIndexToPhysicalPoint(mean_idx.tolist()), dtype=np.float64
    )


def rotation_error_deg(r_true: np.ndarray, r_est: np.ndarray) -> float:
    """Geodesic angular error (degrees) between two 3x3 rotation matrices."""
    rel = r_true.T @ r_est
    cos_theta = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_theta)))


def run_rigid_registration_benchmark(
    fixed_iso: sitk.Image,
    fixed_lesion_iso: sitk.Image,
    gt_euler_deg: tuple[float, float, float] = (4.5, -3.5, 6.0),
    gt_translation_mm: tuple[float, float, float] = (3.2, -2.8, 2.4),
) -> dict[str, Any]:
    """Perturb an isotropic 3D volume by a known SE(3) transform and recover it via SimpleITK."""
    fixed_f32 = sitk.Cast(fixed_iso, sitk.sitkFloat32)

    # Center transform on the physical center of the volume
    size = np.array(fixed_iso.GetSize(), dtype=np.float64)
    center_idx = ((size - 1.0) / 2.0).tolist()
    center_lps = fixed_iso.TransformContinuousIndexToPhysicalPoint(center_idx)

    # Ground-truth transform mapping moving -> fixed (used to synthesize moving via inverse/forward)
    # In SimpleITK Resample, transform maps output (moving) points to input (fixed) points.
    # So to make moving = T_gt(fixed), resampling fixed into moving grid uses T_moving_to_fixed.
    gt_tx = sitk.Euler3DTransform()
    gt_tx.SetCenter(center_lps)
    rx, ry, rz = np.radians(gt_euler_deg)
    gt_tx.SetRotation(float(rx), float(ry), float(rz))
    gt_tx.SetTranslation(tuple(float(v) for v in gt_translation_mm))

    # Synthesize moving image and moving lesion mask by sampling fixed at gt_tx(x_moving)
    # Thus registration mapping fixed -> moving should recover gt_tx.GetInverse()!
    moving_f32 = sitk.Resample(
        fixed_f32,
        fixed_f32,
        gt_tx,
        sitk.sitkLinear,
        -1000.0,
        sitk.sitkFloat32,
    )
    moving_lesion = sitk.Resample(
        fixed_lesion_iso,
        fixed_lesion_iso,
        gt_tx,
        sitk.sitkNearestNeighbor,
        0,
        fixed_lesion_iso.GetPixelID(),
    )

    # Before-registration lesion Dice
    fixed_arr = sitk.GetArrayFromImage(fixed_lesion_iso) > 0
    moving_arr = sitk.GetArrayFromImage(moving_lesion) > 0
    dice_before = float(
        2.0 * np.sum(fixed_arr & moving_arr) / (np.sum(fixed_arr) + np.sum(moving_arr))
    )

    # Multi-resolution SimpleITK rigid registration (Euler3DTransform)
    init_tx = sitk.Euler3DTransform()
    init_tx.SetCenter(center_lps)

    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMeanSquares()
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=2.0,
        minStep=1e-4,
        numberOfIterations=150,
        relaxationFactor=0.5,
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel(shrinkFactors=[2, 1])
    reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[1.0, 0.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init_tx, inPlace=True)

    recovered_tx = reg.Execute(fixed_f32, moving_f32)
    # recovered_tx maps fixed -> moving; expected transform is gt_tx.GetInverse()
    expected_tx = gt_tx.GetInverse()

    # Extract 3x3 rotation matrices and effective translations about center_lps
    base_tx = (
        recovered_tx.GetNthTransform(0)
        if isinstance(recovered_tx, sitk.CompositeTransform)
        else recovered_tx
    )
    est_euler = sitk.Euler3DTransform(base_tx)
    r_est = np.asarray(est_euler.GetMatrix(), dtype=np.float64).reshape(3, 3)

    exp_euler = sitk.Euler3DTransform(expected_tx)
    r_exp = np.asarray(exp_euler.GetMatrix(), dtype=np.float64).reshape(3, 3)

    # Compare physical displacement of the volume center (in mm)
    est_center_mapped = np.asarray(est_euler.TransformPoint(center_lps), dtype=np.float64)
    exp_center_mapped = np.asarray(exp_euler.TransformPoint(center_lps), dtype=np.float64)

    rot_err_deg = rotation_error_deg(r_exp, r_est)
    trans_err_mm = float(np.linalg.norm(est_center_mapped - exp_center_mapped))

    # Resample moving lesion back into fixed space using recovered_tx
    aligned_lesion = sitk.Resample(
        moving_lesion,
        fixed_lesion_iso,
        recovered_tx,
        sitk.sitkNearestNeighbor,
        0,
        fixed_lesion_iso.GetPixelID(),
    )
    aligned_arr = sitk.GetArrayFromImage(aligned_lesion) > 0
    dice_after = float(
        2.0 * np.sum(fixed_arr & aligned_arr) / (np.sum(fixed_arr) + np.sum(aligned_arr))
    )

    return {
        "gt_euler_deg": list(gt_euler_deg),
        "gt_translation_mm": list(gt_translation_mm),
        "rotation_error_deg": rot_err_deg,
        "translation_error_mm": trans_err_mm,
        "lesion_dice_before": dice_before,
        "lesion_dice_after": dice_after,
        "final_metric_value": float(reg.GetMetricValue()),
        "optimizer_iterations": int(reg.GetOptimizerIteration()),
    }

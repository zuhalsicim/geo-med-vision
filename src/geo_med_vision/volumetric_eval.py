"""Anisotropic vs isotropic 3D volumetric evaluation and lightweight PyTorch 3D U-Net detector."""

from __future__ import annotations

from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
import torch.nn as nn
from scipy.ndimage import binary_erosion, binary_opening, distance_transform_edt

from geo_med_vision.medical_imaging import (
    PhantomConfig,
    SyntheticPhantom,
    generate_synthetic_phantom,
    resample_to_isotropic,
)


def compute_dice(pred: np.ndarray, target: np.ndarray) -> float:
    """Compute binary Dice similarity coefficient."""
    p = pred.astype(bool)
    t = target.astype(bool)
    denom = int(np.sum(p) + np.sum(t))
    if denom == 0:
        return 1.0
    return float(2.0 * np.sum(p & t) / denom)


def compute_volume_mm3(mask: np.ndarray, spacing_zyx: tuple[float, float, float]) -> float:
    """Compute physical foreground volume in mm^3 given (sz, sy, sx) spacing."""
    voxel_vol = float(spacing_zyx[0] * spacing_zyx[1] * spacing_zyx[2])
    return float(np.sum(mask.astype(bool)) * voxel_vol)


def compute_surface_distances_mm(
    pred: np.ndarray,
    target: np.ndarray,
    spacing_zyx: tuple[float, float, float],
) -> dict[str, float]:
    """Compute symmetric HDmax, HD95, and ASSD in mm using physical-spacing EDT."""
    p = pred.astype(bool)
    t = target.astype(bool)
    if not np.any(p) or not np.any(t):
        return {"hd_max_mm": float("inf"), "hd95_mm": float("inf"), "assd_mm": float("inf")}

    p_surf = p ^ binary_erosion(p, border_value=0)
    t_surf = t ^ binary_erosion(t, border_value=0)

    dt_t = distance_transform_edt(~t_surf, sampling=spacing_zyx)
    dt_p = distance_transform_edt(~p_surf, sampling=spacing_zyx)

    d_p_to_t = dt_t[p_surf]
    d_t_to_p = dt_p[t_surf]
    all_dists = np.concatenate([d_p_to_t, d_t_to_p])

    return {
        "hd_max_mm": float(np.max(all_dists)),
        "hd95_mm": float(np.percentile(all_dists, 95.0)),
        "assd_mm": float(np.mean(all_dists)),
    }


def _spherical_structuring_element(radius_voxels: int) -> np.ndarray:
    """Build a 3D unit-voxel spherical structuring element."""
    grid = np.arange(-radius_voxels, radius_voxels + 1)
    zz, yy, xx = np.meshgrid(grid, grid, grid, indexing="ij")
    return (xx**2 + yy**2 + zz**2) <= radius_voxels**2


def evaluate_anisotropic_failure_mode(phantom: SyntheticPhantom) -> dict[str, Any]:
    """Demonstrate volume and surface distortion when ignoring anisotropic voxel spacing.

    Compares:
    1. Naive voxel-space volume (assuming 1x1x1 mm) vs physical spacing (0.8x0.8x2.0 mm).
    2. Naive 3D voxel-space morphological opening (radius=2 voxels -> 1.6x1.6x4.0 mm) on the
       anisotropic volume vs the same physical-radius (2.0 mm) opening after SimpleITK
       isotropic resampling (1.0x1.0x1.0 mm).
    """
    aniso_mask = sitk.GetArrayFromImage(phantom.lesion_mask) > 0
    sx, sy, sz = phantom.lesion_mask.GetSpacing()
    spacing_zyx = (sz, sy, sx)
    analytical_vol = phantom.analytical_lesion_volume_mm3

    # 1. Volume calculation failure when voxel spacing is ignored (assuming 1x1x1 mm)
    naive_unit_volume_mm3 = compute_volume_mm3(aniso_mask, (1.0, 1.0, 1.0))
    physical_aniso_volume_mm3 = compute_volume_mm3(aniso_mask, spacing_zyx)
    naive_volume_rel_err_pct = abs(naive_unit_volume_mm3 - analytical_vol) / analytical_vol * 100.0
    physical_volume_rel_err_pct = (
        abs(physical_aniso_volume_mm3 - analytical_vol) / analytical_vol * 100.0
    )

    # 2. Naive voxel-space morphological opening (r=2 voxels) on anisotropic grid
    # In physical space, a 2-voxel radius along Z is 4.0 mm vs 1.6 mm in X/Y,
    # eroding a 6.0 mm sphere unevenly along Z and distorting both volume and surface.
    se_r2 = _spherical_structuring_element(radius_voxels=2)
    naive_morph_mask = binary_opening(aniso_mask, structure=se_r2)
    naive_morph_dice = compute_dice(naive_morph_mask, aniso_mask)
    naive_morph_vol_mm3 = compute_volume_mm3(naive_morph_mask, spacing_zyx)
    naive_morph_vol_err_pct = abs(naive_morph_vol_mm3 - analytical_vol) / analytical_vol * 100.0
    naive_morph_surf = compute_surface_distances_mm(naive_morph_mask, aniso_mask, spacing_zyx)

    # 3. Physical-space SimpleITK isotropic resampling (1x1x1 mm) + same 2.0 mm opening
    iso_mask_img = resample_to_isotropic(
        phantom.lesion_mask, target_spacing=(1.0, 1.0, 1.0), is_label=True
    )
    iso_mask = sitk.GetArrayFromImage(iso_mask_img) > 0
    iso_morph_mask = binary_opening(iso_mask, structure=se_r2)
    iso_morph_dice = compute_dice(iso_morph_mask, iso_mask)
    iso_morph_vol_mm3 = compute_volume_mm3(iso_morph_mask, (1.0, 1.0, 1.0))
    iso_morph_vol_err_pct = abs(iso_morph_vol_mm3 - analytical_vol) / analytical_vol * 100.0
    iso_morph_surf = compute_surface_distances_mm(iso_morph_mask, iso_mask, (1.0, 1.0, 1.0))

    return {
        "analytical_lesion_volume_mm3": analytical_vol,
        "anisotropic_spacing_mm": [sx, sy, sz],
        "naive_unit_voxel_volume_mm3": naive_unit_volume_mm3,
        "naive_unit_voxel_volume_error_pct": naive_volume_rel_err_pct,
        "physical_spacing_volume_mm3": physical_aniso_volume_mm3,
        "physical_spacing_volume_error_pct": physical_volume_rel_err_pct,
        "naive_aniso_morphology": {
            "dice": naive_morph_dice,
            "volume_mm3": naive_morph_vol_mm3,
            "volume_error_pct": naive_morph_vol_err_pct,
            "hd95_mm": naive_morph_surf["hd95_mm"],
            "hd_max_mm": naive_morph_surf["hd_max_mm"],
        },
        "isotropic_resampled_morphology": {
            "dice": iso_morph_dice,
            "volume_mm3": iso_morph_vol_mm3,
            "volume_error_pct": iso_morph_vol_err_pct,
            "hd95_mm": iso_morph_surf["hd95_mm"],
            "hd_max_mm": iso_morph_surf["hd_max_mm"],
        },
    }


class TinyUNet3D(nn.Module):
    """Compact 2-level 3D U-Net for CPU-fast volumetric lesion segmentation."""

    def __init__(self, base_channels: int = 8) -> None:
        super().__init__()
        c = base_channels
        self.enc1 = nn.Sequential(
            nn.Conv3d(1, c, kernel_size=3, padding=1),
            nn.GroupNorm(4, c),
            nn.ReLU(inplace=True),
            nn.Conv3d(c, c, kernel_size=3, padding=1),
            nn.GroupNorm(4, c),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.MaxPool3d(kernel_size=2)
        self.bottleneck = nn.Sequential(
            nn.Conv3d(c, c * 2, kernel_size=3, padding=1),
            nn.GroupNorm(4, c * 2),
            nn.ReLU(inplace=True),
            nn.Conv3d(c * 2, c * 2, kernel_size=3, padding=1),
            nn.GroupNorm(4, c * 2),
            nn.ReLU(inplace=True),
        )
        self.up = nn.ConvTranspose3d(c * 2, c, kernel_size=2, stride=2)
        self.dec1 = nn.Sequential(
            nn.Conv3d(c * 2, c, kernel_size=3, padding=1),
            nn.GroupNorm(4, c),
            nn.ReLU(inplace=True),
            nn.Conv3d(c, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        b = self.bottleneck(self.pool(e1))
        d1 = self.up(b)
        return self.dec1(torch.cat([d1, e1], dim=1))


def _soft_dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    probs = torch.sigmoid(logits)
    inter = torch.sum(probs * targets, dim=(1, 2, 3, 4))
    denom = torch.sum(probs + targets, dim=(1, 2, 3, 4))
    return 1.0 - torch.mean((2.0 * inter + eps) / (denom + eps))


def _normalize_hu(arr: np.ndarray) -> np.ndarray:
    """Window CT intensities to [-200, 400] HU and scale to [0, 1]."""
    clipped = np.clip(arr.astype(np.float32), -200.0, 400.0)
    return (clipped + 200.0) / 600.0


def _pad_or_crop_center_3d(arr: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Center-crop or pad a 3D array (Z, Y, X) to an exact target shape divisible by 2."""
    out = np.zeros(shape, dtype=arr.dtype)
    src_slices = []
    dst_slices = []
    for s_cur, s_tgt in zip(arr.shape, shape, strict=True):
        if s_cur >= s_tgt:
            start = (s_cur - s_tgt) // 2
            src_slices.append(slice(start, start + s_tgt))
            dst_slices.append(slice(0, s_tgt))
        else:
            start = (s_tgt - s_cur) // 2
            src_slices.append(slice(0, s_cur))
            dst_slices.append(slice(start, start + s_cur))
    out[tuple(dst_slices)] = arr[tuple(src_slices)]
    return out


def _extract_liver_roi(
    arr: np.ndarray, mask: np.ndarray, crop_size: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a deterministic 32x32x32 crop around the lower-left liver region."""
    nz, ny, nx = arr.shape
    # Center near the organ quadrant so lesions remain comfortably inside the crop
    cz = max(crop_size // 2, min(nz - crop_size // 2, int(round(nz * 0.38))))
    cy = max(crop_size // 2, min(ny - crop_size // 2, int(round(ny * 0.52))))
    cx = max(crop_size // 2, min(nx - crop_size // 2, int(round(nx * 0.38))))

    def _slice_axis(c: int, n: int) -> slice:
        if n < crop_size:
            return slice(0, n)
        start = max(0, min(n - crop_size, c - crop_size // 2))
        return slice(start, start + crop_size)

    sz, sy, sx = _slice_axis(cz, nz), _slice_axis(cy, ny), _slice_axis(cx, nx)
    crop_img = _pad_or_crop_center_3d(arr[sz, sy, sx], (crop_size, crop_size, crop_size))
    crop_msk = _pad_or_crop_center_3d(mask[sz, sy, sx], (crop_size, crop_size, crop_size))
    return crop_img, crop_msk


def run_3d_unet_detection(test_phantom: SyntheticPhantom, seed: int = 42) -> dict[str, Any]:
    """Train a compact 3D U-Net on isotropic volumes and evaluate on the held-out phantom.

    Compares:
    - Running the 3D detector on the SimpleITK-resampled isotropic volume (1.0x1.0x1.0 mm)
    - Running the same 3D detector naively on the un-resampled anisotropic grid (0.8x0.8x2.0 mm)
      with unit-voxel volume accounting.
    """
    torch.manual_seed(seed)
    np_rng = np.random.default_rng(seed + 100)

    # Generate 10 deterministic synthetic training phantoms resampled to isotropic 1x1x1 mm
    train_imgs: list[np.ndarray] = []
    train_msks: list[np.ndarray] = []
    for idx in range(10):
        lx = float(np_rng.uniform(-9.0, -3.5))
        ly = float(np_rng.uniform(-2.0, 4.0))
        lz = float(np_rng.uniform(-11.0, -5.0))
        rad = float(np_rng.uniform(4.5, 7.2))
        cfg = PhantomConfig(
            lesion_center_local_mm=(lx, ly, lz),
            lesion_radius_mm=rad,
            noise_std_hu=14.0,
            seed=1000 + idx,
        )
        ph = generate_synthetic_phantom(cfg)
        iso_img = resample_to_isotropic(ph.image, (1.0, 1.0, 1.0), is_label=False)
        iso_msk = resample_to_isotropic(ph.lesion_mask, (1.0, 1.0, 1.0), is_label=True)
        arr_img = _normalize_hu(sitk.GetArrayFromImage(iso_img))
        arr_msk = (sitk.GetArrayFromImage(iso_msk) > 0).astype(np.float32)
        c_img, c_msk = _extract_liver_roi(arr_img, arr_msk, crop_size=32)
        train_imgs.append(c_img)
        train_msks.append(c_msk)

    x_train = torch.from_numpy(np.stack(train_imgs)[:, None, :, :, :])
    y_train = torch.from_numpy(np.stack(train_msks)[:, None, :, :, :])

    model = TinyUNet3D(base_channels=8)
    param_count = int(sum(p.numel() for p in model.parameters()))
    optimizer = torch.optim.Adam(model.parameters(), lr=1.2e-2)
    epochs = 26
    batch_size = 2
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()

    model.train()
    final_loss = 0.0
    n_train = x_train.shape[0]
    for _epoch in range(epochs):
        perm = torch.randperm(n_train)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            optimizer.zero_grad()
            logits = model(x_train[idx])
            loss = bce(logits, y_train[idx]) + _soft_dice_loss(logits, y_train[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            n_batches += 1
        scheduler.step()
        final_loss = epoch_loss / max(1, n_batches)

    model.eval()
    analytical_vol = test_phantom.analytical_lesion_volume_mm3

    # 1. Held-out evaluation on SimpleITK isotropic-resampled volume (1x1x1 mm)
    test_iso_img = resample_to_isotropic(test_phantom.image, (1.0, 1.0, 1.0), is_label=False)
    test_iso_msk = resample_to_isotropic(test_phantom.lesion_mask, (1.0, 1.0, 1.0), is_label=True)
    iso_arr = _normalize_hu(sitk.GetArrayFromImage(test_iso_img))
    iso_gt = sitk.GetArrayFromImage(test_iso_msk) > 0
    iso_crop_img, iso_crop_gt = _extract_liver_roi(iso_arr, iso_gt.astype(np.float32), crop_size=32)
    iso_crop_gt_bool = iso_crop_gt > 0.5

    with torch.no_grad():
        iso_logits = model(torch.from_numpy(iso_crop_img[None, None, :, :, :]))
        iso_pred = torch.sigmoid(iso_logits)[0, 0].numpy() >= 0.5

    iso_dice = compute_dice(iso_pred, iso_crop_gt_bool)
    iso_vol_mm3 = compute_volume_mm3(iso_pred, (1.0, 1.0, 1.0))
    iso_vol_err_pct = abs(iso_vol_mm3 - analytical_vol) / analytical_vol * 100.0
    iso_surf = compute_surface_distances_mm(iso_pred, iso_crop_gt_bool, (1.0, 1.0, 1.0))

    # 2. Naive evaluation directly on un-resampled anisotropic volume (ignoring spacing)
    aniso_arr = _normalize_hu(sitk.GetArrayFromImage(test_phantom.image))
    aniso_gt = sitk.GetArrayFromImage(test_phantom.lesion_mask) > 0
    sx, sy, sz = test_phantom.image.GetSpacing()
    aniso_crop_img, aniso_crop_gt = _extract_liver_roi(
        aniso_arr, aniso_gt.astype(np.float32), crop_size=32
    )
    aniso_crop_gt_bool = aniso_crop_gt > 0.5

    with torch.no_grad():
        aniso_logits = model(torch.from_numpy(aniso_crop_img[None, None, :, :, :]))
        aniso_pred = torch.sigmoid(aniso_logits)[0, 0].numpy() >= 0.5

    aniso_dice = compute_dice(aniso_pred, aniso_crop_gt_bool)
    # Naive pipeline assumes 1x1x1 mm voxel volume
    aniso_naive_vol_mm3 = compute_volume_mm3(aniso_pred, (1.0, 1.0, 1.0))
    aniso_naive_vol_err_pct = abs(aniso_naive_vol_mm3 - analytical_vol) / analytical_vol * 100.0
    aniso_surf_physical = compute_surface_distances_mm(aniso_pred, aniso_crop_gt_bool, (sz, sy, sx))

    return {
        "model_parameters": param_count,
        "train_volumes": len(train_imgs),
        "final_train_loss": final_loss,
        "analytical_lesion_volume_mm3": analytical_vol,
        "isotropic_resampled_eval": {
            "physical_dice": iso_dice,
            "predicted_volume_mm3": iso_vol_mm3,
            "volume_error_pct": iso_vol_err_pct,
            "hd95_mm": iso_surf["hd95_mm"],
            "hd_max_mm": iso_surf["hd_max_mm"],
            "assd_mm": iso_surf["assd_mm"],
        },
        "naive_anisotropic_eval": {
            "dice": aniso_dice,
            "naive_unit_volume_mm3": aniso_naive_vol_mm3,
            "naive_volume_error_pct": aniso_naive_vol_err_pct,
            "physical_hd95_mm": aniso_surf_physical["hd95_mm"],
        },
    }

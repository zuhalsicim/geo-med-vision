# geo-med-vision

Reproducible verification bench for 3D volumetric medical imaging and 3D geometric computer vision. Every experiment uses deterministic synthetic ground truth so numerical accuracy, coordinate conventions, and failure modes can be measured directly against known physical quantities.

## Scope

### 1. 3D Medical Imaging (`medical_imaging.py`, `volumetric_eval.py`)

- **Synthetic anisotropic CT phantom:** A `64 x 64 x 32` Hounsfield-unit (`int16`) volume with anisotropic voxel spacing (`0.8 x 0.8 x 2.0 mm`), non-zero LPS physical origin `(-25.0, -24.0, -30.0) mm`, and an oblique orthonormal direction cosine matrix (`8 deg` around X, `12 deg` around Z). Contains torso, lungs, spine, liver, and a spherical lesion of radius `6.0 mm` (analytical volume `904.78 mm^3`) with Gaussian CT noise (`sigma = 12 HU`).
- **NIfTI and multi-slice DICOM round-trip verification:** Serializes the volume to NIfTI (`.nii.gz` via `nibabel`, converting LPS to RAS+) and to a 32-slice DICOM CT series (`.dcm` via `pydicom`, encoding `PixelSpacing`, `ImageOrientationPatient`, and per-slice `ImagePositionPatient`), then reloads both through `SimpleITK` (`sitk.ReadImage` and `sitk.ImageSeriesReader`) to verify bit-exact voxel equality and exact origin, spacing, and direction cosine recovery.
- **Isotropic resampling and 3D rigid registration:** Resamples the anisotropic volume to `1.0 x 1.0 x 1.0 mm` physical space using `SimpleITK`, applies a known 3D rigid perturbation (`(4.5, -3.5, 6.0) deg`, `(3.2, -2.8, 2.4) mm`), and recovers the transform via multi-resolution `Euler3DTransform` registration.
- **Anisotropic spacing failure mode and 3D PyTorch U-Net:** Demonstrates how ignoring anisotropic voxel spacing biases lesion volume, 3D morphological opening, and surface distance, then compares a compact 3D `Conv3d` U-Net (`16,977` parameters) evaluated naively on the un-resampled anisotropic grid versus after `SimpleITK` isotropic resampling.

### 2. 3D Geometric Computer Vision (`geometric_vision.py`)

- **OpenCV camera calibration:** Calibrates a synthetic stereo pinhole rig (`1280 x 960 px`) with Brown-Conrady radial and tangential distortion `(k1, k2, p1, p2)` across 16 noisy checkerboard views (`sigma = 0.25 px`) using `cv2.calibrateCamera`.
- **Stereo triangulation and PnP-RANSAC:** Undistorts and triangulates 80 3D scene points across a `120.04 mm` stereo baseline (`cv2.undistortPoints`, `cv2.triangulatePoints`) under `0.5 px` Gaussian noise, and estimates a novel camera pose with 10 corrupted outlier correspondences (`12.5%` outliers) using `cv2.solvePnPRansac` and `cv2.solvePnPRefineLM`.
- **Sparse bundle adjustment:** Jointly refines 5 free camera poses (Rodrigues rotations and translations under exact 7-DOF gauge fixing) and 60 3D scene points across 337 observations (`209` parameters, Jacobian non-zero density `3.71%`) using `scipy.optimize.least_squares` with an explicit `jac_sparsity` structure.
- **3D rigid point-cloud registration:** Recovers a known SE(3) rigid transform (`(14.0, -11.0, 18.0) deg`, `(15.5, -12.0, 9.5) mm`) on a 250-point noisy asymmetric 3D surface (`sigma = 0.35 mm`) using SVD Kabsch (with reflection guard) and uncorresponded Iterative Closest Point (KDTree + Kabsch) on randomly shuffled target points.

## Verified Results

Exact outputs recorded in [results/verification_summary.json](results/verification_summary.json) by `python -m geo_med_vision.run_verification`:

### 3D Medical Imaging

| Check | Metric | Verified Value |
| :--- | :--- | :--- |
| NIfTI (`.nii.gz`) round-trip | Max voxel diff / origin, spacing, direction error | `0` / `0.0 mm`, `0.0 mm`, `0.0` |
| DICOM (32 `.dcm` slices) round-trip | Max voxel diff / origin, spacing, direction error | `0` / `0.0 mm`, `0.0 mm`, `0.0` |
| Isotropic resampling (`1x1x1 mm`) | Resampled lesion volume / centroid shift | `926.0 mm^3` / `0.1705 mm` |
| SimpleITK 3D rigid registration | Rotation error / translation error | `0.2056 deg` / `0.0015 mm` |
| SimpleITK 3D rigid registration | Lesion Dice (before -> after) | `0.4024` -> `0.9897` |
| Anisotropic spacing volume check | Naive unit-voxel error vs physical spacing error | `20.86%` (`716.0 mm^3`) vs `1.29%` (`916.48 mm^3`) |
| 3D morphological opening (`r = 2`) | Naive anisotropic vs isotropic Dice / HD95 / vol error | `0.8262` (`1.60 mm`, `28.70%`) vs `0.9350` (`1.00 mm`, `10.14%`) |
| 3D PyTorch U-Net (`TinyUNet3D`) | Naive anisotropic Dice / HD95 / unit-vol error | `0.6797` / `16.980 mm` / `25.11%` |
| 3D PyTorch U-Net (`TinyUNet3D`) | Isotropic resampled physical Dice / HD95 / vol error | `0.9258` / `1.000 mm` / `6.32%` |

### 3D Geometric Computer Vision

| Check | Metric | Verified Value |
| :--- | :--- | :--- |
| OpenCV calibration (left / right) | RMS reprojection error | `0.3467 px` / `0.3391 px` |
| OpenCV calibration (left / right) | Focal length `fx` error / radial `k1` error | `0.070 px` (`0.0067`) / `0.376 px` (`0.0009`) |
| Stereo triangulation (80 pts, `0.5 px` noise) | 3D RMSE / median 3D error | `3.9342 mm` / `1.9609 mm` |
| PnP-RANSAC (10 outliers / 70 inliers) | True inliers recovered / false positives | `70 / 70` / `0` |
| PnP-RANSAC + LM refinement | Rotation error / translation error | `0.0135 deg` / `0.2973 mm` |
| Sparse bundle adjustment (`8` evals, `3.71%` nnz) | Reprojection RMS (before -> after) | `22.0818 px` -> `0.3946 px` |
| Sparse bundle adjustment | 3D point RMSE (before -> after) | `12.8671 mm` -> `2.0214 mm` |
| Sparse bundle adjustment | Camera rotation / translation RMSE (after) | `0.0756 deg` / `1.1056 mm` |
| SVD Kabsch (250 pts, `0.35 mm` noise) | Rotation error / translation error | `0.0580 deg` / `0.0259 mm` |
| Uncorresponded ICP (`14` iterations) | Rotation error / translation error | `0.0589 deg` / `0.0285 mm` |

## Reproduction

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -e ".[dev]"

.venv/bin/ruff check src tests
.venv/bin/pytest -v
.venv/bin/python -m geo_med_vision.run_verification
```

On Windows, replace `.venv/bin/` with `.venv\Scripts\`.

## License

Apache-2.0. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

"""3D geometric computer vision: OpenCV calibration, stereo, PnP, sparse BA, Kabsch, and ICP."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera intrinsics with Brown-Conrady radial/tangential distortion."""

    width: int
    height: int
    K: np.ndarray
    dist: np.ndarray  # [k1, k2, p1, p2, k3]


def default_stereo_rig() -> tuple[CameraIntrinsics, CameraIntrinsics, np.ndarray, np.ndarray]:
    """Return a calibrated synthetic stereo rig (left, right, R_rl, t_rl in mm)."""
    k_left = np.array([[920.0, 0.0, 642.0], [0.0, 918.0, 478.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    d_left = np.array([-0.18, 0.06, 0.0012, -0.0008, 0.0], dtype=np.float64)

    k_right = np.array(
        [[925.0, 0.0, 638.0], [0.0, 923.0, 482.0], [0.0, 0.0, 1.0]], dtype=np.float64
    )
    d_right = np.array([-0.16, 0.05, -0.0010, 0.0009, 0.0], dtype=np.float64)

    cam_l = CameraIntrinsics(width=1280, height=960, K=k_left, dist=d_left)
    cam_r = CameraIntrinsics(width=1280, height=960, K=k_right, dist=d_right)

    # Right camera relative to Left: ~120 mm baseline with slight 3 deg toe-in around Y
    r_rl = Rotation.from_euler("xyz", [0.4, -3.0, -0.3], degrees=True).as_matrix()
    t_rl = np.array([-120.0, 2.5, -1.8], dtype=np.float64)
    return cam_l, cam_r, r_rl, t_rl


def rotation_error_deg(r_true: np.ndarray, r_est: np.ndarray) -> float:
    """Geodesic angular error (degrees) between two 3x3 rotation matrices."""
    rel = r_true.T @ r_est
    cos_val = float(np.clip((np.trace(rel) - 1.0) / 2.0, -1.0, 1.0))
    return float(np.degrees(np.arccos(cos_val)))


def _generate_checkerboard_3d(cols: int = 9, rows: int = 6, square_mm: float = 25.0) -> np.ndarray:
    """Return (cols*rows, 3) float32 3D checkerboard corner coordinates on Z=0."""
    obj = np.zeros((cols * rows, 3), dtype=np.float32)
    grid = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2)
    obj[:, :2] = (grid - np.array([(cols - 1) / 2.0, (rows - 1) / 2.0])) * square_mm
    return obj


def _calibrate_single_camera(
    cam: CameraIntrinsics,
    rng: np.random.Generator,
    n_views: int = 16,
    pixel_noise_std: float = 0.25,
) -> dict[str, Any]:
    """Synthesize noisy checkerboard projections and recover intrinsics via cv2.calibrateCamera."""
    obj_pts = _generate_checkerboard_3d()
    obj_list: list[np.ndarray] = []
    img_list: list[np.ndarray] = []

    while len(obj_list) < n_views:
        euler = rng.uniform([-28.0, -28.0, -20.0], [28.0, 28.0, 20.0])
        rmat = Rotation.from_euler("xyz", euler, degrees=True).as_matrix()
        rvec, _ = cv2.Rodrigues(rmat)
        tvec = np.array(
            [rng.uniform(-90.0, 90.0), rng.uniform(-70.0, 70.0), rng.uniform(480.0, 820.0)],
            dtype=np.float64,
        )
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, cam.K, cam.dist)
        pts = proj.reshape(-1, 2)
        if (
            np.all(pts[:, 0] > 30.0)
            and np.all(pts[:, 0] < cam.width - 30.0)
            and np.all(pts[:, 1] > 30.0)
            and np.all(pts[:, 1] < cam.height - 30.0)
        ):
            noisy = pts + rng.normal(0.0, pixel_noise_std, size=pts.shape)
            obj_list.append(obj_pts)
            img_list.append(noisy.astype(np.float32).reshape(-1, 1, 2))

    flags = cv2.CALIB_FIX_K3
    rms, k_est, d_est, _, _ = cv2.calibrateCamera(
        obj_list, img_list, (cam.width, cam.height), None, None, flags=flags
    )
    d_est_flat = d_est.ravel()

    return {
        "rms_reprojection_error_px": float(rms),
        "fx_error_px": float(abs(k_est[0, 0] - cam.K[0, 0])),
        "fy_error_px": float(abs(k_est[1, 1] - cam.K[1, 1])),
        "cx_error_px": float(abs(k_est[0, 2] - cam.K[0, 2])),
        "cy_error_px": float(abs(k_est[1, 2] - cam.K[1, 2])),
        "k1_error": float(abs(d_est_flat[0] - cam.dist[0])),
        "k2_error": float(abs(d_est_flat[1] - cam.dist[1])),
        "p1_error": float(abs(d_est_flat[2] - cam.dist[2])),
        "p2_error": float(abs(d_est_flat[3] - cam.dist[3])),
    }


def run_camera_calibration_benchmark(seed: int = 42) -> dict[str, Any]:
    """Run synthetic OpenCV Brown-Conrady calibration on both cameras of the stereo rig."""
    rng = np.random.default_rng(seed)
    cam_l, cam_r, _, _ = default_stereo_rig()
    return {
        "pixel_noise_std_px": 0.25,
        "views_per_camera": 16,
        "left_camera": _calibrate_single_camera(cam_l, rng),
        "right_camera": _calibrate_single_camera(cam_r, rng),
    }


def run_stereo_and_pnp_benchmark(seed: int = 42) -> dict[str, Any]:
    """Verify OpenCV stereo triangulation and outlier-robust PnP-RANSAC pose estimation."""
    rng = np.random.default_rng(seed + 10)
    cam_l, cam_r, r_rl, t_rl = default_stereo_rig()

    n_pts = 80
    pts_3d = np.column_stack(
        [
            rng.uniform(-160.0, 160.0, size=n_pts),
            rng.uniform(-120.0, 120.0, size=n_pts),
            rng.uniform(550.0, 950.0, size=n_pts),
        ]
    )

    pixel_noise = 0.5
    rvec_l = np.zeros((3, 1), dtype=np.float64)
    tvec_l = np.zeros((3, 1), dtype=np.float64)
    rvec_r, _ = cv2.Rodrigues(r_rl)
    tvec_r = t_rl.reshape(3, 1)

    proj_l, _ = cv2.projectPoints(pts_3d, rvec_l, tvec_l, cam_l.K, cam_l.dist)
    proj_r, _ = cv2.projectPoints(pts_3d, rvec_r, tvec_r, cam_r.K, cam_r.dist)
    obs_l = proj_l.reshape(-1, 2) + rng.normal(0.0, pixel_noise, size=(n_pts, 2))
    obs_r = proj_r.reshape(-1, 2) + rng.normal(0.0, pixel_noise, size=(n_pts, 2))

    # Undistort into normalized camera coordinates and triangulate
    undist_l = cv2.undistortPoints(obs_l.reshape(-1, 1, 2), cam_l.K, cam_l.dist).reshape(-1, 2)
    undist_r = cv2.undistortPoints(obs_r.reshape(-1, 1, 2), cam_r.K, cam_r.dist).reshape(-1, 2)

    p_l = np.hstack([np.eye(3), np.zeros((3, 1))])
    p_r = np.hstack([r_rl, t_rl.reshape(3, 1)])
    pts_4d = cv2.triangulatePoints(p_l, p_r, undist_l.T, undist_r.T)
    pts_tri = (pts_4d[:3] / pts_4d[3]).T

    tri_errs = np.linalg.norm(pts_tri - pts_3d, axis=1)

    # PnP-RANSAC on a novel viewpoint with 10 corrupted outlier correspondences
    r_pnp_gt = Rotation.from_euler("xyz", [9.0, -14.0, 6.5], degrees=True).as_matrix()
    t_pnp_gt = np.array([75.0, -40.0, 65.0], dtype=np.float64)
    rvec_gt, _ = cv2.Rodrigues(r_pnp_gt)

    proj_pnp, _ = cv2.projectPoints(pts_3d, rvec_gt, t_pnp_gt.reshape(3, 1), cam_l.K, cam_l.dist)
    obs_pnp = proj_pnp.reshape(-1, 2) + rng.normal(0.0, pixel_noise, size=(n_pts, 2))

    n_outliers = 10
    outlier_idx = rng.choice(n_pts, size=n_outliers, replace=False)
    obs_pnp[outlier_idx] += rng.choice([-1.0, 1.0], size=(n_outliers, 2)) * rng.uniform(
        60.0, 120.0, size=(n_outliers, 2)
    )

    ok, rvec_est, tvec_est, inliers = cv2.solvePnPRansac(
        pts_3d.astype(np.float64),
        obs_pnp.astype(np.float64),
        cam_l.K,
        cam_l.dist,
        iterationsCount=500,
        reprojectionError=3.0,
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None:
        raise RuntimeError("solvePnPRansac failed to recover camera pose.")

    inlier_ids = inliers.ravel()
    rvec_ref, tvec_ref = cv2.solvePnPRefineLM(
        pts_3d[inlier_ids].astype(np.float64),
        obs_pnp[inlier_ids].astype(np.float64),
        cam_l.K,
        cam_l.dist,
        rvec_est,
        tvec_est,
    )
    r_pnp_est, _ = cv2.Rodrigues(rvec_ref)
    t_pnp_est = tvec_ref.ravel()

    true_inlier_mask = np.ones(n_pts, dtype=bool)
    true_inlier_mask[outlier_idx] = False
    recovered_true_inliers = int(np.sum(true_inlier_mask[inlier_ids]))
    false_positive_inliers = int(np.sum(~true_inlier_mask[inlier_ids]))

    return {
        "num_points": n_pts,
        "pixel_noise_std_px": pixel_noise,
        "stereo_baseline_mm": float(np.linalg.norm(t_rl)),
        "triangulation_rmse_mm": float(np.sqrt(np.mean(tri_errs**2))),
        "triangulation_median_err_mm": float(np.median(tri_errs)),
        "pnp_ransac": {
            "num_injected_outliers": n_outliers,
            "recovered_true_inliers": recovered_true_inliers,
            "total_true_inliers": int(n_pts - n_outliers),
            "false_positive_inliers": false_positive_inliers,
            "rotation_error_deg": rotation_error_deg(r_pnp_gt, r_pnp_est),
            "translation_error_mm": float(np.linalg.norm(t_pnp_est - t_pnp_gt)),
        },
    }


def _project_points_vectorized(
    points_3d: np.ndarray,
    rvecs: np.ndarray,
    tvecs: np.ndarray,
    cam_indices: np.ndarray,
    pt_indices: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> np.ndarray:
    """Project observed 3D points through Rodrigues extrinsics and Brown-Conrady distortion."""
    obs_pts = points_3d[pt_indices]
    obs_r = rvecs[cam_indices]
    obs_t = tvecs[cam_indices]

    # Rodrigues rotation formula (vectorized)
    theta = np.linalg.norm(obs_r, axis=1, keepdims=True)
    small = theta < 1e-12
    safe_theta = np.where(small, 1.0, theta)
    k = obs_r / safe_theta
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    k_dot_p = np.sum(k * obs_pts, axis=1, keepdims=True)
    k_cross_p = np.cross(k, obs_pts)
    p_rot = np.where(
        small,
        obs_pts + np.cross(obs_r, obs_pts),
        obs_pts * cos_t + k_cross_p * sin_t + k * k_dot_p * (1.0 - cos_t),
    )

    p_cam = p_rot + obs_t
    x = p_cam[:, 0] / p_cam[:, 2]
    y = p_cam[:, 1] / p_cam[:, 2]

    k1, k2, p1, p2 = dist[0], dist[1], dist[2], dist[3]
    r2 = x * x + y * y
    radial = 1.0 + k1 * r2 + k2 * (r2 * r2)
    x_d = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    y_d = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y

    u = K[0, 0] * x_d + K[0, 2]
    v = K[1, 1] * y_d + K[1, 2]
    return np.column_stack([u, v])


def _build_ba_sparsity(
    n_cameras: int,
    n_points: int,
    cam_indices: np.ndarray,
    pt_indices: np.ndarray,
) -> lil_matrix:
    """Build explicit sparse Jacobian pattern for camera extrinsics + 3D points.

    Gauge fixing:
    - Camera 0 is fixed (0 params).
    - Camera 1 fixes ||t_1|| = baseline_norm (5 free params: rx, ry, rz, az, el).
    - Cameras 2..M-1 have 6 free params each (rx, ry, rz, tx, ty, tz).
    - Every 3D point has 3 free params (X, Y, Z).
    """
    n_obs = len(cam_indices)
    n_cam_params = 5 + 6 * (n_cameras - 2)
    n_params = n_cam_params + 3 * n_points
    sparsity = lil_matrix((2 * n_obs, n_params), dtype=int)

    for i, (c_idx, p_idx) in enumerate(zip(cam_indices, pt_indices, strict=True)):
        row_u = 2 * i
        row_v = 2 * i + 1
        if c_idx == 1:
            sparsity[row_u, 0:5] = 1
            sparsity[row_v, 0:5] = 1
        elif c_idx >= 2:
            c_start = 5 + 6 * (c_idx - 2)
            sparsity[row_u, c_start : c_start + 6] = 1
            sparsity[row_v, c_start : c_start + 6] = 1

        p_start = n_cam_params + 3 * p_idx
        sparsity[row_u, p_start : p_start + 3] = 1
        sparsity[row_v, p_start : p_start + 3] = 1

    return sparsity


def run_sparse_bundle_adjustment(seed: int = 42) -> dict[str, Any]:
    """Jointly refine 3D points and camera extrinsics via sparse damped least squares."""
    rng = np.random.default_rng(seed + 20)
    cam_l, _, _, _ = default_stereo_rig()
    K = cam_l.K
    dist = cam_l.dist

    n_cameras = 6
    n_points = 60

    # Ground-truth 3D scene points centered around (0, 0, 680 mm)
    pts_gt = np.column_stack(
        [
            rng.uniform(-170.0, 170.0, size=n_points),
            rng.uniform(-125.0, 125.0, size=n_points),
            rng.uniform(540.0, 820.0, size=n_points),
        ]
    )

    # Ground-truth multi-view rig: 6 cameras on a well-conditioned baseline arc
    cam_centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [200.0, 0.0, 20.0],
            [-200.0, 15.0, 25.0],
            [320.0, -45.0, 80.0],
            [-310.0, -50.0, 85.0],
            [70.0, 140.0, 35.0],
        ],
        dtype=np.float64,
    )
    target_pt = np.array([0.0, 0.0, 680.0], dtype=np.float64)

    rvecs_gt = np.zeros((n_cameras, 3), dtype=np.float64)
    tvecs_gt = np.zeros((n_cameras, 3), dtype=np.float64)
    for c in range(n_cameras):
        if c == 0:
            rmat = np.eye(3, dtype=np.float64)
        else:
            z_axis = target_pt - cam_centers[c]
            z_axis /= np.linalg.norm(z_axis)
            up = np.array([0.0, -1.0, 0.0], dtype=np.float64)
            x_axis = np.cross(up, z_axis)
            x_axis /= np.linalg.norm(x_axis)
            y_axis = np.cross(z_axis, x_axis)
            rmat = np.vstack([x_axis, y_axis, z_axis])
        rvec, _ = cv2.Rodrigues(rmat)
        rvecs_gt[c] = rvec.ravel()
        tvecs_gt[c] = -rmat @ cam_centers[c]

    # Build observation graph (~92% visibility across all cameras)
    cam_idx_list: list[int] = []
    pt_idx_list: list[int] = []
    for c in range(n_cameras):
        for j in range(n_points):
            if c in (0, 1) or rng.random() < 0.88:
                cam_idx_list.append(c)
                pt_idx_list.append(j)
    cam_indices = np.asarray(cam_idx_list, dtype=np.int64)
    pt_indices = np.asarray(pt_idx_list, dtype=np.int64)

    pixel_noise_std = 0.5
    obs_clean = _project_points_vectorized(
        pts_gt, rvecs_gt, tvecs_gt, cam_indices, pt_indices, K, dist
    )
    obs_noisy = obs_clean + rng.normal(0.0, pixel_noise_std, size=obs_clean.shape)

    # Exact 7-DOF gauge fixing:
    # - Camera 0 is fixed (R_0 = I, t_0 = 0; 6 DOF).
    # - Camera 1 keeps exact baseline length ||C_1 - C_0|| = ||t_1|| = baseline_norm (1 DOF),
    #   parameterized via unit-sphere angles (az, el) so all other 5 DOFs remain free.
    baseline_norm = float(np.linalg.norm(tvecs_gt[1]))

    def _tvec_to_angles(tvec: np.ndarray) -> np.ndarray:
        unit = tvec / np.linalg.norm(tvec)
        az = float(np.arctan2(unit[2], unit[0]))
        el = float(np.arcsin(np.clip(unit[1], -1.0, 1.0)))
        return np.array([az, el], dtype=np.float64)

    def _angles_to_tvec(az: float, el: float) -> np.ndarray:
        cos_el = np.cos(el)
        return baseline_norm * np.array(
            [cos_el * np.cos(az), np.sin(el), cos_el * np.sin(az)],
            dtype=np.float64,
        )

    # Perturb initial extrinsics (cameras 1..5) and 3D point cloud
    rvecs_init = rvecs_gt.copy()
    tvecs_init = tvecs_gt.copy()
    for c in range(1, n_cameras):
        delta_rot = Rotation.from_euler(
            "xyz", rng.normal(0.0, 1.5, size=3), degrees=True
        ).as_matrix()
        r_gt_mat, _ = cv2.Rodrigues(rvecs_gt[c])
        r_pert, _ = cv2.Rodrigues(delta_rot @ r_gt_mat)
        rvecs_init[c] = r_pert.ravel()
        t_pert = tvecs_gt[c] + rng.normal(0.0, 6.0, size=3)
        if c == 1:
            t_pert = t_pert / np.linalg.norm(t_pert) * baseline_norm
        tvecs_init[c] = t_pert

    pts_init = pts_gt + rng.normal(0.0, 8.0, size=pts_gt.shape)

    n_cam_params = 5 + 6 * (n_cameras - 2)

    def _pack(rvecs: np.ndarray, tvecs: np.ndarray, pts: np.ndarray) -> np.ndarray:
        parts = [rvecs[1], _tvec_to_angles(tvecs[1])]
        for c in range(2, n_cameras):
            parts.extend([rvecs[c], tvecs[c]])
        parts.append(pts.ravel())
        return np.concatenate(parts)

    def _unpack(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rvecs = np.zeros((n_cameras, 3), dtype=np.float64)
        tvecs = np.zeros((n_cameras, 3), dtype=np.float64)
        rvecs[1] = x[0:3]
        tvecs[1] = _angles_to_tvec(float(x[3]), float(x[4]))
        cursor = 5
        for c in range(2, n_cameras):
            rvecs[c] = x[cursor : cursor + 3]
            tvecs[c] = x[cursor + 3 : cursor + 6]
            cursor += 6
        pts = x[n_cam_params:].reshape(n_points, 3)
        return rvecs, tvecs, pts

    def _residuals(x: np.ndarray) -> np.ndarray:
        rv, tv, pts = _unpack(x)
        pred = _project_points_vectorized(pts, rv, tv, cam_indices, pt_indices, K, dist)
        return (pred - obs_noisy).ravel()

    x0 = _pack(rvecs_init, tvecs_init, pts_init)
    res_before = _residuals(x0)
    reproj_rms_before = float(np.sqrt(np.mean(res_before**2)))
    pts_rmse_before = float(np.sqrt(np.mean(np.sum((pts_init - pts_gt) ** 2, axis=1))))

    sparsity = _build_ba_sparsity(n_cameras, n_points, cam_indices, pt_indices)
    jac_density = float(sparsity.nnz / (sparsity.shape[0] * sparsity.shape[1]))

    sol = least_squares(
        _residuals,
        x0,
        jac_sparsity=sparsity,
        method="trf",
        x_scale="jac",
        ftol=1e-9,
        xtol=1e-9,
        gtol=1e-9,
        max_nfev=80,
    )

    rvecs_opt, tvecs_opt, pts_opt = _unpack(sol.x)
    reproj_rms_after = float(np.sqrt(np.mean(sol.fun**2)))
    pts_rmse_after = float(np.sqrt(np.mean(np.sum((pts_opt - pts_gt) ** 2, axis=1))))

    cam_rot_errs_before: list[float] = []
    cam_rot_errs_after: list[float] = []
    cam_trans_errs_before: list[float] = []
    cam_trans_errs_after: list[float] = []
    for c in range(1, n_cameras):
        r_gt_m, _ = cv2.Rodrigues(rvecs_gt[c])
        r_in_m, _ = cv2.Rodrigues(rvecs_init[c])
        r_op_m, _ = cv2.Rodrigues(rvecs_opt[c])
        cam_rot_errs_before.append(rotation_error_deg(r_gt_m, r_in_m))
        cam_rot_errs_after.append(rotation_error_deg(r_gt_m, r_op_m))
        cam_trans_errs_before.append(float(np.linalg.norm(tvecs_init[c] - tvecs_gt[c])))
        cam_trans_errs_after.append(float(np.linalg.norm(tvecs_opt[c] - tvecs_gt[c])))

    return {
        "num_cameras": n_cameras,
        "num_points": n_points,
        "num_observations": int(len(cam_indices)),
        "num_parameters": int(len(x0)),
        "jacobian_nnz_fraction": jac_density,
        "pixel_noise_std_px": pixel_noise_std,
        "converged": bool(sol.success),
        "nfev": int(sol.nfev),
        "reprojection_rms_before_px": reproj_rms_before,
        "reprojection_rms_after_px": reproj_rms_after,
        "point_3d_rmse_before_mm": pts_rmse_before,
        "point_3d_rmse_after_mm": pts_rmse_after,
        "camera_rot_rmse_before_deg": float(np.sqrt(np.mean(np.square(cam_rot_errs_before)))),
        "camera_rot_rmse_after_deg": float(np.sqrt(np.mean(np.square(cam_rot_errs_after)))),
        "camera_trans_rmse_before_mm": float(np.sqrt(np.mean(np.square(cam_trans_errs_before)))),
        "camera_trans_rmse_after_mm": float(np.sqrt(np.mean(np.square(cam_trans_errs_after)))),
    }


def kabsch_rigid_transform(src: np.ndarray, tgt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute optimal SE(3) rigid transform (R, t) minimizing ||(R @ src_i + t) - tgt_i||^2."""
    src_mean = np.mean(src, axis=0)
    tgt_mean = np.mean(tgt, axis=0)
    src_c = src - src_mean
    tgt_c = tgt - tgt_mean

    cov = src_c.T @ tgt_c
    u, _, vt = np.linalg.svd(cov)
    r_mat = vt.T @ u.T
    if np.linalg.det(r_mat) < 0.0:
        vt[-1, :] *= -1.0
        r_mat = vt.T @ u.T
    t_vec = tgt_mean - r_mat @ src_mean
    return r_mat, t_vec


def icp_rigid_registration(
    src: np.ndarray,
    tgt: np.ndarray,
    max_iterations: int = 80,
    tol: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Align uncorresponded 3D point clouds using Iterative Closest Point (KDTree + Kabsch)."""
    r_total = np.eye(3, dtype=np.float64)
    t_total = np.zeros(3, dtype=np.float64)

    # Coarse centroid initialization removes large pure translations cleanly
    t_total = np.mean(tgt, axis=0) - np.mean(src, axis=0)
    tree = cKDTree(tgt)

    prev_err = float("inf")
    iters = 0
    for it in range(1, max_iterations + 1):
        iters = it
        src_tf = (r_total @ src.T).T + t_total
        dists, indices = tree.query(src_tf)
        mean_err = float(np.mean(dists))

        r_step, t_step = kabsch_rigid_transform(src_tf, tgt[indices])
        r_total = r_step @ r_total
        t_total = r_step @ t_total + t_step

        if abs(prev_err - mean_err) < tol:
            break
        prev_err = mean_err

    return r_total, t_total, iters


def _generate_asymmetric_3d_surface(n_points: int = 250, seed: int = 42) -> np.ndarray:
    """Sample a deterministic asymmetric 3D anatomical-like surface with no rotational symmetry."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 2.0 * np.pi, size=n_points)
    v = rng.uniform(0.15, np.pi - 0.15, size=n_points)
    r = (
        40.0
        + 10.0 * np.sin(2.0 * u) * np.sin(v)
        + 7.0 * np.cos(3.0 * v)
        + 5.0 * np.cos(u - 0.7) * np.sin(2.0 * v)
    )
    x = r * np.sin(v) * np.cos(u) * 1.25
    y = r * np.sin(v) * np.sin(u) * 0.90
    z = r * np.cos(v) * 0.75 + 6.0 * np.sin(u)
    return np.column_stack([x, y, z])


def run_kabsch_and_icp_benchmark(
    seed: int = 42,
    gt_euler_deg: tuple[float, float, float] = (14.0, -11.0, 18.0),
    gt_translation_mm: tuple[float, float, float] = (15.5, -12.0, 9.5),
    noise_std_mm: float = 0.35,
) -> dict[str, Any]:
    """Verify SE(3) rigid point-cloud recovery via SVD Kabsch and uncorresponded ICP."""
    rng = np.random.default_rng(seed + 30)
    src = _generate_asymmetric_3d_surface(n_points=250, seed=seed + 31)

    r_gt = Rotation.from_euler("xyz", gt_euler_deg, degrees=True).as_matrix()
    t_gt = np.asarray(gt_translation_mm, dtype=np.float64)
    tgt_noisy = (r_gt @ src.T).T + t_gt + rng.normal(0.0, noise_std_mm, size=src.shape)

    # 1. Exact correspondence SVD Kabsch
    r_kabsch, t_kabsch = kabsch_rigid_transform(src, tgt_noisy)
    aligned_kabsch = (r_kabsch @ src.T).T + t_kabsch
    kabsch_rmse = float(np.sqrt(np.mean(np.sum((aligned_kabsch - tgt_noisy) ** 2, axis=1))))

    # 2. Uncorresponded ICP on randomly shuffled target cloud
    perm = rng.permutation(len(tgt_noisy))
    tgt_shuffled = tgt_noisy[perm]
    r_icp, t_icp, icp_iters = icp_rigid_registration(src, tgt_shuffled)
    aligned_icp = (r_icp @ src.T).T + t_icp
    icp_rmse = float(np.sqrt(np.mean(np.sum((aligned_icp - tgt_noisy) ** 2, axis=1))))

    return {
        "num_points": int(len(src)),
        "noise_std_mm": noise_std_mm,
        "gt_euler_deg": list(gt_euler_deg),
        "gt_translation_mm": list(gt_translation_mm),
        "kabsch": {
            "rotation_error_deg": rotation_error_deg(r_gt, r_kabsch),
            "translation_error_mm": float(np.linalg.norm(t_kabsch - t_gt)),
            "aligned_rmse_mm": kabsch_rmse,
        },
        "icp": {
            "iterations": icp_iters,
            "rotation_error_deg": rotation_error_deg(r_gt, r_icp),
            "translation_error_mm": float(np.linalg.norm(t_icp - t_gt)),
            "aligned_rmse_mm": icp_rmse,
        },
    }

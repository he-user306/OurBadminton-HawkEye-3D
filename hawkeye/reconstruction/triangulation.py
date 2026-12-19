"""情形一（n >= 2）：多相机鲁棒射线交会三角化、外点剔除、非线性精修与 3x3 协方差传播。"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from hawkeye.calibration.models import CameraCalibration, RigCalibration
from .models import Observation2D


@dataclass
class TriangulationResult:
    position_3d: np.ndarray            # (3,)
    covariance: np.ndarray             # (3, 3)
    reproj_err_px: float               # 内点平均重投影残差（px）
    ray_dist_m: float                  # 主机对公垂线长度（m）
    intersection_angle_deg: float      # 最大交会角（度）
    used_cameras: List[str]
    rejected_cameras: List[str]
    confidence: float
    notes: str = ""


def closest_point_between_rays(
    C1: np.ndarray,
    d1: np.ndarray,
    C2: np.ndarray,
    d2: np.ndarray,
) -> Tuple[np.ndarray, float, float, float, float]:
    """计算两条三维异面射线的公垂线中点、公垂线长度、交会角及沿射线深度 (t1, t2)。"""
    d1 = d1 / max(1e-12, float(np.linalg.norm(d1)))
    d2 = d2 / max(1e-12, float(np.linalg.norm(d2)))
    cos_theta = float(np.clip(abs(np.dot(d1, d2)), 0.0, 1.0))
    angle_deg = float(np.degrees(np.arccos(cos_theta)))

    w0 = C1 - C2
    b = float(np.dot(d1, d2))
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    denom = 1.0 - b * b
    if denom < 1e-10:
        # 射线几乎平行
        t1 = 0.0
        t2 = float(np.dot(d2, C1 - C2))
        p1, p2 = C1, C2 + t2 * d2
        return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2)), angle_deg, t1, t2

    t1 = (b * e - d) / denom
    t2 = (e - b * d) / denom
    p1 = C1 + t1 * d1
    p2 = C2 + t2 * d2
    mid = 0.5 * (p1 + p2)
    dist = float(np.linalg.norm(p1 - p2))
    return mid, dist, angle_deg, float(t1), float(t2)


def _refine_huber_gauss_newton(
    X_init: np.ndarray,
    obs_list: List[Tuple[CameraCalibration, Observation2D]],
    *,
    huber_delta_px: float = 4.0,
    max_iters: int = 12,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """以重投影误差加权 Huber Gauss-Newton 精修三维点，并解析输出 3x3 协方差矩阵。"""
    X = np.asarray(X_init, dtype=np.float64).copy()
    for _ in range(max_iters):
        H = np.zeros((3, 3), dtype=np.float64)
        g = np.zeros(3, dtype=np.float64)
        for cam, obs in obs_list:
            uv_pred, J = cam.project_with_jacobian(X, with_distortion=True)
            r = np.array([obs.x_px - uv_pred[0], obs.y_px - uv_pred[1]], dtype=np.float64)
            err = float(np.linalg.norm(r))
            inv_var = 1.0 / max(0.25, float(obs.sigma_px) ** 2)
            huber = 1.0 if err <= huber_delta_px else (huber_delta_px / max(err, 1e-9))
            w = inv_var * huber
            H += w * (J.T @ J)
            g += w * (J.T @ r)
        # 微量 Levenberg-Marquardt 阻尼防止奇异
        H_damped = H + 1e-9 * np.eye(3)
        try:
            dx = np.linalg.solve(H_damped, g)
        except np.linalg.LinAlgError:
            break
        X = X + dx
        if float(np.linalg.norm(dx)) < 1e-6:
            break

    # 在最终点 X 处计算重投影残差与协方差 Σ = (J^T W J)^-1
    H_cov = np.zeros((3, 3), dtype=np.float64)
    errs: List[float] = []
    for cam, obs in obs_list:
        uv_pred, J = cam.project_with_jacobian(X, with_distortion=True)
        e = float(np.hypot(obs.x_px - uv_pred[0], obs.y_px - uv_pred[1]))
        errs.append(e)
        inv_var = 1.0 / max(0.25, float(obs.sigma_px) ** 2)
        H_cov += inv_var * (J.T @ J)

    # 若残差大于标称像素噪声，按卡方因子温和缩放协方差（保守防低估）
    rms_px = float(np.sqrt(np.mean(np.square(errs)))) if errs else 0.0
    mean_sig = float(np.mean([o.sigma_px for _, o in obs_list]))
    chi_scale = max(1.0, (rms_px / max(mean_sig, 0.5)) ** 2)
    try:
        cov = chi_scale * np.linalg.inv(H_cov + 1e-8 * np.eye(3))
    except np.linalg.LinAlgError:
        cov = np.eye(3) * 0.25
    # 保证严格对称正定
    cov = 0.5 * (cov + cov.T)
    return X, cov, rms_px


def triangulate_multiview(
    observations: Dict[str, Observation2D],
    rig: RigCalibration,
    *,
    min_angle_deg: float = 10.0,
    ideal_angle_deg: float = 15.0,
    max_ray_dist_m: float = 0.35,
    max_reproj_err_px: float = 18.0,
    z_bounds: Tuple[float, float] = (-0.5, 16.0),
) -> Optional[TriangulationResult]:
    """对同帧 n >= 2 台相机的观测执行鲁棒多视三角化。

    流程：
    1. 为每路有效观测生成去畸变世界射线 (C_i, d_i)；
    2. 遍历全部机对，计算公垂线中点、公垂线距离与交会角 θ；
    3. 当 n >= 3 时，采用多视角重投影一致性投票（RANSAC 思想）剔除单机误检外点，
       在最大内点集合中选取交会角最大的机对作为初值；
       当 n == 2 时，严格检验正向深度、公垂线距离与重投影残差；
    4. 用 Huber 加权 Gauss-Newton 精修三维点并解析传播 3x3 协方差。
    """
    usable: List[Tuple[str, CameraCalibration, Observation2D, np.ndarray, np.ndarray]] = []
    for cid, obs in observations.items():
        if not obs.is_usable() or cid not in rig.cameras:
            continue
        cam = rig.cameras[cid]
        C, d = cam.pixel_to_ray(obs.x_px, obs.y_px)
        usable.append((cid, cam, obs, C, d))

    if len(usable) < 2:
        return None

    # 评估全部候选机对
    best_candidate = None
    best_key = (-1, -1.0, -1e9)  # (内点数, 交会角, -重投影残差)

    for (i, a), (j, b) in combinations(enumerate(usable), 2):
        cid_a, cam_a, obs_a, Ca, da = a
        cid_b, cam_b, obs_b, Cb, db = b
        mid, ray_dist, angle_deg, t1, t2 = closest_point_between_rays(Ca, da, Cb, db)
        if t1 <= 0.2 or t2 <= 0.2:
            continue
        if not (z_bounds[0] <= mid[2] <= z_bounds[1]):
            continue
        if ray_dist > max_ray_dist_m * 1.5:
            continue

        # 统计与该候选点一致的内点相机
        inliers: List[int] = []
        inlier_errs: List[float] = []
        for idx, (_cid, cam, obs, _C, _d) in enumerate(usable):
            Xc = cam.R @ mid + cam.t
            if Xc[2] <= 0.2:
                continue
            uv = cam.project(mid, with_distortion=True)
            err = float(np.hypot(uv[0] - obs.x_px, uv[1] - obs.y_px))
            if err <= max_reproj_err_px:
                inliers.append(idx)
                inlier_errs.append(err)

        if len(inliers) < 2:
            continue
        # 若该候选机对自身都不在内点里则跳过
        if i not in inliers or j not in inliers:
            continue

        angle_ok = angle_deg >= min_angle_deg
        mean_err = float(np.mean(inlier_errs))
        key = (len(inliers), 1 if angle_ok else 0, angle_deg, -mean_err)
        if best_candidate is None or key > best_key:
            best_key = key
            best_candidate = (mid, ray_dist, angle_deg, inliers)

    if best_candidate is None:
        return None

    mid_init, main_ray_dist, best_angle_deg, inlier_idxs = best_candidate
    inlier_pairs = [(usable[idx][1], usable[idx][2]) for idx in inlier_idxs]
    used_cams = [usable[idx][0] for idx in inlier_idxs]
    rejected_cams = [usable[idx][0] for idx in range(len(usable)) if idx not in inlier_idxs]

    X_opt, cov, rms_px = _refine_huber_gauss_newton(mid_init, inlier_pairs)

    # 最终质量门控
    if rms_px > max_reproj_err_px or main_ray_dist > max_ray_dist_m:
        return None
    if not (z_bounds[0] <= X_opt[2] <= z_bounds[1]):
        return None

    # 计算该内点集中的最大交会角
    max_ang = best_angle_deg
    for idx_a, idx_b in combinations(inlier_idxs, 2):
        _, _, ang, _, _ = closest_point_between_rays(
            usable[idx_a][3], usable[idx_a][4], usable[idx_b][3], usable[idx_b][4]
        )
        if ang > max_ang:
            max_ang = ang

    notes = ""
    # 小交会角显式降权并放大协方差，提醒下游不可轻信深度
    angle_factor = 1.0
    if max_ang < min_angle_deg:
        angle_factor = max(0.15, (max_ang / min_angle_deg) ** 2)
        cov = cov / angle_factor
        notes = f"low_angle({max_ang:.1f}deg)"
    elif max_ang < ideal_angle_deg:
        angle_factor = 0.65 + 0.35 * ((max_ang - min_angle_deg) / max(1e-6, ideal_angle_deg - min_angle_deg))

    err_factor = math.exp(-0.5 * (rms_px / max(3.5, max_reproj_err_px * 0.35)) ** 2)
    dist_factor = math.exp(-0.5 * (main_ray_dist / max(0.08, max_ray_dist_m * 0.4)) ** 2)
    view_bonus = min(1.0, 0.85 + 0.075 * (len(used_cams) - 2))
    confidence = float(np.clip(angle_factor * err_factor * dist_factor * view_bonus, 0.05, 1.0))

    return TriangulationResult(
        position_3d=X_opt,
        covariance=cov,
        reproj_err_px=rms_px,
        ray_dist_m=main_ray_dist,
        intersection_angle_deg=max_ang,
        used_cameras=used_cams,
        rejected_cameras=rejected_cams,
        confidence=confidence,
        notes=notes,
    )

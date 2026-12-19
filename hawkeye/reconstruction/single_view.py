"""情形二（n = 1）：基于邻近多视实测三维点构造竖直运动平面，单机射线求闭式交点与协方差传播。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Optional, Tuple

import numpy as np

from hawkeye.calibration.models import CameraCalibration


@dataclass
class VerticalMotionPlane:
    """竖直运动平面 n_x * x + n_y * y + d = 0（法向量为单位向量，严格不含双脚锚点）。"""

    normal_xy: np.ndarray        # (2,) 单位法向 [nx, ny]
    offset_d: float              # 满足 nx*x + ny*y + d = 0
    centroid_xy: np.ndarray      # (2,) 锚点水平质心
    span_m: float                # 锚点沿飞行方向的水平跨度（m）
    rms_m: float                 # 锚点相对平面的横向残差 RMS（m）
    sigma_d_m: float             # 平面平移不确定度（m）
    sigma_theta_rad: float       # 平面法向角不确定度（rad）
    anchor_count: int

    @property
    def normal_3d(self) -> np.ndarray:
        return np.array([float(self.normal_xy[0]), float(self.normal_xy[1]), 0.0], dtype=np.float64)

    def signed_lateral_distance(self, xy: np.ndarray) -> float:
        return float(self.normal_xy[0] * xy[0] + self.normal_xy[1] * xy[1] + self.offset_d)


def fit_vertical_motion_plane(
    anchor_points_3d: np.ndarray,
    *,
    anchor_weights: Optional[np.ndarray] = None,
    min_span_m: float = 0.35,
    max_rms_m: float = 0.22,
) -> Optional[VerticalMotionPlane]:
    """严格由同一飞行弧段内邻近多视实测三维点（TRIANGULATED）拟合竖直运动平面。"""
    pts = np.asarray(anchor_points_3d, dtype=np.float64).reshape(-1, 3)
    n = len(pts)
    if n < 2:
        return None
    xy = pts[:, :2]
    w = np.ones(n, dtype=np.float64) if anchor_weights is None else np.maximum(np.asarray(anchor_weights, dtype=np.float64), 1e-6)
    w = w / float(np.sum(w))

    centroid = np.sum(xy * w[:, None], axis=0)
    centered = xy - centroid[None, :]
    cov = (centered.T * w) @ centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    # 最大特征值对应飞行主方向，最小特征值对应平面水平法向
    tangent = eigvecs[:, 1]
    normal = eigvecs[:, 0]
    norm = float(np.linalg.norm(normal))
    if norm < 1e-12:
        return None
    normal = normal / norm

    proj_t = centered @ tangent
    span_m = float(np.max(proj_t) - np.min(proj_t))
    if span_m < min_span_m:
        return None

    lat_err = centered @ normal
    rms_m = float(np.sqrt(np.mean(lat_err ** 2)))
    if rms_m > max_rms_m:
        return None

    # 估计平面平移与倾角不确定度（保守下界保证不会过度自信）
    eff_lat_sig = max(0.025, rms_m)
    sigma_d = eff_lat_sig / math.sqrt(max(1.0, float(n)))
    sigma_theta = min(0.25, (eff_lat_sig * 2.0) / max(span_m, 0.25))
    offset_d = -float(np.dot(normal, centroid))

    return VerticalMotionPlane(
        normal_xy=normal,
        offset_d=offset_d,
        centroid_xy=centroid,
        span_m=span_m,
        rms_m=rms_m,
        sigma_d_m=sigma_d,
        sigma_theta_rad=sigma_theta,
        anchor_count=n,
    )


@dataclass
class PlaneIntersectionResult:
    position_3d: np.ndarray
    covariance: np.ndarray
    incidence_angle_deg: float   # 射线与平面的夹角（越大越稳）
    reproj_err_px: float
    confidence: float
    notes: str = ""


def intersect_ray_with_vertical_plane(
    cam: CameraCalibration,
    x_px: float,
    y_px: float,
    plane: VerticalMotionPlane,
    *,
    sigma_px: float = 2.0,
    min_incidence_deg: float = 10.0,
    z_bounds: Tuple[float, float] = (-0.3, 16.0),
    max_distance_from_centroid_m: float = 12.0,
) -> Optional[PlaneIntersectionResult]:
    """求单机去畸变射线 X = C + τ d 与竖直运动平面的闭式交点，并传播射线+平面联合协方差。"""
    C, d = cam.pixel_to_ray(x_px, y_px)
    n3 = plane.normal_3d
    denom = float(np.dot(n3, d))
    sin_inc = abs(denom)
    inc_deg = float(np.degrees(np.arcsin(np.clip(sin_inc, 0.0, 1.0))))
    if inc_deg < min_incidence_deg:
        return None

    tau = -(float(np.dot(n3, C)) + plane.offset_d) / denom
    if tau <= 0.2 or tau > 45.0:
        return None

    X = C + tau * d
    if not (z_bounds[0] <= X[2] <= z_bounds[1]):
        return None
    dist_c = float(np.linalg.norm(X[:2] - plane.centroid_xy))
    if dist_c > max_distance_from_centroid_m:
        return None

    # 1. 像素观测噪声引起的射线角误差传播到交点位置（通过 0.25 px 中心差分求 dX/d(u,v)）
    eps = 0.25
    J_uv = np.zeros((3, 2), dtype=np.float64)
    for k, (du, dv) in enumerate(((eps, 0.0), (0.0, eps))):
        Cp, dp = cam.pixel_to_ray(x_px + du, y_px + dv)
        Cm, dm = cam.pixel_to_ray(x_px - du, y_px - dv)
        denom_p = float(np.dot(n3, dp))
        denom_m = float(np.dot(n3, dm))
        if abs(denom_p) < 1e-6 or abs(denom_m) < 1e-6:
            return None
        Xp = Cp - ((float(np.dot(n3, Cp)) + plane.offset_d) / denom_p) * dp
        Xm = Cm - ((float(np.dot(n3, Cm)) + plane.offset_d) / denom_m) * dm
        J_uv[:, k] = (Xp - Xm) / (2.0 * eps)
    cov_ray = (float(sigma_px) ** 2) * (J_uv @ J_uv.T)

    # 2. 竖直平面位置 + 偏航角不确定度引起的沿射线误差传播（显式放大垂直平面方向方差）
    # 距锚点质心越远，平面角度误差带来的横向不确定度越大：σ_plane = sqrt(σ_d^2 + (dist_c * σ_theta)^2)
    sigma_plane = math.hypot(plane.sigma_d_m, dist_c * plane.sigma_theta_rad)
    # 平面偏移 δd 导致交点沿射线移动 δX = -(δd / (n·d)) * d，同时加上法向固有横移项
    dX_dd = -(1.0 / denom) * d
    cov_plane = (sigma_plane ** 2) * np.outer(dX_dd, dX_dd) + (0.25 * sigma_plane ** 2) * np.outer(n3, n3)

    cov = cov_ray + cov_plane
    cov = 0.5 * (cov + cov.T)

    uv_proj = cam.project(X, with_distortion=True)
    reproj_err = float(np.hypot(uv_proj[0] - x_px, uv_proj[1] - y_px))

    inc_factor = min(1.0, (inc_deg - min_incidence_deg) / 25.0 + 0.35)
    dist_factor = math.exp(-0.5 * (dist_c / 4.5) ** 2)
    rms_factor = math.exp(-0.5 * (plane.rms_m / 0.08) ** 2)
    confidence = float(np.clip(0.75 * inc_factor * dist_factor * rms_factor, 0.08, 0.85))

    return PlaneIntersectionResult(
        position_3d=X,
        covariance=cov,
        incidence_angle_deg=inc_deg,
        reproj_err_px=reproj_err,
        confidence=confidence,
        notes=f"plane_anchors={plane.anchor_count},span={plane.span_m:.2f}m,inc={inc_deg:.1f}deg",
    )

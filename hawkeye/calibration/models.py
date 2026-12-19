"""相机标定与多机标定套件的数据契约、几何投影及持久化。"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .court import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    LINE_WIDTH,
    NET_POST_HEIGHT,
    SHUTTLE_CORK_RADIUS,
)


COORDINATE_FRAME_SPEC = "bwf_corner_origin_rh_v1"


def compute_plane_homography(
    K: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
    z_plane: float = 0.0,
) -> np.ndarray:
    """由相机内外参解析导出平面 Z = z_plane 的世界 (X, Y, 1) -> 去畸变像素 (u, v, 1) 单应矩阵。"""
    t_col = np.asarray(t, dtype=np.float64).reshape(3, 1)
    r1 = R[:, 0:1]
    r2 = R[:, 1:2]
    r3 = R[:, 2:3]
    H = K @ np.hstack([r1, r2, r3 * float(z_plane) + t_col])
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


@dataclass
class CameraCalibration:
    """单台相机的完整内外参及几何工具。"""

    camera_id: str
    image_width: int
    image_height: int
    K: np.ndarray                      # (3, 3) 内参矩阵
    dist_coeffs: np.ndarray            # (5,) [k1, k2, p1, p2, k3]
    R: np.ndarray                      # (3, 3) world -> camera 旋转矩阵
    t: np.ndarray                      # (3,) world -> camera 平移向量
    reproj_rmse_px: float = 0.0
    method: str = "unknown"
    serial_number: str = ""
    notes: str = ""

    def __post_init__(self) -> None:
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        dist = np.asarray(self.dist_coeffs, dtype=np.float64).reshape(-1)
        if dist.size < 5:
            padded = np.zeros(5, dtype=np.float64)
            padded[: dist.size] = dist
            dist = padded
        self.dist_coeffs = dist[:5]
        self.R = np.asarray(self.R, dtype=np.float64).reshape(3, 3)
        self.t = np.asarray(self.t, dtype=np.float64).reshape(3)
        self.image_width = int(self.image_width)
        self.image_height = int(self.image_height)

    @property
    def rvec(self) -> np.ndarray:
        rv, _ = cv2.Rodrigues(self.R)
        return rv.reshape(3)

    @property
    def camera_center(self) -> np.ndarray:
        """相机光心在世界坐标系中的位置 C = -R^T t。"""
        return (-self.R.T @ self.t.reshape(3, 1)).reshape(3)

    @property
    def P(self) -> np.ndarray:
        """去畸变线性投影矩阵 P = K [R | t] (3, 4)。"""
        return self.K @ np.hstack([self.R, self.t.reshape(3, 1)])

    @property
    def H_ground(self) -> np.ndarray:
        """地面 Z = 0 单应矩阵（世界 (X, Y, 1) -> 去畸变像素）。"""
        return compute_plane_homography(self.K, self.R, self.t, z_plane=0.0)

    @property
    def H_cork(self) -> np.ndarray:
        """触地软木球心平面 Z = R_CORK 单应矩阵。"""
        return compute_plane_homography(self.K, self.R, self.t, z_plane=SHUTTLE_CORK_RADIUS)

    def project(self, points_3d: np.ndarray, *, with_distortion: bool = True) -> np.ndarray:
        """将世界系三维点 (N, 3) 或 (3,) 投影到 OpenCV 像素坐标 (N, 2) 或 (2,)。"""
        arr = np.asarray(points_3d, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr.reshape(1, 3) if single else arr.reshape(-1, 3)
        dist = self.dist_coeffs if with_distortion else np.zeros(5, dtype=np.float64)
        img_pts, _ = cv2.projectPoints(pts, self.rvec, self.t.reshape(3, 1), self.K, dist)
        out = img_pts.reshape(-1, 2)
        return out[0] if single else out

    def project_with_jacobian(self, point_3d: np.ndarray, *, with_distortion: bool = True) -> Tuple[np.ndarray, np.ndarray]:
        """计算单个 3D 点的投影像素 (2,) 及对世界点 X 的 2x3 雅可比矩阵 d(u,v)/dX。"""
        X = np.asarray(point_3d, dtype=np.float64).reshape(3)
        uv0 = self.project(X, with_distortion=with_distortion)
        Xc = self.R @ X + self.t
        z = float(Xc[2])
        if abs(z) < 1e-9:
            return uv0, np.zeros((2, 3), dtype=np.float64)
        if not with_distortion or float(np.linalg.norm(self.dist_coeffs)) < 1e-12:
            # 解析针孔雅可比
            fx, fy = self.K[0, 0], self.K[1, 1]
            s = self.K[0, 1]
            x_n, y_n = Xc[0] / z, Xc[1] / z
            J_cam = np.array(
                [
                    [fx / z, s / z, -(fx * x_n + s * y_n) / z],
                    [0.0, fy / z, -fy * y_n / z],
                ],
                dtype=np.float64,
            )
            return uv0, J_cam @ self.R
        # 带畸变时使用高精度中心差分（在标定点附近步长 1e-5 m，光滑且稳定）
        eps = 1e-5
        J = np.zeros((2, 3), dtype=np.float64)
        for k in range(3):
            step = np.zeros(3, dtype=np.float64)
            step[k] = eps
            J[:, k] = (
                self.project(X + step, with_distortion=True)
                - self.project(X - step, with_distortion=True)
            ) / (2.0 * eps)
        return uv0, J

    def undistort_points(self, uv: np.ndarray, *, normalized: bool = False) -> np.ndarray:
        """对 OpenCV 像素坐标 (N, 2) 或 (2,) 去畸变，返回归一化坐标或去畸变像素坐标。"""
        arr = np.asarray(uv, dtype=np.float64)
        single = arr.ndim == 1
        pts = arr.reshape(1, 1, 2) if single else arr.reshape(-1, 1, 2)
        P_out = None if normalized else self.K
        undist = cv2.undistortPoints(pts, self.K, self.dist_coeffs, P=P_out).reshape(-1, 2)
        return undist[0] if single else undist

    def pixel_to_ray(self, x_px: float, y_px: float) -> Tuple[np.ndarray, np.ndarray]:
        """由原图像素 (x_px, y_px) 去畸变后生成世界系射线 (origin C, unit direction d)。"""
        xn, yn = self.undistort_points(np.array([x_px, y_px], dtype=np.float64), normalized=True)
        d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
        d_world = self.R.T @ d_cam
        norm = float(np.linalg.norm(d_world))
        if norm > 1e-12:
            d_world = d_world / norm
        return self.camera_center, d_world

    def pixel_to_plane(
        self,
        x_px: float,
        y_px: float,
        *,
        z_plane: float = 0.0,
        sigma_px: Optional[float] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """将像素点通过去畸变与 z = z_plane 诱导单应精确映射到水平平面，返回 ((X, Y), cov_2x2)。"""
        C, d = self.pixel_to_ray(x_px, y_px)
        if abs(d[2]) < 1e-8:
            raise ValueError(f"相机 {self.camera_id} 射线与平面 Z={z_plane} 平行，无法求交")
        tau = (float(z_plane) - C[2]) / d[2]
        if tau <= 0.0:
            raise ValueError(f"相机 {self.camera_id} 射线与平面 Z={z_plane} 交点在相机后方")
        pt = C + tau * d
        xy = pt[:2].copy()
        if sigma_px is None:
            return xy, None
        # 通过单像素差分求 d(X, Y)/d(u, v) 并传播像素方差
        eps = 0.25
        J = np.zeros((2, 2), dtype=np.float64)
        for idx, (du, dv) in enumerate(((eps, 0.0), (0.0, eps))):
            Cp, dp = self.pixel_to_ray(x_px + du, y_px + dv)
            Cm, dm = self.pixel_to_ray(x_px - du, y_px - dv)
            p_plus = (Cp + ((float(z_plane) - Cp[2]) / dp[2]) * dp)[:2]
            p_minus = (Cm + ((float(z_plane) - Cm[2]) / dm[2]) * dm)[:2]
            J[:, idx] = (p_plus - p_minus) / (2.0 * eps)
        cov = (float(sigma_px) ** 2) * (J @ J.T)
        return xy, cov

    def is_in_image(self, u: float, v: float, margin: float = 0.0) -> bool:
        return (-margin <= u <= self.image_width - 1 + margin) and (-margin <= v <= self.image_height - 1 + margin)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "camera_id": self.camera_id,
            "serial_number": self.serial_number or self.camera_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "K": self.K.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "R": self.R.tolist(),
            "t": self.t.tolist(),
            "camera_center": self.camera_center.tolist(),
            "P": self.P.tolist(),
            "H_ground": self.H_ground.tolist(),
            "H_cork": self.H_cork.tolist(),
            "reproj_rmse_px": float(self.reproj_rmse_px),
            "method": self.method,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CameraCalibration":
        return cls(
            camera_id=str(payload["camera_id"]),
            serial_number=str(payload.get("serial_number", payload["camera_id"])),
            image_width=int(payload["image_width"]),
            image_height=int(payload["image_height"]),
            K=np.asarray(payload["K"], dtype=np.float64),
            dist_coeffs=np.asarray(payload.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64),
            R=np.asarray(payload["R"], dtype=np.float64),
            t=np.asarray(payload["t"], dtype=np.float64),
            reproj_rmse_px=float(payload.get("reproj_rmse_px", 0.0)),
            method=str(payload.get("method", "unknown")),
            notes=str(payload.get("notes", "")),
        )


@dataclass
class RigCalibration:
    """多相机标定套件（统一在 BWF 场角世界坐标系下）。"""

    cameras: Dict[str, CameraCalibration]
    coordinate_frame: str = COORDINATE_FRAME_SPEC
    schema_version: int = 1
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def camera_ids(self) -> List[str]:
        return list(self.cameras.keys())

    def get(self, camera_id: str) -> CameraCalibration:
        if camera_id not in self.cameras:
            raise KeyError(f"标定文件中不存在相机 {camera_id}，已有相机: {list(self.cameras.keys())}")
        return self.cameras[camera_id]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema_version": int(self.schema_version),
            "coordinate_frame": self.coordinate_frame,
            "created_at": self.created_at,
            "court_spec": {
                "width_doubles_m": COURT_WIDTH_DOUBLES,
                "length_m": COURT_LENGTH,
                "line_width_m": LINE_WIDTH,
                "net_post_height_m": NET_POST_HEIGHT,
                "cork_radius_m": SHUTTLE_CORK_RADIUS,
                "origin": "near_left_doubles_outer_corner",
                "axes": "+X right (width), +Y forward (length), +Z up",
            },
            "cameras": {cid: cam.to_dict() for cid, cam in self.cameras.items()},
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "RigCalibration":
        cams_raw = payload.get("cameras", {})
        if isinstance(cams_raw, list):
            cams = {str(item["camera_id"]): CameraCalibration.from_dict(item) for item in cams_raw}
        else:
            cams = {str(cid): CameraCalibration.from_dict(item) for cid, item in cams_raw.items()}
        return cls(
            cameras=cams,
            coordinate_frame=str(payload.get("coordinate_frame", COORDINATE_FRAME_SPEC)),
            schema_version=int(payload.get("schema_version", 1)),
            created_at=str(payload.get("created_at", "")),
            metadata=dict(payload.get("metadata", {})),
        )


def save_calibration(rig: RigCalibration, path: Path) -> Path:
    """将多机标定结果写入 JSON 文件。"""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rig.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return out


def load_calibration(path: Path) -> RigCalibration:
    """从 JSON 文件加载多机标定结果。"""
    src = Path(path)
    payload = json.loads(src.read_text(encoding="utf-8"))
    return RigCalibration.from_dict(payload)

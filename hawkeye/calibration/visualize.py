"""标定重投影可视化检验工具：将标准 3D 球场线框、球网和坐标轴投影回原图。"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import cv2
import numpy as np

from .court import COURT_KEYPOINTS_3D, get_court_ground_lines, get_net_lines
from .models import CameraCalibration, RigCalibration


def _draw_polyline_3d(
    canvas: np.ndarray,
    cam: CameraCalibration,
    p1: Tuple[float, float, float],
    p2: Tuple[float, float, float],
    color: Tuple[int, int, int],
    thickness: int = 2,
    samples: int = 24,
) -> None:
    """将 3D 线段细分后投影为曲线（忠实体现镜头径向畸变）。"""
    a = np.asarray(p1, dtype=np.float64)
    b = np.asarray(p2, dtype=np.float64)
    ts = np.linspace(0.0, 1.0, samples)
    pts3 = a[None, :] * (1.0 - ts[:, None]) + b[None, :] * ts[:, None]
    # 过滤相机后方点
    Xc = (cam.R @ pts3.T).T + cam.t[None, :]
    valid = Xc[:, 2] > 0.2
    if int(np.sum(valid)) < 2:
        return
    uv = cam.project(pts3[valid], with_distortion=True)
    h, w = canvas.shape[:2]
    for i in range(len(uv) - 1):
        u1, v1 = uv[i]
        u2, v2 = uv[i + 1]
        if (
            -w <= u1 <= 2 * w
            and -h <= v1 <= 2 * h
            and -w <= u2 <= 2 * w
            and -h <= v2 <= 2 * h
        ):
            cv2.line(
                canvas,
                (int(round(u1)), int(round(v1))),
                (int(round(u2)), int(round(v2))),
                color,
                thickness,
                cv2.LINE_AA,
            )


def render_calibration_overlay(
    image: np.ndarray,
    cam: CameraCalibration,
    *,
    obs_keypoints: Optional[Dict[str, Sequence[float]]] = None,
    world_keypoints: Optional[Dict[str, Tuple[float, float, float]]] = None,
    out_path: Optional[Path] = None,
) -> np.ndarray:
    """在相机图像上绘制 3D 球场重投影线框、球网、坐标轴和标注点残差。"""
    canvas = image.copy()
    kp_map = world_keypoints if world_keypoints is not None else COURT_KEYPOINTS_3D

    # 1. 地面标准白线（亮绿色）与球网（青色）
    for p1, p2 in get_court_ground_lines(use_line_center=True):
        _draw_polyline_3d(canvas, cam, p1, p2, (40, 240, 90), thickness=2, samples=28)
    for p1, p2 in get_net_lines(use_line_center=True):
        _draw_polyline_3d(canvas, cam, p1, p2, (255, 220, 40), thickness=2, samples=20)

    # 2. 场角世界原点三轴（X=红, Y=绿, Z=蓝，长度 1.2 m）
    origin = (0.0, 0.0, 0.0)
    _draw_polyline_3d(canvas, cam, origin, (1.2, 0.0, 0.0), (50, 50, 255), thickness=3, samples=8)
    _draw_polyline_3d(canvas, cam, origin, (0.0, 1.2, 0.0), (50, 255, 50), thickness=3, samples=8)
    _draw_polyline_3d(canvas, cam, origin, (0.0, 0.0, 1.2), (255, 130, 40), thickness=3, samples=8)
    o_uv = cam.project(np.array(origin), with_distortion=True)
    if cam.is_in_image(o_uv[0], o_uv[1], margin=20):
        cv2.putText(
            canvas,
            "O(0,0,0)",
            (int(round(o_uv[0])) + 8, int(round(o_uv[1])) - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # 3. 观测点（黄圈）vs 重投影点（红叉）及残差
    errs = []
    if obs_keypoints:
        for name, uv_obs in obs_keypoints.items():
            if name not in kp_map or uv_obs is None:
                continue
            uo, vo = float(uv_obs[0]), float(uv_obs[1])
            up, vp = cam.project(np.array(kp_map[name], dtype=np.float64), with_distortion=True)
            e = float(np.hypot(up - uo, vp - vo))
            errs.append(e)
            cv2.circle(canvas, (int(round(uo)), int(round(vo))), 7, (0, 235, 255), 2, cv2.LINE_AA)
            cv2.drawMarker(
                canvas,
                (int(round(up)), int(round(vp))),
                (40, 40, 255),
                cv2.MARKER_TILTED_CROSS,
                14,
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                f"{e:.1f}px",
                (int(round(uo)) + 9, int(round(vo)) - 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (0, 235, 255),
                1,
                cv2.LINE_AA,
            )

    # 4. 顶部信息横幅
    C = cam.camera_center
    rmse = float(np.sqrt(np.mean(np.square(errs)))) if errs else cam.reproj_rmse_px
    banner = (
        f"{cam.camera_id} | f={cam.K[0,0]:.1f}px k1={cam.dist_coeffs[0]:+.4f} | "
        f"C=({C[0]:+.2f},{C[1]:+.2f},{C[2]:+.2f})m | RMSE={rmse:.2f}px"
    )
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 38), (20, 24, 30), -1)
    cv2.putText(canvas, banner, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (240, 248, 255), 2, cv2.LINE_AA)

    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ext = out.suffix.lower() or ".png"
        ok, buf = cv2.imencode(ext, canvas)
        if not ok:
            raise RuntimeError(f"无法保存标定验证图: {out}")
        buf.tofile(str(out))
    return canvas


def save_rig_verification_sheet(
    rig: RigCalibration,
    images_by_cam: Dict[str, np.ndarray],
    obs_by_cam: Optional[Dict[str, Dict[str, Sequence[float]]]] = None,
    out_path: Optional[Path] = None,
) -> np.ndarray:
    """将多台相机的标定重投影验证图拼接为一张对比总览图。"""
    panels = []
    for cid in sorted(rig.cameras.keys()):
        if cid not in images_by_cam:
            continue
        panel = render_calibration_overlay(
            images_by_cam[cid],
            rig.cameras[cid],
            obs_keypoints=(obs_by_cam or {}).get(cid),
        )
        panels.append(panel)
    if not panels:
        raise ValueError("没有可拼接的相机图像")
    target_h = min(p.shape[0] for p in panels)
    resized = [
        cv2.resize(p, (int(round(p.shape[1] * target_h / p.shape[0])), target_h))
        if p.shape[0] != target_h
        else p
        for p in panels
    ]
    sheet = np.hstack(resized)
    if out_path is not None:
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        ext = out.suffix.lower() or ".jpg"
        ok, buf = cv2.imencode(ext, sheet)
        if not ok:
            raise RuntimeError(f"无法保存标定总览图: {out}")
        buf.tofile(str(out))
    return sheet

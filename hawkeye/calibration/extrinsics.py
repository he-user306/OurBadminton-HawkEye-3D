"""多相机外参标定与无棋盘格时的球场特征点联合自标定（PnP + 非线性最小二乘）。"""
from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.optimize import least_squares

from .court import COURT_KEYPOINTS_3D
from .models import CameraCalibration, RigCalibration


def resolve_correspondences(
    obs_keypoints: Dict[str, Sequence[float]],
    world_keypoints: Optional[Dict[str, Tuple[float, float, float]]] = None,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """将 {keypoint_name: [u, v]} 对齐到三维球场特征点，返回 (names, pts_3d, pts_2d)。"""
    kp_map = world_keypoints if world_keypoints is not None else COURT_KEYPOINTS_3D
    names: List[str] = []
    pts_3d: List[Tuple[float, float, float]] = []
    pts_2d: List[Tuple[float, float]] = []
    for name, uv in obs_keypoints.items():
        if name not in kp_map:
            raise KeyError(f"未知的球场特征点名称: {name}")
        if uv is None or len(uv) < 2:
            continue
        names.append(name)
        pts_3d.append(kp_map[name])
        pts_2d.append((float(uv[0]), float(uv[1])))
    if len(names) < 4:
        raise ValueError(f"有效球场对应点过少（{len(names)} 个），至少需要 4 个非共线点")
    return names, np.asarray(pts_3d, dtype=np.float64), np.asarray(pts_2d, dtype=np.float64)


def _solve_pnp_initial(
    pts_3d: np.ndarray,
    pts_2d: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """兼容纯地面共面点与含网柱 3D 非共面点的 PnP 初值求解。"""
    z_span = float(np.ptp(pts_3d[:, 2]))
    n = len(pts_3d)
    best_rvec: Optional[np.ndarray] = None
    best_tvec: Optional[np.ndarray] = None
    best_err = float("inf")

    # 策略 1：当有地面 Z=0 共面点 >= 4 个时，先由平面单应分解初始化，再选 z>0 相机在地面上方的解
    ground_mask = np.abs(pts_3d[:, 2]) < 1e-4
    if int(np.sum(ground_mask)) >= 4:
        H, _ = cv2.findHomography(pts_3d[ground_mask, :2], pts_2d[ground_mask], method=0)
        if H is not None:
            Kinv = np.linalg.inv(K)
            M = Kinv @ H
            s = 0.5 * (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
            if s > 1e-12:
                M = M / s
                for sign in (1.0, -1.0):
                    r1 = sign * M[:, 0]
                    r2 = sign * M[:, 1]
                    t = sign * M[:, 2]
                    r3 = np.cross(r1, r2)
                    R_raw = np.column_stack([r1, r2, r3])
                    U, _, Vt = np.linalg.svd(R_raw)
                    R = U @ Vt
                    if np.linalg.det(R) < 0:
                        U[:, -1] *= -1
                        R = U @ Vt
                    C = -R.T @ t
                    if C[2] <= 0.1:
                        continue
                    rv, _ = cv2.Rodrigues(R)
                    proj, _ = cv2.projectPoints(pts_3d, rv, t.reshape(3, 1), K, dist)
                    err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d) ** 2, axis=1))))
                    if err < best_err:
                        best_err = err
                        best_rvec = rv.reshape(3)
                        best_tvec = t.reshape(3)

    # 策略 2：若存在立体高程点（如网柱顶）或单应未收敛，尝试 EPNP / ITERATIVE / SQPNP
    flags_to_try = [cv2.SOLVEPNP_SQPNP]
    if z_span > 0.1 and n >= 6:
        flags_to_try.extend([cv2.SOLVEPNP_EPNP, cv2.SOLVEPNP_ITERATIVE])
    for flag in flags_to_try:
        try:
            ok, rv, tv = cv2.solvePnP(pts_3d, pts_2d, K, dist, flags=flag)
        except cv2.error:
            continue
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rv)
        C = (-R.T @ tv.reshape(3, 1)).reshape(3)
        if C[2] <= 0.1:
            continue
        proj, _ = cv2.projectPoints(pts_3d, rv, tv, K, dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d) ** 2, axis=1))))
        if err < best_err:
            best_err = err
            best_rvec = rv.reshape(3)
            best_tvec = tv.reshape(3)

    if best_rvec is None or best_tvec is None:
        raise RuntimeError("PnP 初始外参求解失败：请检查对应点坐标是否匹配或无明显误标")
    return best_rvec, best_tvec


def calibrate_camera_extrinsics(
    camera_id: str,
    pts_3d: np.ndarray,
    pts_2d: np.ndarray,
    K: np.ndarray,
    dist_coeffs: np.ndarray,
    image_size: Tuple[int, int],
    *,
    serial_number: str = "",
    method: str = "known_intrinsics_pnp_lm",
    notes: str = "",
) -> CameraCalibration:
    """已知内参 K、dist 时，利用球场 3D-2D 对应点做鲁棒外参精修。"""
    pts_3d = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
    pts_2d = np.asarray(pts_2d, dtype=np.float64).reshape(-1, 2)
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)
    dist = np.asarray(dist_coeffs, dtype=np.float64).reshape(-1)
    if dist.size < 5:
        padded = np.zeros(5, dtype=np.float64)
        padded[: dist.size] = dist
        dist = padded
    dist = dist[:5]

    rvec0, tvec0 = _solve_pnp_initial(pts_3d, pts_2d, K, dist)

    def residuals(params: np.ndarray) -> np.ndarray:
        rv = params[:3].reshape(3, 1)
        tv = params[3:6].reshape(3, 1)
        proj, _ = cv2.projectPoints(pts_3d, rv, tv, K, dist)
        return (proj.reshape(-1, 2) - pts_2d).reshape(-1)

    res = least_squares(
        residuals,
        np.concatenate([rvec0, tvec0]),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=400,
    )
    rvec = res.x[:3].reshape(3, 1)
    tvec = res.x[3:6].reshape(3)
    R, _ = cv2.Rodrigues(rvec)
    proj, _ = cv2.projectPoints(pts_3d, rvec, tvec.reshape(3, 1), K, dist)
    rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d) ** 2, axis=1))))

    return CameraCalibration(
        camera_id=camera_id,
        serial_number=serial_number or camera_id,
        image_width=int(image_size[0]),
        image_height=int(image_size[1]),
        K=K,
        dist_coeffs=dist,
        R=R,
        t=tvec,
        reproj_rmse_px=rmse,
        method=method,
        notes=notes,
    )


def calibrate_camera_from_court(
    camera_id: str,
    pts_3d: np.ndarray,
    pts_2d: np.ndarray,
    image_size: Tuple[int, int],
    *,
    estimate_k1: bool = True,
    estimate_principal: bool = False,
    focal_bounds_px: Optional[Tuple[float, float]] = None,
    serial_number: str = "",
    notes: str = "",
) -> CameraCalibration:
    """无棋盘格内参图时，基于标准球场地面交点 + 网柱高程点联合求解焦距、畸变与外参。

    原理：
    - 地面两族正交平行线（X 方向底线/发球线、Y 方向边线）结合立体网柱顶 (Z=1.55m)
      提供强几何约束，能够稳定确定焦距 f 与外参 (R, t)。
    - 先对焦距 f 做多起点全局网格搜索并求 PnP 初值，再用有界非线性最小二乘精修。
    """
    pts_3d = np.asarray(pts_3d, dtype=np.float64).reshape(-1, 3)
    pts_2d = np.asarray(pts_2d, dtype=np.float64).reshape(-1, 2)
    w, h = int(image_size[0]), int(image_size[1])
    cx0 = (w - 1) * 0.5
    cy0 = (h - 1) * 0.5

    f_min, f_max = focal_bounds_px if focal_bounds_px is not None else (0.55 * w, 2.50 * w)
    zero_dist = np.zeros(5, dtype=np.float64)

    # 1. 多起点焦距扫描，防止局部极小
    best_init = None
    best_score = float("inf")
    for f_try in np.linspace(f_min, f_max, 18):
        K_try = np.array([[f_try, 0.0, cx0], [0.0, f_try, cy0], [0.0, 0.0, 1.0]], dtype=np.float64)
        try:
            rv, tv = _solve_pnp_initial(pts_3d, pts_2d, K_try, zero_dist)
        except RuntimeError:
            continue
        proj, _ = cv2.projectPoints(pts_3d, rv, tv.reshape(3, 1), K_try, zero_dist)
        err = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d) ** 2, axis=1))))
        if err < best_score:
            best_score = err
            best_init = (float(f_try), rv, tv)

    if best_init is None:
        raise RuntimeError(f"相机 {camera_id} 球场自标定初始化失败")

    f_init, rvec0, tvec0 = best_init

    # 2. 有界非线性联合优化：先优化 [f, rvec, tvec]，再按需放开 k1 / 主点微调
    def unpack(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        f = float(x[0])
        rv = x[1:4]
        tv = x[4:7]
        idx = 7
        k1 = float(x[idx]) if estimate_k1 else 0.0
        if estimate_k1:
            idx += 1
        if estimate_principal:
            cx, cy = float(x[idx]), float(x[idx + 1])
        else:
            cx, cy = cx0, cy0
        K = np.array([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        return K, dist, rv, tv

    # 阶段 A：仅优化 f + 外参
    def res_stage_a(p: np.ndarray) -> np.ndarray:
        K = np.array([[p[0], 0.0, cx0], [0.0, p[0], cy0], [0.0, 0.0, 1.0]], dtype=np.float64)
        proj, _ = cv2.projectPoints(pts_3d, p[1:4].reshape(3, 1), p[4:7].reshape(3, 1), K, zero_dist)
        return (proj.reshape(-1, 2) - pts_2d).reshape(-1)

    p0_a = np.concatenate([[f_init], rvec0, tvec0])
    lb_a = np.array([f_min, -np.pi * 2, -np.pi * 2, -np.pi * 2, -50.0, -50.0, -50.0])
    ub_a = np.array([f_max, np.pi * 2, np.pi * 2, np.pi * 2, 50.0, 50.0, 50.0])
    sol_a = least_squares(res_stage_a, p0_a, bounds=(lb_a, ub_a), method="trf", loss="soft_l1", f_scale=2.0, max_nfev=600)

    # 阶段 B：按需放开 k1（加温和正则防过拟合）和主点微调
    p0_list = list(sol_a.x)
    lb_list = list(lb_a)
    ub_list = list(ub_a)
    if estimate_k1:
        p0_list.append(0.0)
        lb_list.append(-0.45)
        ub_list.append(0.45)
    if estimate_principal:
        p0_list.extend([cx0, cy0])
        lb_list.extend([cx0 - 0.08 * w, cy0 - 0.08 * h])
        ub_list.extend([cx0 + 0.08 * w, cy0 + 0.08 * h])

    def res_stage_b(p: np.ndarray) -> np.ndarray:
        K, dist, rv, tv = unpack(p)
        proj, _ = cv2.projectPoints(pts_3d, rv.reshape(3, 1), tv.reshape(3, 1), K, dist)
        err = (proj.reshape(-1, 2) - pts_2d).reshape(-1)
        regs = []
        if estimate_k1:
            regs.append(2.0 * dist[0])  # 轻微偏向低畸变工业镜头先验
        if estimate_principal:
            regs.extend([(K[0, 2] - cx0) / 40.0, (K[1, 2] - cy0) / 40.0])
        return np.concatenate([err, np.asarray(regs, dtype=np.float64)]) if regs else err

    sol_b = least_squares(
        res_stage_b,
        np.asarray(p0_list, dtype=np.float64),
        bounds=(np.asarray(lb_list, dtype=np.float64), np.asarray(ub_list, dtype=np.float64)),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=800,
    )

    K_fin, dist_fin, rv_fin, tv_fin = unpack(sol_b.x)
    R_fin, _ = cv2.Rodrigues(rv_fin.reshape(3, 1))
    proj, _ = cv2.projectPoints(pts_3d, rv_fin.reshape(3, 1), tv_fin.reshape(3, 1), K_fin, dist_fin)
    rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d) ** 2, axis=1))))

    method_name = "court_self_calib_f_k1" if estimate_k1 else "court_self_calib_f_only"
    return CameraCalibration(
        camera_id=camera_id,
        serial_number=serial_number or camera_id,
        image_width=w,
        image_height=h,
        K=K_fin,
        dist_coeffs=dist_fin,
        R=R_fin,
        t=tv_fin,
        reproj_rmse_px=rmse,
        method=method_name,
        notes=notes,
    )


def refine_rig_shared_intrinsics(
    rig: RigCalibration,
    correspondences_by_cam: Dict[str, Tuple[np.ndarray, np.ndarray]],
    *,
    share_focal: bool = False,
    estimate_k1: bool = True,
) -> RigCalibration:
    """多台同型号镜头联合微调（可选共享焦距 f，抑制单视角退化）。"""
    cam_ids = sorted(rig.cameras.keys())
    if not share_focal or len(cam_ids) < 2:
        return rig

    first = rig.cameras[cam_ids[0]]
    w, h = first.image_width, first.image_height
    cx0, cy0 = (w - 1) * 0.5, (h - 1) * 0.5
    f_init = float(np.median([rig.cameras[c].K[0, 0] for c in cam_ids]))
    k1_init = float(np.median([rig.cameras[c].dist_coeffs[0] for c in cam_ids])) if estimate_k1 else 0.0

    p0 = [f_init]
    lb = [0.55 * w]
    ub = [2.50 * w]
    if estimate_k1:
        p0.append(k1_init)
        lb.append(-0.45)
        ub.append(0.45)
    for cid in cam_ids:
        cam = rig.cameras[cid]
        p0.extend(cam.rvec.tolist())
        p0.extend(cam.t.tolist())
        lb.extend([-np.pi * 2] * 3 + [-50.0] * 3)
        ub.extend([np.pi * 2] * 3 + [50.0] * 3)

    def residuals(p: np.ndarray) -> np.ndarray:
        f = float(p[0])
        k1 = float(p[1]) if estimate_k1 else 0.0
        offset = 2 if estimate_k1 else 1
        K = np.array([[f, 0.0, cx0], [0.0, f, cy0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
        all_err = []
        for idx, cid in enumerate(cam_ids):
            pts_3d, pts_2d = correspondences_by_cam[cid]
            rv = p[offset + idx * 6 : offset + idx * 6 + 3].reshape(3, 1)
            tv = p[offset + idx * 6 + 3 : offset + idx * 6 + 6].reshape(3, 1)
            proj, _ = cv2.projectPoints(pts_3d, rv, tv, K, dist)
            all_err.append((proj.reshape(-1, 2) - pts_2d).reshape(-1))
        if estimate_k1:
            all_err.append(np.array([2.0 * k1], dtype=np.float64))
        return np.concatenate(all_err)

    sol = least_squares(
        residuals,
        np.asarray(p0, dtype=np.float64),
        bounds=(np.asarray(lb, dtype=np.float64), np.asarray(ub, dtype=np.float64)),
        method="trf",
        loss="soft_l1",
        f_scale=2.0,
        max_nfev=1000,
    )
    f = float(sol.x[0])
    k1 = float(sol.x[1]) if estimate_k1 else 0.0
    offset = 2 if estimate_k1 else 1
    K = np.array([[f, 0.0, cx0], [0.0, f, cy0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.array([k1, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)

    new_cams: Dict[str, CameraCalibration] = {}
    for idx, cid in enumerate(cam_ids):
        old = rig.cameras[cid]
        rv = sol.x[offset + idx * 6 : offset + idx * 6 + 3].reshape(3, 1)
        tv = sol.x[offset + idx * 6 + 3 : offset + idx * 6 + 6].reshape(3)
        R, _ = cv2.Rodrigues(rv)
        pts_3d, pts_2d = correspondences_by_cam[cid]
        proj, _ = cv2.projectPoints(pts_3d, rv, tv.reshape(3, 1), K, dist)
        rmse = float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - pts_2d) ** 2, axis=1))))
        new_cams[cid] = CameraCalibration(
            camera_id=cid,
            serial_number=old.serial_number,
            image_width=old.image_width,
            image_height=old.image_height,
            K=K,
            dist_coeffs=dist,
            R=R,
            t=tv,
            reproj_rmse_px=rmse,
            method="court_joint_shared_focal",
            notes=old.notes,
        )
    return RigCalibration(cameras=new_cams, metadata=dict(rig.metadata))

"""落点独立定位与界内外三态判定（IN / OUT / REVIEW）。

严格遵循前期收敛原则：
- 落点判定独立于全轨迹平滑，绝不直接取轨迹末点或简单水平投影；
- 当落地触地瞬间存在观测时，利用 z = R_CORK 诱导地面单应逐机投影并做逆方差融合 + 亚帧穿地插值；
- 当触地瞬间无观测或末帧高模糊时，取末段干净三维实测点拟合气动阻力模型积分至 z = R_CORK 外推兜底并标低置信；
- 判定基于相对边线外沿（40 mm 线宽整带归界内）的有符号距离 d 与协方差沿边线法向投影的 R95，输出 IN / OUT / REVIEW。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from hawkeye.calibration.court import SHUTTLE_CORK_RADIUS, evaluate_court_boundary
from hawkeye.calibration.models import RigCalibration
from hawkeye.reconstruction.models import (
    FrameObservationBundle,
    Point3DState,
    SOURCE_PLANE_INTERSECT,
    SOURCE_TRIANGULATED,
    Trajectory3D,
)
from hawkeye.reconstruction.physics import CD_DEFAULT, fit_drag_segment, simulate_shuttle_flight


VERDICT_IN = "IN"
VERDICT_OUT = "OUT"
VERDICT_REVIEW = "REVIEW"

METHOD_HOMOGRAPHY_FUSION = "HOMOGRAPHY_FUSION"
METHOD_SINGLE_HOMOGRAPHY = "SINGLE_VIEW_HOMOGRAPHY"
METHOD_EXTRAPOLATED_FALLBACK = "EXTRAPOLATED_FALLBACK"
METHOD_NO_LANDING = "NO_LANDING"

# 95% 置信椭圆保守系数 sqrt(chi2_2(0.95)) ≈ 2.4477（与本地 sim_final.py 口径一致）
CHI2_95_FACTOR_2D: float = 2.447746830680816


@dataclass
class LandingConfig:
    mode: str = "doubles"                # doubles | singles
    cork_radius_m: float = SHUTTLE_CORK_RADIUS
    direct_touch_max_z_m: float = 0.22   # 可启用地面单应直接定位的最大触地邻域高度
    tail_fit_points: int = 7
    drop_blur_tail_frames: int = 0       # 低帧率高速末帧模糊时可设为 1 或 2
    cd_default: float = CD_DEFAULT
    r95_factor: float = CHI2_95_FACTOR_2D
    min_sigma_m: float = 0.012           # 标定残差与球头切点修正带来的最小物理不确定度地板（1.2 cm）


@dataclass
class LandingResult:
    verdict: str
    method: str
    mode: str
    x_m: Optional[float] = None
    y_m: Optional[float] = None
    z_m: float = SHUTTLE_CORK_RADIUS
    timestamp_s: Optional[float] = None
    frame_idx: Optional[int] = None
    cov_2d: Optional[np.ndarray] = None  # (2, 2) 地面落点协方差（m^2）
    signed_distance_m: Optional[float] = None
    nearest_line: str = ""
    outward_normal: Tuple[float, float] = (1.0, 0.0)
    sigma_normal_m: Optional[float] = None
    r95_m: Optional[float] = None
    confidence: float = 0.0
    used_cameras: List[str] = field(default_factory=list)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "method": self.method,
            "mode": self.mode,
            "x_m": None if self.x_m is None else float(self.x_m),
            "y_m": None if self.y_m is None else float(self.y_m),
            "z_m": float(self.z_m),
            "timestamp_s": None if self.timestamp_s is None else float(self.timestamp_s),
            "frame_idx": None if self.frame_idx is None else int(self.frame_idx),
            "cov_2d": None if self.cov_2d is None else self.cov_2d.tolist(),
            "signed_distance_m": None if self.signed_distance_m is None else float(self.signed_distance_m),
            "signed_distance_cm": None if self.signed_distance_m is None else float(self.signed_distance_m * 100.0),
            "nearest_line": self.nearest_line,
            "outward_normal": [float(self.outward_normal[0]), float(self.outward_normal[1])],
            "sigma_normal_m": None if self.sigma_normal_m is None else float(self.sigma_normal_m),
            "r95_m": None if self.r95_m is None else float(self.r95_m),
            "r95_cm": None if self.r95_m is None else float(self.r95_m * 100.0),
            "confidence": float(self.confidence),
            "used_cameras": list(self.used_cameras),
            "notes": self.notes,
        }

    def save_json(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out


def _find_first_touch_descending_segment(trajectory: Trajectory3D) -> List[Point3DState]:
    """寻找整段回合中最后一个处于真实下落状态并指向首次触地的飞行弧段（忽略已被击回的空中弧段与弹地滚动段）。"""
    valid = trajectory.valid_points(source_types=(SOURCE_TRIANGULATED, SOURCE_PLANE_INTERSECT))
    if len(valid) < 2:
        valid = trajectory.valid_points()
    if len(valid) < 2:
        return valid

    by_seg: Dict[int, List[Point3DState]] = {}
    for p in valid:
        by_seg.setdefault(p.segment_id, []).append(p)

    # 被明确标记为 STRIKE 前弧段的飞行段在落地前已被球员击回，绝不能当作死球落点
    struck_before = {ev.segment_before for ev in trajectory.events if ev.event_type == "STRIKE"}
    # 按弧段末帧时间倒序检查真正的终结飞行段
    seg_order_rev = sorted(by_seg.keys(), key=lambda s: by_seg[s][-1].timestamp_s, reverse=True)

    for seg_id in seg_order_rev:
        if seg_id in struck_before:
            # 既然当前回合在这个弧段之后还发生了击球，说明视频在终结击球后并未观测到地面落点
            break
        pts = by_seg[seg_id]
        if len(pts) < 4:
            continue
        zs = [float(p.z) for p in pts]
        z_max = max(zs)
        if z_max < 0.35:
            # 排除落点之后贴地弹跳/滚动的小弧段，继续向前找触发该弹跳的高空下落弧段
            continue

        # 找从高空下落后的首次最低触地点（第一个 z <= 0.16 的局部极小点，或整段最低点）
        peak_idx = int(np.argmax(zs))
        search_start = min(peak_idx, len(pts) - 2)
        first_low_idx = None
        for i in range(search_start + 1, len(pts)):
            if zs[i] <= 0.16:
                if i + 1 < len(pts) and zs[i + 1] > zs[i] + 0.015:
                    first_low_idx = i
                    break
                first_low_idx = i
                if i + 1 < len(pts) and abs(zs[i + 1] - zs[i]) < 0.015:
                    break
        min_idx = first_low_idx if first_low_idx is not None else (search_start + int(np.argmin(zs[search_start:])))
        prefix = pts[: min_idx + 1]
        if len(prefix) < 3:
            prefix = pts

        # 去掉末尾已经停在地面几乎静止滚动的帧
        trimmed = list(prefix)
        while len(trimmed) >= 4:
            p_last = trimmed[-1]
            p_prev = trimmed[-2]
            dt = max(1e-4, p_last.timestamp_s - p_prev.timestamp_s)
            spd = float(np.linalg.norm(p_last.xyz - p_prev.xyz)) / dt
            if p_last.z is not None and p_prev.z is not None and p_last.z < 0.10 and p_prev.z < 0.10 and spd < 1.2:
                trimmed.pop()
            else:
                break

        z_end = float(trimmed[-1].z)
        z_prev_win = float(trimmed[max(0, len(trimmed) - 4)].z)
        if (z_end - z_prev_win) < -0.02 and z_end < 1.8:
            return trimmed
        # 终结弧段在空中上升或仍处于高空（例如视频在对拉中途结束），明确返回空以报告 NO_LANDING
        return []

    return []


def _inverse_variance_fuse_2d(
    estimates: List[Tuple[str, np.ndarray, np.ndarray]],
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """对多台相机的地面单应落点估计执行逆方差融合。"""
    info_mat = np.zeros((2, 2), dtype=np.float64)
    info_vec = np.zeros(2, dtype=np.float64)
    cams: List[str] = []
    for cid, xy, cov in estimates:
        cov_reg = 0.5 * (cov + cov.T) + 1e-6 * np.eye(2)
        inv_c = np.linalg.inv(cov_reg)
        info_mat += inv_c
        info_vec += inv_c @ xy
        cams.append(cid)
    cov_fused = np.linalg.inv(info_mat)
    xy_fused = cov_fused @ info_vec
    cov_fused = 0.5 * (cov_fused + cov_fused.T)
    return xy_fused, cov_fused, cams


def _adjudicate_from_xy(
    xy: np.ndarray,
    cov_2d: np.ndarray,
    *,
    timestamp_s: float,
    frame_idx: int,
    method: str,
    used_cameras: List[str],
    confidence: float,
    cfg: LandingConfig,
    notes: str = "",
) -> LandingResult:
    # 叠加最小标定与物理建模不确定度地板
    cov_total = 0.5 * (cov_2d + cov_2d.T) + (cfg.min_sigma_m ** 2) * np.eye(2)
    ev = evaluate_court_boundary(float(xy[0]), float(xy[1]), mode=cfg.mode)
    n_vec = np.array(ev.outward_normal, dtype=np.float64)
    sigma_n = float(math.sqrt(max(1e-8, float(n_vec @ cov_total @ n_vec))))
    r95 = float(cfg.r95_factor * sigma_n)

    if ev.signed_distance_m - r95 > 0.0:
        verdict = VERDICT_OUT
    elif ev.signed_distance_m + r95 < 0.0:
        verdict = VERDICT_IN
    else:
        verdict = VERDICT_REVIEW

    return LandingResult(
        verdict=verdict,
        method=method,
        mode=cfg.mode,
        x_m=float(xy[0]),
        y_m=float(xy[1]),
        z_m=float(cfg.cork_radius_m),
        timestamp_s=float(timestamp_s),
        frame_idx=int(frame_idx),
        cov_2d=cov_total,
        signed_distance_m=float(ev.signed_distance_m),
        nearest_line=ev.nearest_line,
        outward_normal=ev.outward_normal,
        sigma_normal_m=sigma_n,
        r95_m=r95,
        confidence=float(np.clip(confidence, 0.05, 1.0)),
        used_cameras=used_cameras,
        notes=notes,
    )


def _detect_2d_fall_bounce_landing(
    seg: List[Point3DState],
    bundles: Optional[List[FrameObservationBundle]],
    rig: RigCalibration,
    cfg: LandingConfig,
) -> Optional[LandingResult]:
    """基于单机（或双机）2D 像素“快速下落 → 触地反弹”拐点直接锁定首次触地帧并用去畸变 z=R_CORK 单应判线。

    当末段某一路相机被球员遮挡、导致 3D 轨迹停在离地几十厘米处但另一路相机清晰拍到落地弹起瞬间时，
    直接利用该拐点像素经 H_cork 单应与完整协方差传播完成独立落点定位（避免大跨度气动外推导致 R95 膨胀）。
    """
    if not bundles or len(seg) < 3 or cfg.drop_blur_tail_frames > 0:
        return None
    last_pt = seg[-1]
    last_raw = last_pt.raw_xyz
    z_cork = float(cfg.cork_radius_m)

    b_sorted = sorted(bundles, key=lambda b: b.global_frame_idx)
    f_to_pos = {b.global_frame_idx: idx for idx, b in enumerate(b_sorted)}
    if last_pt.frame_idx not in f_to_pos:
        return None

    t_last = float(last_pt.timestamp_s)
    start_pos = max(4, f_to_pos[last_pt.frame_idx] - 2)
    end_pos = len(b_sorted) - 3

    for pos in range(start_pos, end_pos + 1):
        b_cur = b_sorted[pos]
        dt_from_last = float(b_cur.timestamp_s) - t_last
        if dt_from_last > 0.85:
            break
        if dt_from_last < -0.05:
            continue

        usable_cur = b_cur.usable_observations()
        for cid, obs_cur in usable_cur.items():
            if cid not in rig.cameras:
                continue
            # 取前后各 6 帧窗口检查是否出现清晰的下落（v 增大）紧接向上反弹（v 减小）拐点
            w_lo = max(0, pos - 6)
            w_hi = min(len(b_sorted), pos + 7)
            rel_idx: List[int] = []
            uv_list: List[Tuple[float, float]] = []
            for p_i in range(w_lo, w_hi):
                o_i = b_sorted[p_i].usable_observations().get(cid)
                if o_i is not None:
                    rel_idx.append(p_i - pos)
                    uv_list.append((float(o_i.x_px), float(o_i.y_px)))
            if 0 not in rel_idx or -1 not in rel_idx or 1 not in rel_idx:
                continue
            k0 = rel_idx.index(0)
            if k0 < 3 or (len(rel_idx) - 1 - k0) < 2:
                continue
            rel_arr = np.asarray(rel_idx, dtype=np.float64)
            uv_arr = np.asarray(uv_list, dtype=np.float64)
            df = np.diff(rel_arr)
            if np.any(df <= 0):
                continue
            du = np.diff(uv_arr[:, 0]) / df
            dv = np.diff(uv_arr[:, 1]) / df

            # 触地前至少 3 步稳定下落 (dv >= +3.0 px/frame)，触地后至少 2 步稳定反弹 (dv < 0)
            pre_lo = max(0, k0 - 4)
            post_hi = min(len(dv), k0 + 3)
            pre_dv = dv[pre_lo:k0]
            post_dv = dv[k0:post_hi]
            focus_du = du[pre_lo:post_hi]
            if len(pre_dv) < 3 or len(post_dv) < 2:
                continue
            if float(np.min(pre_dv[-3:])) < 3.0 or float(np.max(post_dv[:2])) >= 0.0:
                continue
            if float(np.max(np.abs(focus_du))) > 22.0:
                continue

            cam = rig.cameras[cid]
            try:
                xy_g, cov_g = cam.pixel_to_plane(
                    obs_cur.x_px,
                    obs_cur.y_px,
                    z_plane=z_cork,
                    sigma_px=obs_cur.sigma_px,
                )
            except ValueError:
                continue
            if cov_g is None or not np.all(np.isfinite(xy_g)):
                continue
            # 空间一致性校验：相对末段 3D 点水平距离合理
            dist_xy = float(np.linalg.norm(xy_g - last_raw[:2]))
            if dist_xy > 0.55 + 4.5 * max(0.0, dt_from_last):
                continue

            homog_ests: List[Tuple[str, np.ndarray, np.ndarray]] = [(cid, xy_g, cov_g)]
            # 若同一触地帧其他相机也观测到近邻落点，顺带执行逆方差多机融合提升精度
            for other_cid, other_obs in usable_cur.items():
                if other_cid == cid or other_cid not in rig.cameras:
                    continue
                try:
                    xy_o, cov_o = rig.cameras[other_cid].pixel_to_plane(
                        other_obs.x_px,
                        other_obs.y_px,
                        z_plane=z_cork,
                        sigma_px=other_obs.sigma_px,
                    )
                except ValueError:
                    continue
                if cov_o is not None and np.all(np.isfinite(xy_o)) and float(np.linalg.norm(xy_o - xy_g)) < 0.45:
                    homog_ests.append((other_cid, xy_o, cov_o))

            xy_fused, cov_fused, used_cams = _inverse_variance_fuse_2d(homog_ests)
            method = METHOD_HOMOGRAPHY_FUSION if len(used_cams) >= 2 else METHOD_SINGLE_HOMOGRAPHY
            conf = 0.90 if len(used_cams) >= 2 else 0.72
            return _adjudicate_from_xy(
                xy_fused,
                cov_fused,
                timestamp_s=float(b_cur.timestamp_s),
                frame_idx=int(b_cur.global_frame_idx),
                method=method,
                used_cameras=used_cams,
                confidence=conf,
                cfg=cfg,
                notes=f"2d_bounce_inflection(cam={cid},dt={dt_from_last*1000:.0f}ms,views={len(used_cams)})",
            )
    return None


def estimate_landing_and_adjudicate(
    trajectory: Trajectory3D,
    bundles: Optional[List[FrameObservationBundle]],
    rig: RigCalibration,
    *,
    config: Optional[LandingConfig] = None,
) -> LandingResult:
    """独立于全轨迹平滑执行首次触地落点估计与界内外三态判定。"""
    cfg = config if config is not None else LandingConfig()
    seg = _find_first_touch_descending_segment(trajectory)
    if len(seg) < 2:
        has_pts = len(trajectory.valid_points()) >= 2
        note = "视频结束时羽毛球仍处于空中飞行阶段，未观测到落地" if has_pts else "有效三维下落观测不足，无法估计落点"
        return LandingResult(
            verdict=VERDICT_REVIEW,
            method=METHOD_NO_LANDING,
            mode=cfg.mode,
            notes=note,
        )

    bundle_by_frame: Dict[int, FrameObservationBundle] = {
        b.global_frame_idx: b for b in (bundles or [])
    }

    last_pt = seg[-1]
    prev_pt = seg[-2]
    # 独立落点判定严格使用未平滑的原始三维观测（raw_xyz），与全轨迹平滑完全解耦
    last_raw = last_pt.raw_xyz
    prev_raw = prev_pt.raw_xyz
    z_last = float(last_raw[2])
    z_cork = float(cfg.cork_radius_m)

    # 若末段 3D 点仍高于 8 cm，优先检查是否存在清晰的 2D 像素下落→反弹拐点（更贴近真实触地瞬间且免于视差偏移）
    if z_last > 0.08:
        bounce_res = _detect_2d_fall_bounce_landing(seg, bundles, rig, cfg)
        if bounce_res is not None:
            return bounce_res

    # 策略 1：当末帧已逼近触地高度且该帧有真实相机观测时，使用 z = R_CORK 地面单应直接映射 + 逆方差融合
    # 同时结合前/后帧高度线性求亚帧触地时刻并修正球头在穿地瞬间相对该帧的微位移。
    if (
        cfg.drop_blur_tail_frames == 0
        and abs(z_last - z_cork) <= cfg.direct_touch_max_z_m
        and last_pt.frame_idx in bundle_by_frame
    ):
        b_touch = bundle_by_frame[last_pt.frame_idx]
        usable = b_touch.usable_observations()
        homog_ests: List[Tuple[str, np.ndarray, np.ndarray]] = []
        for cid, obs in usable.items():
            if cid not in rig.cameras:
                continue
            cam = rig.cameras[cid]
            try:
                xy_g, cov_g = cam.pixel_to_plane(
                    obs.x_px,
                    obs.y_px,
                    z_plane=z_cork,
                    sigma_px=obs.sigma_px,
                )
            except ValueError:
                continue
            if cov_g is not None and np.all(np.isfinite(xy_g)) and float(np.linalg.norm(xy_g - last_raw[:2])) < 0.65:
                homog_ests.append((cid, xy_g, cov_g))

        if homog_ests:
            xy_fused, cov_fused, used_cams = _inverse_variance_fuse_2d(homog_ests)
            # 亚帧穿地时刻与微高度修正：若观测帧仍高出 z_cork 若干厘米，沿末段速度微调到精确穿地时刻
            dt_step = max(1e-4, last_pt.timestamp_s - prev_pt.timestamp_s)
            v_end = (last_raw - prev_raw) / dt_step
            vz = float(v_end[2])
            t_land = float(last_pt.timestamp_s)
            if vz < -0.5 and abs(z_last - z_cork) > 0.005:
                dt_sub = float(np.clip((z_cork - z_last) / vz, -0.025, 0.045))
                # 当 z_last > z_cork，单应把球从高度 z_last 沿相机射线投影到 z_cork 产生轻微视差，
                # 在双机融合下该视差大幅抵消，此处仅在单机或高度差显著时用物理位移做温和修正
                if len(used_cams) == 1:
                    xy_fused = last_raw[:2] + v_end[:2] * dt_sub
                t_land += dt_sub
                # 高度未恰好触地带来的额外方差
                cov_fused = cov_fused + ((abs(z_last - z_cork) * 0.20) ** 2) * np.eye(2)

            method = METHOD_HOMOGRAPHY_FUSION if len(used_cams) >= 2 else METHOD_SINGLE_HOMOGRAPHY
            conf = 0.90 if len(used_cams) >= 2 else 0.65
            return _adjudicate_from_xy(
                xy_fused,
                cov_fused,
                timestamp_s=t_land,
                frame_idx=last_pt.frame_idx,
                method=method,
                used_cameras=used_cams,
                confidence=conf,
                cfg=cfg,
                notes=f"direct_z={z_last*100:.1f}cm,views={len(used_cams)}",
            )

    # 策略 2（兜底 / 末帧模糊剔除）：用末段干净三维实测点拟合气动阻力模型积分到 z = R_CORK
    clean_pts = [p for p in seg if p.source_type == SOURCE_TRIANGULATED]
    if len(clean_pts) < 4:
        clean_pts = list(seg)
    if cfg.drop_blur_tail_frames > 0 and len(clean_pts) - cfg.drop_blur_tail_frames >= 3:
        clean_pts = clean_pts[: -cfg.drop_blur_tail_frames]

    tail = clean_pts[-cfg.tail_fit_points :]
    ts_t = np.array([p.timestamp_s for p in tail], dtype=np.float64)
    xs_t = np.asarray([p.raw_xyz for p in tail], dtype=np.float64)
    ws_t = np.array([max(0.1, p.confidence) for p in tail], dtype=np.float64)

    fit = fit_drag_segment(ts_t, xs_t, weights=ws_t, fit_cd=len(tail) >= 6, cd_init=cfg.cd_default)
    t_end = float(ts_t[-1])
    from hawkeye.reconstruction.physics import integrate_at_times

    x_end_arr, v_end_arr = integrate_at_times(fit.x0, fit.v0, fit.t0, np.array([t_end]), cd=fit.cd, substep=2e-3)
    x_start = x_end_arr[0].copy()
    v_start = v_end_arr[0].copy()

    if x_start[2] <= z_cork:
        # 末点已在地面以下或刚好触地，直接以该拟合末端作落点
        xy_land = x_start[:2]
        t_land = t_end
        dt_ext = 0.0
    else:
        ts_sim, xs_sim, _ = simulate_shuttle_flight(
            x_start,
            v_start,
            cd=fit.cd,
            dt=5e-4,
            tmax=1.8,
            stop_z=z_cork,
        )
        xy_land = xs_sim[-1, :2]
        dt_ext = float(ts_sim[-1])
        t_land = t_end + dt_ext

    # 合成外推落点协方差：末端实测协方差 + 气动拟合残差 + 外推时长扩散
    base_cov = tail[-1].covariance[:2, :2] if tail[-1].covariance is not None else (0.025 ** 2) * np.eye(2)
    ext_sig = max(0.02, fit.rms_m * 1.6) + 0.45 * dt_ext + 2.2 * (dt_ext ** 2)
    cov_land = base_cov + (ext_sig ** 2) * np.eye(2)

    used_cams = sorted({c for p in tail for c in p.used_cameras})
    conf = float(np.clip(0.58 * math.exp(-dt_ext / 0.25), 0.12, 0.60))
    return _adjudicate_from_xy(
        xy_land,
        cov_land,
        timestamp_s=t_land,
        frame_idx=tail[-1].frame_idx,
        method=METHOD_EXTRAPOLATED_FALLBACK,
        used_cameras=used_cams,
        confidence=conf,
        cfg=cfg,
        notes=f"drag_extrap(fit_n={len(tail)},cd={fit.cd:.2f},dt={dt_ext*1000:.0f}ms,rms={fit.rms_m*100:.1f}cm)",
    )

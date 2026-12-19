"""多相机三维轨迹重建主管道：按真实观测台数 n 分支 + 静态误检净化 + 击球/弹地物理交会重建。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from scipy import sparse
from scipy.optimize import least_squares
from scipy.sparse.linalg import spsolve

from hawkeye.calibration.models import RigCalibration
from .adapters import ObservationSource
from .models import (
    FrameObservationBundle,
    Observation2D,
    Point3DState,
    SOURCE_EXTRAPOLATED,
    SOURCE_INTERPOLATED,
    SOURCE_MISSING,
    SOURCE_PLANE_INTERSECT,
    SOURCE_TRIANGULATED,
    Trajectory3D,
    TrajectoryEvent,
)
from .physics import (
    CD_DEFAULT,
    G_GRAVITY,
    R_CORK,
    DragFitResult,
    extrapolate_tail_physics,
    fit_drag_segment,
    integrate_at_times,
    interpolate_gap_physics,
    segment_flight_strokes,
    shuttle_accel,
)
from .single_view import fit_vertical_motion_plane, intersect_ray_with_vertical_plane
from .triangulation import triangulate_multiview


@dataclass
class ReconstructionConfig:
    """三维重建全流程可调参数。"""

    # n >= 2 三角化门控
    min_angle_deg: float = 10.0
    ideal_angle_deg: float = 15.0
    max_ray_dist_m: float = 0.35
    max_reproj_err_px: float = 18.0
    z_bounds: Tuple[float, float] = (-0.06, 15.0)
    xy_margin_m: float = 4.5          # 允许超出球场范围的最大横向边界（m），过滤远场干扰球

    # 3D 连续性孤立跳点与弧段内局部偏离点剔除
    max_speed_mps: float = 115.0      # 羽毛球最高初速约 100 m/s
    spike_jump_m: float = 1.2         # 单帧大幅孤立毛刺跳变阈值
    local_outlier_max_dev_m: float = 0.16  # 同弧段内局部单帧偏离剔除阈值（m）

    # 2D 静态误检背景目标净化（如场边白包、球员白鞋等）
    static_distractor_radius_px: float = 4.0
    static_distractor_min_hits: int = 3

    # 场内静止死球干扰剔除（对拉高空出画期间双机误锁地面静止旧球）
    floor_distractor_max_z_m: float = 0.28
    floor_distractor_max_span_m: float = 0.30

    # n = 1 竖直运动平面参数（含单机抢救、前沿步长约束、浅角沿射线融合与气动连续性门控）
    plane_min_anchors: int = 3
    plane_window_anchors: int = 14
    plane_min_span_m: float = 0.35
    plane_max_rms_m: float = 0.22
    plane_min_incidence_deg: float = 4.5
    plane_shallow_fusion_deg: float = 22.0
    plane_max_time_gap_s: float = 0.45
    plane_edge_max_step_s: float = 0.10
    plane_edge_max_ext_s: float = 0.55
    plane_kinematic_base_tol_m: float = 0.38
    plane_kinematic_rate_mps: float = 1.6

    # 高远球飞出画面顶边后的高空物理弧顶桥接（同拍上升段+下降段连续气动拟合）
    enable_apex_bridging: bool = True
    apex_bridge_max_gap_s: float = 1.35
    apex_bridge_min_z_m: float = 2.0
    apex_bridge_max_rms_m: float = 0.14

    # 击球 / 弹地物理交会重建（保证真人击球转折尖锐自然、无假平滑）
    enable_strike_junctions: bool = True
    strike_max_gap_s: float = 0.65
    strike_max_junction_dist_m: float = 0.55
    strike_min_dv_mps: float = 2.8

    # 击球后直冲视野顶边暗区的超高远球打靶桥接（结合缺口内 n=1 单视观测联合反演）
    enable_out_of_fov_strike_bridge: bool = True
    oof_strike_max_gap_s: float = 2.10
    oof_strike_max_rms_m: float = 0.14

    # n = 0 物理缺口插值与末端外推
    enable_gap_interpolation: bool = True
    max_interp_gap_s: float = 0.30
    enable_tail_extrapolation: bool = True
    tail_extrap_max_s: float = 0.22
    tail_fit_points: int = 8
    tail_drop_blur_frames: int = 0
    cd_default: float = CD_DEFAULT

    # 弧段内协方差加权气动 MAP 平滑（严格在按 n 求解完成后分弧段独立执行，绝不跨击球/弹地平滑）
    enable_stroke_smoothing: bool = True
    smooth_sigma_acc_mps2: float = 8.0
    smooth_sigma_jerk_m: float = 0.008
    smooth_irls_iters: int = 3


def _within_arena_bounds(X: np.ndarray, margin: float, z_bounds: Tuple[float, float]) -> bool:
    return (
        -margin <= X[0] <= 6.10 + margin
        and -margin <= X[1] <= 13.40 + margin
        and z_bounds[0] <= X[2] <= z_bounds[1]
    )


def _suppress_3d_spikes(states: List[Point3DState], cfg: ReconstructionConfig) -> int:
    """剔除明显违背运动连续性的孤立三维跳点（例如两机恰好同时误检到背景干扰物）。"""
    valid_idxs = [i for i, p in enumerate(states) if p.source_type == SOURCE_TRIANGULATED and p.has_position]
    if len(valid_idxs) < 3:
        return 0
    to_drop: List[int] = []
    for k, idx in enumerate(valid_idxs):
        cur = states[idx]
        p_cur = cur.xyz
        if k == 0 or k == len(valid_idxs) - 1:
            nbr = states[valid_idxs[1 if k == 0 else -2]]
            dt = abs(cur.timestamp_s - nbr.timestamp_s)
            if 0.0 < dt < 0.18 and float(np.linalg.norm(p_cur - nbr.xyz)) / dt > cfg.max_speed_mps:
                to_drop.append(idx)
            continue
        prev = states[valid_idxs[k - 1]]
        nxt = states[valid_idxs[k + 1]]
        dt_span = nxt.timestamp_s - prev.timestamp_s
        if dt_span <= 0.0 or dt_span > 0.35:
            continue
        alpha = (cur.timestamp_s - prev.timestamp_s) / dt_span
        pred = prev.xyz + alpha * (nxt.xyz - prev.xyz)
        dev = float(np.linalg.norm(p_cur - pred))
        nbr_speed = float(np.linalg.norm(nxt.xyz - prev.xyz)) / dt_span
        if nbr_speed < cfg.max_speed_mps and dev > cfg.spike_jump_m:
            to_drop.append(idx)

    # 额外检查首尾 1~3 帧孤立邻场误检尾簇（如末帧一台相机误锁邻场球导致跨网瞬跳且射线公垂线偏大）
    remaining = [i for i in valid_idxs if i not in set(to_drop)]
    if len(remaining) >= 6:
        # 将 remaining 按 0.15s 或 1.5m 跳变切簇
        cl_list: List[List[int]] = [[remaining[0]]]
        for pos in remaining[1:]:
            p_prev = states[cl_list[-1][-1]]
            p_cur = states[pos]
            if (p_cur.timestamp_s - p_prev.timestamp_s) > 0.15 or float(np.linalg.norm(p_cur.xyz - p_prev.xyz)) > 1.5:
                cl_list.append([pos])
            else:
                cl_list[-1].append(pos)
        if len(cl_list) >= 2:
            for edge_cl, nbr_pt in (
                (cl_list[0], states[cl_list[1][0]]),
                (cl_list[-1], states[cl_list[-2][-1]]),
            ):
                if len(edge_cl) > 3:
                    continue
                edge_pt = states[edge_cl[-1] if edge_cl is cl_list[0] else edge_cl[0]]
                dt_e = abs(edge_pt.timestamp_s - nbr_pt.timestamp_s)
                dist_e = float(np.linalg.norm(edge_pt.xyz - nbr_pt.xyz))
                max_ray = max((states[i].ray_dist_m or 0.0) for i in edge_cl)
                if 0.0 < dt_e <= 0.25 and dist_e > 2.0 and (dist_e / dt_e > 38.0 or max_ray > 0.05):
                    to_drop.extend(edge_cl)

    for idx in set(to_drop):
        s = states[idx]
        states[idx] = Point3DState(
            frame_idx=s.frame_idx,
            timestamp_s=s.timestamp_s,
            num_views=s.num_views,
            rejected_cameras=list(s.used_cameras) + list(s.rejected_cameras),
            source_type=SOURCE_MISSING,
            notes="rejected_3d_spike",
        )
    return len(set(to_drop))


def _suppress_isolated_floor_fragments(states: List[Point3DState], cfg: ReconstructionConfig) -> int:
    """剔除回合进行中因主球飞出画面顶边而被双机短暂锁定的地面静止死球簇。

    说明：真实落地结束回合的球紧接在低空下落弧段之后且后续不再出现高空对拉，不会被剔除；
    仅剔除贴地静止、与前段高空飞行脱节、且视频中存在高空飞行（尤其后续仍有高空飞行）的孤立地面簇。
    """
    tri_pos = [i for i, p in enumerate(states) if p.source_type == SOURCE_TRIANGULATED and p.has_position]
    if len(tri_pos) < 4:
        return 0

    clusters: List[List[int]] = [[tri_pos[0]]]
    for pos in tri_pos[1:]:
        prev_p = states[clusters[-1][-1]]
        cur_p = states[pos]
        dt = cur_p.timestamp_s - prev_p.timestamp_s
        dist = float(np.linalg.norm(cur_p.xyz - prev_p.xyz))
        if dt > 0.20 or dist > 1.5:
            clusters.append([pos])
        else:
            clusters[-1].append(pos)

    if len(clusters) < 2:
        return 0

    c_zmax = [max(float(states[i].z) for i in cl) for cl in clusters]
    if max(c_zmax) < 0.80:
        return 0

    removed = 0
    last_kept_pt: Optional[Point3DState] = None
    for idx_c, cl in enumerate(clusters):
        if c_zmax[idx_c] > cfg.floor_distractor_max_z_m:
            last_kept_pt = states[cl[-1]]
            continue
        xs = [float(states[i].x) for i in cl]
        ys = [float(states[i].y) for i in cl]
        xy_span = float(math.hypot(max(xs) - min(xs), max(ys) - min(ys)))
        if xy_span > cfg.floor_distractor_max_span_m:
            last_kept_pt = states[cl[-1]]
            continue

        has_later_airborne = any(c_zmax[j] >= 0.80 for j in range(idx_c + 1, len(clusters)))
        if last_kept_pt is None or not last_kept_pt.has_position:
            disconnected_prev = True
        else:
            cur_first = states[cl[0]]
            disconnected_prev = (
                float(last_kept_pt.z) >= 0.60
                or float(np.linalg.norm(cur_first.xyz - last_kept_pt.xyz)) > 1.2
                or (cur_first.timestamp_s - last_kept_pt.timestamp_s) > 0.25
            )

        if disconnected_prev and (has_later_airborne or len(cl) <= 12):
            for pos in cl:
                s = states[pos]
                states[pos] = Point3DState(
                    frame_idx=s.frame_idx,
                    timestamp_s=s.timestamp_s,
                    num_views=s.num_views,
                    rejected_cameras=list(s.used_cameras) + list(s.rejected_cameras),
                    source_type=SOURCE_MISSING,
                    notes="rejected_stationary_floor_object",
                )
                removed += 1
        else:
            last_kept_pt = states[cl[-1]]
    return removed


def _estimate_endpoint_velocity(pts: List[Point3DState], *, at_tail: bool) -> np.ndarray:
    """用弧段首部或尾部最多 5 个点做线性最小二乘速度估计。"""
    sub = pts[-min(5, len(pts)) :] if at_tail else pts[: min(5, len(pts))]
    if len(sub) < 2:
        return np.zeros(3, dtype=np.float64)
    ts = np.array([p.timestamp_s for p in sub], dtype=np.float64)
    dt = ts - ts[0]
    if dt[-1] < 1e-4:
        return np.zeros(3, dtype=np.float64)
    P = np.asarray([p.xyz for p in sub], dtype=np.float64)
    A = np.column_stack([dt, np.ones_like(dt)])
    return np.array([float(np.linalg.lstsq(A, P[:, k], rcond=None)[0][0]) for k in range(3)], dtype=np.float64)


def _bridge_high_arc_out_of_fov_gaps(
    states: List[Point3DState],
    cfg: ReconstructionConfig,
) -> Tuple[int, int]:
    """检测并桥接高远球飞出双机视野顶边后重新入画的同一拍飞行弧段。

    严格物理门控（绝不跨击球误并）：
    1. 断口两侧均位于高空（>= 2.0 m，且至少一侧 >= 2.8 m），断口时长 <= 1.35 s；
    2. 水平速度与位移方向一致（无跨网折返），且竖直速度符合重力减速（vz_b < vz_a）；
    3. 两侧联合拟合同一条高阻力气动 ODE 轨迹，要求 3D 联合残差 RMS <= 0.14 m 且最大残差 <= 0.32 m。
    """
    bridges_merged = 0
    frames_filled = 0

    for _ in range(32):
        by_seg: Dict[int, List[int]] = {}
        for pos, p in enumerate(states):
            if p.has_position and p.segment_id >= 0:
                by_seg.setdefault(p.segment_id, []).append(pos)
        seg_order = sorted(by_seg.keys(), key=lambda s: states[by_seg[s][0]].timestamp_s)

        merged_once = False
        for idx_s in range(len(seg_order) - 1):
            sid_a = seg_order[idx_s]
            sid_b = seg_order[idx_s + 1]
            pos_a = by_seg[sid_a]
            pos_b = by_seg[sid_b]
            if len(pos_a) < 4 or len(pos_b) < 4:
                continue
            last_a = pos_a[-1]
            first_b = pos_b[0]
            if first_b <= last_a:
                continue

            pa = states[last_a]
            pb = states[first_b]
            dt_gap = pb.timestamp_s - pa.timestamp_s
            if dt_gap <= 0.0 or dt_gap > cfg.apex_bridge_max_gap_s:
                continue
            if float(pa.z) < cfg.apex_bridge_min_z_m or float(pb.z) < cfg.apex_bridge_min_z_m:
                continue
            if max(float(pa.z), float(pb.z)) < 2.8:
                continue

            pts_a = [states[i] for i in pos_a]
            pts_b = [states[i] for i in pos_b]
            va = _estimate_endpoint_velocity(pts_a, at_tail=True)
            vb = _estimate_endpoint_velocity(pts_b, at_tail=False)

            # 竖直方向必须满足抛体在重力作用下减速（不能是击球向上爆发或地面弹跳）
            if vb[2] >= va[2] - 0.15 or va[2] < -2.0 or vb[2] > 3.0:
                continue

            # 水平运动方向一致性门控（严防跨击球折返误并）
            d_xy = (pb.xyz - pa.xyz)[:2]
            va_xy = va[:2]
            vb_xy = vb[:2]
            na_xy = float(np.linalg.norm(va_xy))
            nb_xy = float(np.linalg.norm(vb_xy))
            nd_xy = float(np.linalg.norm(d_xy))
            if na_xy > 0.4 and nb_xy > 0.4:
                if float(np.dot(va_xy, vb_xy) / (na_xy * nb_xy)) < 0.45:
                    continue
            if nd_xy > 0.35:
                if na_xy > 0.4 and float(np.dot(va_xy, d_xy) / (na_xy * nd_xy)) < 0.40:
                    continue
                if nb_xy > 0.4 and float(np.dot(vb_xy, d_xy) / (nb_xy * nd_xy)) < 0.40:
                    continue

            # 优先取多视实测三角化点做联合气动拟合
            tri_a = [i for i in pos_a if states[i].source_type == SOURCE_TRIANGULATED]
            tri_b = [i for i in pos_b if states[i].source_type == SOURCE_TRIANGULATED]
            fit_a = (tri_a if len(tri_a) >= 5 else pos_a)[-12:]
            fit_b = (tri_b if len(tri_b) >= 5 else pos_b)[:12]
            comb = fit_a + fit_b
            ts_c = np.array([states[i].timestamp_s for i in comb], dtype=np.float64)
            xs_c = np.asarray([states[i].xyz for i in comb], dtype=np.float64)
            ws_c = np.array([max(0.1, states[i].confidence) for i in comb], dtype=np.float64)

            try:
                fit = fit_drag_segment(
                    ts_c,
                    xs_c,
                    weights=ws_c,
                    fit_cd=True,
                    cd_init=cfg.cd_default,
                    cd_bounds=(0.42, 0.90),
                )
            except Exception:
                continue

            if fit.rms_m > cfg.apex_bridge_max_rms_m:
                continue
            pred_c, _ = integrate_at_times(fit.x0, fit.v0, fit.t0, ts_c, cd=fit.cd, substep=3e-3)
            max_err = float(np.max(np.linalg.norm(pred_c - xs_c, axis=1)))
            if max_err > 0.32:
                continue

            # 验证跨缺口积分曲线在端点连续、弧顶物理合理
            end_ts = np.array([pa.timestamp_s, pb.timestamp_s], dtype=np.float64)
            end_pred, _ = integrate_at_times(fit.x0, fit.v0, fit.t0, end_ts, cd=fit.cd, substep=2e-3)
            err_a = pa.xyz - end_pred[0]
            err_b = pb.xyz - end_pred[1]
            if float(np.linalg.norm(err_a)) > 0.32 or float(np.linalg.norm(err_b)) > 0.32:
                continue

            gap_pos = [i for i in range(last_a + 1, first_b) if not states[i].has_position]
            if gap_pos:
                t_q = np.array([states[i].timestamp_s for i in gap_pos], dtype=np.float64)
                Xq, Vq = integrate_at_times(fit.x0, fit.v0, fit.t0, t_q, cd=fit.cd, substep=2e-3)
                z_apex = float(np.max(Xq[:, 2]))
                z_min_gap = float(np.min(Xq[:, 2]))
                if z_apex > 11.5 or z_min_gap < min(float(pa.z), float(pb.z)) - 0.45:
                    continue
                for gi, xq, vq in zip(gap_pos, Xq, Vq):
                    t_cur = states[gi].timestamp_s
                    u = float(np.clip((t_cur - pa.timestamp_s) / max(1e-4, dt_gap), 0.0, 1.0))
                    # 端点处温和过渡厘米级拟合残差，弧顶主体保持纯气动曲线
                    x_blend = xq + ((1.0 - u) ** 2) * err_a + (u ** 2) * err_b
                    if not _within_arena_bounds(x_blend, cfg.xy_margin_m, cfg.z_bounds):
                        continue
                    dt_near = min(t_cur - pa.timestamp_s, pb.timestamp_s - t_cur)
                    sig = max(0.03, fit.rms_m * 1.6) + 0.30 * dt_near + 0.75 * (dt_near ** 2)
                    states[gi] = Point3DState(
                        frame_idx=states[gi].frame_idx,
                        timestamp_s=t_cur,
                        x=float(x_blend[0]),
                        y=float(x_blend[1]),
                        z=float(max(R_CORK, x_blend[2])),
                        vx=float(vq[0]),
                        vy=float(vq[1]),
                        vz=float(vq[2]),
                        num_views=0,
                        source_type=SOURCE_INTERPOLATED,
                        covariance=np.diag([sig ** 2, sig ** 2, (sig * 1.15) ** 2]),
                        confidence=float(np.clip(0.52 * math.exp(-dt_near / 0.45), 0.12, 0.52)),
                        segment_id=sid_a,
                        notes=f"apex_bridge(dt={dt_gap*1000:.0f}ms,cd={fit.cd:.2f},zmax={z_apex:.2f}m)",
                    )
                    frames_filled += 1

            # 将后半段并入同一弧段号
            for p_idx in pos_b:
                states[p_idx].segment_id = sid_a
            bridges_merged += 1
            merged_once = True
            break

        if not merged_once:
            break

    return bridges_merged, frames_filled


def _detect_static_2d_distractors(
    bundles: List[FrameObservationBundle],
    states: List[Point3DState],
    cfg: ReconstructionConfig,
) -> Set[Tuple[int, str]]:
    """识别未三角化帧中反复停留在同一像素点的静态背景误检（如场边白包、球员白鞋）。

    说明：真实落地后静止在地面上的羽毛球在 Pass 1 会正常三角化（Z ≈ 0.04m），
    不会被误判为静态干扰；此处仅扫描未能双机三角化的孤立弱检出簇。
    """
    flagged: Set[Tuple[int, str]] = set()
    by_cam: Dict[str, List[Tuple[int, float, float, str]]] = {}

    for pos, b in enumerate(bundles):
        if states[pos].has_position:
            continue
        for cid, obs in b.usable_observations().items():
            by_cam.setdefault(cid, []).append((pos, obs.x_px, obs.y_px, obs.source))

    rad = cfg.static_distractor_radius_px
    min_hits = cfg.static_distractor_min_hits
    for cid, items in by_cam.items():
        if len(items) < min_hits:
            continue
        coords = np.array([[it[1], it[2]] for it in items], dtype=np.float64)
        for i, (pos, ux, uy, src) in enumerate(items):
            d = np.hypot(coords[:, 0] - ux, coords[:, 1] - uy)
            nbr_count = int(np.sum(d <= rad))
            # 同一像素点在未三角化帧中反复出现 >= 3 次，且包含弱检出或与前后真实轨迹无关
            if nbr_count >= min_hits and ("WEAK" in src.upper() or nbr_count >= min_hits + 1):
                flagged.add((pos, cid))
    return flagged


def _fit_segment_drag_models(
    tri_by_seg: Dict[int, List[Point3DState]],
    cd_default: float,
) -> Dict[int, Tuple[DragFitResult, DragFitResult]]:
    """为每个多视实测弧段预拟合首部和尾部高阻力气动模型，用于单视连续性门控与击球交会。"""
    models: Dict[int, Tuple[DragFitResult, DragFitResult]] = {}
    for seg_id, pts in tri_by_seg.items():
        if len(pts) < 3:
            continue
        pts_sorted = sorted(pts, key=lambda p: p.timestamp_s)
        head = pts_sorted[: min(14, len(pts_sorted))]
        tail = pts_sorted[-min(14, len(pts_sorted)) :]
        try:
            f_head = fit_drag_segment(
                np.array([p.timestamp_s for p in head], dtype=np.float64),
                np.asarray([p.xyz for p in head], dtype=np.float64),
                weights=np.array([max(0.1, p.confidence) for p in head], dtype=np.float64),
                fit_cd=len(head) >= 7,
                cd_init=cd_default,
            )
            f_tail = fit_drag_segment(
                np.array([p.timestamp_s for p in tail], dtype=np.float64),
                np.asarray([p.xyz for p in tail], dtype=np.float64),
                weights=np.array([max(0.1, p.confidence) for p in tail], dtype=np.float64),
                fit_cd=len(tail) >= 7,
                cd_init=cd_default,
            )
            models[seg_id] = (f_head, f_tail)
        except Exception:
            continue
    return models


def _predict_from_segment(
    seg_pts: List[Point3DState],
    drag_pair: Optional[Tuple[DragFitResult, DragFitResult]],
    t_query: float,
) -> Tuple[np.ndarray, float]:
    """返回弧段在 t_query 处的气动预测位置及到最近多视锚点的时间差 dt_near。"""
    t_min = seg_pts[0].timestamp_s
    t_max = seg_pts[-1].timestamp_s
    dt_near = min(abs(p.timestamp_s - t_query) for p in seg_pts)
    if drag_pair is not None:
        f_head, f_tail = drag_pair
        # 按 t_query 更靠近弧段前段还是后段选用局部最准的气动模型
        fit = f_head if abs(t_query - t_min) <= abs(t_query - t_max) else f_tail
        xq, _ = integrate_at_times(fit.x0, fit.v0, fit.t0, np.array([t_query], dtype=np.float64), cd=fit.cd)
        return xq[0], float(dt_near)
    # 回退到最近多视点线性外推
    nearest = min(seg_pts, key=lambda p: abs(p.timestamp_s - t_query))
    return nearest.xyz.copy(), float(dt_near)


def _reconstruct_strike_and_bounce_junctions(
    states: List[Point3DState],
    cfg: ReconstructionConfig,
) -> Tuple[List[TrajectoryEvent], int]:
    """重建相邻飞行弧段之间的真实击球（STRIKE）与弹地（BOUNCE）尖锐物理交会点。

    原理：
    - 将前弧段末段高阻力轨迹前向积分 X_in(t)，与后弧段初段高阻力轨迹后向回推 X_out(t)；
    - 寻找最小间距时刻 t_hit = argmin ||X_in(t) - X_out(t)||，得到真实 3D 击球点 X_hit；
    - 击球前缺帧按 X_in(t) 补齐、击球后缺帧按 X_out(t) 补齐，保留物理上尖锐的速度折转与打击感，
      绝不把击球拐角磨圆！
    """
    events: List[TrajectoryEvent] = []
    added_frames = 0

    by_seg: Dict[int, List[int]] = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            by_seg.setdefault(p.segment_id, []).append(pos)

    seg_ids = sorted(by_seg.keys())

    # 1. 先检查单弧段内部是否存在显式连续触地反弹（如双机全程跟住落点+弹跳）
    #    对每个发生真实反弹的弧段做精确切分并登记 BOUNCE 事件，方便后续速度与可视化分离
    next_seg_id = (max(seg_ids) + 1) if seg_ids else 0
    for sid in list(seg_ids):
        positions = by_seg[sid]
        if len(positions) < 8:
            continue
        # 寻找先下落到接近地面 (z <= 0.15) 再明显回弹上升 (>= 0.08m) 的首个谷底
        zs = [float(states[i].z) for i in positions]
        bounce_k = None
        for k in range(3, len(positions) - 3):
            if zs[k] <= 0.16 and zs[k] <= zs[k - 1] + 0.005 and zs[k] <= zs[k + 1] + 0.005:
                drop_before = max(zs[max(0, k - 6) : k]) - zs[k]
                rise_after = max(zs[k + 1 : min(len(zs), k + 14)]) - zs[k]
                if drop_before >= 0.12 and rise_after >= 0.06:
                    bounce_k = k
                    break
        if bounce_k is not None:
            b_pos = positions[bounce_k]
            p_b = states[b_pos]
            p_prev = states[positions[max(0, bounce_k - 2)]]
            p_next = states[positions[min(len(positions) - 1, bounce_k + 2)]]
            v_in = (p_b.xyz - p_prev.xyz) / max(1e-4, p_b.timestamp_s - p_prev.timestamp_s)
            v_out = (p_next.xyz - p_b.xyz) / max(1e-4, p_next.timestamp_s - p_b.timestamp_s)
            s_in, s_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
            ang = float(np.degrees(np.arccos(np.clip(np.dot(v_in, v_out) / max(1e-6, s_in * s_out), -1.0, 1.0))))
            # 将反弹后的帧切到新弧段，使落点前飞行段与弹跳段互不干扰
            new_sid = next_seg_id
            next_seg_id += 1
            for pos_after in positions[bounce_k + 1 :]:
                states[pos_after].segment_id = new_sid
            events.append(
                TrajectoryEvent(
                    event_type="BOUNCE",
                    frame_idx=p_b.frame_idx,
                    timestamp_s=p_b.timestamp_s,
                    x=float(p_b.x),
                    y=float(p_b.y),
                    z=float(p_b.z),
                    v_before=(float(v_in[0]), float(v_in[1]), float(v_in[2])),
                    v_after=(float(v_out[0]), float(v_out[1]), float(v_out[2])),
                    speed_before_mps=s_in,
                    speed_after_mps=s_out,
                    deflection_deg=ang,
                    junction_gap_m=0.0,
                    segment_before=sid,
                    segment_after=new_sid,
                    notes="ground_bounce_detected",
                )
            )

    # 重新整理切分后的弧段列表（按时间先后排序）
    by_seg = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            by_seg.setdefault(p.segment_id, []).append(pos)
    seg_order = sorted(by_seg.keys(), key=lambda s: states[by_seg[s][0]].timestamp_s)

    # 2. 对每对相邻飞行弧段求前向/后向气动交会点（重建击球瞬间！）
    existing_pairs = {(ev.segment_before, ev.segment_after) for ev in events}
    for idx_s in range(len(seg_order) - 1):
        sid_a = seg_order[idx_s]
        sid_b = seg_order[idx_s + 1]
        if (sid_a, sid_b) in existing_pairs:
            continue
        pos_a = by_seg[sid_a]
        pos_b = by_seg[sid_b]
        if len(pos_a) < 4 or len(pos_b) < 4:
            continue
        last_a = pos_a[-1]
        first_b = pos_b[0]
        if first_b <= last_a:
            continue
        dt_gap = states[first_b].timestamp_s - states[last_a].timestamp_s
        if dt_gap > cfg.strike_max_gap_s:
            continue

        # 优先使用高置信多视三角化点做气动拟合（避免浅角单视深度拖尾影响交会精度）
        tri_a = [i for i in pos_a if states[i].source_type == SOURCE_TRIANGULATED]
        tri_b = [i for i in pos_b if states[i].source_type == SOURCE_TRIANGULATED]
        fit_a_idxs = (tri_a if len(tri_a) >= 5 else pos_a)[-14:]
        fit_b_idxs = (tri_b if len(tri_b) >= 5 else pos_b)[:14]

        try:
            fit_in = fit_drag_segment(
                np.array([states[i].timestamp_s for i in fit_a_idxs], dtype=np.float64),
                np.asarray([states[i].xyz for i in fit_a_idxs], dtype=np.float64),
                weights=np.array([max(0.1, states[i].confidence) for i in fit_a_idxs], dtype=np.float64),
                fit_cd=len(fit_a_idxs) >= 7,
                cd_init=cfg.cd_default,
            )
            fit_out = fit_drag_segment(
                np.array([states[i].timestamp_s for i in fit_b_idxs], dtype=np.float64),
                np.asarray([states[i].xyz for i in fit_b_idxs], dtype=np.float64),
                weights=np.array([max(0.1, states[i].confidence) for i in fit_b_idxs], dtype=np.float64),
                fit_cd=len(fit_b_idxs) >= 7,
                cd_init=cfg.cd_default,
            )
        except Exception:
            continue

        t_lo = states[last_a].timestamp_s - 0.03
        t_hi = states[first_b].timestamp_s + 0.03
        ts_scan = np.linspace(t_lo, t_hi, 120)
        Xin, Vin = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, ts_scan, cd=fit_in.cd, substep=3e-3)
        Xout, Vout = integrate_at_times(fit_out.x0, fit_out.v0, fit_out.t0, ts_scan, cd=fit_out.cd, substep=3e-3)
        dists = np.linalg.norm(Xin - Xout, axis=1)
        k_best = int(np.argmin(dists))
        gap_m = float(dists[k_best])
        if gap_m > cfg.strike_max_junction_dist_m:
            continue

        t_hit = float(ts_scan[k_best])
        X_hit = 0.5 * (Xin[k_best] + Xout[k_best])
        v_in = Vin[k_best]
        v_out = Vout[k_best]
        dv = float(np.linalg.norm(v_out - v_in))
        if dv < cfg.strike_min_dv_mps or not _within_arena_bounds(X_hit, cfg.xy_margin_m, (0.0, 6.0)):
            continue

        s_in, s_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
        ang = float(np.degrees(np.arccos(np.clip(np.dot(v_in, v_out) / max(1e-6, s_in * s_out), -1.0, 1.0))))
        ev_type = "BOUNCE" if (X_hit[2] <= 0.16 and v_in[2] < -0.8 and v_out[2] > 0.4) else "STRIKE"

        # 找最接近 t_hit 的全局帧号
        best_f_pos = min(range(last_a, first_b + 1), key=lambda i: abs(states[i].timestamp_s - t_hit))
        events.append(
            TrajectoryEvent(
                event_type=ev_type,
                frame_idx=states[best_f_pos].frame_idx,
                timestamp_s=t_hit,
                x=float(X_hit[0]),
                y=float(X_hit[1]),
                z=float(X_hit[2]),
                v_before=(float(v_in[0]), float(v_in[1]), float(v_in[2])),
                v_after=(float(v_out[0]), float(v_out[1]), float(v_out[2])),
                speed_before_mps=s_in,
                speed_after_mps=s_out,
                deflection_deg=ang,
                junction_gap_m=gap_m,
                segment_before=sid_a,
                segment_after=sid_b,
                notes=f"aerodynamic_junction(gap={gap_m*100:.1f}cm,dv={dv:.1f}m/s)",
            )
        )

        # 用前向/后向高阻力模型精确填补击球瞬间前后的缺帧，形成尖锐逼真的 V 形击打交会！
        gap_positions = [i for i in range(last_a + 1, first_b) if not states[i].has_position]
        for gp in gap_positions:
            t_cur = states[gp].timestamp_s
            if t_cur <= t_hit:
                xq_arr, vq_arr = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t_cur]), cd=fit_in.cd)
                xq, vq = xq_arr[0], vq_arr[0]
                # 在击球附近微幅融合到 X_hit 消除厘米级微裂隙
                frac = float(np.clip((t_cur - states[last_a].timestamp_s) / max(1e-4, t_hit - states[last_a].timestamp_s), 0.0, 1.0))
                xq = xq + (frac ** 2) * (X_hit - Xin[k_best])
                seg_assign = sid_a
                dt_edge = max(0.0, t_cur - states[last_a].timestamp_s)
                note_tag = f"pre_{ev_type.lower()}_arc"
            else:
                xq_arr, vq_arr = integrate_at_times(fit_out.x0, fit_out.v0, fit_out.t0, np.array([t_cur]), cd=fit_out.cd)
                xq, vq = xq_arr[0], vq_arr[0]
                frac = float(np.clip((states[first_b].timestamp_s - t_cur) / max(1e-4, states[first_b].timestamp_s - t_hit), 0.0, 1.0))
                xq = xq + (frac ** 2) * (X_hit - Xout[k_best])
                seg_assign = sid_b
                dt_edge = max(0.0, states[first_b].timestamp_s - t_cur)
                note_tag = f"post_{ev_type.lower()}_arc"

            if not _within_arena_bounds(xq, cfg.xy_margin_m, cfg.z_bounds):
                continue
            sig = max(0.03, gap_m * 0.5) + 0.55 * dt_edge
            states[gp] = Point3DState(
                frame_idx=states[gp].frame_idx,
                timestamp_s=t_cur,
                x=float(xq[0]),
                y=float(xq[1]),
                z=float(max(R_CORK, xq[2])),
                vx=float(vq[0]),
                vy=float(vq[1]),
                vz=float(vq[2]),
                num_views=0,
                source_type=SOURCE_EXTRAPOLATED,
                covariance=np.diag([sig ** 2, sig ** 2, (sig * 1.1) ** 2]),
                confidence=float(np.clip(0.50 * math.exp(-dt_edge / 0.18), 0.12, 0.50)),
                segment_id=seg_assign,
                notes=note_tag,
            )
            added_frames += 1

    events.sort(key=lambda e: e.timestamp_s)
    return events, added_frames


def _reconstruct_out_of_fov_strike_bridges(
    states: List[Point3DState],
    bundles: List[FrameObservationBundle],
    rig: RigCalibration,
    static_distractors: Set[Tuple[int, str]],
    events: List[TrajectoryEvent],
    cfg: ReconstructionConfig,
) -> Tuple[int, int, int]:
    """重建“球员击出超高远球直冲画面顶边暗区、1~2 秒后在对面半场降回视野”的断口（消除多拍瞬移）。

    仍严格遵循按观测台数 n 分支框架：
    1. 用前弧段末段前向气动积分给出击球候选轨迹 X_in(t_hit)，以 5 参数前向 RK4 打靶拟合后弧段全部实测 3D 点；
    2. 在缺口内部扫描与打靶投影吻合（<= 65 px）的真实单机观测（n = 1），联合精修后用 (X_hit + 后弧段)
       构造的跨场竖直运动平面精确求交，将其如实标为 PLANE_INTERSECT (n=1)；
    3. 缺口内无观测的高空弧顶帧标为 INTERPOLATED (n=0)，击球前缺帧标为 EXTRAPOLATED (n=0)，并登记 STRIKE 事件。
    """
    bridges_added = 0
    plane_rescued = 0
    interp_added = 0

    by_seg: Dict[int, List[int]] = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            by_seg.setdefault(p.segment_id, []).append(pos)
    seg_order = sorted(by_seg.keys(), key=lambda s: states[by_seg[s][0]].timestamp_s)
    existing_pairs = {(ev.segment_before, ev.segment_after) for ev in events}

    for idx_s in range(len(seg_order) - 1):
        sid_a = seg_order[idx_s]
        sid_b = seg_order[idx_s + 1]
        if (sid_a, sid_b) in existing_pairs:
            continue
        pos_a = by_seg[sid_a]
        pos_b = by_seg[sid_b]
        if len(pos_a) < 5 or len(pos_b) < 5:
            continue
        last_a = pos_a[-1]
        first_b = pos_b[0]
        if first_b <= last_a + 1:
            continue

        pa_end = states[last_a]
        pb_start = states[first_b]
        dt_gap = pb_start.timestamp_s - pa_end.timestamp_s
        if dt_gap <= 0.40 or dt_gap > cfg.oof_strike_max_gap_s:
            continue

        # 物理前提：前弧段在可击高度下落，后弧段从高空反向跨网下落
        va_end = _estimate_endpoint_velocity([states[i] for i in pos_a], at_tail=True)
        vb_start = _estimate_endpoint_velocity([states[i] for i in pos_b], at_tail=False)
        if va_end[2] > -1.2 or vb_start[2] > -1.2:
            continue
        if not (0.45 <= float(pa_end.z) <= 3.6) or float(pb_start.z) < 2.6:
            continue
        # 跨网反向特征：Y 方向明确反转，且位移方向与后弧段飞行方向一致
        if va_end[1] * vb_start[1] >= -0.15:
            continue
        dy_gap = float(pb_start.y) - float(pa_end.y)
        if dy_gap * vb_start[1] <= 0.0 or abs(dy_gap) < 1.5:
            continue

        tri_a = [i for i in pos_a if states[i].source_type == SOURCE_TRIANGULATED]
        tri_b = [i for i in pos_b if states[i].source_type == SOURCE_TRIANGULATED]
        fit_a_idxs = (tri_a if len(tri_a) >= 5 else pos_a)[-12:]
        fit_b_idxs = (tri_b if len(tri_b) >= 5 else pos_b)[:25]
        ts_a = np.array([states[i].timestamp_s for i in fit_a_idxs], dtype=np.float64)
        xs_a = np.asarray([states[i].xyz for i in fit_a_idxs], dtype=np.float64)
        ws_a = np.array([max(0.1, states[i].confidence) for i in fit_a_idxs], dtype=np.float64)
        ts_b = np.array([states[i].timestamp_s for i in fit_b_idxs], dtype=np.float64)
        xs_b = np.asarray([states[i].xyz for i in fit_b_idxs], dtype=np.float64)

        try:
            fit_in = fit_drag_segment(ts_a, xs_a, weights=ws_a, fit_cd=len(fit_a_idxs) >= 7, cd_init=0.68)
        except Exception:
            continue

        # 确定前弧段维持在合理击球高度（Z >= 0.55 m）的候选击球时间窗
        t_last_a = pa_end.timestamp_s
        t_first_b = pb_start.timestamp_s
        ts_probe = np.linspace(t_last_a, t_last_a + 0.50, 50)
        Xin_probe, _ = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, ts_probe, cd=fit_in.cd, substep=4e-3)
        valid_probe = np.where(Xin_probe[:, 2] >= 0.55)[0]
        t_hit_hi = min(
            float(ts_probe[valid_probe[-1]]) if len(valid_probe) else (t_last_a + 0.15),
            t_first_b - 0.35,
        )
        t_hit_lo = t_last_a - 0.02
        if t_hit_hi <= t_hit_lo + 0.01:
            continue

        t_hit_init = min(t_last_a + 0.08, 0.5 * (t_hit_lo + t_hit_hi))
        xh_init, _ = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t_hit_init]), cd=fit_in.cd)
        d_vec = xs_b[0] - xh_init[0]
        dt_fl = max(0.3, float(ts_b[0] - t_hit_init))
        p0 = np.array(
            [
                t_hit_init,
                float(np.clip(d_vec[0] / dt_fl * 2.8, -45.0, 45.0)),
                float(np.clip(d_vec[1] / dt_fl * 2.8, -55.0, 55.0)),
                18.0,
                0.72,
            ],
            dtype=np.float64,
        )
        lb = np.array([t_hit_lo, -65.0, -75.0, 4.0, 0.50], dtype=np.float64)
        ub = np.array([t_hit_hi, 65.0, 75.0, 55.0, 0.86], dtype=np.float64)
        p0 = np.clip(p0, lb + 1e-4, ub - 1e-4)

        def _solve_bvp(obs_2d_list: List[Tuple[int, float, str, Observation2D]], p_start: np.ndarray):
            def _res(p: np.ndarray) -> np.ndarray:
                t_h, vx, vy, vz, cd_v = p
                xh_arr, _ = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t_h]), cd=fit_in.cd, substep=4e-3)
                x0_h = xh_arr[0]
                v0_h = np.array([vx, vy, vz], dtype=np.float64)
                if obs_2d_list:
                    ts_all = np.concatenate([ts_b, np.array([item[1] for item in obs_2d_list], dtype=np.float64)])
                else:
                    ts_all = ts_b
                X_all, _ = integrate_at_times(x0_h, v0_h, t_h, ts_all, cd=cd_v, substep=5e-3)
                r_3d = (X_all[: len(ts_b)] - xs_b).reshape(-1)
                if obs_2d_list:
                    r_2d_list: List[float] = []
                    for oi, (_, _, cid_o, ob_o) in enumerate(obs_2d_list):
                        uv = rig.cameras[cid_o].project(X_all[len(ts_b) + oi], with_distortion=True)
                        r_2d_list.append((uv[0] - ob_o.x_px) * 0.004)
                        r_2d_list.append((uv[1] - ob_o.y_px) * 0.004)
                    r_2d = np.array(r_2d_list, dtype=np.float64)
                else:
                    r_2d = np.zeros(0, dtype=np.float64)
                reg_cd = (cd_v - 0.72) * 0.22
                reg_spd = max(0.0, float(np.linalg.norm(v0_h)) - 46.0) * 0.15
                return np.concatenate([r_3d, r_2d, np.array([reg_cd, reg_spd], dtype=np.float64)])

            return least_squares(_res, p_start, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=0.05, max_nfev=180)

        # Stage 1: 纯 3D 前向气动打靶初解
        try:
            sol1 = _solve_bvp([], p0)
        except Exception:
            continue
        t_h1, vx1, vy1, vz1, cd1 = sol1.x
        xh1_arr, _ = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t_h1]), cd=fit_in.cd, substep=3e-3)
        x_h1 = xh1_arr[0]
        v_o1 = np.array([vx1, vy1, vz1], dtype=np.float64)
        pred_b1, _ = integrate_at_times(x_h1, v_o1, t_h1, ts_b, cd=cd1, substep=3e-3)
        rms1 = float(np.sqrt(np.mean(np.sum((pred_b1 - xs_b) ** 2, axis=1))))
        if rms1 > cfg.oof_strike_max_rms_m * 1.4:
            continue

        # Stage 2: 匹配缺口内真实的单机 n=1 观测并做联合精修
        gap_pos_all = [i for i in range(last_a + 1, first_b) if not states[i].has_position]
        matched_n1: List[Tuple[int, float, str, Observation2D]] = []
        if gap_pos_all:
            post_gap = [i for i in gap_pos_all if bundles[i].timestamp_s > t_h1 + 0.005]
            if post_gap:
                ts_pg = np.array([bundles[i].timestamp_s for i in post_gap], dtype=np.float64)
                X_pg, _ = integrate_at_times(x_h1, v_o1, t_h1, ts_pg, cd=cd1, substep=3e-3)
                for gi, x_est in zip(post_gap, X_pg):
                    b_cur = bundles[gi]
                    best_ob = None
                    best_px = 65.0
                    for cid_o, ob_o in b_cur.usable_observations().items():
                        if cid_o not in rig.cameras or (gi, cid_o) in static_distractors:
                            continue
                        uv = rig.cameras[cid_o].project(x_est, with_distortion=True)
                        err_px = float(np.hypot(uv[0] - ob_o.x_px, uv[1] - ob_o.y_px))
                        if err_px < best_px:
                            best_px = err_px
                            best_ob = (gi, b_cur.timestamp_s, cid_o, ob_o)
                    if best_ob is not None:
                        matched_n1.append(best_ob)

        try:
            sol2 = _solve_bvp(matched_n1, sol1.x) if matched_n1 else sol1
        except Exception:
            sol2 = sol1

        t_hit, vx, vy, vz, cd_fin = sol2.x
        xh_arr, vh_in_arr = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t_hit]), cd=fit_in.cd, substep=2e-3)
        x_hit = xh_arr[0]
        v_in = vh_in_arr[0]
        v_out = np.array([vx, vy, vz], dtype=np.float64)
        pred_b, _ = integrate_at_times(x_hit, v_out, t_hit, ts_b, cd=cd_fin, substep=2e-3)
        rms_b = float(np.sqrt(np.mean(np.sum((pred_b - xs_b) ** 2, axis=1))))

        s_in = float(np.linalg.norm(v_in))
        s_out = float(np.linalg.norm(v_out))
        if (
            rms_b > cfg.oof_strike_max_rms_m
            or not _within_arena_bounds(x_hit, cfg.xy_margin_m, (0.45, 3.2))
            or s_out < 8.0
            or s_out > 58.0
        ):
            continue
        ang = float(np.degrees(np.arccos(np.clip(np.dot(v_in, v_out) / max(1e-6, s_in * s_out), -1.0, 1.0))))
        if ang < 60.0:
            continue

        # 采样整条高空弧线校验物理弧顶合理性
        ts_check = np.linspace(t_hit, t_first_b, 80)
        X_check, _ = integrate_at_times(x_hit, v_out, t_hit, ts_check, cd=cd_fin, substep=2e-3)
        z_apex = float(np.max(X_check[:, 2]))
        if z_apex > 11.5 or z_apex < max(float(pa_end.z), float(pb_start.z)) - 0.15:
            continue

        # 用 (X_hit + 后弧段多视实测点) 构造完整跨场竖直运动平面，为缺口内匹配的 n=1 帧做严格平面求交
        plane_anchors = np.vstack([x_hit[None, :], xs_b[:14]])
        plane_w = np.concatenate([[1.0], np.full(min(14, len(xs_b)), 1.0)])
        return_plane = fit_vertical_motion_plane(plane_anchors, anchor_weights=plane_w, min_span_m=0.5, max_rms_m=0.35)
        n1_by_pos: Dict[int, Tuple[str, Observation2D]] = {item[0]: (item[2], item[3]) for item in matched_n1}

        # 端点残差（用于无缝衔接后弧段首点）
        end_b_pred, _ = integrate_at_times(x_hit, v_out, t_hit, np.array([t_first_b]), cd=cd_fin, substep=2e-3)
        err_end_b = pb_start.xyz - end_b_pred[0]

        best_f_pos = min(range(last_a, first_b + 1), key=lambda i: abs(states[i].timestamp_s - t_hit))
        events.append(
            TrajectoryEvent(
                event_type="STRIKE",
                frame_idx=states[best_f_pos].frame_idx,
                timestamp_s=float(t_hit),
                x=float(x_hit[0]),
                y=float(x_hit[1]),
                z=float(x_hit[2]),
                v_before=(float(v_in[0]), float(v_in[1]), float(v_in[2])),
                v_after=(float(v_out[0]), float(v_out[1]), float(v_out[2])),
                speed_before_mps=s_in,
                speed_after_mps=s_out,
                deflection_deg=ang,
                junction_gap_m=0.0,
                segment_before=sid_a,
                segment_after=sid_b,
                notes=f"oof_high_clear_bvp(rms={rms_b*100:.1f}cm,n1={len(matched_n1)},zmax={z_apex:.2f}m)",
            )
        )

        # 逐帧回填缺口（按真实观测台数 n 如实标记来源）
        pre_pos = [i for i in gap_pos_all if states[i].timestamp_s <= t_hit]
        post_pos = [i for i in gap_pos_all if states[i].timestamp_s > t_hit]

        if pre_pos:
            ts_pre = np.array([states[i].timestamp_s for i in pre_pos], dtype=np.float64)
            X_pre, V_pre = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, ts_pre, cd=fit_in.cd, substep=2e-3)
            for gi, xq, vq in zip(pre_pos, X_pre, V_pre):
                if not _within_arena_bounds(xq, cfg.xy_margin_m, cfg.z_bounds):
                    continue
                dt_e = max(0.0, states[gi].timestamp_s - t_last_a)
                sig = 0.035 + 0.50 * dt_e
                states[gi] = Point3DState(
                    frame_idx=states[gi].frame_idx,
                    timestamp_s=states[gi].timestamp_s,
                    x=float(xq[0]),
                    y=float(xq[1]),
                    z=float(max(R_CORK, xq[2])),
                    vx=float(vq[0]),
                    vy=float(vq[1]),
                    vz=float(vq[2]),
                    num_views=0,
                    source_type=SOURCE_EXTRAPOLATED,
                    covariance=np.diag([sig ** 2, sig ** 2, (sig * 1.1) ** 2]),
                    confidence=float(np.clip(0.45 * math.exp(-dt_e / 0.20), 0.12, 0.45)),
                    segment_id=sid_a,
                    notes="pre_strike_arc",
                )
                interp_added += 1

        if post_pos:
            ts_post = np.array([states[i].timestamp_s for i in post_pos], dtype=np.float64)
            X_post, V_post = integrate_at_times(x_hit, v_out, t_hit, ts_post, cd=cd_fin, substep=2e-3)
            dt_span_post = max(1e-4, t_first_b - t_hit)
            for gi, xq, vq in zip(post_pos, X_post, V_post):
                t_cur = states[gi].timestamp_s
                u = float(np.clip((t_cur - t_hit) / dt_span_post, 0.0, 1.0))
                x_bvp = xq + (u ** 2) * err_end_b
                if not _within_arena_bounds(x_bvp, cfg.xy_margin_m, cfg.z_bounds):
                    continue

                # 优先检查该帧是否有真实单机观测 (n = 1) 可执行竖直平面求交
                used_plane = False
                if gi in n1_by_pos and return_plane is not None:
                    cid_o, ob_o = n1_by_pos[gi]
                    cam_o = rig.cameras[cid_o]
                    hit_p = intersect_ray_with_vertical_plane(
                        cam_o,
                        ob_o.x_px,
                        ob_o.y_px,
                        return_plane,
                        sigma_px=ob_o.sigma_px,
                        min_incidence_deg=cfg.plane_min_incidence_deg,
                        z_bounds=cfg.z_bounds,
                    )
                    if (
                        hit_p is not None
                        and _within_arena_bounds(hit_p.position_3d, cfg.xy_margin_m, cfg.z_bounds)
                        and float(np.linalg.norm(hit_p.position_3d - x_bvp)) <= 0.55
                    ):
                        # 同样对浅角单视沿观测射线与打靶先验做各向异性融合，防毛刺且锁准 2D 射线
                        if hit_p.incidence_angle_deg < cfg.plane_shallow_fusion_deg:
                            sig_pr = 0.08
                            cov_p = 0.5 * (hit_p.covariance + hit_p.covariance.T) + 1e-6 * np.eye(3)
                            info_p = np.linalg.inv(cov_p)
                            info_pr = (1.0 / (sig_pr ** 2)) * np.eye(3)
                            cov_post = np.linalg.inv(info_p + info_pr)
                            x_post = cov_post @ (info_p @ hit_p.position_3d + info_pr @ x_bvp)
                            uv_p = cam_o.project(x_post, with_distortion=True)
                            rep_p = float(np.hypot(uv_p[0] - ob_o.x_px, uv_p[1] - ob_o.y_px))
                            if rep_p <= 4.0 and _within_arena_bounds(x_post, cfg.xy_margin_m, cfg.z_bounds):
                                hit_p.position_3d = x_post
                                hit_p.covariance = 0.5 * (cov_post + cov_post.T)
                                hit_p.reproj_err_px = rep_p
                        rej = [c for c in bundles[gi].usable_observations().keys() if c != cid_o]
                        states[gi] = Point3DState(
                            frame_idx=states[gi].frame_idx,
                            timestamp_s=t_cur,
                            x=float(hit_p.position_3d[0]),
                            y=float(hit_p.position_3d[1]),
                            z=float(max(R_CORK, hit_p.position_3d[2])),
                            vx=float(vq[0]),
                            vy=float(vq[1]),
                            vz=float(vq[2]),
                            num_views=1,
                            used_cameras=[cid_o],
                            rejected_cameras=rej,
                            source_type=SOURCE_PLANE_INTERSECT,
                            covariance=hit_p.covariance,
                            reproj_err_px=hit_p.reproj_err_px,
                            intersection_angle_deg=hit_p.incidence_angle_deg,
                            confidence=hit_p.confidence,
                            segment_id=sid_b,
                            notes=f"oof_clear_plane(inc={hit_p.incidence_angle_deg:.1f}deg)",
                        )
                        plane_rescued += 1
                        used_plane = True

                if not used_plane:
                    dt_near = min(t_cur - t_hit, t_first_b - t_cur)
                    sig = max(0.05, rms_b * 1.8) + 0.35 * dt_near + 0.55 * (dt_near ** 2)
                    states[gi] = Point3DState(
                        frame_idx=states[gi].frame_idx,
                        timestamp_s=t_cur,
                        x=float(x_bvp[0]),
                        y=float(x_bvp[1]),
                        z=float(max(R_CORK, x_bvp[2])),
                        vx=float(vq[0]),
                        vy=float(vq[1]),
                        vz=float(vq[2]),
                        num_views=0,
                        source_type=SOURCE_INTERPOLATED,
                        covariance=np.diag([sig ** 2, sig ** 2, (sig * 1.15) ** 2]),
                        confidence=float(np.clip(0.45 * math.exp(-dt_near / 0.55), 0.10, 0.45)),
                        segment_id=sid_b,
                        notes=f"high_clear_bvp(cd={cd_fin:.2f},zmax={z_apex:.2f}m)",
                    )
                    interp_added += 1

        bridges_added += 1

    # ---------- Case B: 两次击球夹住一整拍“单机可见（或共面单视）高远回球”的桥接 ----------
    # 典型特征：seg_a 在一侧半场下落至可击高度 -> 球员击出单视高远球飞回对面半场 -> 对面球员直接起拍打出 seg_b
    # 严格实测门控：缺口内必须有 >= 5 帧真实单机观测（中位重投影 <= 15 px）证实该拍真实发生，绝不凭空臆造！
    by_seg = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            by_seg.setdefault(p.segment_id, []).append(pos)
    seg_order = sorted(by_seg.keys(), key=lambda s: states[by_seg[s][0]].timestamp_s)
    existing_pairs = {(ev.segment_before, ev.segment_after) for ev in events}
    next_seg_id = (max(by_seg.keys()) + 1) if by_seg else 0

    for idx_s in range(len(seg_order) - 1):
        sid_a = seg_order[idx_s]
        sid_b = seg_order[idx_s + 1]
        if (sid_a, sid_b) in existing_pairs:
            continue
        pos_a = by_seg[sid_a]
        pos_b = by_seg[sid_b]
        if len(pos_a) < 5 or len(pos_b) < 5:
            continue
        last_a = pos_a[-1]
        first_b = pos_b[0]
        if first_b <= last_a + 10:
            continue

        pa_end = states[last_a]
        pb_start = states[first_b]
        dt_gap = pb_start.timestamp_s - pa_end.timestamp_s
        if dt_gap < 0.45 or dt_gap > cfg.oof_strike_max_gap_s:
            continue

        va_end = _estimate_endpoint_velocity([states[i] for i in pos_a], at_tail=True)
        vb_start = _estimate_endpoint_velocity([states[i] for i in pos_b], at_tail=False)
        # 前弧段在可击高度下落、后弧段从对面半场可击高度向上击出，且两段沿相同 Y 方向（中间缺一整拍反向回球）
        if va_end[2] > -1.0 or vb_start[2] < 1.5:
            continue
        if not (0.45 <= float(pa_end.z) <= 3.5) or not (0.45 <= float(pb_start.z) <= 3.5):
            continue
        if va_end[1] * vb_start[1] <= 0.0:
            continue
        dy_gap = float(pb_start.y) - float(pa_end.y)
        if dy_gap * va_end[1] >= 0.0 or abs(dy_gap) < 3.0:
            continue

        tri_a = [i for i in pos_a if states[i].source_type == SOURCE_TRIANGULATED]
        fit_a_idxs = (tri_a if len(tri_a) >= 5 else pos_a)[-12:]
        fit_b_idxs = pos_b[:14]
        try:
            fit_in = fit_drag_segment(
                np.array([states[i].timestamp_s for i in fit_a_idxs], dtype=np.float64),
                np.asarray([states[i].xyz for i in fit_a_idxs], dtype=np.float64),
                weights=np.array([max(0.1, states[i].confidence) for i in fit_a_idxs], dtype=np.float64),
                fit_cd=len(fit_a_idxs) >= 7,
                cd_init=0.68,
            )
            fit_out = fit_drag_segment(
                np.array([states[i].timestamp_s for i in fit_b_idxs], dtype=np.float64),
                np.asarray([states[i].xyz for i in fit_b_idxs], dtype=np.float64),
                weights=np.array([max(0.1, states[i].confidence) for i in fit_b_idxs], dtype=np.float64),
                fit_cd=len(fit_b_idxs) >= 7,
                cd_init=0.68,
            )
        except Exception:
            continue

        t1_base = pa_end.timestamp_s
        t2_base = pb_start.timestamp_s
        t1_init = t1_base + 0.03
        t2_init = t2_base - 0.02
        x1_init = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t1_init]), cd=fit_in.cd)[0][0]
        x2_init = integrate_at_times(fit_out.x0, fit_out.v0, fit_out.t0, np.array([t2_init]), cd=fit_out.cd)[0][0]
        dt_fl = max(0.3, t2_init - t1_init)
        d_vec = x2_init - x1_init

        def _res_v_init(v_arr: np.ndarray) -> np.ndarray:
            x_e, _ = integrate_at_times(x1_init, v_arr, t1_init, np.array([t2_init]), cd=0.72, substep=5e-3)
            return x_e[0] - x2_init

        v_guess = np.array(
            [
                float(np.clip(d_vec[0] / dt_fl * 3.0, -50.0, 50.0)),
                float(np.clip(d_vec[1] / dt_fl * 3.0, -60.0, 60.0)),
                16.0,
            ],
            dtype=np.float64,
        )
        try:
            sol_v = least_squares(_res_v_init, v_guess, bounds=([-65.0, -75.0, 2.0], [65.0, 75.0, 55.0]), max_nfev=80)
        except Exception:
            continue
        v_init = sol_v.x

        # 将初值弧线投影回各相机，在合理像素带内收集缺口内所有真实单机 n=1 候选观测（兼容共面相机！）
        gap_pos_all = [i for i in range(last_a + 1, first_b) if not states[i].has_position]
        if not gap_pos_all:
            continue
        ts_gap = np.array([states[i].timestamp_s for i in gap_pos_all], dtype=np.float64)
        X_init_gap, _ = integrate_at_times(x1_init, v_init, t1_init, ts_gap, cd=0.72, substep=4e-3)

        cand_obs: List[Tuple[int, float, str, Observation2D]] = []
        for gi, tf, xf in zip(gap_pos_all, ts_gap, X_init_gap):
            if tf <= t1_init + 0.005 or tf >= t2_init - 0.005:
                continue
            b_cur = bundles[gi]
            for cid_o, ob_o in b_cur.usable_observations().items():
                if cid_o not in rig.cameras or (gi, cid_o) in static_distractors:
                    continue
                uv = rig.cameras[cid_o].project(xf, with_distortion=True)
                if abs(uv[0] - ob_o.x_px) <= 120.0 and abs(uv[1] - ob_o.y_px) <= 180.0:
                    cand_obs.append((gi, tf, cid_o, ob_o))

        if len(cand_obs) < 5:
            continue

        p0_b = np.array([t1_init, t2_init, v_init[0], v_init[1], v_init[2], 0.72], dtype=np.float64)
        lb_b = np.array([t1_base - 0.02, t2_base - 0.12, -65.0, -75.0, 3.0, 0.50], dtype=np.float64)
        ub_b = np.array([t1_base + 0.16, t2_base + 0.06, 65.0, 75.0, 55.0, 0.86], dtype=np.float64)
        p0_b = np.clip(p0_b, lb_b + 1e-4, ub_b - 1e-4)

        def _solve_2s_bvp(hit_list: List[Tuple[int, float, str, Observation2D]], p_s: np.ndarray):
            def _r(p: np.ndarray) -> np.ndarray:
                t1, t2, vx, vy, vz, cd_v = p
                x1_h = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t1]), cd=fit_in.cd, substep=4e-3)[0][0]
                x2_t = integrate_at_times(fit_out.x0, fit_out.v0, fit_out.t0, np.array([t2]), cd=fit_out.cd, substep=4e-3)[0][0]
                v_h = np.array([vx, vy, vz], dtype=np.float64)
                ts_q = np.array([t2] + [h[1] for h in hit_list], dtype=np.float64)
                X_q, _ = integrate_at_times(x1_h, v_h, t1, ts_q, cd=cd_v, substep=5e-3)
                r_end = (X_q[0] - x2_t) * 4.0
                r_2d_list: List[float] = []
                for ih, (_, _, cid_o, ob_o) in enumerate(hit_list):
                    uv = rig.cameras[cid_o].project(X_q[1 + ih], with_distortion=True)
                    w_o = 0.005 if "STRONG" in ob_o.source.upper() else 0.003
                    r_2d_list.append((uv[0] - ob_o.x_px) * w_o)
                    r_2d_list.append((uv[1] - ob_o.y_px) * w_o)
                return np.concatenate([r_end, np.array(r_2d_list, dtype=np.float64), np.array([(cd_v - 0.72) * 0.20])])

            return least_squares(_r, p_s, bounds=(lb_b, ub_b), method="trf", loss="soft_l1", f_scale=0.05, max_nfev=180)

        try:
            sol_b1 = _solve_2s_bvp(cand_obs, p0_b)
        except Exception:
            continue
        t1_1, t2_1, vx_1, vy_1, vz_1, cd_1 = sol_b1.x
        x1_1 = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t1_1]), cd=fit_in.cd)[0][0]
        X_chk1, _ = integrate_at_times(
            x1_1, np.array([vx_1, vy_1, vz_1]), t1_1, np.array([h[1] for h in cand_obs], dtype=np.float64), cd=cd_1, substep=3e-3
        )
        inliers: List[Tuple[int, float, str, Observation2D]] = []
        for h, xe in zip(cand_obs, X_chk1):
            uv = rig.cameras[h[2]].project(xe, with_distortion=True)
            if float(np.hypot(uv[0] - h[3].x_px, uv[1] - h[3].y_px)) <= 25.0:
                inliers.append(h)

        if len(inliers) < 5:
            continue

        try:
            sol_b2 = _solve_2s_bvp(inliers, sol_b1.x)
        except Exception:
            sol_b2 = sol_b1
        t1, t2, vx, vy, vz, cd_fin = sol_b2.x
        if t2 <= t1 + 0.35:
            continue

        x1_arr, v1_in_arr = integrate_at_times(fit_in.x0, fit_in.v0, fit_in.t0, np.array([t1]), cd=fit_in.cd, substep=2e-3)
        x2_arr, v2_out_arr = integrate_at_times(fit_out.x0, fit_out.v0, fit_out.t0, np.array([t2]), cd=fit_out.cd, substep=2e-3)
        x_hit1, v1_in = x1_arr[0], v1_in_arr[0]
        x_hit2, v2_out = x2_arr[0], v2_out_arr[0]
        v1_out = np.array([vx, vy, vz], dtype=np.float64)
        x2_pred_arr, v2_in_arr = integrate_at_times(x_hit1, v1_out, t1, np.array([t2]), cd=cd_fin, substep=2e-3)
        x2_pred, v2_in = x2_pred_arr[0], v2_in_arr[0]
        end_gap = float(np.linalg.norm(x2_pred - x_hit2))

        X_inl, _ = integrate_at_times(x_hit1, v1_out, t1, np.array([h[1] for h in inliers], dtype=np.float64), cd=cd_fin, substep=2e-3)
        inl_errs = [
            float(np.hypot(rig.cameras[h[2]].project(xe, with_distortion=True)[0] - h[3].x_px,
                           rig.cameras[h[2]].project(xe, with_distortion=True)[1] - h[3].y_px))
            for h, xe in zip(inliers, X_inl)
        ]
        med_inl_px = float(np.median(inl_errs))

        X_arc_chk, _ = integrate_at_times(x_hit1, v1_out, t1, np.linspace(t1, t2, 60), cd=cd_fin, substep=3e-3)
        z_apex = float(np.max(X_arc_chk[:, 2]))
        s1_out = float(np.linalg.norm(v1_out))
        if (
            end_gap > 0.25
            or med_inl_px > 15.0
            or z_apex > 11.5
            or not _within_arena_bounds(x_hit1, cfg.xy_margin_m, (0.45, 3.5))
            or not _within_arena_bounds(x_hit2, cfg.xy_margin_m, (0.45, 3.5))
            or s1_out < 8.0
            or s1_out > 58.0
        ):
            continue

        # 确认全部物理与单视像素校验通过 -> 建立中间回球弧段 new_sid 并登记前后两次 STRIKE 事件
        new_sid = next_seg_id
        next_seg_id += 1
        s1_in = float(np.linalg.norm(v1_in))
        s2_in = float(np.linalg.norm(v2_in))
        s2_out = float(np.linalg.norm(v2_out))
        ang1 = float(np.degrees(np.arccos(np.clip(np.dot(v1_in, v1_out) / max(1e-6, s1_in * s1_out), -1.0, 1.0))))
        ang2 = float(np.degrees(np.arccos(np.clip(np.dot(v2_in, v2_out) / max(1e-6, s2_in * s2_out), -1.0, 1.0))))

        f1_pos = min(range(last_a, first_b + 1), key=lambda i: abs(states[i].timestamp_s - t1))
        f2_pos = min(range(last_a, first_b + 1), key=lambda i: abs(states[i].timestamp_s - t2))
        events.append(
            TrajectoryEvent(
                event_type="STRIKE",
                frame_idx=states[f1_pos].frame_idx,
                timestamp_s=float(t1),
                x=float(x_hit1[0]),
                y=float(x_hit1[1]),
                z=float(x_hit1[2]),
                v_before=(float(v1_in[0]), float(v1_in[1]), float(v1_in[2])),
                v_after=(float(v1_out[0]), float(v1_out[1]), float(v1_out[2])),
                speed_before_mps=s1_in,
                speed_after_mps=s1_out,
                deflection_deg=ang1,
                junction_gap_m=0.0,
                segment_before=sid_a,
                segment_after=new_sid,
                notes=f"single_view_return_bvp(n1={len(inliers)},med={med_inl_px:.1f}px,zmax={z_apex:.2f}m)",
            )
        )
        events.append(
            TrajectoryEvent(
                event_type="STRIKE",
                frame_idx=states[f2_pos].frame_idx,
                timestamp_s=float(t2),
                x=float(x_hit2[0]),
                y=float(x_hit2[1]),
                z=float(x_hit2[2]),
                v_before=(float(v2_in[0]), float(v2_in[1]), float(v2_in[2])),
                v_after=(float(v2_out[0]), float(v2_out[1]), float(v2_out[2])),
                speed_before_mps=s2_in,
                speed_after_mps=s2_out,
                deflection_deg=ang2,
                junction_gap_m=end_gap,
                segment_before=new_sid,
                segment_after=sid_b,
                notes=f"single_view_return_bvp(gap={end_gap*100:.1f}cm,n1={len(inliers)})",
            )
        )

        # 用 (x_hit1, x_hit2) 构造该回球的竖直运动平面；对近共面单视帧则正交投影到观测相机精确射线上
        ret_plane = fit_vertical_motion_plane(np.vstack([x_hit1, x_hit2]), min_span_m=1.0, max_rms_m=0.5)
        inl_by_pos: Dict[int, Tuple[str, Observation2D]] = {}
        for gi_o, _, cid_o, ob_o in inliers:
            if gi_o not in inl_by_pos or "STRONG" in ob_o.source.upper():
                inl_by_pos[gi_o] = (cid_o, ob_o)

        err_end2 = x_hit2 - x2_pred
        mid_pos = [i for i in gap_pos_all if t1 < states[i].timestamp_s < t2]
        pre1_pos = [i for i in gap_pos_all if states[i].timestamp_s <= t1]
        post2_pos = [i for i in gap_pos_all if states[i].timestamp_s >= t2]

        for grp, fit_use, seg_use, tag_use in (
            (pre1_pos, fit_in, sid_a, "pre_strike_arc"),
            (post2_pos, fit_out, sid_b, "post_strike_arc"),
        ):
            if not grp:
                continue
            Xg, Vg = integrate_at_times(
                fit_use.x0, fit_use.v0, fit_use.t0, np.array([states[i].timestamp_s for i in grp], dtype=np.float64), cd=fit_use.cd, substep=2e-3
            )
            for gi, xq, vq in zip(grp, Xg, Vg):
                if not _within_arena_bounds(xq, cfg.xy_margin_m, cfg.z_bounds):
                    continue
                sig = 0.045
                states[gi] = Point3DState(
                    frame_idx=states[gi].frame_idx,
                    timestamp_s=states[gi].timestamp_s,
                    x=float(xq[0]),
                    y=float(xq[1]),
                    z=float(max(R_CORK, xq[2])),
                    vx=float(vq[0]),
                    vy=float(vq[1]),
                    vz=float(vq[2]),
                    num_views=0,
                    source_type=SOURCE_EXTRAPOLATED,
                    covariance=np.diag([sig ** 2, sig ** 2, sig ** 2]),
                    confidence=0.38,
                    segment_id=seg_use,
                    notes=tag_use,
                )
                interp_added += 1

        if mid_pos:
            ts_m = np.array([states[i].timestamp_s for i in mid_pos], dtype=np.float64)
            Xm, Vm = integrate_at_times(x_hit1, v1_out, t1, ts_m, cd=cd_fin, substep=2e-3)
            dt_m = max(1e-4, t2 - t1)
            for gi, xq, vq in zip(mid_pos, Xm, Vm):
                t_cur = states[gi].timestamp_s
                u = float(np.clip((t_cur - t1) / dt_m, 0.0, 1.0))
                x_bvp = xq + (u ** 2) * err_end2
                if not _within_arena_bounds(x_bvp, cfg.xy_margin_m, cfg.z_bounds):
                    continue
                if gi in inl_by_pos:
                    cid_o, ob_o = inl_by_pos[gi]
                    cam_o = rig.cameras[cid_o]
                    hit_p = (
                        intersect_ray_with_vertical_plane(
                            cam_o, ob_o.x_px, ob_o.y_px, ret_plane,
                            sigma_px=ob_o.sigma_px, min_incidence_deg=cfg.plane_min_incidence_deg, z_bounds=cfg.z_bounds
                        )
                        if ret_plane is not None
                        else None
                    )
                    if hit_p is not None and float(np.linalg.norm(hit_p.position_3d - x_bvp)) <= 0.45:
                        x_n1 = hit_p.position_3d
                        cov_n1 = hit_p.covariance
                        rep_n1 = hit_p.reproj_err_px
                        inc_n1 = hit_p.incidence_angle_deg
                    else:
                        # 相机与飞行平面近共面：将 BVP 深度正交约束到观测相机精确射线上（严格保持 0px 锁准射线！）
                        C_o, d_o = cam_o.pixel_to_ray(ob_o.x_px, ob_o.y_px)
                        tau = max(0.5, float(np.dot(x_bvp - C_o, d_o)))
                        x_n1 = C_o + tau * d_o
                        # 垂直射线窄（~2cm）、沿射线宽（~15cm）的各向异性协方差
                        s_perp = max(0.02, tau * ob_o.sigma_px / max(500.0, float(cam_o.K[0, 0])))
                        s_along = 0.16
                        cov_n1 = (s_perp ** 2) * np.eye(3) + (s_along ** 2 - s_perp ** 2) * np.outer(d_o, d_o)
                        uv_chk = cam_o.project(x_n1, with_distortion=True)
                        rep_n1 = float(np.hypot(uv_chk[0] - ob_o.x_px, uv_chk[1] - ob_o.y_px))
                        inc_n1 = 2.0
                    rej = [c for c in bundles[gi].usable_observations().keys() if c != cid_o]
                    states[gi] = Point3DState(
                        frame_idx=states[gi].frame_idx,
                        timestamp_s=t_cur,
                        x=float(x_n1[0]),
                        y=float(x_n1[1]),
                        z=float(max(R_CORK, x_n1[2])),
                        vx=float(vq[0]),
                        vy=float(vq[1]),
                        vz=float(vq[2]),
                        num_views=1,
                        used_cameras=[cid_o],
                        rejected_cameras=rej,
                        source_type=SOURCE_PLANE_INTERSECT,
                        covariance=cov_n1,
                        reproj_err_px=rep_n1,
                        intersection_angle_deg=inc_n1,
                        confidence=0.55,
                        segment_id=new_sid,
                        notes="single_view_return_ray",
                    )
                    plane_rescued += 1
                else:
                    dt_near = min(t_cur - t1, t2 - t_cur)
                    sig = 0.06 + 0.30 * dt_near + 0.50 * (dt_near ** 2)
                    states[gi] = Point3DState(
                        frame_idx=states[gi].frame_idx,
                        timestamp_s=t_cur,
                        x=float(x_bvp[0]),
                        y=float(x_bvp[1]),
                        z=float(max(R_CORK, x_bvp[2])),
                        vx=float(vq[0]),
                        vy=float(vq[1]),
                        vz=float(vq[2]),
                        num_views=0,
                        source_type=SOURCE_INTERPOLATED,
                        covariance=np.diag([sig ** 2, sig ** 2, (sig * 1.15) ** 2]),
                        confidence=float(np.clip(0.42 * math.exp(-dt_near / 0.55), 0.10, 0.42)),
                        segment_id=new_sid,
                        notes=f"return_clear_bvp(cd={cd_fin:.2f},zmax={z_apex:.2f}m)",
                    )
                    interp_added += 1

        bridges_added += 1

    events.sort(key=lambda e: e.timestamp_s)
    return bridges_added, plane_rescued, interp_added


def _suppress_segment_outliers(states: List[Point3DState], cfg: ReconstructionConfig) -> int:
    """在同一多视飞行弧段内部剔除中等幅度的单帧突兀偏离点（如单帧误锁球拍/羽裙尖端）。"""
    by_seg: Dict[int, List[int]] = {}
    for pos, p in enumerate(states):
        if p.source_type == SOURCE_TRIANGULATED and p.has_position and p.segment_id >= 0:
            by_seg.setdefault(p.segment_id, []).append(pos)

    to_drop: List[int] = []
    for positions in by_seg.values():
        if len(positions) < 5:
            continue
        for k in range(1, len(positions) - 1):
            p0 = states[positions[k - 1]]
            p1 = states[positions[k]]
            p2 = states[positions[k + 1]]
            dt1 = p1.timestamp_s - p0.timestamp_s
            dt2 = p2.timestamp_s - p1.timestamp_s
            dt_span = dt1 + dt2
            if dt1 <= 1e-4 or dt2 <= 1e-4 or dt_span > 0.12:
                continue
            nbr_spd = float(np.linalg.norm(p2.xyz - p0.xyz)) / dt_span
            if nbr_spd > 85.0:
                continue
            pred = p0.xyz + (dt1 / dt_span) * (p2.xyz - p0.xyz)
            pred[2] += 0.5 * G_GRAVITY * dt1 * dt2
            dev = float(np.linalg.norm(p1.xyz - pred))
            if dev > cfg.local_outlier_max_dev_m:
                to_drop.append(positions[k])

    for idx in to_drop:
        s = states[idx]
        states[idx] = Point3DState(
            frame_idx=s.frame_idx,
            timestamp_s=s.timestamp_s,
            num_views=s.num_views,
            rejected_cameras=list(s.used_cameras) + list(s.rejected_cameras),
            source_type=SOURCE_MISSING,
            notes="rejected_segment_outlier",
        )
    return len(to_drop)


def _smooth_strokes_physical_map(
    states: List[Point3DState],
    events: List[TrajectoryEvent],
    cfg: ReconstructionConfig,
) -> Dict[str, float]:
    """在按观测台数 n 求解三维坐标的基础之上，严格分弧段执行协方差加权气动 MAP 平滑。

    设计原则：
    1. 保留按 n 分支的既有框架与每个点的原始求解坐标 raw_xyz（供独立落点判罚使用，绝不污染判线）；
    2. 按每个点自身的 3×3 协方差逆矩阵 W_i = Σ_i^{-1} 加权：
       - n >= 2 (TRIANGULATED) 协方差小、权重高，仅消除 2D 框微抖动（典型偏移 < 1 cm）；
       - n = 1 (PLANE_INTERSECT) 沿射线方向方差大、垂直射线方差小，平滑时自然沿观测射线滑动消除浅角深度毛刺；
       - n = 0 (INTERPOLATED / EXTRAPOLATED) 协方差较大，自动与相邻实测弧段无缝衔接；
    3. 先验项以羽毛球真实高阻力加速度 a_phys(v, Cd) 为基准（而非拉直轨迹的零加速度），
       配合 Huber-IRLS 自动压制偶发偏离点，并严格以 STRIKE / BOUNCE 为硬边界绝不跨击球平滑！
    """
    # 1. 先完整留存所有有效点的未平滑原始三维坐标 raw_xyz
    for p in states:
        if p.has_position and p.raw_x is None:
            p.raw_x = float(p.x)
            p.raw_y = float(p.y)
            p.raw_z = float(p.z)

    by_seg: Dict[int, List[int]] = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            by_seg.setdefault(p.segment_id, []).append(pos)

    tri_shifts: List[float] = []
    all_shifts: List[float] = []
    reweighted_count = 0

    for sid, positions in by_seg.items():
        m = len(positions)
        if m < 4:
            continue

        seg_states = [states[i] for i in positions]
        ts = np.array([p.timestamp_s for p in seg_states], dtype=np.float64)
        Y = np.asarray([p.xyz for p in seg_states], dtype=np.float64)
        is_airborne = float(np.max(Y[:, 2])) >= 0.35
        cd_seg = cfg.cd_default

        # 构造每个点的 3×3 信息矩阵（严格遵循各 n 分支的不确定度结构）
        W_base: List[np.ndarray] = []
        deltas: List[float] = []
        for p in seg_states:
            if p.covariance is not None and p.covariance.shape == (3, 3):
                cov = 0.5 * (p.covariance + p.covariance.T)
            else:
                s0 = (
                    0.02
                    if p.source_type == SOURCE_TRIANGULATED
                    else (0.05 if p.source_type == SOURCE_PLANE_INTERSECT else 0.08)
                )
                cov = (s0 ** 2) * np.eye(3, dtype=np.float64)

            if p.source_type == SOURCE_TRIANGULATED:
                rep = p.reproj_err_px if p.reproj_err_px is not None else 0.5
                floor_s = 0.018 * max(1.0, float(rep) / 1.5)
                cov_eff = cov + (floor_s ** 2) * np.eye(3, dtype=np.float64)
                delta = 0.030
            elif p.source_type == SOURCE_PLANE_INTERSECT:
                ang = p.intersection_angle_deg if p.intersection_angle_deg is not None else 20.0
                floor_s = 0.025 if ang >= 15.0 else 0.035
                cov_eff = cov + (floor_s ** 2) * np.eye(3, dtype=np.float64)
                delta = 0.035
            elif p.source_type == SOURCE_INTERPOLATED:
                cov_eff = cov + (0.045 ** 2) * np.eye(3, dtype=np.float64)
                delta = 0.045
            else:  # SOURCE_EXTRAPOLATED
                cov_eff = cov + (0.060 ** 2) * np.eye(3, dtype=np.float64)
                delta = 0.045

            cov_eff = 0.5 * (cov_eff + cov_eff.T) + 1e-6 * np.eye(3, dtype=np.float64)
            W_base.append(np.linalg.inv(cov_eff))
            deltas.append(delta)

        X = Y.copy()
        huber_w = np.ones(m, dtype=np.float64)
        n_iters = max(1, int(cfg.smooth_irls_iters))

        for _ in range(n_iters):
            V = np.zeros_like(X)
            for i in range(m):
                if i == 0:
                    dt = max(1e-4, ts[1] - ts[0])
                    V[i] = (X[1] - X[0]) / dt
                elif i == m - 1:
                    dt = max(1e-4, ts[-1] - ts[-2])
                    V[i] = (X[-1] - X[-2]) / dt
                else:
                    dt = max(1e-4, ts[i + 1] - ts[i - 1])
                    V[i] = (X[i + 1] - X[i - 1]) / dt

            rows: List[int] = []
            cols: List[int] = []
            vals: List[float] = []
            b_vec = np.zeros(3 * m, dtype=np.float64)

            # 1) 按 n 观测协方差加权的数据保真项
            for i in range(m):
                Wi = huber_w[i] * W_base[i]
                bi = 3 * i
                for r in range(3):
                    for c in range(3):
                        v_rc = float(Wi[r, c])
                        if v_rc != 0.0:
                            rows.append(bi + r)
                            cols.append(bi + c)
                            vals.append(v_rc)
                b_vec[bi : bi + 3] += Wi @ Y[i]

            # 预先识别弧段内部是否存在未切分的持续速度突变（击球/弹地安全阀，借鉴脉冲感知平滑思路）：
            # 仅比较持续两帧前后速度，避免把单帧噪声毛刺误当击球，从而既压毛刺又绝不跨击球涂抹！
            impulse_guard = np.ones(m, dtype=np.float64)
            for i in range(1, m - 1):
                h1 = float(ts[i] - ts[i - 1])
                h2 = float(ts[i + 1] - ts[i])
                if h1 <= 1e-4 or h2 <= 1e-4 or h1 > 0.12 or h2 > 0.12:
                    impulse_guard[i] = 0.0
                    continue
                if i >= 2 and i + 2 < m:
                    dt_b = float(ts[i - 1] - ts[i - 2])
                    dt_a = float(ts[i + 2] - ts[i + 1])
                    if 1e-4 < dt_b <= 0.12 and 1e-4 < dt_a <= 0.12:
                        vb = (Y[i - 1] - Y[i - 2]) / dt_b
                        va = (Y[i + 2] - Y[i + 1]) / dt_a
                        ab = shuttle_accel(vb, cd=cd_seg) if is_airborne else np.zeros(3, dtype=np.float64)
                        aa = shuttle_accel(va, cd=cd_seg) if is_airborne else np.zeros(3, dtype=np.float64)
                        exp_dv = 0.5 * (ab + aa) * (h1 + h2)
                        innov = float(np.linalg.norm((va - vb) - exp_dv))
                        if innov > 7.5:
                            impulse_guard[i] = 0.0
                        elif innov > 3.5:
                            impulse_guard[i] = 1.0 / (1.0 + ((innov - 3.5) / 2.5) ** 4)

            # 2) 高阻力气动加速度物理先验项（位移量纲归一化，自适应帧率且不压平弧顶）
            for i in range(1, m - 1):
                if impulse_guard[i] <= 1e-6:
                    continue
                h1 = float(ts[i] - ts[i - 1])
                h2 = float(ts[i + 1] - ts[i])
                if h1 <= 1e-4 or h2 <= 1e-4 or h1 > 0.12 or h2 > 0.12:
                    continue
                a_phys = shuttle_accel(V[i], cd=cd_seg) if is_airborne else np.zeros(3, dtype=np.float64)
                c_prev = h2 / (h1 + h2)
                c_cur = -1.0
                c_next = h1 / (h1 + h2)
                rhs_vec = 0.5 * h1 * h2 * a_phys
                sig_d2 = max(0.0010, 0.5 * cfg.smooth_sigma_acc_mps2 * h1 * h2)
                w2 = float(impulse_guard[i]) / (sig_d2 ** 2)
                coeffs = ((i - 1, c_prev), (i, c_cur), (i + 1, c_next))
                for idx1, cc1 in coeffs:
                    b1 = 3 * idx1
                    for idx2, cc2 in coeffs:
                        b2 = 3 * idx2
                        s_val = w2 * cc1 * cc2
                        for r in range(3):
                            rows.append(b1 + r)
                            cols.append(b2 + r)
                            vals.append(s_val)
                    b_vec[b1 : b1 + 3] += (w2 * cc1) * rhs_vec

            # 3) 物理加加速度（三阶差分减去气动加速度变化量）连续项：
            #    高速击球初段气动减速度本身剧烈变化，扣除 h^2*(a_{i+1}-a_i) 后实现零偏置平滑，绝不压低杀球/高远球初速！
            w3_base = 1.0 / (max(1e-4, cfg.smooth_sigma_jerk_m) ** 2)
            for i in range(1, m - 2):
                g3 = min(float(impulse_guard[i]), float(impulse_guard[i + 1]))
                if g3 <= 1e-6:
                    continue
                w3 = g3 * w3_base
                h1 = float(ts[i] - ts[i - 1])
                h2 = float(ts[i + 1] - ts[i])
                h3 = float(ts[i + 2] - ts[i + 1])
                if max(h1, h2, h3) > 0.05:
                    continue
                if is_airborne:
                    a_i = shuttle_accel(V[i], cd=cd_seg)
                    a_ip1 = shuttle_accel(V[i + 1], cd=cd_seg)
                    h_mean = (h1 + h2 + h3) / 3.0
                    rhs3 = (h_mean ** 2) * (a_ip1 - a_i)
                else:
                    rhs3 = np.zeros(3, dtype=np.float64)
                coeffs3 = ((i - 1, -1.0), (i, 3.0), (i + 1, -3.0), (i + 2, 1.0))
                for idx1, cc1 in coeffs3:
                    b1 = 3 * idx1
                    for idx2, cc2 in coeffs3:
                        b2 = 3 * idx2
                        s_val = w3 * cc1 * cc2
                        for r in range(3):
                            rows.append(b1 + r)
                            cols.append(b2 + r)
                            vals.append(s_val)
                    b_vec[b1 : b1 + 3] += (w3 * cc1) * rhs3

            H = sparse.csc_matrix((vals, (rows, cols)), shape=(3 * m, 3 * m))
            try:
                X_new = np.asarray(spsolve(H, b_vec), dtype=np.float64).reshape(m, 3)
                if np.all(np.isfinite(X_new)):
                    X = X_new
                else:
                    break
            except Exception:
                break

            # Huber / Cauchy-IRLS 鲁棒降权：自动压制突兀偏离主轨迹的异常点
            for i in range(m):
                r_i = float(np.linalg.norm(X[i] - Y[i]))
                d_i = deltas[i]
                if r_i <= d_i:
                    huber_w[i] = 1.0
                elif r_i <= 0.10:
                    huber_w[i] = d_i / r_i
                else:
                    huber_w[i] = (d_i / r_i) ** 2

        for i, pos in enumerate(positions):
            p = states[pos]
            z_sm = float(X[i, 2])
            if p.raw_z is not None and p.raw_z >= R_CORK:
                z_sm = max(R_CORK, z_sm)
            shift_m = float(np.linalg.norm(np.array([X[i, 0], X[i, 1], z_sm]) - Y[i]))
            all_shifts.append(shift_m)
            if p.source_type == SOURCE_TRIANGULATED:
                tri_shifts.append(shift_m)
            if huber_w[i] < 0.99:
                reweighted_count += 1
            p.x = float(X[i, 0])
            p.y = float(X[i, 1])
            p.z = z_sm

    # 2. 将 STRIKE / BOUNCE 交会顶点与平滑后的前后弧段端点精对齐，确保击球 V 形转折严丝合缝
    for ev in events:
        pos_a = by_seg.get(ev.segment_before)
        pos_b = by_seg.get(ev.segment_after)
        if not pos_a:
            continue
        if ev.event_type == "BOUNCE":
            # 触地反弹点紧贴前弧段末帧
            p_b = states[pos_a[-1]]
            if abs(p_b.frame_idx - ev.frame_idx) <= 1 and p_b.has_position:
                ev.x, ev.y, ev.z = float(p_b.x), float(p_b.y), float(p_b.z)
            continue
        if not pos_b or len(pos_a) < 3 or len(pos_b) < 3:
            continue
        pa_end = states[pos_a[-1]]
        pb_start = states[pos_b[0]]
        va_end = _estimate_endpoint_velocity([states[i] for i in pos_a[-4:]], at_tail=True)
        vb_start = _estimate_endpoint_velocity([states[i] for i in pos_b[:4]], at_tail=False)
        t_lo = min(pa_end.timestamp_s, pb_start.timestamp_s) - 0.015
        t_hi = max(pa_end.timestamp_s, pb_start.timestamp_s) + 0.015
        ts_scan = np.linspace(t_lo, t_hi, 60)
        Xin, Vin = integrate_at_times(pa_end.xyz, va_end, pa_end.timestamp_s, ts_scan, cd=cfg.cd_default, substep=3e-3)
        Xout, Vout = integrate_at_times(pb_start.xyz, vb_start, pb_start.timestamp_s, ts_scan, cd=cfg.cd_default, substep=3e-3)
        dists = np.linalg.norm(Xin - Xout, axis=1)
        k_best = int(np.argmin(dists))
        gap_m = float(dists[k_best])
        if gap_m <= cfg.strike_max_junction_dist_m:
            x_hit = 0.5 * (Xin[k_best] + Xout[k_best])
            v_in = Vin[k_best]
            v_out = Vout[k_best]
            s_in, s_out = float(np.linalg.norm(v_in)), float(np.linalg.norm(v_out))
            if s_in > 0.5 and s_out > 0.5:
                ang = float(np.degrees(np.arccos(np.clip(np.dot(v_in, v_out) / (s_in * s_out), -1.0, 1.0))))
                ev.timestamp_s = float(ts_scan[k_best])
                ev.x, ev.y, ev.z = float(x_hit[0]), float(x_hit[1]), float(max(R_CORK, x_hit[2]))
                ev.v_before = (float(v_in[0]), float(v_in[1]), float(v_in[2]))
                ev.v_after = (float(v_out[0]), float(v_out[1]), float(v_out[2]))
                ev.speed_before_mps = s_in
                ev.speed_after_mps = s_out
                ev.deflection_deg = ang
                ev.junction_gap_m = gap_m

    return {
        "smooth_tri_median_shift_cm": float(np.median(tri_shifts) * 100.0) if tri_shifts else 0.0,
        "smooth_max_shift_cm": float(np.max(all_shifts) * 100.0) if all_shifts else 0.0,
        "smooth_outliers_reweighted": int(reweighted_count),
    }


def _compute_velocities(states: List[Point3DState]) -> None:
    """严格在同一飞行弧段内用中心差分（端点前/后差分）估计三维速度，绝不跨击球平滑！"""
    by_seg: Dict[int, List[int]] = {}
    for idx, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            by_seg.setdefault(p.segment_id, []).append(idx)

    for idxs in by_seg.values():
        if len(idxs) < 2:
            continue
        for k, cur_i in enumerate(idxs):
            cur = states[cur_i]
            if k == 0:
                nxt = states[idxs[1]]
                dt = nxt.timestamp_s - cur.timestamp_s
                v = (nxt.xyz - cur.xyz) / dt if dt > 1e-5 else None
            elif k == len(idxs) - 1:
                prv = states[idxs[-2]]
                dt = cur.timestamp_s - prv.timestamp_s
                v = (cur.xyz - prv.xyz) / dt if dt > 1e-5 else None
            else:
                prv = states[idxs[k - 1]]
                nxt = states[idxs[k + 1]]
                dt = nxt.timestamp_s - prv.timestamp_s
                v = (nxt.xyz - prv.xyz) / dt if dt > 1e-5 else None
            if v is not None:
                cur.vx, cur.vy, cur.vz = float(v[0]), float(v[1]), float(v[2])


def reconstruct_trajectory(
    source: ObservationSource,
    rig: RigCalibration,
    *,
    config: Optional[ReconstructionConfig] = None,
    bundles_override: Optional[List[FrameObservationBundle]] = None,
) -> Trajectory3D:
    """运行完整的多相机羽毛球三维重建管道。"""
    cfg = config if config is not None else ReconstructionConfig()
    bundles = bundles_override if bundles_override is not None else source.load_bundles()
    if not bundles:
        return Trajectory3D(
            points=[],
            coordinate_frame=rig.coordinate_frame,
            nominal_fps=source.nominal_fps,
            camera_ids=source.camera_ids,
            metadata=source.metadata,
        )

    # ---------- Pass 1: 情形一 n >= 2 多视三角化 ----------
    states: List[Point3DState] = []
    for b in bundles:
        usable = b.usable_observations()
        n_views = len(usable)
        if n_views >= 2:
            tri = triangulate_multiview(
                usable,
                rig,
                min_angle_deg=cfg.min_angle_deg,
                ideal_angle_deg=cfg.ideal_angle_deg,
                max_ray_dist_m=cfg.max_ray_dist_m,
                max_reproj_err_px=cfg.max_reproj_err_px,
                z_bounds=cfg.z_bounds,
            )
            if tri is not None and _within_arena_bounds(tri.position_3d, cfg.xy_margin_m, cfg.z_bounds):
                states.append(
                    Point3DState(
                        frame_idx=b.global_frame_idx,
                        timestamp_s=b.timestamp_s,
                        x=float(tri.position_3d[0]),
                        y=float(tri.position_3d[1]),
                        z=float(tri.position_3d[2]),
                        num_views=len(tri.used_cameras),
                        used_cameras=tri.used_cameras,
                        rejected_cameras=tri.rejected_cameras,
                        source_type=SOURCE_TRIANGULATED,
                        covariance=tri.covariance,
                        reproj_err_px=tri.reproj_err_px,
                        ray_dist_m=tri.ray_dist_m,
                        intersection_angle_deg=tri.intersection_angle_deg,
                        confidence=tri.confidence,
                        notes=tri.notes,
                    )
                )
                continue

        states.append(
            Point3DState(
                frame_idx=b.global_frame_idx,
                timestamp_s=b.timestamp_s,
                num_views=n_views,
                source_type=SOURCE_MISSING,
            )
        )

    spikes_removed = _suppress_3d_spikes(states, cfg)
    floor_distractors_removed = _suppress_isolated_floor_fragments(states, cfg)
    static_distractors = _detect_static_2d_distractors(bundles, states, cfg)

    # ---------- Pass 2: 基于多视实测点划分飞行弧段 + 弧段内局部偏离点净化 + 预拟合气动参考模型 ----------
    stroke_ranges = segment_flight_strokes(states)
    for seg_id, (f_start, f_end) in enumerate(stroke_ranges):
        for p in states:
            if f_start <= p.frame_idx <= f_end and p.source_type == SOURCE_TRIANGULATED:
                p.segment_id = seg_id

    local_outliers_removed = _suppress_segment_outliers(states, cfg)

    tri_by_seg: Dict[int, List[Point3DState]] = {}
    for p in states:
        if p.source_type == SOURCE_TRIANGULATED and p.segment_id >= 0:
            tri_by_seg.setdefault(p.segment_id, []).append(p)
    for seg_pts in tri_by_seg.values():
        seg_pts.sort(key=lambda p: p.timestamp_s)

    seg_drag_models = _fit_segment_drag_models(tri_by_seg, cfg.cd_default)

    # ---------- Pass 3: 情形二 n = 1（含单机误检失败后的单视抢救）竖直运动平面求交 ----------
    # 关键改进：
    # 1. 自动过滤静态背景误检（场边白包/球员白鞋）；
    # 2. 区分弧段内部缺口与边缘外延：边缘单视采用前沿连续生长（单步 <= 0.10s），严防跨越空白断口把地面白鞋误连为落点；
    # 3. 严格限制各弧段非重叠时间边界，杜绝跨击球点错归属导致后续插值覆盖实测点！
    plane_solved = 0
    all_seg_ids = sorted(tri_by_seg.keys(), key=lambda s: tri_by_seg[s][0].timestamp_s)
    seg_t_min: Dict[int, float] = {s: tri_by_seg[s][0].timestamp_s for s in all_seg_ids}
    seg_t_max: Dict[int, float] = {s: tri_by_seg[s][-1].timestamp_s for s in all_seg_ids}
    seg_bound_lo: Dict[int, float] = {}
    seg_bound_hi: Dict[int, float] = {}
    for k, sid in enumerate(all_seg_ids):
        seg_bound_lo[sid] = seg_t_max[all_seg_ids[k - 1]] if k > 0 else -1e9
        seg_bound_hi[sid] = seg_t_min[all_seg_ids[k + 1]] if (k + 1 < len(all_seg_ids)) else 1e9

    def _solve_plane_for_segment(
        pos: int,
        b: FrameObservationBundle,
        usable: Dict[str, Observation2D],
        seg_id: int,
        frontier_pt: Point3DState,
    ) -> Optional[Tuple[float, str, List[str], int, object]]:
        seg_pts = tri_by_seg[seg_id]
        ranked = sorted(seg_pts, key=lambda p: abs(p.timestamp_s - b.timestamp_s))
        anchors = ranked[: max(cfg.plane_min_anchors, cfg.plane_window_anchors)]
        anchor_xyz = np.asarray([p.xyz for p in anchors], dtype=np.float64)
        anchor_w = np.asarray([max(0.1, p.confidence) for p in anchors], dtype=np.float64)
        plane = fit_vertical_motion_plane(
            anchor_xyz,
            anchor_weights=anchor_w,
            min_span_m=cfg.plane_min_span_m,
            max_rms_m=cfg.plane_max_rms_m,
        )
        if plane is None:
            return None

        pred_xyz, dt_near = _predict_from_segment(seg_pts, seg_drag_models.get(seg_id), b.timestamp_s)
        kin_tol = cfg.plane_kinematic_base_tol_m + cfg.plane_kinematic_rate_mps * dt_near

        best_local = None
        best_cost = float("inf")
        dt_front = abs(b.timestamp_s - frontier_pt.timestamp_s)
        for cid, obs in usable.items():
            cam = rig.cameras[cid]
            hit = intersect_ray_with_vertical_plane(
                cam,
                obs.x_px,
                obs.y_px,
                plane,
                sigma_px=obs.sigma_px,
                min_incidence_deg=cfg.plane_min_incidence_deg,
                z_bounds=cfg.z_bounds,
            )
            if hit is None or not _within_arena_bounds(hit.position_3d, cfg.xy_margin_m, cfg.z_bounds):
                continue
            dev_pred = float(np.linalg.norm(hit.position_3d - pred_xyz))
            if dev_pred > kin_tol:
                continue
            if dt_front > 1e-4 and float(np.linalg.norm(hit.position_3d - frontier_pt.xyz)) / dt_front > 55.0:
                continue
            nearest_anchor = ranked[0]
            dt_a = abs(b.timestamp_s - nearest_anchor.timestamp_s)
            if dt_a > 1e-4 and float(np.linalg.norm(hit.position_3d - nearest_anchor.xyz)) / dt_a > 55.0:
                continue

            # 浅入射角（如 5°~22°）单视射线-平面求交沿射线深度敏感：
            # 利用各向异性协方差 Σ_plane（垂直射线窄、沿射线宽）与同弧段气动先验做精确信息矩阵融合，
            # 仅沿观测相机射线方向修正深度，保持 2D 射线严格锁准目标同时消除 10~25cm 深度毛刺！
            if hit.incidence_angle_deg < cfg.plane_shallow_fusion_deg and seg_id in seg_drag_models:
                sig_prior = 0.045 + 0.50 * dt_near + 1.5 * (dt_near ** 2)
                cov_p = 0.5 * (hit.covariance + hit.covariance.T) + 1e-6 * np.eye(3, dtype=np.float64)
                info_p = np.linalg.inv(cov_p)
                info_prior = (1.0 / (sig_prior ** 2)) * np.eye(3, dtype=np.float64)
                cov_post = np.linalg.inv(info_p + info_prior)
                cov_post = 0.5 * (cov_post + cov_post.T)
                x_post = cov_post @ (info_p @ hit.position_3d + info_prior @ pred_xyz)
                if _within_arena_bounds(x_post, cfg.xy_margin_m, cfg.z_bounds):
                    uv_post = cam.project(x_post, with_distortion=True)
                    rep_post = float(np.hypot(uv_post[0] - obs.x_px, uv_post[1] - obs.y_px))
                    if rep_post <= 3.5:
                        hit.position_3d = x_post
                        hit.covariance = cov_post
                        hit.reproj_err_px = rep_post
                        hit.notes = f"{hit.notes},ray_prior_fused"
                        dev_pred = float(np.linalg.norm(hit.position_3d - pred_xyz))

            cost = dev_pred + 0.015 * max(0.0, 20.0 - hit.incidence_angle_deg)
            if cost < best_cost:
                best_cost = cost
                rej = [c for c in b.usable_observations().keys() if c != cid]
                best_local = (cost, cid, rej, seg_id, hit)
        return best_local

    def _usable_for_pos(pos: int, b: FrameObservationBundle) -> Dict[str, Observation2D]:
        return {
            cid: obs
            for cid, obs in b.usable_observations().items()
            if cid in rig.cameras and (pos, cid) not in static_distractors
        }

    def _assign_plane_hit(pos: int, b: FrameObservationBundle, choice: Tuple[float, str, List[str], int, object]) -> None:
        _, cid, rej, seg_id, hit = choice
        states[pos] = Point3DState(
            frame_idx=b.global_frame_idx,
            timestamp_s=b.timestamp_s,
            x=float(hit.position_3d[0]),
            y=float(hit.position_3d[1]),
            z=float(hit.position_3d[2]),
            num_views=1,
            used_cameras=[cid],
            rejected_cameras=rej,
            source_type=SOURCE_PLANE_INTERSECT,
            covariance=hit.covariance,
            reproj_err_px=hit.reproj_err_px,
            intersection_angle_deg=hit.incidence_angle_deg,
            confidence=hit.confidence,
            segment_id=seg_id,
            notes=hit.notes,
        )

    # Pass 3a: 弧段内部夹心帧（严格位于同弧段 [t_min, t_max] 内）
    for pos, b in enumerate(bundles):
        if states[pos].has_position:
            continue
        usable = _usable_for_pos(pos, b)
        if not usable:
            continue
        for sid in all_seg_ids:
            seg_pts = tri_by_seg[sid]
            if len(seg_pts) < cfg.plane_min_anchors:
                continue
            if not (seg_t_min[sid] < b.timestamp_s < seg_t_max[sid]):
                continue
            nearest_pt = min(seg_pts, key=lambda p: abs(p.timestamp_s - b.timestamp_s))
            if abs(nearest_pt.timestamp_s - b.timestamp_s) > cfg.plane_max_time_gap_s:
                continue
            choice = _solve_plane_for_segment(pos, b, usable, sid, nearest_pt)
            if choice is not None:
                _assign_plane_hit(pos, b, choice)
                plane_solved += 1
                break

    # Pass 3b: 弧段首尾边缘前沿连续生长（单步 <= plane_edge_max_step_s，按时间距前沿由近到远推进，严禁弧段交叉）
    seg_first_pos: Dict[int, int] = {}
    seg_last_pos: Dict[int, int] = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            if p.segment_id not in seg_first_pos:
                seg_first_pos[p.segment_id] = pos
            seg_last_pos[p.segment_id] = pos

    seg_order_idx = {sid: k for k, sid in enumerate(all_seg_ids)}
    for _ in range(30):
        # 收集当前一轮可达前沿的未求解帧，按距前沿时间差从小到大优先确认
        frontier_jobs: List[Tuple[float, int, List[Tuple[int, Point3DState]]]] = []
        for pos, b in enumerate(bundles):
            if states[pos].has_position:
                continue
            t_cur = b.timestamp_s
            cands: List[Tuple[int, Point3DState]] = []
            min_step = float("inf")
            for sid in all_seg_ids:
                if len(tri_by_seg[sid]) < cfg.plane_min_anchors or sid not in seg_first_pos:
                    continue
                if t_cur < seg_t_min[sid]:
                    f_pos = seg_first_pos[sid]
                    dt_step = states[f_pos].timestamp_s - t_cur
                    dt_ext = seg_t_min[sid] - t_cur
                    if (
                        0.0 < dt_step <= cfg.plane_edge_max_step_s
                        and dt_ext <= cfg.plane_edge_max_ext_s
                        and t_cur > seg_bound_lo[sid]
                    ):
                        cands.append((sid, states[f_pos]))
                        min_step = min(min_step, dt_step)
                elif t_cur > seg_t_max[sid]:
                    l_pos = seg_last_pos[sid]
                    dt_step = t_cur - states[l_pos].timestamp_s
                    dt_ext = t_cur - seg_t_max[sid]
                    if (
                        0.0 < dt_step <= cfg.plane_edge_max_step_s
                        and dt_ext <= cfg.plane_edge_max_ext_s
                        and t_cur < seg_bound_hi[sid]
                    ):
                        cands.append((sid, states[l_pos]))
                        min_step = min(min_step, dt_step)
            if cands:
                frontier_jobs.append((min_step, pos, cands))

        if not frontier_jobs:
            break
        frontier_jobs.sort(key=lambda item: item[0])

        added_round = 0
        for _, pos, cands in frontier_jobs:
            if states[pos].has_position:
                continue
            b = bundles[pos]
            usable = _usable_for_pos(pos, b)
            if not usable:
                continue
            best_choice = None
            for sid, f_pt in cands:
                # 再次检查动态更新后的非重叠边界
                if b.timestamp_s <= seg_bound_lo[sid] or b.timestamp_s >= seg_bound_hi[sid]:
                    continue
                ch = _solve_plane_for_segment(pos, b, usable, sid, f_pt)
                if ch is not None and (best_choice is None or ch[0] < best_choice[0]):
                    best_choice = ch
            if best_choice is not None:
                _assign_plane_hit(pos, b, best_choice)
                sid_win = best_choice[3]
                if pos < seg_first_pos[sid_win]:
                    seg_first_pos[sid_win] = pos
                    k_idx = seg_order_idx[sid_win]
                    if k_idx > 0:
                        prev_sid = all_seg_ids[k_idx - 1]
                        seg_bound_hi[prev_sid] = min(seg_bound_hi[prev_sid], b.timestamp_s)
                if pos > seg_last_pos[sid_win]:
                    seg_last_pos[sid_win] = pos
                    k_idx = seg_order_idx[sid_win]
                    if k_idx + 1 < len(all_seg_ids):
                        next_sid = all_seg_ids[k_idx + 1]
                        seg_bound_lo[next_sid] = max(seg_bound_lo[next_sid], b.timestamp_s)
                plane_solved += 1
                added_round += 1
        if added_round == 0:
            break

    # ---------- Pass 4: 情形三 n = 0 同弧段内部物理插值 ----------
    interp_count = 0
    seg_positions: Dict[int, List[int]] = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            seg_positions.setdefault(p.segment_id, []).append(pos)

    if cfg.enable_gap_interpolation:
        for seg_id, positions in seg_positions.items():
            if len(positions) < 4:
                continue
            for k in range(len(positions) - 1):
                p_left = positions[k]
                p_right = positions[k + 1]
                if p_right - p_left <= 1:
                    continue
                dt_gap = states[p_right].timestamp_s - states[p_left].timestamp_s
                if dt_gap > cfg.max_interp_gap_s:
                    continue
                gap_pos = [i for i in range(p_left + 1, p_right) if not states[i].has_position]
                if not gap_pos:
                    continue
                left_slice = positions[max(0, k - 4) : k + 1]
                right_slice = positions[k + 1 : min(len(positions), k + 6)]
                anchor_pos = left_slice + right_slice
                ts_a = np.array([states[i].timestamp_s for i in anchor_pos], dtype=np.float64)
                xs_a = np.asarray([states[i].xyz for i in anchor_pos], dtype=np.float64)
                ws_a = np.array([max(0.1, states[i].confidence) for i in anchor_pos], dtype=np.float64)
                t_q = np.array([states[i].timestamp_s for i in gap_pos], dtype=np.float64)
                try:
                    Xq, Vq, sigs, fit = interpolate_gap_physics(ts_a, xs_a, t_q, weights=ws_a, cd_init=cfg.cd_default)
                except Exception:
                    continue
                for gi, xq, vq, sg in zip(gap_pos, Xq, Vq, sigs):
                    if not _within_arena_bounds(xq, cfg.xy_margin_m, cfg.z_bounds):
                        continue
                    states[gi] = Point3DState(
                        frame_idx=states[gi].frame_idx,
                        timestamp_s=states[gi].timestamp_s,
                        x=float(xq[0]),
                        y=float(xq[1]),
                        z=float(xq[2]),
                        vx=float(vq[0]),
                        vy=float(vq[1]),
                        vz=float(vq[2]),
                        num_views=0,
                        source_type=SOURCE_INTERPOLATED,
                        covariance=np.diag(sg ** 2),
                        confidence=float(np.clip(0.55 * math.exp(-dt_gap / 0.25), 0.10, 0.55)),
                        segment_id=seg_id,
                        notes=f"gap_interp(dt={dt_gap*1000:.0f}ms,cd={fit.cd:.2f})",
                    )
                    interp_count += 1

    # ---------- Pass 4.5: 高远球飞出画面顶边后的物理弧顶桥接 ----------
    apex_bridges_merged = 0
    apex_bridge_frames = 0
    if cfg.enable_apex_bridging:
        apex_bridges_merged, apex_bridge_frames = _bridge_high_arc_out_of_fov_gaps(states, cfg)
        interp_count += apex_bridge_frames

    # ---------- Pass 5: 击球/弹地物理交会重建（精确衔接弧段，恢复打击感） ----------
    events: List[TrajectoryEvent] = []
    junction_extrap = 0
    if cfg.enable_strike_junctions:
        events, junction_extrap = _reconstruct_strike_and_bounce_junctions(states, cfg)

    # ---------- Pass 5.5: 出画超高远球击球打靶桥接（消除长断口瞬移 + 抢救缺口内 n=1 单视帧） ----------
    oof_strike_bridges = 0
    if cfg.enable_out_of_fov_strike_bridge:
        oof_strike_bridges, oof_plane, oof_interp = _reconstruct_out_of_fov_strike_bridges(
            states, bundles, rig, static_distractors, events, cfg
        )
        plane_solved += oof_plane
        interp_count += oof_interp

    # ---------- Pass 6: 末段落地前无观测气动外推 ----------
    extrap_count = junction_extrap
    seg_positions = {}
    for pos, p in enumerate(states):
        if p.has_position and p.segment_id >= 0:
            seg_positions.setdefault(p.segment_id, []).append(pos)

    if cfg.enable_tail_extrapolation and seg_positions:
        last_seg_id = max(seg_positions.keys(), key=lambda s: states[seg_positions[s][-1]].timestamp_s)
        positions = seg_positions[last_seg_id]
        if len(positions) >= 4:
            tail_pos = positions[-cfg.tail_fit_points :]
            ts_t = np.array([states[i].timestamp_s for i in tail_pos], dtype=np.float64)
            xs_t = np.asarray([states[i].xyz for i in tail_pos], dtype=np.float64)
            ws_t = np.array([max(0.1, states[i].confidence) for i in tail_pos], dtype=np.float64)
            last_idx = positions[-1]
            dz = xs_t[-1, 2] - xs_t[max(0, len(xs_t) - 3), 2]
            if dz < -0.02 and xs_t[-1, 2] > R_CORK + 0.03:
                cand_idxs = [
                    i
                    for i in range(last_idx + 1, len(states))
                    if not states[i].has_position
                    and (states[i].timestamp_s - states[last_idx].timestamp_s) <= cfg.tail_extrap_max_s
                ]
                if cand_idxs:
                    t_q = np.array([states[i].timestamp_s for i in cand_idxs], dtype=np.float64)
                    try:
                        Xq, Vq, sigs, fit = extrapolate_tail_physics(
                            ts_t,
                            xs_t,
                            t_q,
                            weights=ws_t,
                            cd_init=cfg.cd_default,
                            drop_tail_frames=cfg.tail_drop_blur_frames,
                        )
                    except Exception:
                        Xq = np.zeros((0, 3))
                        Vq = np.zeros((0, 3))
                        sigs = np.zeros((0, 3))
                        fit = None
                    # 安全护栏：若末段末端处于空中且任一相机在候选帧中持续观测到从末端出发、
                    # 但与继续下坠投影明显背离（> 35 px，说明球员在末帧刚刚向上击回）的连续 2D 轨迹，
                    # 则立刻中止末段下坠外推，严禁穿透球拍伪造下坠红点。
                    tail_contradicted = False
                    if len(Xq) >= 2:
                        for cid_c, cam_c in rig.cameras.items():
                            uv_prev = cam_c.project(xs_t[-1], with_distortion=True)
                            linked = False
                            divergent = 0
                            for gi_c, xq_c in zip(cand_idxs, Xq):
                                obs_c = _usable_for_pos(gi_c, bundles[gi_c]).get(cid_c)
                                if obs_c is None:
                                    continue
                                uv_obs = np.array([obs_c.x_px, obs_c.y_px], dtype=np.float64)
                                step_px = float(np.linalg.norm(uv_obs - uv_prev))
                                if (not linked and step_px <= 80.0) or (linked and step_px <= 60.0):
                                    linked = True
                                    uv_prev = uv_obs
                                    uv_pred = cam_c.project(xq_c, with_distortion=True)
                                    if float(np.linalg.norm(uv_obs - uv_pred)) > 35.0:
                                        divergent += 1
                            if divergent >= 2:
                                tail_contradicted = True
                                break

                    for gi, xq, vq, sg in ([] if tail_contradicted else zip(cand_idxs, Xq, Vq, sigs)):
                        if xq[2] < R_CORK - 0.05:
                            break
                        if not _within_arena_bounds(xq, cfg.xy_margin_m, cfg.z_bounds):
                            break
                        dt_ext = states[gi].timestamp_s - states[last_idx].timestamp_s
                        states[gi] = Point3DState(
                            frame_idx=states[gi].frame_idx,
                            timestamp_s=states[gi].timestamp_s,
                            x=float(xq[0]),
                            y=float(xq[1]),
                            z=float(max(R_CORK, xq[2])),
                            vx=float(vq[0]),
                            vy=float(vq[1]),
                            vz=float(vq[2]),
                            num_views=0,
                            source_type=SOURCE_EXTRAPOLATED,
                            covariance=np.diag(sg ** 2),
                            confidence=float(np.clip(0.45 * math.exp(-dt_ext / 0.15), 0.08, 0.45)),
                            segment_id=last_seg_id,
                            notes=f"tail_extrap(dt={dt_ext*1000:.0f}ms,cd={fit.cd:.2f})",
                        )
                        extrap_count += 1

    # ---------- Pass 7: 弧段内协方差加权气动 MAP 平滑（保留 raw_xyz 供独立落点判罚，严禁跨击球平滑） ----------
    smooth_diag: Dict[str, float] = {
        "smooth_tri_median_shift_cm": 0.0,
        "smooth_max_shift_cm": 0.0,
        "smooth_outliers_reweighted": 0,
    }
    if cfg.enable_stroke_smoothing:
        smooth_diag = _smooth_strokes_physical_map(states, events, cfg)

    # ---------- Pass 8: 严格分弧段计算三维速度与质量统计 ----------
    _compute_velocities(states)

    tri_pts = [p for p in states if p.source_type == SOURCE_TRIANGULATED]
    plane_pts = [p for p in states if p.source_type == SOURCE_PLANE_INTERSECT]
    interp_pts = [p for p in states if p.source_type == SOURCE_INTERPOLATED]
    extrap_pts = [p for p in states if p.source_type == SOURCE_EXTRAPOLATED]
    reproj_vals = [p.reproj_err_px for p in tri_pts if p.reproj_err_px is not None]
    ray_vals = [p.ray_dist_m for p in tri_pts if p.ray_dist_m is not None]
    ang_vals = [p.intersection_angle_deg for p in tri_pts if p.intersection_angle_deg is not None]

    diagnostics = {
        "total_frames": len(states),
        "triangulated_frames": len(tri_pts),
        "plane_intersect_frames": len(plane_pts),
        "interpolated_frames": len(interp_pts),
        "extrapolated_frames": len(extrap_pts),
        "spikes_removed": spikes_removed,
        "local_outliers_removed": local_outliers_removed,
        "floor_distractors_removed": floor_distractors_removed,
        "static_2d_distractors_filtered": len(static_distractors),
        "apex_bridges_merged": apex_bridges_merged,
        "apex_bridge_frames": apex_bridge_frames,
        "oof_strike_bridges": oof_strike_bridges,
        "stroke_segments": len(seg_positions),
        "strike_events": sum(1 for e in events if e.event_type == "STRIKE"),
        "bounce_events": sum(1 for e in events if e.event_type == "BOUNCE"),
        "smooth_tri_median_shift_cm": smooth_diag["smooth_tri_median_shift_cm"],
        "smooth_max_shift_cm": smooth_diag["smooth_max_shift_cm"],
        "smooth_outliers_reweighted": smooth_diag["smooth_outliers_reweighted"],
        "reproj_err_median_px": float(np.median(reproj_vals)) if reproj_vals else None,
        "reproj_err_p95_px": float(np.percentile(reproj_vals, 95)) if reproj_vals else None,
        "ray_dist_median_cm": float(np.median(ray_vals) * 100.0) if ray_vals else None,
        "ray_dist_p95_cm": float(np.percentile(ray_vals, 95) * 100.0) if ray_vals else None,
        "angle_median_deg": float(np.median(ang_vals)) if ang_vals else None,
        "angle_min_deg": float(np.min(ang_vals)) if ang_vals else None,
    }

    return Trajectory3D(
        points=states,
        coordinate_frame=rig.coordinate_frame,
        nominal_fps=source.nominal_fps,
        camera_ids=source.camera_ids,
        events=events,
        diagnostics=diagnostics,
        metadata=dict(source.metadata),
    )

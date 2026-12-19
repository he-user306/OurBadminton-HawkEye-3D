"""羽毛球高阻力气动物理模型：RK4 积分、阻力轨迹拟合、缺口插值、末端外推与击球分段。"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import least_squares

from hawkeye.calibration.court import SHUTTLE_CORK_RADIUS
from .models import Point3DState


# 标准羽毛球空气动力学参数（与本地可行性仿真保持一致）
G_GRAVITY: float = 9.81
RHO_AIR: float = 1.225
AREA_SHUTTLE: float = 28e-4      # 28 cm^2 等效迎风面积
MASS_SHUTTLE: float = 5.0e-3     # 5.0 g
CD_DEFAULT: float = 0.62
R_CORK: float = SHUTTLE_CORK_RADIUS


def shuttle_accel(v: np.ndarray, cd: float = CD_DEFAULT) -> np.ndarray:
    """高阻力羽毛球三维加速度：a = g - 0.5 * rho * A * Cd * |v| * v / m。"""
    v_arr = np.asarray(v, dtype=np.float64)
    # 防止反向积分试探步长过大时速度平方溢出
    speed = float(math.sqrt(float(v_arr[0] * v_arr[0] + v_arr[1] * v_arr[1] + v_arr[2] * v_arr[2])))
    a_grav = np.array([0.0, 0.0, -G_GRAVITY], dtype=np.float64)
    if speed < 1e-9:
        return a_grav
    if speed > 160.0:
        v_arr = v_arr * (160.0 / speed)
        speed = 160.0
    k = 0.5 * RHO_AIR * AREA_SHUTTLE * float(cd) / MASS_SHUTTLE
    return a_grav - (k * speed) * v_arr


def _rk4_step(x: np.ndarray, v: np.ndarray, dt: float, cd: float) -> Tuple[np.ndarray, np.ndarray]:
    a1 = shuttle_accel(v, cd)
    k1_x, k1_v = v, a1

    v2 = v + 0.5 * dt * k1_v
    a2 = shuttle_accel(v2, cd)
    k2_x, k2_v = v2, a2

    v3 = v + 0.5 * dt * k2_v
    a3 = shuttle_accel(v3, cd)
    k3_x, k3_v = v3, a3

    v4 = v + dt * k3_v
    a4 = shuttle_accel(v4, cd)
    k4_x, k4_v = v4, a4

    x_next = x + (dt / 6.0) * (k1_x + 2.0 * k2_x + 2.0 * k3_x + k4_x)
    v_next = v + (dt / 6.0) * (k1_v + 2.0 * k2_v + 2.0 * k3_v + k4_v)
    spd_next = float(math.sqrt(float(v_next[0] * v_next[0] + v_next[1] * v_next[1] + v_next[2] * v_next[2])))
    if spd_next > 160.0:
        v_next = v_next * (160.0 / spd_next)
    return x_next, v_next


def simulate_shuttle_flight(
    x0: Sequence[float],
    v0: Sequence[float],
    *,
    cd: float = CD_DEFAULT,
    dt: float = 1e-3,
    tmax: float = 6.0,
    stop_z: Optional[float] = R_CORK,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """前向积分模拟完整羽毛球飞行，可选在触地高度 stop_z 处线性亚步精确截断。"""
    x = np.asarray(x0, dtype=np.float64).copy()
    v = np.asarray(v0, dtype=np.float64).copy()
    ts = [0.0]
    xs = [x.copy()]
    vs = [v.copy()]
    t = 0.0
    steps = max(1, int(round(tmax / dt)))
    for _ in range(steps):
        x_next, v_next = _rk4_step(x, v, dt, cd)
        t_next = t + dt
        if stop_z is not None and t_next > 0.02 and x_next[2] <= stop_z and x[2] > stop_z:
            frac = float((x[2] - stop_z) / max(1e-9, x[2] - x_next[2]))
            frac = max(0.0, min(1.0, frac))
            x_hit = x + frac * (x_next - x)
            v_hit = v + frac * (v_next - v)
            t_hit = t + frac * dt
            ts.append(t_hit)
            xs.append(x_hit)
            vs.append(v_hit)
            break
        x, v, t = x_next, v_next, t_next
        ts.append(t)
        xs.append(x.copy())
        vs.append(v.copy())
        if stop_z is not None and t > 0.05 and x[2] <= stop_z:
            break
    return np.asarray(ts, dtype=np.float64), np.asarray(xs, dtype=np.float64), np.asarray(vs, dtype=np.float64)


def integrate_at_times(
    x0: np.ndarray,
    v0: np.ndarray,
    t0: float,
    t_query: np.ndarray,
    *,
    cd: float = CD_DEFAULT,
    substep: float = 2e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    """从 (t0, x0, v0) 双向 RK4 积分到任意查询时刻数组 t_query，返回 (X_query, V_query)。"""
    tq = np.asarray(t_query, dtype=np.float64)
    out_x = np.zeros((len(tq), 3), dtype=np.float64)
    out_v = np.zeros((len(tq), 3), dtype=np.float64)
    if len(tq) == 0:
        return out_x, out_v

    # 将查询时刻拆为前向 (>= t0) 和后向 (< t0)，分别顺序推进
    for sign in (1.0, -1.0):
        if sign > 0:
            idxs = np.where(tq >= t0)[0]
            order = idxs[np.argsort(tq[idxs])]
        else:
            idxs = np.where(tq < t0)[0]
            order = idxs[np.argsort(-tq[idxs])]
        cur_t = float(t0)
        cur_x = np.asarray(x0, dtype=np.float64).copy()
        cur_v = np.asarray(v0, dtype=np.float64).copy()
        for k in order:
            target = float(tq[k])
            rem = target - cur_t
            n_sub = max(1, int(np.ceil(abs(rem) / substep)))
            h = rem / n_sub
            for _ in range(n_sub):
                cur_x, cur_v = _rk4_step(cur_x, cur_v, h, cd)
            cur_t = target
            out_x[k] = cur_x
            out_v[k] = cur_v
    return out_x, out_v


@dataclass
class DragFitResult:
    t0: float
    x0: np.ndarray
    v0: np.ndarray
    cd: float
    rms_m: float
    success: bool


def fit_drag_segment(
    ts: np.ndarray,
    xs: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    fit_cd: bool = True,
    cd_init: float = CD_DEFAULT,
    cd_bounds: Tuple[float, float] = (0.38, 0.92),
) -> DragFitResult:
    """用羽毛球高阻力动力学模型非线性最小二乘拟合一段三维轨迹点。"""
    t_arr = np.asarray(ts, dtype=np.float64)
    x_arr = np.asarray(xs, dtype=np.float64).reshape(-1, 3)
    n = len(t_arr)
    if n < 2:
        raise ValueError("物理拟合至少需要 2 个时间点")

    t0 = float(t_arr[0])
    dt_rel = t_arr - t0
    w_arr = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_sqrt = np.sqrt(np.maximum(w_arr, 1e-6))

    # 多项式初值估计 x0, v0
    deg = 2 if n >= 4 else 1
    x0_init = np.zeros(3, dtype=np.float64)
    v0_init = np.zeros(3, dtype=np.float64)
    for axis in range(3):
        coef = np.polyfit(dt_rel, x_arr[:, axis], deg, w=w_sqrt)
        x0_init[axis] = float(np.polyval(coef, 0.0))
        v0_init[axis] = float(np.polyval(np.polyder(coef), 0.0))

    if n < 5:
        fit_cd = False

    if fit_cd:
        p0 = np.concatenate([x0_init, v0_init, [cd_init]])
        lb = np.concatenate([x0_init - 1.5, np.full(3, -95.0), [cd_bounds[0]]])
        ub = np.concatenate([x0_init + 1.5, np.full(3, 95.0), [cd_bounds[1]]])
    else:
        p0 = np.concatenate([x0_init, v0_init])
        lb = np.concatenate([x0_init - 1.5, np.full(3, -95.0)])
        ub = np.concatenate([x0_init + 1.5, np.full(3, 95.0)])

    def residuals(p: np.ndarray) -> np.ndarray:
        cur_cd = float(p[6]) if fit_cd else float(cd_init)
        pred_x, _ = integrate_at_times(p[:3], p[3:6], t0, t_arr, cd=cur_cd, substep=4e-3)
        diff = (pred_x - x_arr) * w_sqrt[:, None]
        if fit_cd:
            # 温和拉向标准阻力系数，避免短弧段过拟合 Cd
            reg = np.array([(cur_cd - cd_init) * 0.08], dtype=np.float64)
            return np.concatenate([diff.reshape(-1), reg])
        return diff.reshape(-1)

    sol = least_squares(residuals, p0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=0.05, max_nfev=180)
    x_fin = sol.x[:3].copy()
    v_fin = sol.x[3:6].copy()
    cd_fin = float(sol.x[6]) if fit_cd else float(cd_init)
    pred_x, _ = integrate_at_times(x_fin, v_fin, t0, t_arr, cd=cd_fin, substep=3e-3)
    rms = float(np.sqrt(np.mean(np.sum((pred_x - x_arr) ** 2, axis=1))))
    return DragFitResult(t0=t0, x0=x_fin, v0=v_fin, cd=cd_fin, rms_m=rms, success=bool(sol.success))


def interpolate_gap_physics(
    ts_anchor: np.ndarray,
    xs_anchor: np.ndarray,
    t_query: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    cd_init: float = CD_DEFAULT,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, DragFitResult]:
    """利用缺口两侧实测点拟合高阻力物理轨迹并对缺口内时刻插值，返回 (X, V, sigmas_3, fit)。"""
    fit = fit_drag_segment(ts_anchor, xs_anchor, weights=weights, fit_cd=len(ts_anchor) >= 6, cd_init=cd_init)
    Xq, Vq = integrate_at_times(fit.x0, fit.v0, fit.t0, t_query, cd=fit.cd, substep=2e-3)
    # 距最近锚点时间越长，不确定度越大
    base_sig = max(0.025, fit.rms_m * 1.5)
    sigmas = np.zeros((len(t_query), 3), dtype=np.float64)
    for i, t in enumerate(t_query):
        dt_near = float(np.min(np.abs(ts_anchor - t)))
        s = base_sig + 0.35 * dt_near + 1.8 * (dt_near ** 2)
        sigmas[i] = [s, s, s * 1.15]
    return Xq, Vq, sigmas, fit


def extrapolate_tail_physics(
    ts_tail: np.ndarray,
    xs_tail: np.ndarray,
    t_query: np.ndarray,
    *,
    weights: Optional[np.ndarray] = None,
    cd_init: float = CD_DEFAULT,
    drop_tail_frames: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, DragFitResult]:
    """用末段干净实测 3D 点拟合气动模型后前向外推，协方差随外推时长单调放大。"""
    t_use = np.asarray(ts_tail, dtype=np.float64)
    x_use = np.asarray(xs_tail, dtype=np.float64).reshape(-1, 3)
    w_use = None if weights is None else np.asarray(weights, dtype=np.float64)
    if drop_tail_frames > 0 and len(t_use) - drop_tail_frames >= 3:
        t_use = t_use[:-drop_tail_frames]
        x_use = x_use[:-drop_tail_frames]
        if w_use is not None:
            w_use = w_use[:-drop_tail_frames]

    fit = fit_drag_segment(t_use, x_use, weights=w_use, fit_cd=len(t_use) >= 7, cd_init=cd_init)
    Xq, Vq = integrate_at_times(fit.x0, fit.v0, fit.t0, t_query, cd=fit.cd, substep=2e-3)
    t_end = float(t_use[-1])
    base_sig = max(0.03, fit.rms_m * 1.8)
    sigmas = np.zeros((len(t_query), 3), dtype=np.float64)
    for i, t in enumerate(t_query):
        dt_ext = max(0.0, float(t) - t_end)
        s = base_sig + 0.65 * dt_ext + 3.5 * (dt_ext ** 2)
        sigmas[i] = [s, s, s * 1.25]
    return Xq, Vq, sigmas, fit


def segment_flight_strokes(
    points: Sequence[Point3DState],
    *,
    max_gap_s: float = 0.25,
    angle_break_deg: float = 65.0,
    min_speed_mps: float = 1.5,
) -> List[Tuple[int, int]]:
    """根据时间断口、速度方向突变（击球/弹地）将实测三维轨迹切分为独立飞行弧段 [(start_idx, end_idx), ...]。"""
    measured = [p for p in points if p.has_position]
    if not measured:
        return []
    if len(measured) <= 2:
        return [(measured[0].frame_idx, measured[-1].frame_idx)]

    breaks: List[int] = [0]
    for i in range(1, len(measured)):
        prev = measured[i - 1]
        cur = measured[i]
        dt_prev = cur.timestamp_s - prev.timestamp_s
        if dt_prev > max_gap_s:
            if i > breaks[-1]:
                breaks.append(i)
            continue
        # 若 cur 恰好是已登记的新弧段首点，不再跨段比较 (i-1 -> i)
        if i <= breaks[-1]:
            continue
        if i + 1 < len(measured):
            nxt = measured[i + 1]
            dt_next = nxt.timestamp_s - cur.timestamp_s
            if dt_prev > 1e-4 and dt_next > 1e-4 and dt_next <= max_gap_s:
                v1 = (cur.xyz - prev.xyz) / dt_prev
                v2 = (nxt.xyz - cur.xyz) / dt_next
                s1 = float(np.linalg.norm(v1))
                s2 = float(np.linalg.norm(v2))
                # 若相机恰好拍到羽毛球贴在拍面上瞬间近乎停顿（s1 或 s2 < min_speed_mps），
                # 自动借用紧邻前/后一帧的有效飞行速度判断是否发生了真实击球折返。
                v1_cmp, s1_cmp = v1, s1
                v2_cmp, s2_cmp = v2, s2
                if s1_cmp < min_speed_mps and i - 2 >= breaks[-1]:
                    dt_b0 = prev.timestamp_s - measured[i - 2].timestamp_s
                    if 1e-4 < dt_b0 <= max_gap_s:
                        vb0 = (prev.xyz - measured[i - 2].xyz) / dt_b0
                        sb0 = float(np.linalg.norm(vb0))
                        if sb0 >= min_speed_mps:
                            v1_cmp, s1_cmp = vb0, sb0
                if s2_cmp < min_speed_mps and i + 2 < len(measured):
                    dt_a0 = measured[i + 2].timestamp_s - nxt.timestamp_s
                    if 1e-4 < dt_a0 <= max_gap_s:
                        va0 = (measured[i + 2].xyz - nxt.xyz) / dt_a0
                        sa0 = float(np.linalg.norm(va0))
                        if sa0 >= min_speed_mps:
                            v2_cmp, s2_cmp = va0, sa0
                if s1_cmp >= min_speed_mps and s2_cmp >= min_speed_mps:
                    cos_ang = float(np.clip(np.dot(v1_cmp, v2_cmp) / (s1_cmp * s2_cmp), -1.0, 1.0))
                    ang = float(np.degrees(np.arccos(cos_ang)))
                    # 球拍击球特征：三维速度方向剧烈折转，或 Y 向跨网飞行方向直接反向
                    y_flip = (v1_cmp[1] * v2_cmp[1] < -2.0) and (abs(v1_cmp[1]) > 1.5 and abs(v2_cmp[1]) > 1.5)
                    # 触地反弹特征：z 接近地面且 vz 由负转正
                    bounce = (cur.z is not None and cur.z < 0.28 and v1_cmp[2] < -1.0 and v2_cmp[2] > 0.5)
                    if ang >= angle_break_deg or y_flip or bounce:
                        # 精确归属转折点 cur，避免把击球前最后一点错分进击球后弧段导致跨击球插值涂抹：
                        # 1) 若缺口在 (cur, nxt) 之间，则击球发生在缺口内，cur 必属于前弧段 -> 断点在 i+1；
                        # 2) 若缺口在 (prev, cur) 之间，则 cur 必属于后弧段 -> 断点在 i；
                        # 3) 连续帧时比较 v1 与前续速度、v2 与后续速度的一致性决定 cur 归属。
                        if dt_next > 1.5 * dt_prev:
                            break_pos = i + 1
                        elif dt_prev > 1.5 * dt_next:
                            break_pos = i
                        else:
                            a_before: Optional[float] = None
                            a_after: Optional[float] = None
                            if i - 2 >= breaks[-1]:
                                dt_b = prev.timestamp_s - measured[i - 2].timestamp_s
                                if 1e-4 < dt_b <= max_gap_s:
                                    vb = (prev.xyz - measured[i - 2].xyz) / dt_b
                                    sb = float(np.linalg.norm(vb))
                                    if sb >= min_speed_mps:
                                        a_before = float(np.degrees(np.arccos(np.clip(np.dot(vb, v1) / (sb * s1), -1.0, 1.0))))
                            if i + 2 < len(measured):
                                dt_a = measured[i + 2].timestamp_s - nxt.timestamp_s
                                if 1e-4 < dt_a <= max_gap_s:
                                    va = (measured[i + 2].xyz - nxt.xyz) / dt_a
                                    sa = float(np.linalg.norm(va))
                                    if sa >= min_speed_mps:
                                        a_after = float(np.degrees(np.arccos(np.clip(np.dot(v2, va) / (s2 * sa), -1.0, 1.0))))
                            if a_before is not None and a_after is not None:
                                break_pos = (i + 1) if a_before <= a_after else i
                            elif a_before is not None and a_before < 40.0:
                                break_pos = i + 1
                            else:
                                break_pos = i + 1
                        if break_pos > breaks[-1] and break_pos < len(measured):
                            breaks.append(break_pos)

    segments: List[Tuple[int, int]] = []
    for k, start_pos in enumerate(breaks):
        end_pos = (breaks[k + 1] - 1) if (k + 1 < len(breaks)) else (len(measured) - 1)
        if end_pos >= start_pos:
            segments.append((measured[start_pos].frame_idx, measured[end_pos].frame_idx))
    return segments

"""三维重建核验与可视化套件：离线交互式 3D HTML 核验台 + 4 联诊断图 + 双机 3D->2D 重投影叠加视频。"""
from __future__ import annotations

import base64
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np

from hawkeye.adjudication.landing import LandingResult
from hawkeye.calibration.court import (
    COURT_LENGTH,
    COURT_WIDTH_DOUBLES,
    get_court_ground_lines,
    get_net_lines,
)
from hawkeye.calibration.models import RigCalibration
from hawkeye.calibration.visualize import _draw_polyline_3d
from hawkeye.reconstruction.models import (
    FrameObservationBundle,
    Point3DState,
    SOURCE_EXTRAPOLATED,
    SOURCE_INTERPOLATED,
    SOURCE_PLANE_INTERSECT,
    SOURCE_TRIANGULATED,
    Trajectory3D,
)
from .shuttle_model import build_shuttlecock_mesh


# 统一配色方案（按来源清晰区分实测与估计点）
SOURCE_COLORS_HEX = {
    SOURCE_TRIANGULATED: "#00D4FF",      # 亮青：n >= 2 实测三角化
    SOURCE_PLANE_INTERSECT: "#FF9F1C",   # 橙色：n = 1 竖直平面求交
    SOURCE_INTERPOLATED: "#C084FC",      # 紫色：n = 0 缺口物理插值
    SOURCE_EXTRAPOLATED: "#FF4D6D",      # 红色：n = 0 末端物理外推
}

SOURCE_COLORS_BGR = {
    SOURCE_TRIANGULATED: (255, 212, 0),
    SOURCE_PLANE_INTERSECT: (28, 159, 255),
    SOURCE_INTERPOLATED: (252, 132, 192),
    SOURCE_EXTRAPOLATED: (109, 77, 255),
}


def render_verification_plots(
    trajectory: Trajectory3D,
    rig: RigCalibration,
    out_path: Path,
    *,
    landing: Optional[LandingResult] = None,
    title: str = "Hawk-Eye 3D Reconstruction Verification",
) -> Path:
    """生成 4 联静态高清核验图（3D 球场轨迹 / 顶视与落点不确定椭圆 / 高度-速度曲线 / 几何诊断残差）。"""
    valid = trajectory.valid_points()
    fig = plt.figure(figsize=(16, 10), dpi=150)
    fig.patch.set_facecolor("#F8FAFC")

    # 1. 左上：3D 球场与轨迹
    ax3d = fig.add_subplot(2, 2, 1, projection="3d")
    ax3d.set_facecolor("#FFFFFF")
    for p1, p2 in get_court_ground_lines():
        ax3d.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#1B5E20", lw=1.2)
    for p1, p2 in get_net_lines():
        ax3d.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#0284C7", lw=1.3)

    # 相机位置与朝向
    for cid, cam in rig.cameras.items():
        C = cam.camera_center
        look = cam.R.T @ np.array([0.0, 0.0, 1.8])
        ax3d.scatter([C[0]], [C[1]], [C[2]], color="#111827", s=45, marker="^")
        ax3d.plot([C[0], C[0] + look[0]], [C[1], C[1] + look[1]], [C[2], C[2] + look[2]], color="#64748B", lw=1.2)
        ax3d.text(C[0], C[1], C[2] + 0.25, cid, fontsize=7, color="#111827")

    if valid:
        # 按弧段分别绘制平滑轨迹（绝不跨弧段乱拉直线），并在击球/弹地交会点精准连接
        by_seg: Dict[int, List[Point3DState]] = {}
        for p in valid:
            by_seg.setdefault(p.segment_id, []).append(p)
        for seg_pts in by_seg.values():
            ax3d.plot(
                [p.x for p in seg_pts],
                [p.y for p in seg_pts],
                [0.0 for _ in seg_pts],
                color="#94A3B8",
                lw=1.0,
                ls="--",
                alpha=0.65,
            )
            ax3d.plot(
                [p.x for p in seg_pts],
                [p.y for p in seg_pts],
                [p.z for p in seg_pts],
                color="#334155",
                lw=1.3,
                alpha=0.75,
            )
        # 在击球/弹地事件处用准确交会点衔接相邻弧段（合并同类图例避免多拍图例堆叠）
        n_strikes = sum(1 for e in trajectory.events if e.event_type == "STRIKE")
        strike_labeled_3d = False
        for ev in trajectory.events:
            pts_b = by_seg.get(ev.segment_before)
            pts_a = by_seg.get(ev.segment_after)
            if pts_b:
                ax3d.plot([pts_b[-1].x, ev.x], [pts_b[-1].y, ev.y], [pts_b[-1].z, ev.z], color="#F59E0B", lw=1.6)
            if pts_a:
                ax3d.plot([ev.x, pts_a[0].x], [ev.y, pts_a[0].y], [ev.z, pts_a[0].z], color="#F59E0B", lw=1.6)
            if ev.event_type == "STRIKE":
                lbl = f"STRIKE ({n_strikes})" if not strike_labeled_3d else None
                strike_labeled_3d = True
                ax3d.scatter([ev.x], [ev.y], [ev.z], c="#F59E0B", edgecolor="#78350F", s=95, marker="D", zorder=8, label=lbl)
        for stype, color in SOURCE_COLORS_HEX.items():
            sub = [p for p in valid if p.source_type == stype]
            if sub:
                ax3d.scatter(
                    [p.x for p in sub],
                    [p.y for p in sub],
                    [p.z for p in sub],
                    c=color,
                    s=18,
                    label=f"{stype} ({len(sub)})",
                    depthshade=False,
                )
    if landing is not None and landing.x_m is not None and landing.y_m is not None:
        ax3d.scatter([landing.x_m], [landing.y_m], [0.02], c="#DC2626", s=95, marker="*", label=f"Landing ({landing.verdict})")

    ax3d.set_xlim(-1.2, COURT_WIDTH_DOUBLES + 1.2)
    ax3d.set_ylim(-5.0, COURT_LENGTH + 1.2)
    ax3d.set_zlim(0.0, max(5.5, max((p.z for p in valid), default=4.0) + 0.5))
    ax3d.set_xlabel("X (m) Width")
    ax3d.set_ylabel("Y (m) Length")
    ax3d.set_zlabel("Z (m) Height")
    ax3d.set_title("3D Court & Reconstructed Trajectory (Corner Origin)")
    ax3d.legend(loc="upper right", fontsize=7)

    # 2. 右上：俯视场地 + 落点与 95% 椭圆
    ax_top = fig.add_subplot(2, 2, 2)
    ax_top.set_facecolor("#ECFDF5")
    for p1, p2 in get_court_ground_lines():
        ax_top.plot([p1[0], p2[0]], [p1[1], p2[1]], color="#065F46", lw=1.4)
    ax_top.axhline(6.70, color="#0284C7", lw=1.8, ls="--", label="Net (Y=6.70m)")
    ax_top.plot([0.0], [0.0], marker="o", color="#DC2626", ms=6)
    ax_top.text(0.12, -0.35, "Origin (0,0)", fontsize=8, color="#DC2626")

    for stype, color in SOURCE_COLORS_HEX.items():
        sub = [p for p in valid if p.source_type == stype]
        if sub:
            ax_top.scatter([p.x for p in sub], [p.y for p in sub], c=color, s=16, label=stype, zorder=4)
    if valid:
        by_seg_top: Dict[int, List[Point3DState]] = {}
        for p in valid:
            by_seg_top.setdefault(p.segment_id, []).append(p)
        for seg_pts in by_seg_top.values():
            ax_top.plot([p.x for p in seg_pts], [p.y for p in seg_pts], color="#334155", lw=1.1, alpha=0.65, zorder=3)
        strike_idx_top = 0
        for ev in trajectory.events:
            pts_b = by_seg_top.get(ev.segment_before)
            pts_a = by_seg_top.get(ev.segment_after)
            if pts_b:
                ax_top.plot([pts_b[-1].x, ev.x], [pts_b[-1].y, ev.y], color="#F59E0B", lw=1.5, zorder=4)
            if pts_a:
                ax_top.plot([ev.x, pts_a[0].x], [ev.y, pts_a[0].y], color="#F59E0B", lw=1.5, zorder=4)
            if ev.event_type == "STRIKE":
                strike_idx_top += 1
                ax_top.scatter([ev.x], [ev.y], c="#F59E0B", edgecolor="#78350F", s=90, marker="D", zorder=7)
                txt = f"#{strike_idx_top} {ev.speed_after_mps*3.6:.0f}" if n_strikes > 3 else f"HIT {ev.speed_after_mps*3.6:.0f}km/h"
                ax_top.text(ev.x + 0.14, ev.y + 0.12, txt, fontsize=7.5 if n_strikes > 3 else 8, color="#B45309", fontweight="bold")

    if landing is not None and landing.x_m is not None and landing.y_m is not None:
        ax_top.scatter([landing.x_m], [landing.y_m], c="#DC2626", s=120, marker="*", zorder=6)
        if landing.cov_2d is not None:
            eigvals, eigvecs = np.linalg.eigh(landing.cov_2d)
            order = np.argsort(eigvals)[::-1]
            eigvals = np.maximum(eigvals[order], 1e-8)
            eigvecs = eigvecs[:, order]
            angle = float(np.degrees(np.arctan2(eigvecs[1, 0], eigvecs[0, 0])))
            w_ell = 2.0 * 2.4477 * math.sqrt(eigvals[0])
            h_ell = 2.0 * 2.4477 * math.sqrt(eigvals[1])
            ell = Ellipse(
                (landing.x_m, landing.y_m),
                width=w_ell,
                height=h_ell,
                angle=angle,
                edgecolor="#DC2626",
                facecolor="#FCA5A5",
                alpha=0.35,
                lw=1.6,
                zorder=5,
            )
            ax_top.add_patch(ell)
        d_cm = (landing.signed_distance_m or 0.0) * 100.0
        r_cm = (landing.r95_m or 0.0) * 100.0
        ax_top.set_title(
            f"Top-Down View | Verdict: {landing.verdict} (d={d_cm:+.1f} cm, R95={r_cm:.1f} cm, {landing.method})"
        )
    else:
        ax_top.set_title("Top-Down Court Projection | Mid-Rally Clip (No Ground Landing)")
    ax_top.set_aspect("equal", adjustable="box")
    ax_top.set_xlim(-1.2, COURT_WIDTH_DOUBLES + 1.2)
    ax_top.set_ylim(-1.2, COURT_LENGTH + 1.2)
    ax_top.set_xlabel("X (m)")
    ax_top.set_ylabel("Y (m)")
    ax_top.grid(True, alpha=0.25)

    # 3. 左下：高度 Z(t) 与速度 |v(t)| 随时间变化
    ax_z = fig.add_subplot(2, 2, 3)
    if valid:
        by_seg_z: Dict[int, List[Point3DState]] = {}
        for p in valid:
            by_seg_z.setdefault(p.segment_id, []).append(p)
        for seg_pts in by_seg_z.values():
            ax_z.plot([p.timestamp_s for p in seg_pts], [p.z for p in seg_pts], color="#475569", lw=1.2, alpha=0.75)
        strike_labeled_z = False
        for ev in trajectory.events:
            pts_b = by_seg_z.get(ev.segment_before)
            pts_a = by_seg_z.get(ev.segment_after)
            if pts_b:
                ax_z.plot([pts_b[-1].timestamp_s, ev.timestamp_s], [pts_b[-1].z, ev.z], color="#F59E0B", lw=1.5)
            if pts_a:
                ax_z.plot([ev.timestamp_s, pts_a[0].timestamp_s], [ev.z, pts_a[0].z], color="#F59E0B", lw=1.5)
            if ev.event_type == "STRIKE":
                lbl_z = f"STRIKE ({n_strikes})" if not strike_labeled_z else None
                strike_labeled_z = True
                ax_z.scatter([ev.timestamp_s], [ev.z], c="#F59E0B", edgecolor="#78350F", s=85, marker="D", zorder=8, label=lbl_z)
        for stype, color in SOURCE_COLORS_HEX.items():
            sub = [p for p in valid if p.source_type == stype]
            if sub:
                ax_z.scatter([p.timestamp_s for p in sub], [p.z for p in sub], c=color, s=16, label=stype)
        ax_z.axhline(1.55, color="#0284C7", ls="--", lw=1.0, label="Net height 1.55m")
        ax_z.axhline(0.0, color="#15803D", ls="-", lw=1.0)
        v_pts = [p for p in valid if p.velocity is not None]
        if v_pts:
            ax_v = ax_z.twinx()
            for seg_pts in by_seg_z.values():
                vp = [p for p in seg_pts if p.velocity is not None]
                if len(vp) >= 2:
                    ax_v.plot(
                        [p.timestamp_s for p in vp],
                        [float(np.linalg.norm(p.velocity)) for p in vp],
                        color="#9333EA",
                        lw=1.1,
                        alpha=0.5,
                    )
            ax_v.set_ylabel("Speed |v| (m/s)", color="#9333EA")
    ax_z.set_xlabel("Time (s)")
    ax_z.set_ylabel("Height Z (m)")
    ax_z.set_title("Height Z(t) & Speed Profile (Color = Source Branch)")
    ax_z.grid(True, alpha=0.25)
    ax_z.legend(loc="upper right", fontsize=7)

    # 4. 右下：重投影残差 (px)、公垂线距离 (cm) 与交会角 (deg)
    ax_diag = fig.add_subplot(2, 2, 4)
    tri_pts = [p for p in valid if p.source_type == SOURCE_TRIANGULATED]
    if tri_pts:
        f_idx = [p.frame_idx for p in tri_pts]
        rep = [p.reproj_err_px or 0.0 for p in tri_pts]
        rdist = [(p.ray_dist_m or 0.0) * 100.0 for p in tri_pts]
        ax_diag.plot(f_idx, rep, color="#0284C7", lw=1.4, label="Reproj err (px)")
        ax_diag.plot(f_idx, rdist, color="#EA580C", lw=1.4, label="Ray dist (cm)")
        ax_ang = ax_diag.twinx()
        ang = [p.intersection_angle_deg or 0.0 for p in tri_pts]
        ax_ang.plot(f_idx, ang, color="#16A34A", lw=1.1, ls="--", alpha=0.7, label="Angle (deg)")
        ax_ang.set_ylabel("Intersection Angle (deg)", color="#16A34A")
        ax_diag.legend(loc="upper left", fontsize=8)
    else:
        ax_diag.text(0.5, 0.5, "No multi-view triangulated frames", ha="center", va="center", transform=ax_diag.transAxes)
    ax_diag.set_xlabel("Global Frame Index")
    ax_diag.set_ylabel("Reproj Error (px) / Ray Dist (cm)")
    ax_diag.set_title("Triangulation Geometry Diagnostics")
    ax_diag.grid(True, alpha=0.25)

    counts = trajectory.summary_counts()
    d = trajectory.diagnostics
    subtitle = (
        f"{title}  |  TRI={counts[SOURCE_TRIANGULATED]}  PLANE={counts[SOURCE_PLANE_INTERSECT]}  "
        f"INTERP={counts[SOURCE_INTERPOLATED]}  EXTRAP={counts[SOURCE_EXTRAPOLATED]}  "
        f"|  Reproj med={d.get('reproj_err_median_px') or 0:.2f}px  "
        f"RayDist med={d.get('ray_dist_median_cm') or 0:.1f}cm  Angle med={d.get('angle_median_deg') or 0:.1f}deg"
    )
    fig.suptitle(subtitle, fontsize=11, fontweight="bold", color="#0F172A")
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out), dpi=150)
    plt.close(fig)
    return out


def render_reprojection_video(
    trajectory: Trajectory3D,
    bundles: Sequence[FrameObservationBundle],
    rig: RigCalibration,
    videos_by_cam: Dict[str, Path],
    out_video_path: Path,
    *,
    aligned_videos: bool = False,
    keyframes_out_path: Optional[Path] = None,
    max_output_width: int = 1920,
    trail_length: int = 18,
    active_only_padding: int = 12,
) -> Dict[str, Any]:
    """将 3D 球场线框与重建的 3D 羽毛球轨迹反向重投影回原双机/多机视频并拼成核验视频。

    每一帧画面同屏展示：
    - 绿色细线：3D 标准球场重投影线框（一眼验证标定）；
    - 黄色圆圈：原始 2D 检测坐标 (x_px, y_px)；
    - 青/橙/紫/红十字与拖尾：重建 3D 点反向投影 P·X_3D（一眼核验 3D 点是否紧贴真实球影！）。
    """
    cam_ids = [cid for cid in sorted(rig.cameras.keys()) if cid in videos_by_cam and Path(videos_by_cam[cid]).is_file()]
    if not cam_ids:
        raise FileNotFoundError("没有可用于生成重投影核验视频的相机视频文件")

    state_by_frame = {p.frame_idx: p for p in trajectory.points}
    bundle_by_frame = {b.global_frame_idx: b for b in bundles}

    # 确定有效帧范围（如果有 3D 轨迹，聚焦在有球的帧段附近，大幅提速并方便核验）
    valid_frames = [p.frame_idx for p in trajectory.points if p.has_position]
    if valid_frames:
        f_start = max(0, min(valid_frames) - active_only_padding)
        f_end = min(len(bundles) - 1, max(valid_frames) + active_only_padding)
    else:
        f_start = 0
        f_end = max(0, len(bundles) - 1)

    caps = {cid: cv2.VideoCapture(str(videos_by_cam[cid])) for cid in cam_ids}
    # 预计算静态球场线框底图叠加层，避免逐帧重绘几十条 3D 折线
    wireframe_masks: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    panel_sizes: Dict[str, Tuple[int, int]] = {}
    for cid in cam_ids:
        cap = caps[cid]
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        panel_sizes[cid] = (w, h)
        overlay = np.zeros((h, w, 3), dtype=np.uint8)
        cam = rig.cameras[cid]
        for p1, p2 in get_court_ground_lines():
            _draw_polyline_3d(overlay, cam, p1, p2, (40, 210, 80), thickness=1, samples=22)
        for p1, p2 in get_net_lines():
            _draw_polyline_3d(overlay, cam, p1, p2, (230, 200, 40), thickness=1, samples=16)
        mask = np.any(overlay > 0, axis=2)
        wireframe_masks[cid] = (overlay, mask)

    # 计算输出拼接尺寸
    raw_total_w = sum(panel_sizes[cid][0] for cid in cam_ids)
    raw_h = max(panel_sizes[cid][1] for cid in cam_ids)
    scale = min(1.0, float(max_output_width) / max(1, raw_total_w))
    out_w = int(round(raw_total_w * scale)) // 2 * 2
    out_h = int(round(raw_h * scale)) // 2 * 2

    out_path = Path(out_video_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(out_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        float(trajectory.nominal_fps or 60.0),
        (out_w, out_h),
    )

    # 为每个相机维护当前读取指针（顺序读取比随机 seek 快很多且精确）
    cur_pos = {cid: -1 for cid in cam_ids}
    last_frame = {cid: np.zeros((panel_sizes[cid][1], panel_sizes[cid][0], 3), dtype=np.uint8) for cid in cam_ids}

    def read_cam_frame(cid: str, target_0based: int) -> np.ndarray:
        if target_0based < 0:
            return last_frame[cid].copy()
        cap = caps[cid]
        if target_0based < cur_pos[cid] or target_0based - cur_pos[cid] > 15:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_0based)
            cur_pos[cid] = target_0based - 1
        while cur_pos[cid] < target_0based:
            ok, frm = cap.read()
            if not ok:
                break
            cur_pos[cid] += 1
            last_frame[cid] = frm
        return last_frame[cid].copy()

    # 抽选 6 个代表性关键帧生成联系表便于一键静态核验
    key_candidates = valid_frames if valid_frames else list(range(f_start, f_end + 1))
    key_indices = set(
        int(key_candidates[i])
        for i in np.linspace(0, max(0, len(key_candidates) - 1), min(6, len(key_candidates)), dtype=int)
    ) if key_candidates else set()
    key_snapshots: List[np.ndarray] = []

    trail_3d: List[Tuple[np.ndarray, str, int]] = []
    written = 0
    try:
        for gidx in range(f_start, f_end + 1):
            st = state_by_frame.get(gidx)
            bd = bundle_by_frame.get(gidx)
            if st is not None and st.has_position:
                trail_3d.append((st.xyz, st.source_type, st.segment_id))
                if len(trail_3d) > trail_length:
                    trail_3d.pop(0)

            panels = []
            for cid in cam_ids:
                cam = rig.cameras[cid]
                # 定位该相机原始视频中的 0-based 帧号
                if bd is not None and cid in bd.observations and bd.observations[cid].raw_frame_index is not None:
                    raw_0 = bd.observations[cid].raw_frame_index - 1
                else:
                    raw_0 = gidx
                frm = read_cam_frame(cid, raw_0)

                # 半透明叠加 3D 球场线框
                wf, mask = wireframe_masks[cid]
                frm[mask] = (0.45 * frm[mask] + 0.55 * wf[mask]).astype(np.uint8)

                # 绘制 3D 重建拖尾投影（仅在同一弧段且画面合理邻域内连线，绝不跨断口乱拉直线）
                if len(trail_3d) >= 2:
                    pts_t = np.asarray([item[0] for item in trail_3d], dtype=np.float64)
                    uvs_t = cam.project(pts_t, with_distortion=True)
                    for k in range(len(uvs_t) - 1):
                        if trail_3d[k][2] != trail_3d[k + 1][2]:
                            continue
                        if not (
                            cam.is_in_image(uvs_t[k][0], uvs_t[k][1], margin=120)
                            and cam.is_in_image(uvs_t[k + 1][0], uvs_t[k + 1][1], margin=120)
                        ):
                            continue
                        p1 = (int(round(uvs_t[k][0])), int(round(uvs_t[k][1])))
                        p2 = (int(round(uvs_t[k + 1][0])), int(round(uvs_t[k + 1][1])))
                        col = SOURCE_COLORS_BGR.get(trail_3d[k + 1][1], (255, 255, 255))
                        cv2.line(frm, p1, p2, col, 2, cv2.LINE_AA)

                # 原始 2D 检测圆圈（黄色）
                obs_2d = bd.observations.get(cid) if bd is not None else None
                if obs_2d is not None and obs_2d.is_usable():
                    cv2.circle(
                        frm,
                        (int(round(obs_2d.x_px)), int(round(obs_2d.y_px))),
                        10,
                        (0, 240, 255),
                        2,
                        cv2.LINE_AA,
                    )

                # 当前 3D 重建点反向投影（按来源着色十字 + 实测残差；高球出顶边时在画面顶端标出水平追踪指示）
                if st is not None and st.has_position:
                    uv3 = cam.project(st.xyz, with_distortion=True)
                    col = SOURCE_COLORS_BGR.get(st.source_type, (255, 255, 255))
                    if cam.is_in_image(uv3[0], uv3[1], margin=20):
                        pt_i = (int(round(uv3[0])), int(round(uv3[1])))
                        cv2.drawMarker(frm, pt_i, (20, 20, 20), cv2.MARKER_CROSS, 24, 4, cv2.LINE_AA)
                        cv2.drawMarker(frm, pt_i, col, cv2.MARKER_CROSS, 22, 2, cv2.LINE_AA)
                        if obs_2d is not None and obs_2d.is_usable():
                            e_px = float(np.hypot(uv3[0] - obs_2d.x_px, uv3[1] - obs_2d.y_px))
                            cv2.putText(
                                frm,
                                f"e={e_px:.1f}px",
                                (pt_i[0] + 14, pt_i[1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.65,
                                col,
                                2,
                                cv2.LINE_AA,
                            )
                    elif uv3[1] < 0 and np.isfinite(uv3[0]):
                        ux = int(np.clip(round(uv3[0]), 60, frm.shape[1] - 320))
                        cv2.drawMarker(frm, (ux, 58), col, cv2.MARKER_TRIANGLE_UP, 18, 2, cv2.LINE_AA)
                        cv2.putText(
                            frm,
                            f"HIGH ARC Z={st.z:.2f}m (ABOVE FOV)",
                            (ux + 16, 65),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.60,
                            col,
                            2,
                            cv2.LINE_AA,
                        )

                # 顶部状态条
                cv2.rectangle(frm, (0, 0), (frm.shape[1], 42), (18, 22, 28), -1)
                if st is not None and st.has_position:
                    hud = (
                        f"{cid} | F={gidx} t={st.timestamp_s:.2f}s | {st.source_type} (n={st.num_views}) | "
                        f"XYZ=({st.x:.2f}, {st.y:.2f}, {st.z:.2f})m"
                    )
                    txt_col = SOURCE_COLORS_BGR.get(st.source_type, (240, 240, 240))
                else:
                    hud = f"{cid} | F={gidx} | NO 3D"
                    txt_col = (180, 180, 180)
                cv2.putText(frm, hud, (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.72, txt_col, 2, cv2.LINE_AA)
                panels.append(frm)

            combined = np.hstack(panels)
            if combined.shape[1] != out_w or combined.shape[0] != out_h:
                combined = cv2.resize(combined, (out_w, out_h), interpolation=cv2.INTER_AREA)
            writer.write(combined)
            written += 1
            if gidx in key_indices:
                key_snapshots.append(combined.copy())
    finally:
        writer.release()
        for cap in caps.values():
            cap.release()

    if keyframes_out_path is not None and key_snapshots:
        # 2 列 × N 行拼接关键帧核验大图
        cell_w = 960
        cell_h = int(round(cell_w * out_h / max(1, out_w)))
        thumbs = [cv2.resize(img, (cell_w, cell_h), interpolation=cv2.INTER_AREA) for img in key_snapshots]
        cols = 2 if len(thumbs) >= 2 else 1
        rows = (len(thumbs) + cols - 1) // cols
        grid = np.full((rows * cell_h, cols * cell_w, 3), 20, dtype=np.uint8)
        for idx, th in enumerate(thumbs):
            r, c = divmod(idx, cols)
            grid[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w] = th
        kp = Path(keyframes_out_path)
        kp.parent.mkdir(parents=True, exist_ok=True)
        ok, buf = cv2.imencode(kp.suffix.lower() or ".jpg", grid)
        if ok:
            buf.tofile(str(kp))

    return {
        "video_path": str(out_path),
        "frames_written": written,
        "frame_range": [f_start, f_end],
        "keyframes_saved": len(key_snapshots),
    }


def _compute_damped_skirt_axes(points: Sequence[Point3DState], tau_s: float = 0.020) -> Dict[int, Tuple[float, float, float]]:
    """计算带 20 ms 气动指数阻尼的羽毛球球裙轴向（局部 +Z 指向 -v），消除击球瞬间生硬 180° 闪变。"""
    axes: Dict[int, Tuple[float, float, float]] = {}
    prev_axis: Optional[np.ndarray] = None
    prev_t: Optional[float] = None
    for p in points:
        if not p.has_position:
            continue
        target: Optional[np.ndarray] = None
        if p.velocity is not None:
            v = np.asarray(p.velocity, dtype=np.float64)
            spd = float(np.linalg.norm(v))
            if spd >= 0.85:
                target = -v / spd
            elif p.z is not None and p.z < 0.14:
                hs = float(math.hypot(v[0], v[1]))
                if hs > 0.04:
                    tilt = math.radians(38.0)
                    target = np.array(
                        [-math.cos(tilt) * (v[0] / hs), -math.cos(tilt) * (v[1] / hs), math.sin(tilt)],
                        dtype=np.float64,
                    )
        if target is None:
            cur = prev_axis.copy() if prev_axis is not None else np.array([0.0, -0.94, 0.34], dtype=np.float64)
        elif prev_axis is not None and prev_t is not None and 0.0 < (p.timestamp_s - prev_t) <= 0.15:
            dt = float(p.timestamp_s - prev_t)
            dot_v = float(np.clip(np.dot(prev_axis, target), -1.0, 1.0))
            ang = math.acos(dot_v)
            rot_axis = np.cross(prev_axis, target)
            rn = float(np.linalg.norm(rot_axis))
            if rn > 1e-8 and ang > 1e-5:
                k = rot_axis / rn
                theta = ang * (1.0 - math.exp(-dt / max(1e-4, tau_s)))
                # Rodrigues 旋转公式（无需额外依赖）
                cur = (
                    prev_axis * math.cos(theta)
                    + np.cross(k, prev_axis) * math.sin(theta)
                    + k * float(np.dot(k, prev_axis)) * (1.0 - math.cos(theta))
                )
                cn = float(np.linalg.norm(cur))
                if cn > 1e-9:
                    cur = cur / cn
            else:
                cur = target
        else:
            cur = target
        prev_axis = cur
        prev_t = float(p.timestamp_s)
        axes[p.frame_idx] = (round(float(cur[0]), 4), round(float(cur[1]), 4), round(float(cur[2]), 4))
    return axes


def _extract_landing_closeup(
    landing: Optional[LandingResult],
    rig: RigCalibration,
    videos_by_cam: Optional[Dict[str, Path]],
    bundles: Optional[List[FrameObservationBundle]],
    aligned_videos: bool = False,
) -> Optional[Dict[str, Any]]:
    """当有原始视频且检出落点时，提取触地前后 [-8, +12] 帧的局部特写图（base64 JPEG）供 0.2× 慢放核验。"""
    if (
        landing is None
        or landing.x_m is None
        or landing.y_m is None
        or landing.frame_idx is None
        or not videos_by_cam
    ):
        return None
    cam_cands = [c for c in (landing.used_cameras or []) if c in videos_by_cam and c in rig.cameras]
    if not cam_cands:
        cam_cands = [c for c in rig.cameras if c in videos_by_cam]
    if not cam_cands:
        return None
    cid = cam_cands[0]
    vpath = Path(videos_by_cam[cid])
    if not vpath.is_file():
        return None

    cam = rig.cameras[cid]
    uv_land = cam.project(np.array([landing.x_m, landing.y_m, landing.z_m], dtype=np.float64), with_distortion=True)
    u0, v0 = float(uv_land[0]), float(uv_land[1])
    if not (0 <= u0 < cam.image_width and 0 <= v0 < cam.image_height):
        return None

    impact_f = int(landing.frame_idx)
    f_lo = max(0, impact_f - 8)
    f_hi = impact_f + 12

    # 建立 global_frame_idx -> 视频 0-based 帧索引映射（兼容 WARN 丢脉冲未对齐视频）
    raw_idx_map: Dict[int, int] = {}
    if bundles and not aligned_videos:
        for b in bundles:
            obs = b.observations.get(cid)
            if obs is not None and obs.raw_frame_index is not None and obs.raw_frame_index >= 1:
                raw_idx_map[b.global_frame_idx] = int(obs.raw_frame_index) - 1

    cap = cv2.VideoCapture(str(vpath))
    if not cap.isOpened():
        return None
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if w <= 0 or h <= 0 or total_v <= 0:
            return None
        crop_w, crop_h = min(360, w), min(270, h)
        left = max(0, min(w - crop_w, int(round(u0)) - crop_w // 2))
        top = max(0, min(h - crop_h, int(round(v0)) - crop_h // 2))
        frames_out: List[Dict[str, Any]] = []
        for gf in range(f_lo, f_hi + 1):
            vidx = raw_idx_map.get(gf, gf)
            if vidx < 0 or vidx >= total_v:
                continue
            cap.set(cv2.CAP_PROP_POS_FRAMES, vidx)
            ok, img = cap.read()
            if not ok or img is None:
                continue
            crop = img[top : top + crop_h, left : left + crop_w]
            ok_enc, buf = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 86])
            if not ok_enc:
                continue
            frames_out.append(
                {
                    "f": gf,
                    "img": "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii"),
                }
            )
    finally:
        cap.release()

    if len(frames_out) < 3:
        return None
    return {
        "camera": cid,
        "impact_f": impact_f,
        "width": crop_w,
        "height": crop_h,
        "cross": [round(u0 - left, 1), round(v0 - top, 1)],
        "frames": frames_out,
    }


def export_interactive_3d_html(
    trajectory: Trajectory3D,
    rig: RigCalibration,
    out_html_path: Path,
    *,
    landing: Optional[LandingResult] = None,
    title: str = "Hawk-Eye 3D 羽毛球三维重建核验台",
    videos_by_cam: Optional[Dict[str, Path]] = None,
    bundles: Optional[List[FrameObservationBundle]] = None,
    aligned_videos: bool = False,
) -> Path:
    """导出纯离线单文件交互式 3D 核验 HTML（双击浏览器打开，支持 360° 鼠标旋转/缩放、高度波形时间轴、球姿预览与落地慢放特写）。"""
    court_lines = [[list(p1), list(p2)] for p1, p2 in get_court_ground_lines()]
    net_lines = [[list(p1), list(p2)] for p1, p2 in get_net_lines()]

    cam_data = []
    for cid, cam in rig.cameras.items():
        C = cam.camera_center
        # 构造相机视锥 4 条棱用于 3D 空间方位核验
        corners_px = [(0, 0), (cam.image_width - 1, 0), (cam.image_width - 1, cam.image_height - 1), (0, cam.image_height - 1)]
        frustum = []
        for ux, vy in corners_px:
            _, d = cam.pixel_to_ray(ux, vy)
            frustum.append((C + 1.4 * d).tolist())
        cam_data.append(
            {
                "id": cid,
                "center": C.tolist(),
                "frustum": frustum,
                "rmse": round(float(cam.reproj_rmse_px), 2),
            }
        )

    damped_axes = _compute_damped_skirt_axes(trajectory.points)
    pts_payload = []
    for p in trajectory.points:
        if not p.has_position:
            continue
        sig = p.sigma_xyz_m or (0.0, 0.0, 0.0)
        spd = float(np.linalg.norm(p.velocity)) if p.velocity is not None else None
        ax_vec = damped_axes.get(p.frame_idx)
        pts_payload.append(
            {
                "f": p.frame_idx,
                "t": round(float(p.timestamp_s), 4),
                "x": round(float(p.x), 4),
                "y": round(float(p.y), 4),
                "z": round(float(p.z), 4),
                "rx": None if p.raw_x is None else round(float(p.raw_x), 4),
                "ry": None if p.raw_y is None else round(float(p.raw_y), 4),
                "rz": None if p.raw_z is None else round(float(p.raw_z), 4),
                "vx": None if p.vx is None else round(float(p.vx), 3),
                "vy": None if p.vy is None else round(float(p.vy), 3),
                "vz": None if p.vz is None else round(float(p.vz), 3),
                "ax": None if ax_vec is None else ax_vec[0],
                "ay": None if ax_vec is None else ax_vec[1],
                "az": None if ax_vec is None else ax_vec[2],
                "spd": None if spd is None else round(spd, 2),
                "n": p.num_views,
                "cams": p.used_cameras,
                "src": p.source_type,
                "rep": None if p.reproj_err_px is None else round(float(p.reproj_err_px), 2),
                "rdist_cm": None if p.ray_dist_m is None else round(float(p.ray_dist_m * 100.0), 2),
                "ang": None if p.intersection_angle_deg is None else round(float(p.intersection_angle_deg), 1),
                "sig_cm": [round(s * 100.0, 1) for s in sig],
                "conf": round(float(p.confidence), 3),
                "seg": p.segment_id,
                "notes": p.notes,
            }
        )

    landing_payload = None
    if landing is not None and landing.x_m is not None and landing.y_m is not None:
        ell_pts = []
        if landing.cov_2d is not None:
            eigvals, eigvecs = np.linalg.eigh(landing.cov_2d)
            eigvals = np.maximum(eigvals, 1e-8)
            for th in np.linspace(0, 2 * math.pi, 48):
                local = np.array([2.4477 * math.sqrt(eigvals[0]) * math.cos(th), 2.4477 * math.sqrt(eigvals[1]) * math.sin(th)])
                wxy = np.array([landing.x_m, landing.y_m]) + eigvecs @ local
                ell_pts.append([round(float(wxy[0]), 4), round(float(wxy[1]), 4), 0.01])
        landing_payload = {
            "verdict": landing.verdict,
            "method": landing.method,
            "mode": landing.mode,
            "f": landing.frame_idx,
            "x": round(float(landing.x_m), 4),
            "y": round(float(landing.y_m), 4),
            "d_cm": round(float((landing.signed_distance_m or 0.0) * 100.0), 2),
            "r95_cm": round(float((landing.r95_m or 0.0) * 100.0), 2),
            "line": landing.nearest_line,
            "ellipse": ell_pts,
            "notes": landing.notes,
        }

    events_payload = [
        {
            "type": ev.event_type,
            "f": ev.frame_idx,
            "t": round(float(ev.timestamp_s), 4),
            "x": round(float(ev.x), 4),
            "y": round(float(ev.y), 4),
            "z": round(float(ev.z), 4),
            "v_in": round(float(ev.speed_before_mps), 2),
            "v_out": round(float(ev.speed_after_mps), 2),
            "kmh_out": round(float(ev.speed_after_mps * 3.6), 1),
            "deg": round(float(ev.deflection_deg), 1),
            "gap_cm": round(float(ev.junction_gap_m * 100.0), 1),
            "seg_before": ev.segment_before,
            "seg_after": ev.segment_after,
            "notes": ev.notes,
        }
        for ev in trajectory.events
    ]

    landing_closeup = _extract_landing_closeup(landing, rig, videos_by_cam, bundles, aligned_videos=aligned_videos)
    shuttle_mesh = build_shuttlecock_mesh(cork_lat_steps=5, cork_lon_steps=16, vane_length_steps=5)
    data_blob = {
        "title": title,
        "courtLines": court_lines,
        "netLines": net_lines,
        "cameras": cam_data,
        "points": pts_payload,
        "events": events_payload,
        "landing": landing_payload,
        "landingCloseup": landing_closeup,
        "shuttleMesh": shuttle_mesh.to_compact_json_dict(),
        "summary": trajectory.summary_counts(),
        "diagnostics": trajectory.diagnostics,
    }
    data_json = json.dumps(data_blob, ensure_ascii=False)

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<title>{title}</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: "Microsoft YaHei", "Segoe UI", sans-serif; }}
  body {{ background: #0B1120; color: #E2E8F0; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }}
  header {{ display: flex; align-items: center; justify-content: space-between; padding: 10px 18px; background: #111827; border-bottom: 1px solid #1F2937; }}
  header h1 {{ font-size: 16px; font-weight: 600; color: #F8FAFC; }}
  .badge {{ padding: 4px 12px; border-radius: 999px; font-weight: 700; font-size: 13px; letter-spacing: 0.5px; }}
  .badge-IN {{ background: #065F46; color: #6EE7B7; border: 1px solid #10B981; }}
  .badge-OUT {{ background: #7F1D1D; color: #FCA5A5; border: 1px solid #EF4444; }}
  .badge-REVIEW {{ background: #78350F; color: #FDE68A; border: 1px solid #F59E0B; }}
  .main {{ flex: 1; display: flex; min-height: 0; }}
  .stage {{ flex: 1; position: relative; background: radial-gradient(circle at 50% 35%, #162238 0%, #090E1A 100%); }}
  canvas {{ width: 100%; height: 100%; display: block; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  .sidebar {{ width: 320px; background: #111827; border-left: 1px solid #1F2937; padding: 14px; overflow-y: auto; display: flex; flex-direction: column; gap: 12px; }}
  .card {{ background: #1E293B; border: 1px solid #334155; border-radius: 8px; padding: 11px 12px; }}
  .card h2 {{ font-size: 13px; color: #93C5FD; margin-bottom: 8px; text-transform: uppercase; letter-spacing: 0.4px; }}
  .btn-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }}
  button {{ background: #334155; color: #F1F5F9; border: 1px solid #475569; border-radius: 6px; padding: 6px 8px; font-size: 12px; cursor: pointer; }}
  button:hover {{ background: #475569; }}
  button.primary {{ background: #0284C7; border-color: #38BDF8; }}
  .kv {{ display: flex; justify-content: space-between; font-size: 12px; padding: 3px 0; border-bottom: 1px dashed #334155; }}
  .kv:last-child {{ border-bottom: none; }}
  .kv .k {{ color: #94A3B8; }}
  .kv .v {{ color: #F8FAFC; font-family: Consolas, monospace; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 8px; font-size: 12px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
  .controls {{ background: #111827; border-top: 1px solid #1F2937; padding: 8px 18px 10px; display: flex; flex-direction: column; gap: 6px; }}
  .controls-row {{ display: flex; align-items: center; gap: 10px; }}
  .profile-wrap {{ position: relative; height: 52px; width: 100%; background: #0B1220; border: 1px solid #1E293B; border-radius: 6px; overflow: hidden; cursor: crosshair; }}
  #profileCanvas {{ width: 100%; height: 100%; display: block; }}
  #profileCursor {{ position: absolute; top: 0; bottom: 0; width: 2px; background: #FFFFFF; box-shadow: 0 0 6px #38BDF8; pointer-events: none; }}
  #poseCanvas {{ width: 100%; height: 136px; display: block; background: radial-gradient(circle at 50% 45%, #16243A 0%, #0B1220 100%); border-radius: 6px; border: 1px solid #334155; }}
  input[type=range] {{ flex: 1; accent-color: #38BDF8; }}
  label.chk {{ display: flex; align-items: center; gap: 6px; font-size: 12px; color: #CBD5E1; margin-top: 4px; cursor: pointer; }}
  .hint {{ position: absolute; left: 14px; bottom: 12px; font-size: 12px; color: #94A3B8; background: rgba(15,23,42,0.75); padding: 6px 10px; border-radius: 6px; pointer-events: none; }}
  .hud-top {{ position: absolute; left: 14px; top: 12px; font-size: 12px; color: #E2E8F0; background: rgba(15,23,42,0.78); border: 1px solid rgba(56,189,248,0.35); padding: 7px 12px; border-radius: 8px; pointer-events: none; font-family: "Microsoft YaHei", Consolas, monospace; line-height: 1.5; }}
</style>
</head>
<body>
<header>
  <h1 id="title">Hawk-Eye 3D</h1>
  <div style="display:flex;align-items:center;gap:10px;">
    <button id="btnCloseup" style="display:none;" onclick="toggleLandingCloseup()">🎬 落地实拍 0.2× 慢放</button>
    <div id="verdictBox"></div>
  </div>
</header>
<div class="main">
  <div class="stage">
    <canvas id="canvas"></canvas>
    <div class="hud-top" id="hudTop">准备回放...</div>
    <div class="hint">左键拖动旋转视角 · 滚轮缩放 · 右键拖动平移 · 空格播放/暂停 · 方向键逐帧 · [ / ] 切拍</div>
  </div>
  <aside class="sidebar">
    <div class="card">
      <h2>轨迹显示模式（走过后渐进）</h2>
      <div class="btn-grid">
        <button id="modeStrokeProg" class="primary" onclick="setTrailMode('stroke_prog')">当前拍渐进</button>
        <button id="modeCumProg" onclick="setTrailMode('cum_prog')">累计渐进</button>
        <button id="modeAll" onclick="setTrailMode('all')">全景总览</button>
      </div>
      <label class="chk"><input type="checkbox" id="chkPastGhost" checked onchange="render()"> 历史已飞过弧段淡化留影</label>
      <label class="chk"><input type="checkbox" id="chkShowDots" onchange="render()"> 显示逐帧采样圆点（默认纯平滑丝带）</label>
      <label class="chk"><input type="checkbox" id="chkRawCompare" onchange="render()"> 叠加平滑前原始 n-分支点对比</label>
    </div>
    <div class="card">
      <h2>预设视角与模型</h2>
      <div class="btn-grid">
        <button onclick="setView('iso')">3D 斜视</button>
        <button onclick="setView('top')">顶视俯拍</button>
        <button onclick="setView('side')">侧面高度</button>
        <button onclick="setView('behind')">底线后视</button>
        <button onclick="setView('ball')">特写球体</button>
        <button onclick="setView('landing')">聚焦落点</button>
      </div>
      <label class="chk"><input type="checkbox" id="chkShuttle" checked onchange="render()"> 显示 BWF 16 羽标准羽毛球模型</label>
      <label class="chk"><input type="checkbox" id="chkLandShuttle" checked onchange="render()"> 落点处显示 1:1 真实触地球影</label>
      <div style="display:flex;align-items:center;gap:6px;margin-top:6px;font-size:12px;color:#CBD5E1;">
        <span>球体比例</span>
        <input type="range" id="shuttleScale" min="1" max="8" step="0.5" value="3.5" oninput="onScaleChange(this.value)" style="flex:1;" />
        <span id="scaleVal" style="font-family:Consolas,monospace;min-width:34px;text-align:right;">3.5×</span>
      </div>
      <div class="btn-grid" style="margin-top:5px;">
        <button onclick="setShuttleScale(1.0)">1× 真实</button>
        <button onclick="setShuttleScale(3.5)">3.5× 飞行</button>
        <button onclick="setShuttleScale(6.0)">6× 全局</button>
      </div>
      <label class="chk"><input type="checkbox" id="chkCams" checked onchange="render()"> 显示相机机位与视锥</label>
      <label class="chk"><input type="checkbox" id="chkShadow" checked onchange="render()"> 显示地面垂直阴影线</label>
      <label class="chk"><input type="checkbox" id="chkEvents" checked onchange="render()"> 显示击球/触地冲击波标记</label>
    </div>
    <div class="card">
      <h2>击球与弹地事件（点击跳转）</h2>
      <div id="eventsBox" style="display:flex;flex-direction:column;gap:6px;"></div>
    </div>
    <div class="card">
      <h2>点位来源图例</h2>
      <div class="legend" id="legendBox"></div>
    </div>
    <div class="card">
      <h2>羽毛球姿态 · 放大预览（20ms 气动阻尼）</h2>
      <canvas id="poseCanvas" width="280" height="136"></canvas>
    </div>
    <div class="card">
      <h2>当前帧三维核验</h2>
      <div id="frameInfo"></div>
    </div>
    <div class="card">
      <h2>落点独立判罚</h2>
      <div id="landingInfo"></div>
    </div>
    <div class="card">
      <h2>整段几何质检汇总</h2>
      <div id="diagInfo"></div>
    </div>
  </aside>
</div>
<div class="controls">
  <div class="profile-wrap" id="profileWrap" title="点击或拖动高度波形图直接跳帧">
    <canvas id="profileCanvas"></canvas>
    <div id="profileCursor"></div>
  </div>
  <div class="controls-row">
    <button class="primary" id="btnPlay" onclick="togglePlay()">播放</button>
    <button onclick="stepStroke(-1)" title="跳转到上一拍起点">⏮ 上一拍</button>
    <button onclick="stepStroke(1)" title="跳转到下一拍起点">下一拍 ⏭</button>
    <button onclick="setSpeed(0.25)" id="spd025">0.25×</button>
    <button class="primary" onclick="setSpeed(0.5)" id="spd050">0.5×</button>
    <button onclick="setSpeed(1.0)" id="spd100">1.0×</button>
    <button onclick="manualStep(-1)">◀</button>
    <button onclick="manualStep(1)">▶</button>
    <input type="range" id="slider" min="0" max="0" value="0" oninput="onSlide(this.value)" />
    <span id="frameLabel" style="font-family:Consolas,monospace;font-size:13px;min-width:145px;text-align:right;">0 / 0</span>
  </div>
</div>
<script>
const DATA = {data_json};
const COLORS = {{
  TRIANGULATED: "#00D4FF",
  PLANE_INTERSECT: "#FF9F1C",
  INTERPOLATED: "#C084FC",
  EXTRAPOLATED: "#FF4D6D"
}};

// 统计按时间先后排序的各飞行拍次范围，并建立真实视频帧时钟索引（杜绝任何跨缺口瞬移）
const STROKE_RANGES = [];
const FRAME_TO_IDX = new Map();
for (let i = 0; i < DATA.points.length; i++) {{
  FRAME_TO_IDX.set(DATA.points[i].f, i);
  const s = DATA.points[i].seg;
  if (!STROKE_RANGES.length || STROKE_RANGES[STROKE_RANGES.length - 1].seg !== s) {{
    STROKE_RANGES.push({{ seg: s, start: i, end: i }});
  }} else {{
    STROKE_RANGES[STROKE_RANGES.length - 1].end = i;
  }}
}}
const MIN_F = DATA.points.length ? DATA.points[0].f : 0;
const MAX_F = DATA.points.length ? DATA.points[DATA.points.length - 1].f : 0;

document.getElementById("title").textContent = DATA.title;
const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

let camYaw = -0.48, camPitch = 0.40, camDist = 17.5;
let target = [3.05, 6.2, 1.0];
let curGlobalF = MIN_F;
let curIdx = 0;
let hasCurFrame = FRAME_TO_IDX.has(curGlobalF);
let playing = false, playTimer = null, playSpeed = 0.5;
let trailMode = "stroke_prog"; // "stroke_prog" | "cum_prog" | "all"
let closeupMode = false;
const CLOSEUP_IMGS = new Map();
if (DATA.landingCloseup && DATA.landingCloseup.frames && DATA.landingCloseup.frames.length) {{
  const btnC = document.getElementById("btnCloseup");
  if (btnC) btnC.style.display = "inline-block";
  for (const fr of DATA.landingCloseup.frames) {{
    const im = new Image();
    im.onload = () => {{ if (!playing) render(); }};
    im.src = fr.img;
    CLOSEUP_IMGS.set(fr.f, im);
  }}
}}
const PEAK_Z = Math.max(2.0, ...DATA.points.map(p => p.z || 0));
const profileCanvas = document.getElementById("profileCanvas");
const pctx = profileCanvas ? profileCanvas.getContext("2d") : null;
const poseCanvas = document.getElementById("poseCanvas");
const poseCtx = poseCanvas ? poseCanvas.getContext("2d") : null;

function syncIdxFromGlobalF() {{
  if (!DATA.points.length) {{ curIdx = 0; hasCurFrame = false; return; }}
  if (FRAME_TO_IDX.has(curGlobalF)) {{
    curIdx = FRAME_TO_IDX.get(curGlobalF);
    hasCurFrame = true;
    return;
  }}
  hasCurFrame = false;
  let last = 0;
  for (let i = 0; i < DATA.points.length; i++) {{
    if (DATA.points[i].f <= curGlobalF) last = i;
    else break;
  }}
  curIdx = last;
}}

function resize() {{
  const rect = canvas.parentElement.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.max(1, Math.floor(rect.width * dpr));
  canvas.height = Math.max(1, Math.floor(rect.height * dpr));
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  drawProfile();
  render();
}}
window.addEventListener("resize", resize);

function project3D(p) {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const dx = p[0] - target[0], dy = p[1] - target[1], dz = p[2] - target[2];
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const cp = Math.cos(camPitch), sp = Math.sin(camPitch);
  // 严格右手系轨道相机：camYaw=0, camPitch=0 时相机位于近底线后方(-Y)朝远场(+Y)观察，
  // 屏幕右向=+X、屏幕上向=+Z、视线深度沿+Y递增（det=+1，与真实球场左右完全一致）
  const x1 = cy * dx + sy * dy;
  const y1 = -sy * dx + cy * dy;
  const z1 = dz;
  const x2 = x1;
  const y2 = sp * y1 + cp * z1;
  const z2 = cp * y1 - sp * z1;
  const depth = camDist + z2;
  if (depth < 0.25) return null;
  const f = Math.min(w, h) * 1.05;
  return [w * 0.5 + (x2 * f) / depth, h * 0.5 - (y2 * f) / depth, depth];
}}

function drawSeg(a, b, color, width, dash=[], alpha=1.0) {{
  const pa = project3D(a), pb = project3D(b);
  if (!pa || !pb) return;
  ctx.save();
  ctx.globalAlpha = alpha;
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.setLineDash(dash);
  ctx.beginPath();
  ctx.moveTo(pa[0], pa[1]);
  ctx.lineTo(pb[0], pb[1]);
  ctx.stroke();
  ctx.restore();
}}

// ---------- BWF 国际标准 16 羽羽毛球 3D 渲染器（带法向光照 + 深度排序 + 20ms 阻尼飞行姿态对齐） ----------
function computeShuttleBasis(vx, vy, vz, zHeight, dampedAxis=null) {{
  let zx = 0, zy = -0.94, zz = 0.34;
  if (dampedAxis && dampedAxis[0] !== null && dampedAxis[1] !== null && dampedAxis[2] !== null) {{
    const an = Math.hypot(dampedAxis[0], dampedAxis[1], dampedAxis[2]) || 1;
    zx = dampedAxis[0] / an; zy = dampedAxis[1] / an; zz = dampedAxis[2] / an;
  }} else {{
    let fx = 0, fy = 1, fz = -0.35;
    const hasV = (vx !== null && vy !== null && vz !== null);
    if (hasV) {{
      const spd = Math.hypot(vx, vy, vz);
      if (spd >= 0.85) {{
        fx = vx / spd; fy = vy / spd; fz = vz / spd;
      }} else if (zHeight < 0.14) {{
        const hs = Math.hypot(vx, vy);
        if (hs > 0.04) {{
          const tilt = 38 * Math.PI / 180;
          fx = Math.cos(tilt) * (vx / hs);
          fy = Math.cos(tilt) * (vy / hs);
          fz = -Math.sin(tilt);
        }} else {{
          fx = 0.78; fy = 0.0; fz = -0.62;
        }}
      }}
    }}
    const fn = Math.hypot(fx, fy, fz) || 1;
    zx = -fx / fn; zy = -fy / fn; zz = -fz / fn;
  }}
  let rx = 0, ry = 0, rz = 1;
  if (Math.abs(zz) > 0.96) {{ rx = 1; ry = 0; rz = 0; }}
  // x_axis = normalize(up x z_axis)
  let xx = ry * zz - rz * zy, xy = rz * zx - rx * zz, xz = rx * zy - ry * zx;
  const xn = Math.hypot(xx, xy, xz) || 1;
  xx /= xn; xy /= xn; xz /= xn;
  // y_axis = z_axis x x_axis
  const yx = zy * xz - zz * xy, yy = zz * xx - zx * xz, yz = zx * xy - zy * xx;
  return [[xx, xy, xz], [yx, yy, yz], [zx, zy, zz]];
}}

function xformPt(pt, pos, basis, scale) {{
  const lx = pt[0] * scale, ly = pt[1] * scale, lz = pt[2] * scale;
  return [
    pos[0] + basis[0][0] * lx + basis[1][0] * ly + basis[2][0] * lz,
    pos[1] + basis[0][1] * lx + basis[1][1] * ly + basis[2][1] * lz,
    pos[2] + basis[0][2] * lx + basis[1][2] * ly + basis[2][2] * lz
  ];
}}

function shadeRGB(baseRGB, shade) {{
  const r = Math.max(0, Math.min(255, Math.round(baseRGB[0] * shade)));
  const g = Math.max(0, Math.min(255, Math.round(baseRGB[1] * shade)));
  const b = Math.max(0, Math.min(255, Math.round(baseRGB[2] * shade)));
  return `rgb(${{r}},${{g}},${{b}})`;
}}

function drawShuttlecock3D(pos, vx, vy, vz, scale, alpha=0.96, dampedAxis=null, targetCtx=null, projFn=null) {{
  const M = DATA.shuttleMesh;
  if (!M) return;
  const c2d = targetCtx || ctx;
  const pfn = projFn || project3D;
  const basis = computeShuttleBasis(vx, vy, vz, pos[2], dampedAxis);
  const lightDir = [0.42, -0.35, 0.84];
  const drawList = [];

  function pushFaces(faces, baseRGB, strokeColor, twoSided) {{
    for (const poly of faces) {{
      const wpts = poly.map(p => xformPt(p, pos, basis, scale));
      const ppts = wpts.map(pfn);
      if (ppts.some(p => !p)) continue;
      let depth = 0;
      for (const pp of ppts) depth += pp[2];
      depth /= ppts.length;
      // 计算世界系面法向并做简易漫反射着色
      let shade = 0.85;
      if (wpts.length >= 3) {{
        const a = wpts[0], b = wpts[1], c = wpts[2];
        const e1 = [b[0]-a[0], b[1]-a[1], b[2]-a[2]];
        const e2 = [c[0]-a[0], c[1]-a[1], c[2]-a[2]];
        let nx = e1[1]*e2[2] - e1[2]*e2[1];
        let ny = e1[2]*e2[0] - e1[0]*e2[2];
        let nz = e1[0]*e2[1] - e1[1]*e2[0];
        const nn = Math.hypot(nx, ny, nz) || 1;
        nx /= nn; ny /= nn; nz /= nn;
        let ndl = nx*lightDir[0] + ny*lightDir[1] + nz*lightDir[2];
        if (twoSided) ndl = Math.abs(ndl);
        shade = 0.56 + 0.44 * Math.max(0, ndl);
      }}
      drawList.push({{ type: "poly", depth, pts: ppts, fill: shadeRGB(baseRGB, shade), stroke: strokeColor, alpha }});
    }}
  }}

  pushFaces(M.corkFaces, [246, 240, 228], "rgba(180,170,152,0.45)", false);
  pushFaces(M.bandFaces, [220, 38, 38], "rgba(153,27,27,0.65)", false);
  pushFaces(M.vaneFaces, [248, 250, 255], "rgba(148,163,184,0.55)", true);

  for (const seg of M.shafts) {{
    const pa = pfn(xformPt(seg[0], pos, basis, scale));
    const pb = pfn(xformPt(seg[1], pos, basis, scale));
    if (!pa || !pb) continue;
    drawList.push({{ type: "line", depth: 0.5*(pa[2]+pb[2]) - 0.002, pa, pb, color: "rgba(226,232,240,0.92)", lw: Math.max(1.0, Math.min(2.4, 10 / Math.max(1, pa[2]))) }});
  }}
  for (const ring of M.rings) {{
    for (let i = 0; i < ring.length - 1; i++) {{
      const pa = pfn(xformPt(ring[i], pos, basis, scale));
      const pb = pfn(xformPt(ring[i+1], pos, basis, scale));
      if (!pa || !pb) continue;
      drawList.push({{ type: "line", depth: 0.5*(pa[2]+pb[2]) - 0.003, pa, pb, color: "rgba(56,189,248,0.88)", lw: Math.max(1.0, Math.min(2.2, 9 / Math.max(1, pa[2]))) }});
    }}
  }}

  // 画家算法：由远及近绘制，呈现立体遮挡效果
  drawList.sort((a, b) => b.depth - a.depth);
  c2d.save();
  for (const item of drawList) {{
    if (item.type === "poly") {{
      c2d.globalAlpha = item.alpha;
      c2d.fillStyle = item.fill;
      c2d.strokeStyle = item.stroke;
      c2d.lineWidth = 0.65;
      c2d.beginPath();
      c2d.moveTo(item.pts[0][0], item.pts[0][1]);
      for (let i = 1; i < item.pts.length; i++) c2d.lineTo(item.pts[i][0], item.pts[i][1]);
      c2d.closePath();
      c2d.fill();
      c2d.stroke();
    }} else {{
      c2d.globalAlpha = 0.95;
      c2d.strokeStyle = item.color;
      c2d.lineWidth = item.lw;
      c2d.beginPath();
      c2d.moveTo(item.pa[0], item.pa[1]);
      c2d.lineTo(item.pb[0], item.pb[1]);
      c2d.stroke();
    }}
  }}
  c2d.restore();
}}

function renderPosePreview(cp) {{
  if (!poseCtx || !poseCanvas) return;
  const w = poseCanvas.width, h = poseCanvas.height;
  poseCtx.clearRect(0, 0, w, h);
  if (!cp) return;
  const cy = Math.cos(camYaw), sy = Math.sin(camYaw);
  const cp_p = Math.cos(camPitch), sp_p = Math.sin(camPitch);
  const projPose = (pt) => {{
    // 球体居中绕质心 (0, 0, 0.042m) 偏移，使用与主视口一致的右手系视角
    const dx = pt[0], dy = pt[1], dz = pt[2];
    const x1 = cy * dx + sy * dy;
    const y1 = -sy * dx + cy * dy;
    const y2 = sp_p * y1 + cp_p * dz;
    const z2 = cp_p * y1 - sp_p * dz;
    const depth = 0.35 + z2;
    if (depth < 0.05) return null;
    const f = 430;
    return [w * 0.5 + (x1 * f) / depth, h * 0.54 - (y2 * f) / depth, depth];
  }};
  const ax = (cp.ax !== null && cp.ax !== undefined) ? [cp.ax, cp.ay, cp.az] : null;
  const off = ax ? [-ax[0] * 0.040, -ax[1] * 0.040, -ax[2] * 0.040] : [0, 0, 0];
  drawShuttlecock3D(off, cp.vx, cp.vy, cp.vz, 1.0, 0.98, ax, poseCtx, projPose);
}}

function drawProfile() {{
  if (!pctx || !profileCanvas || !DATA.points.length) return;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.max(1, Math.floor(profileCanvas.clientWidth * dpr));
  const h = Math.max(1, Math.floor(profileCanvas.clientHeight * dpr));
  if (profileCanvas.width !== w || profileCanvas.height !== h) {{
    profileCanvas.width = w;
    profileCanvas.height = h;
  }}
  pctx.clearRect(0, 0, w, h);
  const span = Math.max(1, MAX_F - MIN_F);
  const mapX = (f) => ((f - MIN_F) / span) * w;
  const mapY = (z) => h - 7 * dpr - (Math.max(0, z) / PEAK_Z) * (h - 14 * dpr);

  // 球网 1.55m 参考虚线
  const yNet = mapY(1.55);
  pctx.save();
  pctx.strokeStyle = "rgba(56,189,248,0.35)";
  pctx.setLineDash([4 * dpr, 4 * dpr]);
  pctx.lineWidth = 1 * dpr;
  pctx.beginPath(); pctx.moveTo(0, yNet); pctx.lineTo(w, yNet); pctx.stroke();
  pctx.restore();

  // 按 n-分支着色绘制高度波形与底部来源条
  const pts = DATA.points;
  const barW = Math.max(1.5 * dpr, w / span + 0.5);
  for (let i = 0; i < pts.length; i++) {{
    const p = pts[i];
    const x = mapX(p.f);
    const col = COLORS[p.src] || "#94A3B8";
    pctx.fillStyle = col;
    pctx.fillRect(x, h - 4 * dpr, barW, 4 * dpr);
    if (i > 0 && pts[i - 1].seg === p.seg && (p.f - pts[i - 1].f) <= 2) {{
      pctx.strokeStyle = col;
      pctx.lineWidth = 1.8 * dpr;
      pctx.beginPath();
      pctx.moveTo(mapX(pts[i - 1].f), mapY(pts[i - 1].z));
      pctx.lineTo(x, mapY(p.z));
      pctx.stroke();
    }}
  }}
  // 标注击球点（橙色菱形）与落点（红点）
  for (const ev of (DATA.events || [])) {{
    const ex = mapX(ev.f), ey = mapY(ev.z);
    pctx.fillStyle = ev.type === "STRIKE" ? "#F59E0B" : "#38BDF8";
    pctx.beginPath();
    pctx.arc(ex, ey, 3.2 * dpr, 0, Math.PI * 2);
    pctx.fill();
  }}
  if (DATA.landing && DATA.landing.f != null) {{
    const lx = mapX(DATA.landing.f);
    pctx.fillStyle = "#EF4444";
    pctx.beginPath();
    pctx.arc(lx, mapY(0.05), 4.0 * dpr, 0, Math.PI * 2);
    pctx.fill();
  }}
  pctx.fillStyle = "rgba(148,163,184,0.85)";
  pctx.font = `${{10 * dpr}}px Consolas`;
  pctx.fillText(`Z(t) 峰值 ${{PEAK_Z.toFixed(2)}}m · 蓝虚线=网高1.55m`, 6 * dpr, 11 * dpr);
}}

function drawLandingCloseup(w, h) {{
  const C = DATA.landingCloseup;
  if (!C || !C.frames || !C.frames.length) return;
  let best = C.frames[0], bestD = 1e9;
  for (const fr of C.frames) {{
    const d = Math.abs(fr.f - curGlobalF);
    if (d < bestD) {{ bestD = d; best = fr; }}
  }}
  const im = CLOSEUP_IMGS.get(best.f);
  if (im && im.naturalWidth) {{
    const aspect = C.width / C.height;
    let dw = Math.min(w * 0.88, h * 0.86 * aspect);
    let dh = dw / aspect;
    const ox = (w - dw) * 0.5, oy = (h - dh) * 0.5;
    ctx.drawImage(im, ox, oy, dw, dh);
    ctx.strokeStyle = "#38BDF8"; ctx.lineWidth = 2;
    ctx.strokeRect(ox, oy, dw, dh);
    // 绘制落点十字准星
    const cx = ox + (C.cross[0] / C.width) * dw;
    const cy = oy + (C.cross[1] / C.height) * dh;
    ctx.strokeStyle = "#EF4444"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.moveTo(cx - 14, cy); ctx.lineTo(cx + 14, cy); ctx.moveTo(cx, cy - 14); ctx.lineTo(cx, cy + 14); ctx.stroke();
    ctx.beginPath(); ctx.arc(cx, cy, 8, 0, Math.PI * 2); ctx.stroke();
    const dtMs = Math.round((best.f - C.impact_f) * 1000 / 60);
    ctx.fillStyle = "rgba(15,23,42,0.82)";
    ctx.fillRect(ox + 8, oy + 8, 280, 28);
    ctx.fillStyle = "#F8FAFC"; ctx.font = "bold 13px Microsoft YaHei, Consolas";
    ctx.fillText(`${{C.camera}} 实拍特写 · F=${{best.f}} (${{dtMs >= 0 ? "+" : ""}}${{dtMs}} ms)`, ox + 16, oy + 27);
  }}
}}

function toggleLandingCloseup() {{
  const C = DATA.landingCloseup;
  if (!C || !C.frames || !C.frames.length) return;
  stopPlayIfRunning();
  closeupMode = !closeupMode;
  const btnC = document.getElementById("btnCloseup");
  if (btnC) {{
    btnC.className = closeupMode ? "primary" : "";
    btnC.textContent = closeupMode ? "↩ 返回 3D 球场视角" : "🎬 落地实拍 0.2× 慢放";
  }}
  if (closeupMode) {{
    curGlobalF = C.frames[0].f;
    syncIdxFromGlobalF();
    setSpeed(0.25);
    updateSidebar();
    render();
    togglePlay();
  }} else {{
    setSpeed(0.5);
    updateSidebar();
    render();
  }}
}}

function render() {{
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);
  if (closeupMode && DATA.landingCloseup) {{
    drawLandingCloseup(w, h);
    renderPosePreview((hasCurFrame && DATA.points.length && curIdx < DATA.points.length) ? DATA.points[curIdx] : null);
    return;
  }}

  // 球场绿地垫多边形
  const pad = [[ -0.5, -0.5, 0 ], [ 6.6, -0.5, 0 ], [ 6.6, 13.9, 0 ], [ -0.5, 13.9, 0 ]];
  const pp = pad.map(project3D);
  if (pp.every(Boolean)) {{
    ctx.fillStyle = "rgba(16, 110, 74, 0.32)";
    ctx.beginPath();
    ctx.moveTo(pp[0][0], pp[0][1]);
    for (let i=1;i<pp.length;i++) ctx.lineTo(pp[i][0], pp[i][1]);
    ctx.closePath();
    ctx.fill();
  }}

  // 地面白线与球网
  for (const [a, b] of DATA.courtLines) drawSeg(a, b, "rgba(241,245,249,0.88)", 1.6);
  for (const [a, b] of DATA.netLines) drawSeg(a, b, "rgba(56,189,248,0.85)", 1.8);

  // 世界原点三轴 (O at 0,0,0)
  drawSeg([0,0,0], [1.2,0,0], "#EF4444", 2.6);
  drawSeg([0,0,0], [0,1.2,0], "#22C55E", 2.6);
  drawSeg([0,0,0], [0,0,1.2], "#3B82F6", 2.6);
  const po = project3D([0, 0, 0]);
  if (po) {{
    ctx.fillStyle = "#F8FAFC"; ctx.font = "12px Consolas";
    ctx.fillText("O(0,0,0)", po[0] + 6, po[1] + 14);
  }}

  // 相机机位与视锥
  if (document.getElementById("chkCams").checked) {{
    for (const c of DATA.cameras) {{
      const pc = project3D(c.center);
      for (const fpt of c.frustum) drawSeg(c.center, fpt, "rgba(148,163,184,0.45)", 1.0);
      for (let i=0;i<4;i++) drawSeg(c.frustum[i], c.frustum[(i+1)%4], "rgba(148,163,184,0.45)", 1.0);
      if (pc) {{
        ctx.fillStyle = "#FACC15";
        ctx.beginPath(); ctx.arc(pc[0], pc[1], 5, 0, Math.PI*2); ctx.fill();
        ctx.fillStyle = "#FEF08A"; ctx.font = "11px Consolas";
        ctx.fillText(`${{c.id}} (RMSE ${{c.rmse}}px)`, pc[0] + 8, pc[1] - 6);
      }}
    }}
  }}

  // 落点与 95% 椭圆
  if (DATA.landing) {{
    const L = DATA.landing;
    if (L.ellipse && L.ellipse.length > 2) {{
      const ep = L.ellipse.map(project3D);
      if (ep.every(Boolean)) {{
        ctx.fillStyle = "rgba(239,68,68,0.22)";
        ctx.strokeStyle = "#EF4444";
        ctx.lineWidth = 1.6;
        ctx.beginPath();
        ctx.moveTo(ep[0][0], ep[0][1]);
        for (let i=1;i<ep.length;i++) ctx.lineTo(ep[i][0], ep[i][1]);
        ctx.closePath(); ctx.fill(); ctx.stroke();
      }}
    }}
    const pl = project3D([L.x, L.y, 0.02]);
    if (pl) {{
      ctx.fillStyle = "#EF4444";
      ctx.beginPath(); ctx.arc(pl[0], pl[1], 6, 0, Math.PI*2); ctx.fill();
      ctx.strokeStyle = "#FFFFFF"; ctx.lineWidth = 1.8; ctx.stroke();
    }}
  }}

  // 轨迹渲染：默认“球走过后才渐进显示当前拍平滑丝带”，支持累计渐进与全景总览切换
  const showAll = (trailMode === "all");
  const isStrokeProg = (trailMode === "stroke_prog");
  const showPastGhost = document.getElementById("chkPastGhost").checked;
  const showDots = document.getElementById("chkShowDots").checked;
  const showRawCompare = document.getElementById("chkRawCompare").checked;
  const showShadow = document.getElementById("chkShadow").checked;
  const showEvents = document.getElementById("chkEvents").checked;
  const pts = DATA.points;
  const endIdx = showAll ? pts.length - 1 : curIdx;
  const curPt = (pts.length && curIdx < pts.length) ? pts[curIdx] : null;
  const curSeg = curPt ? curPt.seg : -999;
  const curTime = curPt ? curPt.t : 0;

  if (showShadow) {{
    for (let i = 0; i < endIdx; i++) {{
      if (pts[i+1].seg !== pts[i].seg) continue;
      const inCurSeg = (pts[i+1].seg === curSeg);
      if (isStrokeProg && !inCurSeg && !showPastGhost) continue;
      const shAlpha = (isStrokeProg && !inCurSeg) ? 0.14 : 0.42;
      drawSeg([pts[i].x, pts[i].y, 0], [pts[i+1].x, pts[i+1].y, 0], "rgba(148,163,184,0.85)", inCurSeg ? 1.5 : 1.0, [4, 4], shAlpha);
    }}
  }}

  // 分段绘制已飞过的平滑轨迹丝带（当前拍高亮发光，历史拍可淡化留影，未来段绝不提前显示）
  for (let i = 0; i < endIdx; i++) {{
    if (pts[i+1].seg !== pts[i].seg) continue;
    const inCurSeg = (pts[i+1].seg === curSeg);
    if (isStrokeProg && !inCurSeg && !showPastGhost) continue;
    const col = COLORS[pts[i+1].src] || "#E2E8F0";
    if (isStrokeProg && !inCurSeg) {{
      drawSeg([pts[i].x, pts[i].y, pts[i].z], [pts[i+1].x, pts[i+1].y, pts[i+1].z], col, 1.5, [], 0.18);
    }} else {{
      const distTail = curIdx - i;
      const isHotTrail = (!showAll && inCurSeg && distTail >= 0 && distTail <= 26);
      const baseW = isStrokeProg ? 3.2 : 2.5;
      const lw = isHotTrail ? (baseW + 2.4 * (1 - distTail / 26)) : baseW;
      // 当前活跃拍加柔和外光晕提升 3D 纵深辨识度
      if (inCurSeg && !showAll) {{
        drawSeg([pts[i].x, pts[i].y, pts[i].z], [pts[i+1].x, pts[i+1].y, pts[i+1].z], col, lw + 4.0, [], 0.18);
      }}
      drawSeg([pts[i].x, pts[i].y, pts[i].z], [pts[i+1].x, pts[i+1].y, pts[i+1].z], col, lw, [], 0.96);
    }}
  }}

  // 通过真实击球/弹地事件点精确衔接已飞过的相邻弧段（形成尖锐真实的击打 V 形转折）
  const events = DATA.events || [];
  for (const ev of events) {{
    if (!showAll && curTime < ev.t - 0.02) continue;
    const touchesCur = (ev.seg_before === curSeg || ev.seg_after === curSeg);
    if (isStrokeProg && !touchesCur && !showPastGhost) continue;
    let lastBefore = null, firstAfter = null;
    for (let i = 0; i <= endIdx && i < pts.length; i++) {{
      if (pts[i].seg === ev.seg_before) lastBefore = pts[i];
      if (pts[i].seg === ev.seg_after && firstAfter === null) firstAfter = pts[i];
    }}
    const jCol = ev.type === "STRIKE" ? "#F59E0B" : "#38BDF8";
    const jAlpha = (isStrokeProg && !touchesCur) ? 0.20 : 0.95;
    const jW = (isStrokeProg && !touchesCur) ? 1.5 : 3.0;
    if (lastBefore) drawSeg([lastBefore.x, lastBefore.y, lastBefore.z], [ev.x, ev.y, ev.z], jCol, jW, [], jAlpha);
    if (firstAfter) drawSeg([ev.x, ev.y, ev.z], [firstAfter.x, firstAfter.y, firstAfter.z], jCol, jW, [], jAlpha);
    if (showShadow && (!isStrokeProg || touchesCur)) {{
      if (lastBefore) drawSeg([lastBefore.x, lastBefore.y, 0], [ev.x, ev.y, 0], "rgba(245,158,11,0.5)", 1.3, [3, 3]);
      if (firstAfter) drawSeg([ev.x, ev.y, 0], [firstAfter.x, firstAfter.y, 0], "rgba(245,158,11,0.5)", 1.3, [3, 3]);
    }}
  }}

  // 可选：叠加平滑前原始 n-分支点（灰白十字）便于核验平滑偏移极小且有效消除突兀毛刺
  if (showRawCompare) {{
    for (let i = 0; i <= endIdx && i < pts.length; i++) {{
      const p = pts[i];
      if (p.rx === null || p.ry === null || p.rz === null) continue;
      if (isStrokeProg && p.seg !== curSeg) continue;
      const pr = project3D([p.rx, p.ry, p.rz]);
      if (!pr) continue;
      ctx.save();
      ctx.strokeStyle = "rgba(248, 113, 113, 0.78)";
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(pr[0] - 3.5, pr[1] - 3.5); ctx.lineTo(pr[0] + 3.5, pr[1] + 3.5);
      ctx.moveTo(pr[0] + 3.5, pr[1] - 3.5); ctx.lineTo(pr[0] - 3.5, pr[1] + 3.5);
      ctx.stroke();
      ctx.restore();
    }}
  }}

  // 当前帧垂线与可选逐帧采样圆点（仅当真实帧时钟上该帧有球时才绘制当前球位垂线，无球间隙不瞬移）
  for (let i = 0; i <= endIdx && i < pts.length; i++) {{
    const p = pts[i];
    const isCur = (hasCurFrame && i === curIdx);
    if (!isCur && !showDots) continue;
    if (!isCur && isStrokeProg && p.seg !== curSeg) continue;
    const pp2 = project3D([p.x, p.y, p.z]);
    if (!pp2) continue;
    const col = COLORS[p.src] || "#FFFFFF";
    if (isCur && showShadow) drawSeg([p.x, p.y, 0], [p.x, p.y, p.z], "rgba(250,204,21,0.82)", 1.6, [3, 3]);
    ctx.fillStyle = isCur ? "#FFFFFF" : col;
    ctx.beginPath();
    ctx.arc(pp2[0], pp2[1], isCur ? 5.0 : 2.3, 0, Math.PI * 2);
    ctx.fill();
    if (isCur) {{
      ctx.strokeStyle = col; ctx.lineWidth = 2.2; ctx.stroke();
    }}
  }}

  // 绘制击球 STRIKE / 弹地 BOUNCE 冲击波光环与简洁标签（渐进模式仅显示当前/刚经过拍的文字，避免堆叠遮挡）
  if (showEvents) {{
    for (const ev of events) {{
      if (!showAll && curTime < ev.t - 0.03) continue;
      const touchesCur = (ev.seg_before === curSeg || ev.seg_after === curSeg);
      if (isStrokeProg && !touchesCur && !showPastGhost) continue;
      const pe = project3D([ev.x, ev.y, ev.z]);
      if (!pe) continue;
      const isStrike = ev.type === "STRIKE";
      const ringCol = isStrike ? "#F59E0B" : "#38BDF8";
      const dtEv = curTime - ev.t;
      if (dtEv >= -0.02 && dtEv <= 0.28) {{
        const prog = Math.max(0, Math.min(1, (dtEv + 0.02) / 0.30));
        const rad = 10 + prog * 36;
        ctx.save();
        ctx.strokeStyle = ringCol;
        ctx.globalAlpha = 1.0 - prog;
        ctx.lineWidth = 3.2 * (1.0 - prog * 0.6);
        ctx.beginPath();
        ctx.arc(pe[0], pe[1], rad, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }}
      const dim = (isStrokeProg && !touchesCur);
      ctx.save();
      ctx.globalAlpha = dim ? 0.25 : 0.96;
      ctx.fillStyle = ringCol;
      ctx.strokeStyle = "#FFFFFF";
      ctx.lineWidth = 1.5;
      const rDia = dim ? 4.5 : 6.5;
      ctx.beginPath();
      ctx.moveTo(pe[0], pe[1] - rDia);
      ctx.lineTo(pe[0] + rDia, pe[1]);
      ctx.lineTo(pe[0], pe[1] + rDia);
      ctx.lineTo(pe[0] - rDia, pe[1]);
      ctx.closePath();
      ctx.fill();
      ctx.stroke();
      const showLabel = showAll ? (events.length <= 4) : (touchesCur || (dtEv >= -0.02 && dtEv <= 1.2));
      if (showLabel) {{
        ctx.font = "bold 12px Microsoft YaHei, Consolas";
        ctx.fillStyle = isStrike ? "#FDE68A" : "#BAE6FD";
        const tag = isStrike ? `⚡ 击球 ${{ev.kmh_out}} km/h` : `◉ 触地反弹`;
        ctx.fillText(tag, pe[0] + 10, pe[1] - 6);
      }}
      ctx.restore();
    }}
  }}

  // 在当前帧渲染动态姿态的 16 羽标准羽毛球 3D 模型（真实帧时钟无球间隙时隐去球体，绝不瞬移）
  const sScale = parseFloat(document.getElementById("shuttleScale").value) || 3.5;
  const curPtForPose = (hasCurFrame && pts.length && curIdx < pts.length) ? pts[curIdx] : null;
  if (document.getElementById("chkShuttle").checked && curPtForPose) {{
    const axCur = (curPtForPose.ax !== null && curPtForPose.ax !== undefined) ? [curPtForPose.ax, curPtForPose.ay, curPtForPose.az] : null;
    drawShuttlecock3D([curPtForPose.x, curPtForPose.y, curPtForPose.z], curPtForPose.vx, curPtForPose.vy, curPtForPose.vz, sScale, 0.96, axCur);
  }}
  renderPosePreview(curPtForPose);
  // 临近落地帧时在右下角自动弹出真实原片画中画，直观对照压线瞬间
  if (DATA.landingCloseup && CLOSEUP_IMGS.has(curGlobalF) && w > 640) {{
    const C = DATA.landingCloseup;
    const im = CLOSEUP_IMGS.get(curGlobalF);
    if (im && im.naturalWidth) {{
      const pw = 200, ph = Math.round(200 * C.height / C.width);
      const px = w - pw - 14, py = h - ph - 14;
      ctx.save();
      ctx.drawImage(im, px, py, pw, ph);
      ctx.strokeStyle = "#38BDF8"; ctx.lineWidth = 1.5;
      ctx.strokeRect(px, py, pw, ph);
      const cx = px + (C.cross[0] / C.width) * pw, cy = py + (C.cross[1] / C.height) * ph;
      ctx.strokeStyle = "#EF4444"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.moveTo(cx - 7, cy); ctx.lineTo(cx + 7, cy); ctx.moveTo(cx, cy - 7); ctx.lineTo(cx, cy + 7); ctx.stroke();
      ctx.restore();
    }}
  }}
  // 在落点位置保留 1:1 真实尺寸（90mm / 26.5mm 球头）的 16 羽标准羽毛球，方便对照 40mm 边线核验压线
  if (document.getElementById("chkLandShuttle").checked && DATA.landing) {{
    const L = DATA.landing;
    let lvx = 0.0, lvy = 1.0, lvz = -3.0;
    if (pts.length) {{
      // 取最接近落点的帧速度来对齐落地瞬间斜角
      let bestP = pts[pts.length - 1], bestD = 1e9;
      for (const p of pts) {{
        const d = Math.hypot(p.x - L.x, p.y - L.y) + p.z * 0.5;
        if (d < bestD) {{ bestD = d; bestP = p; }}
      }}
      if (bestP.vx !== null) {{ lvx = bestP.vx; lvy = bestP.vy; lvz = bestP.vz; }}
    }}
    drawShuttlecock3D([L.x, L.y, 0.0135], lvx, lvy, lvz, 1.0, 0.92);
  }}
}}

function setShuttleScale(v) {{
  document.getElementById("shuttleScale").value = v;
  document.getElementById("scaleVal").textContent = parseFloat(v).toFixed(1) + "×";
  render();
}}
function onScaleChange(v) {{
  document.getElementById("scaleVal").textContent = parseFloat(v).toFixed(1) + "×";
  render();
}}

function setView(mode) {{
  if (mode === "iso" || mode === "reset") {{ camYaw = -0.48; camPitch = 0.40; camDist = 17.5; target = [3.05, 6.2, 1.0]; }}
  else if (mode === "top") {{ camYaw = 0.0; camPitch = 1.55; camDist = 18.0; target = [3.05, 6.7, 0.0]; }}
  else if (mode === "side") {{ camYaw = Math.PI * 0.5; camPitch = 0.08; camDist = 17.0; target = [3.05, 6.7, 1.6]; }}
  else if (mode === "behind") {{ camYaw = 0.0; camPitch = 0.25; camDist = 15.0; target = [3.05, 5.5, 1.2]; }}
  else if (mode === "ball" && DATA.points.length) {{
    const p = DATA.points[curIdx];
    camYaw = -0.65; camPitch = 0.32; camDist = 0.95; target = [p.x, p.y, p.z];
    setShuttleScale(1.0);
    return;
  }}
  else if (mode === "landing" && DATA.landing) {{
    camYaw = -0.45; camPitch = 0.82; camDist = 1.6; target = [DATA.landing.x, DATA.landing.y, 0.03];
    setShuttleScale(1.0);
    return;
  }}
  render();
}}

// 鼠标交互
let dragMode = null, lx = 0, ly = 0;
canvas.addEventListener("contextmenu", e => e.preventDefault());
canvas.addEventListener("mousedown", e => {{ dragMode = e.button === 2 ? "pan" : "orbit"; lx = e.clientX; ly = e.clientY; }});
window.addEventListener("mouseup", () => {{ dragMode = null; }});
window.addEventListener("mousemove", e => {{
  if (!dragMode) return;
  const dx = e.clientX - lx, dy = e.clientY - ly;
  lx = e.clientX; ly = e.clientY;
  if (dragMode === "orbit") {{
    camYaw -= dx * 0.007;
    camPitch = Math.max(-0.2, Math.min(1.56, camPitch + dy * 0.007));
  }} else {{
    const s = camDist * 0.0014;
    target[0] -= (Math.cos(camYaw) * dx) * s;
    target[1] -= (Math.sin(camYaw) * dx) * s;
    target[2] += dy * s;
  }}
  render();
}});
canvas.addEventListener("wheel", e => {{
  e.preventDefault();
  camDist = Math.max(0.25, Math.min(45.0, camDist * (e.deltaY > 0 ? 1.1 : 0.91)));
  render();
}}, {{ passive: false }});

function kv(k, v) {{ return `<div class="kv"><span class="k">${{k}}</span><span class="v">${{v}}</span></div>`; }}

function getCurrentStrokeIdx() {{
  for (let k = 0; k < STROKE_RANGES.length; k++) {{
    if (curIdx >= STROKE_RANGES[k].start && curIdx <= STROKE_RANGES[k].end) return k;
  }}
  return 0;
}}

function setTrailMode(mode) {{
  trailMode = mode;
  document.getElementById("modeStrokeProg").className = (mode === "stroke_prog") ? "primary" : "";
  document.getElementById("modeCumProg").className = (mode === "cum_prog") ? "primary" : "";
  document.getElementById("modeAll").className = (mode === "all") ? "primary" : "";
  render();
}}

function updateSidebar() {{
  const pts = DATA.points;
  const slider = document.getElementById("slider");
  slider.min = MIN_F;
  slider.max = MAX_F;
  slider.value = curGlobalF;
  const pcur = document.getElementById("profileCursor");
  if (pcur) {{
    const pct = 100 * (curGlobalF - MIN_F) / Math.max(1, MAX_F - MIN_F);
    pcur.style.left = `${{Math.max(0, Math.min(100, pct))}}%`;
  }}
  const sk = getCurrentStrokeIdx();
  const sTotal = Math.max(1, STROKE_RANGES.length);
  document.getElementById("frameLabel").textContent = pts.length ? `第 ${{sk+1}}/${{sTotal}} 拍 · F=${{curGlobalF}}` : "0 / 0";
  const hud = document.getElementById("hudTop");
  if (pts.length && hasCurFrame) {{
    const p = pts[curIdx];
    const kmh = p.spd !== null ? (p.spd * 3.6).toFixed(0) : "-";
    hud.innerHTML =
      `<span style="color:#38BDF8;font-weight:700;">第 ${{sk+1}} / ${{sTotal}} 拍</span> · F=${{p.f}} (${{p.t.toFixed(2)}}s) · ` +
      `<span style="color:${{COLORS[p.src]||'#fff'}}">${{p.src}} (n=${{p.n}})</span><br>` +
      `高度 Z=${{p.z.toFixed(2)}}m · 速度 ${{kmh}} km/h · 坐标 (${{p.x.toFixed(2)}}, ${{p.y.toFixed(2)}})m`;
    document.getElementById("frameInfo").innerHTML =
      kv("全局帧号 / 时间", `F=${{p.f}} / ${{p.t.toFixed(3)}} s`) +
      kv("三维位置 (m)", `(${{p.x.toFixed(3)}}, ${{p.y.toFixed(3)}}, ${{p.z.toFixed(3)}})`) +
      kv("速度 |v|", p.spd !== null ? `${{p.spd.toFixed(2)}} m/s (${{kmh}} km/h)` : "-") +
      kv("求解分支", `<span style="color:${{COLORS[p.src]||'#fff'}}">${{p.src}} (n=${{p.n}})</span>`) +
      kv("使用相机", p.cams.length ? p.cams.join(", ") : "-") +
      kv("重投影误差", p.rep !== null ? `${{p.rep}} px` : "-") +
      kv("射线公垂线距离", p.rdist_cm !== null ? `${{p.rdist_cm}} cm` : "-") +
      kv("交会角 / 入射角", p.ang !== null ? `${{p.ang}}°` : "-") +
      kv("1σ 空间精度 (cm)", `±(${{p.sig_cm.join(", ")}})`) +
      kv("置信度 / 拍次", `${{p.conf}} / #${{sk+1}} (seg#${{p.seg}})`);
  }} else if (pts.length) {{
    hud.innerHTML = `<span style="color:#FDE68A;font-weight:700;">⏸ 画面无观测间隙</span> · F=${{curGlobalF}}（等待下一段轨迹出现）`;
    document.getElementById("frameInfo").innerHTML = kv("全局帧号", `F=${{curGlobalF}}`) + kv("状态", "无观测间隙（未瞬移）");
  }} else {{
    hud.textContent = "暂无有效三维点";
    document.getElementById("frameInfo").innerHTML = kv("状态", "暂无有效三维点");
  }}
}}

function stopPlayIfRunning() {{
  if (playing) togglePlay();
}}
function onSlide(v) {{
  stopPlayIfRunning();
  curGlobalF = Math.max(MIN_F, Math.min(MAX_F, parseInt(v, 10) || MIN_F));
  syncIdxFromGlobalF();
  updateSidebar(); render();
}}
function stepFrame(d) {{
  if (!DATA.points.length) return;
  curGlobalF = Math.max(MIN_F, Math.min(MAX_F, curGlobalF + d));
  syncIdxFromGlobalF();
  updateSidebar(); render();
}}
function manualStep(d) {{ stopPlayIfRunning(); stepFrame(d); }}
function stepStroke(delta) {{
  if (!STROKE_RANGES.length) return;
  stopPlayIfRunning();
  const nextK = Math.max(0, Math.min(STROKE_RANGES.length - 1, getCurrentStrokeIdx() + delta));
  curGlobalF = DATA.points[STROKE_RANGES[nextK].start].f;
  syncIdxFromGlobalF();
  updateSidebar(); render();
}}
function setSpeed(s) {{
  playSpeed = s;
  for (const [id, v] of [["spd025", 0.25], ["spd050", 0.5], ["spd100", 1.0]]) {{
    const el = document.getElementById(id);
    if (el) el.className = (Math.abs(v - s) < 1e-3) ? "primary" : "";
  }}
  if (playing) {{
    clearInterval(playTimer);
    playTimer = setInterval(playTick, Math.max(12, Math.round(16.67 / playSpeed)));
  }}
}}
function playTick() {{
  if (closeupMode && DATA.landingCloseup && DATA.landingCloseup.frames.length) {{
    const cFrames = DATA.landingCloseup.frames;
    const cEnd = cFrames[cFrames.length - 1].f;
    if (curGlobalF >= cEnd) {{ curGlobalF = cFrames[0].f; syncIdxFromGlobalF(); updateSidebar(); render(); return; }}
  }}
  if (curGlobalF >= MAX_F) {{ togglePlay(); return; }}
  stepFrame(1);
}}
function togglePlay() {{
  playing = !playing;
  document.getElementById("btnPlay").textContent = playing ? "暂停" : "播放";
  if (playing) {{
    if (curGlobalF >= MAX_F) {{ curGlobalF = MIN_F; syncIdxFromGlobalF(); }}
    playTimer = setInterval(playTick, Math.max(12, Math.round(16.67 / playSpeed)));
  }} else if (playTimer) {{
    clearInterval(playTimer); playTimer = null;
  }}
}}
function jumpToFrame(targetF, focusPos) {{
  if (!DATA.points.length) return;
  stopPlayIfRunning();
  let best = 0, bestD = 1e9;
  for (let i = 0; i < DATA.points.length; i++) {{
    const d = Math.abs(DATA.points[i].f - targetF);
    if (d < bestD) {{ bestD = d; best = i; }}
  }}
  curGlobalF = DATA.points[best].f;
  syncIdxFromGlobalF();
  if (focusPos) {{ target = focusPos.slice(); camDist = 5.5; camPitch = 0.45; }}
  updateSidebar();
  render();
}}
window.addEventListener("keydown", e => {{
  if (e.key === "ArrowLeft") manualStep(-1);
  else if (e.key === "ArrowRight") manualStep(1);
  else if (e.key === "[") stepStroke(-1);
  else if (e.key === "]") stepStroke(1);
  else if (e.key === " ") {{ e.preventDefault(); togglePlay(); }}
}});

// 高度波形时间轴点击/拖拽跳帧
const profileWrap = document.getElementById("profileWrap");
if (profileWrap) {{
  let profDrag = false;
  const scrubProfile = (e) => {{
    const rect = profileWrap.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
    const fTarget = Math.round(MIN_F + frac * (MAX_F - MIN_F));
    onSlide(fTarget);
  }};
  profileWrap.addEventListener("pointerdown", e => {{ profDrag = true; profileWrap.setPointerCapture(e.pointerId); scrubProfile(e); }});
  profileWrap.addEventListener("pointermove", e => {{ if (profDrag) scrubProfile(e); }});
  profileWrap.addEventListener("pointerup", () => {{ profDrag = false; }});
  profileWrap.addEventListener("pointercancel", () => {{ profDrag = false; }});
}}

// 初始化静态面板
document.getElementById("legendBox").innerHTML = Object.entries(COLORS).map(
  ([k, c]) => `<span><span class="dot" style="background:${{c}}"></span>${{k}} (${{DATA.summary[k]||0}})</span>`
).join("");

const evBox = document.getElementById("eventsBox");
if (DATA.events && DATA.events.length) {{
  evBox.innerHTML = DATA.events.map((ev, idx) => {{
    const icon = ev.type === "STRIKE" ? "⚡ 击球" : "◉ 触地反弹";
    const info = ev.type === "STRIKE"
      ? `${{ev.v_in}}→${{ev.v_out}} m/s (${{ev.kmh_out}} km/h, 折角 ${{ev.deg}}°)`
      : `Z=${{ev.z.toFixed(2)}}m (折角 ${{ev.deg}}°)`;
    return `<button style="text-align:left;padding:7px 9px;" onclick="jumpToFrame(${{ev.f}}, [${{ev.x}}, ${{ev.y}}, ${{ev.z}}])">
      <div style="font-weight:700;color:${{ev.type==='STRIKE'?'#FDE68A':'#7DD3FC'}}">${{icon}} #${{idx+1}} · F=${{ev.f}} (${{ev.t.toFixed(2)}}s)</div>
      <div style="font-size:11px;color:#CBD5E1;margin-top:2px;">${{info}}</div>
    </button>`;
  }}).join("");
}} else {{
  evBox.innerHTML = kv("事件", "单拍飞行（无中途击球折转）");
}}

if (DATA.landing) {{
  const L = DATA.landing;
  document.getElementById("verdictBox").innerHTML = `<span class="badge badge-${{L.verdict}}">落点判定：${{L.verdict}} (d=${{L.d_cm >= 0 ? "+" : ""}}${{L.d_cm}} cm, R95=${{L.r95_cm}} cm)</span>`;
  document.getElementById("landingInfo").innerHTML =
    kv("判定结果", L.verdict) +
    kv("落点坐标 (m)", `(${{L.x.toFixed(3)}}, ${{L.y.toFixed(3)}})`) +
    kv("最近边线", `${{L.line}} (${{L.mode}})`) +
    kv("有符号距离 d", `${{L.d_cm >= 0 ? "+" : ""}}${{L.d_cm}} cm (<0 界内)`) +
    kv("R95 不确定半径", `±${{L.r95_cm}} cm`) +
    kv("估计方法", L.method);
}} else {{
  document.getElementById("verdictBox").innerHTML = `<span class="badge badge-REVIEW">多拍对拉片段（空中结束，无地面落点）</span>`;
  document.getElementById("landingInfo").innerHTML = kv("状态", "视频结束时球仍在空中飞行（NO_LANDING）");
}}

const D = DATA.diagnostics || {{}};
document.getElementById("diagInfo").innerHTML =
  kv("总帧数 / 弧段数", `${{D.total_frames||0}} / ${{D.stroke_segments||0}}`) +
  kv("多视三角化帧", D.triangulated_frames || 0) +
  kv("单视平面求交帧", D.plane_intersect_frames || 0) +
  kv("插值 / 外推帧", `${{D.interpolated_frames||0}} / ${{D.extrapolated_frames||0}}`) +
  kv("剔除跳点 / 局外点", `${{D.spikes_removed||0}} / ${{D.local_outliers_removed||0}}`) +
  kv("平滑中位偏移 (TRI)", D.smooth_tri_median_shift_cm != null ? `${{D.smooth_tri_median_shift_cm.toFixed(2)}} cm` : "-") +
  kv("重投影中位 / P95", D.reproj_err_median_px != null ? `${{D.reproj_err_median_px.toFixed(2)}} / ${{D.reproj_err_p95_px.toFixed(2)}} px` : "-") +
  kv("公垂线中位 / P95", D.ray_dist_median_cm != null ? `${{D.ray_dist_median_cm.toFixed(1)}} / ${{D.ray_dist_p95_cm.toFixed(1)}} cm` : "-") +
  kv("交会角中位 / 最小", D.angle_median_deg != null ? `${{D.angle_median_deg.toFixed(1)}}° / ${{D.angle_min_deg.toFixed(1)}}°` : "-");

updateSidebar();
resize();
// 打开后默认以 0.5× 慢放从第 1 帧开始渐进绘制走过的轨迹，按空格或拖进度条可随时暂停逐帧核验
if (DATA.points.length > 5) {{
  togglePlay();
}}
</script>
</body>
</html>
"""
    out = Path(out_html_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8")
    return out

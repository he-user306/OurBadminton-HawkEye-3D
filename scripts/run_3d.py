"""多相机三维重建 + 落点独立判罚 + 交互式 3D 核验套件一键入口。"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hawkeye.adjudication import LandingConfig, estimate_landing_and_adjudicate
from hawkeye.calibration import load_calibration
from hawkeye.reconstruction import (
    HawkEyeSessionAdapter,
    OpenDatasetAdapter,
    ReconstructionConfig,
    SyntheticSimAdapter,
    reconstruct_trajectory,
)
from hawkeye.replay import (
    export_interactive_3d_html,
    render_reprojection_video,
    render_verification_plots,
)


def _to_portable_path(path: Path) -> str:
    resolved = path.expanduser().resolve()
    for base, prefix in ((PROJECT_ROOT, ""), (PROJECT_ROOT.parent, "../")):
        try:
            rel = resolved.relative_to(base.resolve())
            return f"{prefix}{rel.as_posix()}"
        except ValueError:
            continue
    return str(resolved)


def main() -> None:
    parser = argparse.ArgumentParser(description="羽毛球鹰眼三维重建、落点判定与可视化核验工具")
    parser.add_argument("--calibration", required=True, type=Path, help="多机标定文件 calibration.json")

    src_grp = parser.add_mutually_exclusive_group(required=True)
    src_grp.add_argument("--session-dir", type=Path, help="自有海康同步采集会话目录（含 session_meta.json / sync_manifest.csv）")
    src_grp.add_argument("--synthetic", choices=("clear", "drop", "drive", "smash"), help="物理仿真基准验证模式")
    src_grp.add_argument("--open-json", type=Path, help="开源多视角球类标准 JSON 数据文件")

    parser.add_argument("--obs-dir", type=Path, help="多机二维观测根目录（配合 --session-dir，如 runs/multi2d/<session>）")
    parser.add_argument("--obs", action="append", default=[], help="显式指定单机观测：CAM_ID=path/to/observations.csv（可重复）")
    parser.add_argument("--aligned-videos", action="store_true", help="声明 2D 观测来自 session_dir/aligned/*.mp4")
    parser.add_argument("--court-mode", choices=("doubles", "singles"), default="doubles", help="落点判定边线模式，默认 doubles")
    parser.add_argument("--drop-blur-tail", type=int, default=0, help="落点物理外推时剔除末段高模糊帧数，默认 0")
    parser.add_argument("--output-dir", type=Path, help="结果输出目录（默认 runs/reconstruction/<name>）")
    parser.add_argument("--no-reproj-video", action="store_true", help="跳过 3D->2D 双机重投影核验视频渲染")
    parser.add_argument("--max-reproj-px", type=float, default=18.0, help="三角化重投影误差门限（px），默认 18.0")
    parser.add_argument("--max-ray-dist-m", type=float, default=0.35, help="两射线公垂线最大允许距离（m），默认 0.35")
    args = parser.parse_args()

    rig = load_calibration(args.calibration)
    videos_by_cam: Dict[str, Path] = {}
    run_label = "run"

    if args.session_dir is not None:
        sdir = args.session_dir.expanduser().resolve()
        run_label = sdir.name
        if args.obs:
            obs_map: Dict[str, Path] = {}
            for item in args.obs:
                if "=" not in item:
                    parser.error(f"--obs 参数格式应为 CAM_ID=path，实际收到: {item}")
                cid, pstr = item.split("=", 1)
                obs_map[cid.strip()] = Path(pstr.strip()).expanduser().resolve()
            source = HawkEyeSessionAdapter(sdir, obs_map, aligned_videos=args.aligned_videos)
        else:
            obs_root = args.obs_dir or (PROJECT_ROOT / "runs" / "multi2d" / sdir.name)
            source = HawkEyeSessionAdapter.from_obs_dir(sdir, obs_root, aligned_videos=args.aligned_videos)
        for cid in source.camera_ids:
            vpath = (sdir / "aligned" / f"{cid}.mp4") if args.aligned_videos else (sdir / f"{cid}.mp4")
            if vpath.is_file():
                videos_by_cam[cid] = vpath
    elif args.synthetic is not None:
        run_label = f"synthetic_{args.synthetic}"
        cam_ids = sorted(rig.camera_ids)
        keep_cam = cam_ids[0]
        # 仿真基准刻意覆盖 n>=2（主飞行段）、n=1（单视竖直平面段）与 n=0（短缺口段）
        source = SyntheticSimAdapter(
            rig,
            shot_name=args.synthetic,
            fps=60.0,
            sigma_px=1.5,
            single_view_ranges=[(18, 25, keep_cam)],
            gap_ranges=[(32, 34)],
            drop_terminal_frames=2,
        )
    else:
        open_path = args.open_json.expanduser().resolve()
        run_label = open_path.stem
        source = OpenDatasetAdapter(json_path=open_path)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = (args.output_dir or (PROJECT_ROOT / "runs" / "reconstruction" / f"{run_label}_{run_id}")).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    bundles = source.load_bundles()
    rec_cfg = ReconstructionConfig(
        max_reproj_err_px=args.max_reproj_px,
        max_ray_dist_m=args.max_ray_dist_m,
    )
    trajectory = reconstruct_trajectory(source, rig, config=rec_cfg, bundles_override=bundles)
    landing_cfg = LandingConfig(mode=args.court_mode, drop_blur_tail_frames=args.drop_blur_tail)
    landing = estimate_landing_and_adjudicate(trajectory, bundles, rig, config=landing_cfg)

    # 1. 保存结构化 3D 轨迹与落点判定结果
    trajectory.to_csv(out_dir / "trajectory_3d.csv")
    trajectory.to_json(out_dir / "trajectory_3d.json")
    landing.save_json(out_dir / "landing_result.json")

    # 2. 生成离线交互式 3D HTML 核验台（含高度波形时间轴、20ms 阻尼球姿预览与落地 0.2× 实拍特写） + 4 联静态诊断图
    html_path = export_interactive_3d_html(
        trajectory,
        rig,
        out_dir / "viewer_3d.html",
        landing=landing,
        title=f"Hawk-Eye 3D 核验台 — {run_label}",
        videos_by_cam=videos_by_cam if videos_by_cam else None,
        bundles=bundles,
        aligned_videos=args.aligned_videos,
    )
    png_path = render_verification_plots(
        trajectory,
        rig,
        out_dir / "verification_summary.png",
        landing=landing,
        title=f"Hawk-Eye 3D Verification — {run_label}",
    )

    # 3. 如有原始同步视频，生成 3D->2D 双机重投影叠加核验视频与关键帧大图
    reproj_info = None
    if videos_by_cam and not args.no_reproj_video:
        reproj_info = render_reprojection_video(
            trajectory,
            bundles,
            rig,
            videos_by_cam,
            out_dir / "reproj_verify.mp4",
            aligned_videos=args.aligned_videos,
            keyframes_out_path=out_dir / "reproj_keyframes.jpg",
        )

    run_record = {
        "schema_version": 1,
        "label": run_label,
        "calibration": _to_portable_path(args.calibration),
        "summary": trajectory.summary_counts(),
        "diagnostics": trajectory.diagnostics,
        "landing": landing.to_dict(),
        "reprojection_video": reproj_info,
        "artifacts": {
            "trajectory_csv": "trajectory_3d.csv",
            "trajectory_json": "trajectory_3d.json",
            "landing_json": "landing_result.json",
            "viewer_html": html_path.name,
            "summary_png": png_path.name,
            "reproj_mp4": "reproj_verify.mp4" if reproj_info else None,
            "reproj_keyframes": "reproj_keyframes.jpg" if reproj_info else None,
        },
    }
    (out_dir / "run_3d.json").write_text(json.dumps(run_record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # 控制台打印简明核验摘要
    c = trajectory.summary_counts()
    d = trajectory.diagnostics
    print("=" * 72)
    print(f"三维重建完成：{run_label}")
    print(f"输出目录：{_to_portable_path(out_dir)}")
    print(
        f"帧统计：总计 {c['total']} | TRIANGULATED={c['TRIANGULATED']} | "
        f"PLANE_INTERSECT={c['PLANE_INTERSECT']} | INTERPOLATED={c['INTERPOLATED']} | "
        f"EXTRAPOLATED={c['EXTRAPOLATED']} | 剔除跳点={d.get('spikes_removed', 0)}"
    )
    if d.get("reproj_err_median_px") is not None:
        print(
            f"几何精度：重投影中位数={d['reproj_err_median_px']:.2f}px (P95={d['reproj_err_p95_px']:.2f}px) | "
            f"公垂线中位数={d['ray_dist_median_cm']:.1f}cm | 交会角中位数={d['angle_median_deg']:.1f}deg"
        )
    if trajectory.events:
        for ev in trajectory.events:
            print(
                f"关键事件：{ev.event_type} @ F={ev.frame_idx} ({ev.timestamp_s:.2f}s) "
                f"XYZ=({ev.x:.2f},{ev.y:.2f},{ev.z:.2f})m | "
                f"速度 {ev.speed_before_mps:.1f}->{ev.speed_after_mps:.1f} m/s ({ev.speed_after_mps*3.6:.0f} km/h, 折角 {ev.deflection_deg:.0f}°)"
            )
    if landing.x_m is not None:
        print(
            f"落点判定：{landing.verdict} ({landing.method}) | "
            f"位置=({landing.x_m:.3f}, {landing.y_m:.3f})m | "
            f"距 {landing.nearest_line} 外沿 d={landing.signed_distance_m*100:+.1f}cm, R95=±{landing.r95_m*100:.1f}cm"
        )
    else:
        print(f"落点判定：{landing.method} | {landing.notes}")
    print(f"交互式 3D 核验台：{html_path}")
    print(f"四联诊断图：{png_path}")
    if reproj_info:
        print(f"双机 3D->2D 重投影视频：{out_dir / 'reproj_verify.mp4'}")
    print("=" * 72)


if __name__ == "__main__":
    main()

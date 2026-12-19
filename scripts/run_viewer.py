"""三维重建结果交互查看器：一键打开浏览器 3D 核验台，或启动 Matplotlib 交互三维窗口。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import webbrowser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _open_matplotlib_3d(run_dir: Path, calib_path: Path | None, shuttle_scale: float = 4.0) -> None:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from hawkeye.calibration import COURT_LENGTH, COURT_WIDTH_DOUBLES, get_court_ground_lines, get_net_lines, load_calibration
    from hawkeye.reconstruction import Trajectory3D
    from hawkeye.replay import build_shuttlecock_mesh, transform_mesh_to_world
    from hawkeye.replay.viewer3d import SOURCE_COLORS_HEX

    traj = Trajectory3D.from_json(run_dir / "trajectory_3d.json")
    valid = traj.valid_points()

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")
    for p1, p2 in get_court_ground_lines():
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#1B5E20", lw=1.4)
    for p1, p2 in get_net_lines():
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]], color="#0284C7", lw=1.6)

    if calib_path is not None and calib_path.is_file():
        rig = load_calibration(calib_path)
        for cid, cam in rig.cameras.items():
            C = cam.camera_center
            ax.scatter([C[0]], [C[1]], [C[2]], c="#111827", s=60, marker="^")
            ax.text(C[0], C[1], C[2] + 0.25, cid)

    if valid:
        ax.plot([p.x for p in valid], [p.y for p in valid], [0.0 for _ in valid], color="#94A3B8", ls="--", lw=1.0)
        ax.plot([p.x for p in valid], [p.y for p in valid], [p.z for p in valid], color="#334155", lw=1.2, alpha=0.6)
        for stype, col in SOURCE_COLORS_HEX.items():
            sub = [p for p in valid if p.source_type == stype]
            if sub:
                ax.scatter([p.x for p in sub], [p.y for p in sub], [p.z for p in sub], c=col, s=26, label=f"{stype} ({len(sub)})")
        # 在轨迹最高点/末帧绘制 16 羽标准羽毛球 3D 模型
        mesh = build_shuttlecock_mesh()
        sample_p = max(valid, key=lambda p: p.z or 0.0)
        world_m = transform_mesh_to_world(mesh, sample_p.xyz, sample_p.velocity, scale=shuttle_scale)
        ax.add_collection3d(Poly3DCollection(world_m["cork_faces"], facecolor="#F5F0E6", edgecolor="#94A3B8", linewidths=0.25))
        ax.add_collection3d(Poly3DCollection(world_m["band_faces"], facecolor="#DC2626", edgecolor="#991B1B", linewidths=0.25))
        ax.add_collection3d(Poly3DCollection(world_m["vane_faces"], facecolor="#FFFFFF", edgecolor="#94A3B8", linewidths=0.35, alpha=0.9))
        for seg in world_m["shaft_segments"]:
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], color="#475569", lw=0.8)

    landing_file = run_dir / "landing_result.json"
    if landing_file.is_file():
        ld = json.loads(landing_file.read_text(encoding="utf-8"))
        if ld.get("x_m") is not None and ld.get("y_m") is not None:
            ax.scatter([ld["x_m"]], [ld["y_m"]], [0.02], c="#DC2626", s=140, marker="*", label=f"Landing ({ld['verdict']})")

    ax.set_xlim(-1.2, COURT_WIDTH_DOUBLES + 1.2)
    ax.set_ylim(-5.0, COURT_LENGTH + 1.2)
    ax.set_zlim(0.0, max(5.5, max((p.z for p in valid), default=4.0) + 0.5))
    ax.set_xlabel("X (m) Width")
    ax.set_ylabel("Y (m) Length")
    ax.set_zlabel("Z (m) Height")
    ax.set_title(f"Hawk-Eye 3D Interactive Verification — {run_dir.name}")
    ax.legend(loc="upper right")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="打开三维重建交互式核验视图（含 BWF 16 羽标准羽毛球模型）")
    parser.add_argument("--run-dir", type=Path, help="run_3d.py 输出目录")
    parser.add_argument("--matplotlib", action="store_true", help="启动 Matplotlib 原生 3D 拖拽窗口（默认在浏览器打开 viewer_3d.html）")
    parser.add_argument("--calibration", type=Path, help="可选：配合 --matplotlib 显示相机机位")
    parser.add_argument("--shuttle-scale", type=float, default=4.0, help="Matplotlib 窗口内羽毛球缩放倍率，默认 4.0")
    parser.add_argument("--export-shuttle-obj", type=Path, help="导出 BWF 16 羽标准羽毛球 OBJ/MTL 3D 模型到指定路径")
    parser.add_argument("--shuttle-preview", type=Path, help="生成 BWF 16 羽标准羽毛球三视图 PNG 到指定路径")
    args = parser.parse_args()

    if args.export_shuttle_obj is not None:
        from hawkeye.replay import export_shuttlecock_obj

        obj_p, mtl_p = export_shuttlecock_obj(args.export_shuttle_obj)
        print(f"已导出 BWF 16 羽标准羽毛球 3D 模型: {obj_p} (材质 {mtl_p.name})")
    if args.shuttle_preview is not None:
        from hawkeye.replay import render_shuttlecock_blueprint

        png_p = render_shuttlecock_blueprint(args.shuttle_preview)
        print(f"已导出 16 羽标准羽毛球三视图核验图: {png_p}")
    if args.run_dir is None:
        if args.export_shuttle_obj is None and args.shuttle_preview is None:
            parser.error("请提供 --run-dir 或 --export-shuttle-obj / --shuttle-preview")
        return

    rdir = args.run_dir.expanduser().resolve()
    run_meta = rdir / "run_3d.json"
    if run_meta.is_file():
        meta = json.loads(run_meta.read_text(encoding="utf-8"))
        print(f"核验目录：{rdir}")
        print("摘要：", json.dumps(meta.get("summary", {}), ensure_ascii=False))
        print("诊断：", json.dumps(meta.get("diagnostics", {}), ensure_ascii=False))
        ld = meta.get("landing", {})
        if ld.get("x_m") is not None:
            print(
                f"落点：{ld['verdict']} ({ld['method']}) @ ({ld['x_m']:.3f}, {ld['y_m']:.3f})m | "
                f"d={ld['signed_distance_cm']:+.1f}cm, R95=±{ld['r95_cm']:.1f}cm"
            )

    if args.matplotlib:
        _open_matplotlib_3d(rdir, args.calibration, shuttle_scale=args.shuttle_scale)
        return

    html = rdir / "viewer_3d.html"
    if not html.is_file():
        raise FileNotFoundError(f"未找到交互式核验页: {html}")
    webbrowser.open(html.as_uri())
    print(f"已在默认浏览器中打开 3D 交互核验台: {html}")


if __name__ == "__main__":
    main()

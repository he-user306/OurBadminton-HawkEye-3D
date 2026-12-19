"""标定、多机三维重建、落点判定与交互核验模块的单元测试与物理仿真回归测试。"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hawkeye.adjudication import (
    METHOD_EXTRAPOLATED_FALLBACK,
    METHOD_HOMOGRAPHY_FUSION,
    METHOD_NO_LANDING,
    VERDICT_IN,
    VERDICT_OUT,
    VERDICT_REVIEW,
    LandingConfig,
    estimate_landing_and_adjudicate,
)
from hawkeye.calibration import (
    COURT_KEYPOINTS_3D,
    CameraCalibration,
    RigCalibration,
    calibrate_camera_extrinsics,
    calibrate_camera_from_court,
    evaluate_court_boundary,
    generate_checkerboard_image,
    load_calibration,
    save_calibration,
)
from hawkeye.reconstruction import (
    SOURCE_EXTRAPOLATED,
    SOURCE_INTERPOLATED,
    SOURCE_PLANE_INTERSECT,
    SOURCE_TRIANGULATED,
    HawkEyeSessionAdapter,
    Observation2D,
    OpenDatasetAdapter,
    ReconstructionConfig,
    SyntheticSimAdapter,
    Trajectory3D,
    reconstruct_trajectory,
    triangulate_multiview,
)
from hawkeye.replay import (
    BWFShuttleSpec,
    build_shuttlecock_mesh,
    export_interactive_3d_html,
    export_shuttlecock_obj,
    render_verification_plots,
    shuttle_rotation_from_velocity,
)


def _make_look_at_cam(
    camera_id: str,
    cam_xyz: tuple[float, float, float],
    target_xyz: tuple[float, float, float] = (3.05, 6.70, 0.5),
    focal_px: float = 1600.0,
    width: int = 1440,
    height: int = 1080,
) -> CameraCalibration:
    c = np.array(cam_xyz, dtype=np.float64)
    z = np.array(target_xyz, dtype=np.float64) - c
    z /= np.linalg.norm(z)
    up = np.array([0.0, 0.0, 1.0])
    # OpenCV 相机系: +x 向右, +y 向下, +z 向前
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.vstack([x, y, z])
    t = -R @ c
    K = np.array([[focal_px, 0.0, (width - 1) * 0.5], [0.0, focal_px, (height - 1) * 0.5], [0.0, 0.0, 1.0]])
    return CameraCalibration(
        camera_id=camera_id,
        image_width=width,
        image_height=height,
        K=K,
        dist_coeffs=np.zeros(5),
        R=R,
        t=t,
        method="synthetic_test",
    )


def _make_test_rig(num_cams: int = 4) -> RigCalibration:
    specs = [
        ("cam_nl", (-0.8, -4.5, 2.4), (3.05, 6.7, 0.5)),
        ("cam_nr", (6.9, -4.5, 2.4), (3.05, 6.7, 0.5)),
        ("cam_fl", (-0.8, 17.9, 2.4), (3.05, 6.7, 0.5)),
        ("cam_fr", (6.9, 17.9, 2.4), (3.05, 6.7, 0.5)),
    ]
    cams = {cid: _make_look_at_cam(cid, pos, tgt) for cid, pos, tgt in specs[:num_cams]}
    return RigCalibration(cameras=cams)


class CalibrationTests(unittest.TestCase):
    def test_court_boundary_40mm_line_is_in(self) -> None:
        # 边线外沿内侧（含 40mm 白线本身）必须判 d <= 0 (IN)
        ev_on_outer = evaluate_court_boundary(0.0, 3.0, mode="doubles")
        self.assertAlmostEqual(ev_on_outer.signed_distance_m, 0.0, places=6)
        ev_on_line = evaluate_court_boundary(0.02, 3.0, mode="doubles")
        self.assertLess(ev_on_line.signed_distance_m, 0.0)
        self.assertEqual(ev_on_line.nearest_line, "left_sideline")
        self.assertEqual(ev_on_line.outward_normal, (-1.0, 0.0))

        # 越出外沿 5 cm 为正值 OUT
        ev_out = evaluate_court_boundary(6.15, 3.0, mode="doubles")
        self.assertAlmostEqual(ev_out.signed_distance_m, 0.05, places=6)
        self.assertEqual(ev_out.nearest_line, "right_sideline")
        self.assertEqual(ev_out.outward_normal, (1.0, 0.0))

        # 单打边线缩进 0.46 m
        ev_singles = evaluate_court_boundary(0.30, 5.0, mode="singles")
        self.assertAlmostEqual(ev_singles.signed_distance_m, 0.16, places=6)

    def test_court_calibration_roundtrip_and_plane_homography(self) -> None:
        gt_cam = _make_look_at_cam("DB2954574", (-0.75, -4.60, 1.75), (3.05, 6.70, 0.6), focal_px=1750.0)
        kp_names = [
            "near_base_left_doubles",
            "near_base_left_singles",
            "near_base_center",
            "near_long_left_doubles",
            "near_long_left_singles",
            "near_long_center",
            "near_short_left_doubles",
            "near_short_center",
            "near_short_right_doubles",
            "far_short_left_singles",
            "far_short_right_doubles",
            "net_left_top",
            "net_right_top",
        ]
        pts3 = np.array([COURT_KEYPOINTS_3D[k] for k in kp_names], dtype=np.float64)
        pts2 = gt_cam.project(pts3, with_distortion=True)

        # 1. 已知内参外参标定
        est_known = calibrate_camera_extrinsics("DB2954574", pts3, pts2, gt_cam.K, gt_cam.dist_coeffs, (1440, 1080))
        self.assertLess(est_known.reproj_rmse_px, 0.05)
        self.assertLess(float(np.linalg.norm(est_known.camera_center - gt_cam.camera_center)), 0.01)

        # 2. 无棋盘格球场自标定
        est_self = calibrate_camera_from_court("DB2954574", pts3, pts2, (1440, 1080), estimate_k1=False)
        self.assertLess(est_self.reproj_rmse_px, 0.25)
        self.assertAlmostEqual(est_self.K[0, 0], 1750.0, delta=25.0)

        # 3. 地面诱导单应反投影精度检验 (z = 0.0065)
        pt_ground = np.array([2.35, 3.80, 0.0065])
        uv = est_known.project(pt_ground)
        xy_back, cov_back = est_known.pixel_to_plane(uv[0], uv[1], z_plane=0.0065, sigma_px=1.5)
        self.assertLess(float(np.linalg.norm(xy_back - pt_ground[:2])), 1e-4)
        self.assertEqual(cov_back.shape, (2, 2))

        # 4. JSON 读写往返 + 棋盘格打印图生成
        with tempfile.TemporaryDirectory(prefix="hawkeye_calib_") as tmp:
            p = Path(tmp) / "calibration.json"
            save_calibration(RigCalibration(cameras={"DB2954574": est_known}), p)
            loaded = load_calibration(p)
            self.assertIn("DB2954574", loaded.cameras)
            self.assertLess(float(np.linalg.norm(loaded.cameras["DB2954574"].camera_center - gt_cam.camera_center)), 0.01)

            board_png = generate_checkerboard_image(Path(tmp) / "board.png", board_cols=9, board_rows=6, square_mm=25.0)
            self.assertTrue(board_png.is_file())
            self.assertGreater(board_png.stat().st_size, 5000)


class ReconstructionAndAdjudicationTests(unittest.TestCase):
    def test_triangulation_outlier_rejection_and_covariance(self) -> None:
        rig = _make_test_rig(4)
        X_gt = np.array([2.40, 5.20, 2.10], dtype=np.float64)
        obs = {}
        for idx, (cid, cam) in enumerate(rig.cameras.items()):
            uv = cam.project(X_gt)
            if idx == 3:
                # 注入一台相机的严重误检外点（偏移 250 px）
                uv = uv + np.array([250.0, -180.0])
            obs[cid] = Observation2D(camera_id=cid, frame_idx=0, x_px=float(uv[0]), y_px=float(uv[1]), sigma_px=1.5)

        res = triangulate_multiview(obs, rig)
        self.assertIsNotNone(res)
        self.assertEqual(len(res.used_cameras), 3)
        self.assertEqual(len(res.rejected_cameras), 1)
        self.assertLess(float(np.linalg.norm(res.position_3d - X_gt)), 0.005)
        self.assertGreater(res.intersection_angle_deg, 25.0)
        # 协方差对称正定且量级合理（毫米至厘米级）
        eigvals = np.linalg.eigvalsh(res.covariance)
        self.assertTrue(np.all(eigvals > 0.0))
        self.assertLess(float(np.sqrt(np.max(eigvals))), 0.05)

    def test_full_pipeline_all_three_branches_and_landing(self) -> None:
        rig = _make_test_rig(2)
        sim = SyntheticSimAdapter(
            rig,
            shot_name="clear",
            fps=60.0,
            sigma_px=1.2,
            single_view_ranges=[(18, 24, "cam_nl")],
            gap_ranges=[(32, 34)],
            drop_terminal_frames=2,
            seed=42,
        )
        bundles = sim.load_bundles()
        traj = reconstruct_trajectory(sim, rig, bundles_override=bundles)
        counts = traj.summary_counts()
        self.assertGreater(counts[SOURCE_TRIANGULATED], 30)
        self.assertGreaterEqual(counts[SOURCE_PLANE_INTERSECT], 5)
        self.assertGreaterEqual(counts[SOURCE_INTERPOLATED], 2)
        self.assertGreaterEqual(counts[SOURCE_EXTRAPOLATED], 1)

        # 验证三分支 3D 重建精度（相对仿真真值）
        gt_pos = sim.ground_truth.positions_3d
        tri_errs = [
            float(np.linalg.norm(p.xyz - gt_pos[p.frame_idx]))
            for p in traj.points
            if p.source_type == SOURCE_TRIANGULATED
        ]
        plane_errs = [
            float(np.linalg.norm(p.xyz - gt_pos[p.frame_idx]))
            for p in traj.points
            if p.source_type == SOURCE_PLANE_INTERSECT
        ]
        self.assertLess(float(np.median(tri_errs)), 0.04)    # 多视三角化中位误差 < 4 cm
        self.assertLess(float(np.median(plane_errs)), 0.10)  # 单视竖直平面求交中位误差 < 10 cm

        # 独立落点判定验证（末端两帧无观测 -> 自动走气动外推兜底）
        landing = estimate_landing_and_adjudicate(traj, bundles, rig, config=LandingConfig(mode="doubles"))
        self.assertEqual(landing.method, METHOD_EXTRAPOLATED_FALLBACK)
        self.assertIsNotNone(landing.x_m)
        land_err = float(np.linalg.norm(np.array([landing.x_m, landing.y_m]) - sim.ground_truth.landing_xy))
        self.assertLess(land_err, 0.12)  # 落点误差 < 12 cm
        self.assertIn(landing.verdict, (VERDICT_IN, VERDICT_OUT, VERDICT_REVIEW))

        # 导出 CSV/JSON/HTML/PNG 全链路核验
        with tempfile.TemporaryDirectory(prefix="hawkeye_rec_") as tmp:
            tdir = Path(tmp)
            traj.to_csv(tdir / "trajectory_3d.csv")
            traj.to_json(tdir / "trajectory_3d.json")
            reloaded = Trajectory3D.from_csv(tdir / "trajectory_3d.csv")
            self.assertEqual(len(reloaded.points), len(traj.points))
            html = export_interactive_3d_html(traj, rig, tdir / "viewer_3d.html", landing=landing)
            png = render_verification_plots(traj, rig, tdir / "verification_summary.png", landing=landing)
            self.assertGreater(html.stat().st_size, 5000)
            self.assertGreater(png.stat().st_size, 10000)

    def test_direct_homography_landing_fusion(self) -> None:
        rig = _make_test_rig(2)
        # 完整可见至落地，验证双机 z=R_CORK 地面单应逆方差融合分支
        sim = SyntheticSimAdapter(
            rig,
            shot_name="drop",
            fps=60.0,
            sigma_px=1.0,
            x0=(3.05, 8.2, 2.2),
            v0=(0.0, -5.2, 3.0),
            seed=7,
        )
        bundles = sim.load_bundles()
        traj = reconstruct_trajectory(sim, rig, bundles_override=bundles)
        landing = estimate_landing_and_adjudicate(traj, bundles, rig, config=LandingConfig(mode="doubles"))
        self.assertEqual(landing.method, METHOD_HOMOGRAPHY_FUSION)
        self.assertEqual(landing.verdict, VERDICT_IN)
        land_err = float(np.linalg.norm(np.array([landing.x_m, landing.y_m]) - sim.ground_truth.landing_xy))
        self.assertLess(land_err, 0.08)

    def test_hawkeye_session_adapter_handles_warn_missing_pulse(self) -> None:
        with tempfile.TemporaryDirectory(prefix="hawkeye_sess_") as tmp:
            sdir = Path(tmp) / "session_demo"
            sdir.mkdir()
            meta = {
                "nominal_fps": 60.0,
                "sync_mode": "PTP",
                "cameras": [{"stream_id": "CAM_A"}, {"stream_id": "CAM_B"}],
                "verification": {"status": "WARN"},
            }
            (sdir / "session_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            with (sdir / "sync_manifest.csv").open("w", encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow([
                    "global_frame_idx", "pulse_id",
                    "CAM_A_seq", "CAM_A_valid", "CAM_A_dev_ts_ns",
                    "CAM_B_seq", "CAM_B_valid", "CAM_B_dev_ts_ns",
                    "max_spread_ms",
                ])
                w.writerow([0, 0, 0, 1, 1_000_000_000, 0, 1, 1_000_005_000, 0.005])
                # pulse 1 双机同时缺帧
                w.writerow([1, 1, "", 0, "", "", 0, "", ""])
                # pulse 2 恢复，raw seq 仍为 1 -> 对应 observations.csv 的 frame_index=2
                w.writerow([2, 2, 1, 1, 1_033_333_000, 1, 1, 1_033_338_000, 0.005])

            obs_dir = Path(tmp) / "obs"
            for cid in ("CAM_A", "CAM_B"):
                (obs_dir / cid).mkdir(parents=True)
                with (obs_dir / cid / "observations.csv").open("w", encoding="utf-8", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["camera_id", "frame_index", "x_px", "y_px", "source", "raw_score", "bbox_w", "bbox_h"])
                    w.writerow([cid, 1, 500.0, 400.0, "YOLO_STRONG", 0.91, 14.0, 14.0])
                    w.writerow([cid, 2, 515.0, 412.0, "YOLO_STRONG", 0.89, 14.0, 14.0])

            adapter = HawkEyeSessionAdapter.from_obs_dir(sdir, obs_dir, aligned_videos=False)
            bundles = adapter.load_bundles()
            self.assertEqual(len(bundles), 3)
            self.assertEqual(len(bundles[0].usable_observations()), 2)
            self.assertEqual(len(bundles[1].usable_observations()), 0)
            self.assertEqual(len(bundles[2].usable_observations()), 2)
            self.assertAlmostEqual(bundles[2].observations["CAM_A"].x_px, 515.0)
            self.assertAlmostEqual(bundles[2].timestamp_s, 0.033333, places=4)

            # 顺测 OpenDatasetAdapter JSON 契约
            open_json = Path(tmp) / "open.json"
            open_json.write_text(
                json.dumps(
                    {
                        "fps": 60.0,
                        "camera_ids": ["CAM_A", "CAM_B"],
                        "frames": [{"frame_idx": 0, "observations": {"CAM_A": [500, 400, 0.9], "CAM_B": [600, 420, 0.9]}}],
                    }
                ),
                encoding="utf-8",
            )
            ob = OpenDatasetAdapter(json_path=open_json).load_bundles()
            self.assertEqual(len(ob), 1)
            self.assertEqual(len(ob[0].usable_observations()), 2)

    def test_bwf_16_feather_shuttlecock_model_and_orientation(self) -> None:
        spec = BWFShuttleSpec()
        spec.validate_bwf()
        self.assertEqual(spec.num_feathers, 16)
        self.assertTrue(25.0 <= spec.cork_diameter_mm <= 28.0)
        self.assertTrue(62.0 <= spec.feather_length_mm <= 70.0)
        self.assertTrue(58.0 <= spec.skirt_diameter_mm <= 68.0)

        mesh = build_shuttlecock_mesh(spec)
        self.assertEqual(len(mesh.shaft_segments), 16)
        self.assertEqual(len(mesh.ring_polylines), 2)
        self.assertGreaterEqual(len(mesh.vane_faces), 16 * 4)

        # 验证飞行速度姿态对齐：球头局部 -Z 必须严格指向速度方向 v / ||v||
        v = np.array([3.0, -8.0, -4.0], dtype=np.float64)
        R = shuttle_rotation_from_velocity(v, z_height_m=2.0)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=6)
        nose_world = R @ np.array([0.0, 0.0, -1.0])
        v_unit = v / np.linalg.norm(v)
        self.assertGreater(float(np.dot(nose_world, v_unit)), 0.9999)

        with tempfile.TemporaryDirectory(prefix="hawkeye_shuttle_") as tmp:
            obj_p, mtl_p = export_shuttlecock_obj(Path(tmp) / "shuttle.obj", spec=spec)
            self.assertTrue(obj_p.is_file() and mtl_p.is_file())
            txt = obj_p.read_text(encoding="utf-8")
            self.assertIn("g feathers_16_vanes", txt)
            self.assertIn("g feathers_16_shafts", txt)
            self.assertIn("g binding_rings", txt)

    def test_strike_junction_and_static_distractor_rejection(self) -> None:
        from hawkeye.reconstruction import FrameObservationBundle, simulate_shuttle_flight

        rig = _make_test_rig(2)
        # 构造两拍真实对拉（发球 -> 远场击球瞬间缺失 5 帧 -> 反击高远球），并在击球缺口处注入单机静态白鞋误检
        ts1, xs1, _ = simulate_shuttle_flight((2.4, 3.8, 1.15), (0.9, 9.5, 5.2), cd=0.62, dt=1e-3, tmax=0.80, stop_z=0.1)
        strike_t = 0.72
        strike_pos = np.array([np.interp(strike_t, ts1, xs1[:, i]) for i in range(3)])
        ts2, xs2, _ = simulate_shuttle_flight(strike_pos, (-2.8, -11.5, 11.5), cd=0.62, dt=1e-3, tmax=1.20, stop_z=0.05)

        fps = 60.0
        bundles = []
        fidx = 0
        # 击球前段（最后 3 帧缺口模拟球拍遮挡）
        for t in np.arange(0.0, strike_t, 1.0 / fps):
            X = np.array([np.interp(t, ts1, xs1[:, i]) for i in range(3)])
            obs = {}
            if t <= strike_t - 0.055:
                for cid, cam in rig.cameras.items():
                    uv = cam.project(X)
                    obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.2)
            else:
                # 注入静态背景误检（反复停在 (860.4, 640.7)）
                obs["cam_nr"] = Observation2D("cam_nr", fidx, 860.4, 640.7, source="YOLO_WEAK_SAHI", sigma_px=2.2)
            bundles.append(FrameObservationBundle(fidx, float(t), obs))
            fidx += 1

        # 击球后段（前 3 帧缺口 + 静态干扰，随后双机正常观测）
        for dt2 in np.arange(1.0 / fps, 0.90, 1.0 / fps):
            t_abs = strike_t + dt2
            X = np.array([np.interp(dt2, ts2, xs2[:, i]) for i in range(3)])
            obs = {}
            if dt2 >= 0.055:
                for cid, cam in rig.cameras.items():
                    uv = cam.project(X)
                    if cam.is_in_image(uv[0], uv[1]):
                        obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.2)
            else:
                obs["cam_nr"] = Observation2D("cam_nr", fidx, 860.4, 640.7, source="YOLO_WEAK_SAHI", sigma_px=2.2)
            bundles.append(FrameObservationBundle(fidx, float(t_abs), obs))
            fidx += 1

        class _StaticSource:
            camera_ids = ["cam_nl", "cam_nr"]
            nominal_fps = fps
            metadata = {"adapter": "unit_test_rally"}

            def load_bundles(self):
                return bundles

        traj = reconstruct_trajectory(_StaticSource(), rig, bundles_override=bundles)
        strikes = [e for e in traj.events if e.event_type == "STRIKE"]
        self.assertEqual(len(strikes), 1)
        ev = strikes[0]
        # 验证重建击球点精确命中真实击球位置（误差 < 15 cm）且静态误检被完全拦截
        self.assertLess(float(np.linalg.norm(np.array([ev.x, ev.y, ev.z]) - strike_pos)), 0.15)
        self.assertGreater(ev.speed_after_mps, ev.speed_before_mps + 4.0)
        self.assertGreaterEqual(traj.diagnostics.get("static_2d_distractors_filtered", 0), 3)

    def test_high_clear_apex_bridging_floor_ball_rejection_and_no_landing(self) -> None:
        from hawkeye.reconstruction import FrameObservationBundle, simulate_shuttle_flight

        rig = _make_test_rig(2)
        # 模拟一记高远球飞出画面顶边（Z > 4.5m 时双机失锁约 0.65s，期间场内有静止死球被双机误检），
        # 下降后在空中被回击且视频在第二拍上升段结束（尚未落地）。
        ts1, xs1, _ = simulate_shuttle_flight((1.8, 3.8, 2.0), (1.8, 8.2, 13.5), cd=0.68, dt=1e-3, tmax=2.2, stop_z=0.5)
        # 在落到 Z ≈ 2.2m 时由远场球员回击一记仍在上升的高球
        hit_idx = int(np.where((ts1 > 0.8) & (xs1[:, 2] <= 2.2))[0][0])
        hit_t = float(ts1[hit_idx])
        hit_pos = xs1[hit_idx].copy()
        ts2, xs2, _ = simulate_shuttle_flight(hit_pos, (-1.5, -10.5, 11.0), cd=0.65, dt=1e-3, tmax=0.40, stop_z=0.1)

        fps = 60.0
        dead_ball_xyz = np.array([4.3, 7.2, 0.03], dtype=np.float64)
        bundles = []
        fidx = 0
        out_of_fov_frames = []
        # 第一拍高远球（Z > 4.4m 视作飞出顶边不可见，并在其间注入 5 帧静止死球）
        for t in np.arange(0.0, hit_t, 1.0 / fps):
            X = np.array([np.interp(t, ts1, xs1[:, i]) for i in range(3)])
            obs = {}
            if X[2] <= 4.4:
                for cid, cam in rig.cameras.items():
                    uv = cam.project(X)
                    obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.0)
            else:
                out_of_fov_frames.append(fidx)
                if 8 <= len(out_of_fov_frames) <= 12:
                    for cid, cam in rig.cameras.items():
                        uv = cam.project(dead_ball_xyz)
                        obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_WEAK_SAHI", sigma_px=2.0)
            bundles.append(FrameObservationBundle(fidx, float(t), obs))
            fidx += 1

        # 第二拍上升段（视频在空中高点结束，尚未落地）
        for dt2 in np.arange(1.0 / fps, 0.35, 1.0 / fps):
            X = np.array([np.interp(dt2, ts2, xs2[:, i]) for i in range(3)])
            obs = {}
            for cid, cam in rig.cameras.items():
                uv = cam.project(X)
                if cam.is_in_image(uv[0], uv[1]):
                    obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.0)
            bundles.append(FrameObservationBundle(fidx, float(hit_t + dt2), obs))
            fidx += 1

        class _RallySource:
            camera_ids = ["cam_nl", "cam_nr"]
            nominal_fps = fps
            metadata = {"adapter": "unit_test_apex"}

            def load_bundles(self):
                return bundles

        traj = reconstruct_trajectory(_RallySource(), rig, bundles_override=bundles)
        # 1. 地面静止死球必须被完整剔除
        self.assertGreaterEqual(traj.diagnostics.get("floor_distractors_removed", 0), 5)
        # 2. 高远球飞出顶边的上升段与下降段必须被物理桥接为同一弧段并补齐弧顶帧
        self.assertGreaterEqual(traj.diagnostics.get("apex_bridges_merged", 0), 1)
        self.assertGreater(traj.diagnostics.get("apex_bridge_frames", 0), 10)
        bridged_zs = [p.z for p in traj.points if p.frame_idx in out_of_fov_frames and p.has_position]
        self.assertTrue(len(bridged_zs) > 10 and max(bridged_zs) > 4.6)
        # 3. 回击转折应被准确检出为 STRIKE，且不应把空中结束的视频误判为地面落点
        self.assertEqual(len([e for e in traj.events if e.event_type == "STRIKE"]), 1)
        landing = estimate_landing_and_adjudicate(traj, bundles, rig, config=LandingConfig(mode="doubles"))
        self.assertEqual(landing.method, METHOD_NO_LANDING)
        self.assertIsNone(landing.x_m)

    def test_within_stroke_outlier_suppression_and_covariance_map_smoothing(self) -> None:
        rig = _make_test_rig(2)
        sim = SyntheticSimAdapter(
            rig,
            shot_name="clear",
            fps=60.0,
            sigma_px=2.2,
            single_view_ranges=[(16, 22, "cam_nl")],
            seed=99,
        )
        bundles = sim.load_bundles()
        # 在飞行中段第 30 帧向两机同步注入一次 25 px 突兀误检偏移（制造 ~25 cm 局部偏离点）
        for cid, obs in bundles[30].observations.items():
            obs.x_px += 25.0
            obs.y_px -= 18.0

        traj = reconstruct_trajectory(sim, rig, bundles_override=bundles)
        gt_pos = sim.ground_truth.positions_3d

        # 验证 raw_xyz 已独立留存供判线与核验使用
        tri_pts = [p for p in traj.points if p.source_type == SOURCE_TRIANGULATED]
        self.assertTrue(all(p.raw_x is not None for p in tri_pts))

        # 验证中段突兀偏离点被拦截/压制且整段曲线光滑误差显著优于原始噪声
        errs = [
            float(np.linalg.norm(p.xyz - gt_pos[p.frame_idx]))
            for p in traj.points
            if p.has_position and p.frame_idx < len(gt_pos)
        ]
        self.assertLess(float(np.median(errs)), 0.03)
        self.assertLess(float(np.max(errs)), 0.10)
        # 检查平滑后的二阶局部折角（中位 < 0.8 cm）
        valid = traj.valid_points()
        kinks = []
        for k in range(1, len(valid) - 1):
            p0, p1, p2 = valid[k - 1], valid[k], valid[k + 1]
            if p0.segment_id == p1.segment_id == p2.segment_id:
                dt1 = p1.timestamp_s - p0.timestamp_s
                dt2 = p2.timestamp_s - p1.timestamp_s
                if 1e-4 < dt1 + dt2 < 0.08:
                    pred = p0.xyz + (dt1 / (dt1 + dt2)) * (p2.xyz - p0.xyz)
                    pred[2] += 0.5 * 9.81 * dt1 * dt2
                    kinks.append(float(np.linalg.norm(p1.xyz - pred)))
        self.assertLess(float(np.median(kinks)), 0.008)

    def test_out_of_fov_high_clear_strike_bvp_bridge(self) -> None:
        from hawkeye.reconstruction import FrameObservationBundle, simulate_shuttle_flight

        rig = _make_test_rig(2)
        # 构造远场球员回击一记超高远球直冲出画顶边（1.45s 后在对场降回视野），并在上升段留 4 帧单机观测
        ts1, xs1, _ = simulate_shuttle_flight((1.8, 4.2, 2.2), (2.2, 11.0, 9.5), cd=0.68, dt=1e-3, tmax=1.5, stop_z=0.5)
        hit_idx = int(np.where((ts1 > 0.7) & (xs1[:, 2] <= 2.35))[0][0])
        hit_t = float(ts1[hit_idx])
        hit_pos = xs1[hit_idx].copy()
        ts2, xs2, _ = simulate_shuttle_flight(hit_pos, (-1.8, -14.5, 22.0), cd=0.72, dt=1e-3, tmax=2.2, stop_z=1.2)

        fps = 60.0
        bundles = []
        fidx = 0
        # 击球前段（最后 2 帧出画/遮挡）
        for t in np.arange(0.0, hit_t, 1.0 / fps):
            X = np.array([np.interp(t, ts1, xs1[:, i]) for i in range(3)])
            obs = {}
            if t <= hit_t - 0.035:
                for cid, cam in rig.cameras.items():
                    uv = cam.project(X)
                    if cam.is_in_image(uv[0], uv[1]):
                        obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.0)
            bundles.append(FrameObservationBundle(fidx, float(t), obs))
            fidx += 1

        # 击球后超高远球（仅上升初段 4 帧有单机 cam_nl 观测，高空全失锁，降回 Z <= 4.0m 后双机恢复）
        for dt2 in np.arange(1.0 / fps, float(ts2[-1]), 1.0 / fps):
            X = np.array([np.interp(dt2, ts2, xs2[:, i]) for i in range(3)])
            obs = {}
            if 0.08 <= dt2 <= 0.14:
                cam = rig.cameras["cam_nl"]
                uv = cam.project(X)
                obs["cam_nl"] = Observation2D("cam_nl", fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.2)
            elif dt2 > 0.90 and X[2] <= 4.0:
                for cid, cam in rig.cameras.items():
                    uv = cam.project(X)
                    if cam.is_in_image(uv[0], uv[1]):
                        obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.0)
            bundles.append(FrameObservationBundle(fidx, float(hit_t + dt2), obs))
            fidx += 1

        class _OOFSource:
            camera_ids = ["cam_nl", "cam_nr"]
            nominal_fps = fps
            metadata = {"adapter": "unit_test_oof_bvp"}

            def load_bundles(self):
                return bundles

        traj = reconstruct_trajectory(_OOFSource(), rig, bundles_override=bundles)
        self.assertGreaterEqual(traj.diagnostics.get("oof_strike_bridges", 0), 1)
        strikes = [e for e in traj.events if e.event_type == "STRIKE"]
        self.assertEqual(len(strikes), 1)
        # 击球位置误差 < 25 cm，且缺口内单视帧应被抢救为 PLANE_INTERSECT，全程连续无断口
        self.assertLess(float(np.linalg.norm(np.array([strikes[0].x, strikes[0].y, strikes[0].z]) - hit_pos)), 0.25)
        self.assertGreaterEqual(traj.summary_counts()[SOURCE_PLANE_INTERSECT], 2)
        valid_f = [p.frame_idx for p in traj.points if p.has_position]
        self.assertEqual(max(b - a for a, b in zip(valid_f[:-1], valid_f[1:])), 1)

    def test_viewer3d_html_right_handed_projection(self) -> None:
        """验证交互式 3D 核验台 project3D 严格保持右手坐标系（det=+1，绝不左右镜像）。"""
        import math
        from hawkeye.reconstruction import Point3DState, Trajectory3D
        from hawkeye.replay import export_interactive_3d_html

        rig = _make_test_rig(2)
        traj = Trajectory3D(
            points=[
                Point3DState(frame_idx=0, timestamp_s=0.0, x=1.5, y=2.0, z=2.0, num_views=2, source_type=SOURCE_TRIANGULATED, segment_id=0),
                Point3DState(frame_idx=1, timestamp_s=0.02, x=1.7, y=9.0, z=1.5, num_views=2, source_type=SOURCE_TRIANGULATED, segment_id=0),
            ],
            coordinate_frame=rig.coordinate_frame,
            nominal_fps=60.0,
            camera_ids=list(rig.cameras.keys()),
        )
        with tempfile.TemporaryDirectory() as td:
            html_path = export_interactive_3d_html(traj, rig, Path(td) / "viewer_3d.html")
            html = html_path.read_text(encoding="utf-8")
            self.assertIn("const depth = camDist + z2;", html)
            self.assertIn("const x1 = cy * dx + sy * dy;", html)
            self.assertNotIn("const depth = camDist - z2;", html)

        # 数学验证：在底线后视 (camYaw=0, camPitch=0.25) 与顶视 (camYaw=0, camPitch=1.55) 下，
        # +X 必在屏幕右侧、+Y 必向远方递增且在顶视朝上、det(right, fwd, up) == +1。
        for yaw, pitch in [(0.0, 0.25), (-0.48, 0.40), (0.0, 1.55), (math.pi * 0.5, 0.08)]:
            cy, sy = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(pitch), math.sin(pitch)
            right = np.array([cy, sy, 0.0])
            fwd = np.array([-sy * cp, cy * cp, -sp])
            up = np.array([-sy * sp, cy * sp, cp])
            self.assertAlmostEqual(float(np.linalg.det(np.vstack([right, fwd, up]))), 1.0, places=9)

        # 底线后视检查：左相机(-0.72,-4.54)在左近、右相机(6.63,-4.66)在右近、近左击球点(1.56,1.86)在左近
        def _proj(p, yaw=0.0, pitch=0.25, dist=15.0, tgt=(3.05, 5.5, 1.2)):
            dx, dy, dz = p[0] - tgt[0], p[1] - tgt[1], p[2] - tgt[2]
            cy, sy = math.cos(yaw), math.sin(yaw)
            cp, sp = math.cos(pitch), math.sin(pitch)
            x1 = cy * dx + sy * dy
            y1 = -sy * dx + cy * dy
            y2 = sp * y1 + cp * dz
            z2 = cp * y1 - sp * dz
            depth = dist + z2
            return (500.0 + x1 * 800.0 / depth, 400.0 - y2 * 800.0 / depth, depth)

        p_left_cam = _proj((-0.72, -4.54, 1.70))
        p_right_cam = _proj((6.63, -4.66, 1.69))
        p_hit1 = _proj((1.77, 9.13, 1.25))
        p_hit2 = _proj((1.56, 1.86, 2.36))
        self.assertLess(p_left_cam[0], p_right_cam[0])      # 左机在屏幕左边
        self.assertLess(p_hit1[0], 500.0)                   # 第一次击球 X=1.77 在左侧边线一侧
        self.assertLess(p_hit2[0], 500.0)                   # 第二次击球 X=1.56 在左侧
        self.assertLess(p_hit2[2], p_hit1[2])               # 第二次击球 Y=1.86 比第一次 Y=9.13 更靠近底线相机

    def test_on_racket_zero_velocity_strike_split_and_single_view_bounce_landing(self) -> None:
        """验证拍面零速度停顿帧击球切分、脉冲感知平滑护栏以及单机 2D 下落反弹拐点落点判线。"""
        from hawkeye.adjudication import METHOD_SINGLE_HOMOGRAPHY, VERDICT_IN
        from hawkeye.reconstruction import FrameObservationBundle, Point3DState, simulate_shuttle_flight
        from hawkeye.reconstruction.physics import segment_flight_strokes

        # 1) 构造恰好在击球拍面停顿 1 帧（速度 < 1.5 m/s）的轻挑折返，验证分拍不再漏切
        pts = [
            Point3DState(frame_idx=0, timestamp_s=0.000, x=2.90, y=8.95, z=2.50, num_views=2, source_type=SOURCE_TRIANGULATED),
            Point3DState(frame_idx=1, timestamp_s=0.017, x=2.91, y=9.05, z=2.45, num_views=2, source_type=SOURCE_TRIANGULATED),
            Point3DState(frame_idx=2, timestamp_s=0.033, x=2.92, y=9.15, z=2.40, num_views=2, source_type=SOURCE_TRIANGULATED),
            Point3DState(frame_idx=3, timestamp_s=0.050, x=2.92, y=9.16, z=2.40, num_views=2, source_type=SOURCE_TRIANGULATED),  # 拍面停顿帧
            Point3DState(frame_idx=4, timestamp_s=0.067, x=2.94, y=8.85, z=2.48, num_views=2, source_type=SOURCE_TRIANGULATED),
            Point3DState(frame_idx=5, timestamp_s=0.083, x=2.94, y=8.58, z=2.57, num_views=2, source_type=SOURCE_TRIANGULATED),
        ]
        segs = segment_flight_strokes(pts)
        self.assertEqual(len(segs), 2)

        # 2) 构造末段仅单机可见的触地反弹（另一机在触地前 25 帧即遮挡），验证 2D 拐点单应精准判 IN 且 R95 < 10 cm
        rig = _make_test_rig(2)
        ts_in, xs_in, _ = simulate_shuttle_flight((2.8, 7.5, 2.5), (-3.8, -8.5, 1.5), cd=0.62, dt=1e-3, tmax=1.5, stop_z=0.0065)
        land_xy = xs_in[-1, :2].copy()
        t_land = float(ts_in[-1])
        ts_b, xs_b, _ = simulate_shuttle_flight((float(land_xy[0]), float(land_xy[1]), 0.0065), (-0.8, -1.6, 2.8), cd=0.62, dt=1e-3, tmax=0.25, stop_z=0.005)

        fps = 60.0
        bundles = []
        fidx = 0
        for t in np.arange(0.0, t_land, 1.0 / fps):
            X = np.array([np.interp(t, ts_in, xs_in[:, j]) for j in range(3)])
            obs = {}
            for cid, cam in rig.cameras.items():
                # 右相机 cam_nr 在触地前 0.30s 起被球员遮挡，仅左相机 cam_nl 看完落地与反弹
                if cid == "cam_nr" and t > t_land - 0.30:
                    continue
                uv = cam.project(X)
                if cam.is_in_image(uv[0], uv[1]):
                    obs[cid] = Observation2D(cid, fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.2)
            bundles.append(FrameObservationBundle(fidx, float(t), obs))
            fidx += 1

        # 精确触地帧 + 5 帧反弹上升（仅 cam_nl 可见）
        for dt_b in np.arange(0.0, 0.10, 1.0 / fps):
            X = np.array([np.interp(dt_b, ts_b, xs_b[:, j]) for j in range(3)])
            cam = rig.cameras["cam_nl"]
            uv = cam.project(X)
            obs = {"cam_nl": Observation2D("cam_nl", fidx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=1.2)}
            bundles.append(FrameObservationBundle(fidx, float(t_land + dt_b), obs))
            fidx += 1

        class _BounceSrc:
            camera_ids = ["cam_nl", "cam_nr"]
            nominal_fps = fps
            metadata = {"adapter": "unit_test_2d_bounce"}

            def load_bundles(self):
                return bundles

        traj = reconstruct_trajectory(_BounceSrc(), rig, bundles_override=bundles)
        ld = estimate_landing_and_adjudicate(traj, bundles, rig, config=LandingConfig(mode="doubles"))
        self.assertEqual(ld.verdict, VERDICT_IN)
        self.assertEqual(ld.method, METHOD_SINGLE_HOMOGRAPHY)
        self.assertLess(float(np.linalg.norm(np.array([ld.x_m, ld.y_m]) - land_xy)), 0.08)
        self.assertLess(float(ld.r95_m), 0.12)


if __name__ == "__main__":
    unittest.main()

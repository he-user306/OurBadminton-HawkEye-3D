"""多相机标定 CLI：支持球场特征点标定、棋盘格内参标定与打印标定板生成。"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Dict

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if not __package__ and str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hawkeye.calibration import (
    COURT_KEYPOINTS_3D,
    RigCalibration,
    calibrate_camera_extrinsics,
    calibrate_camera_from_court,
    calibrate_intrinsics_from_manifest,
    generate_checkerboard_image,
    refine_rig_shared_intrinsics,
    render_calibration_overlay,
    resolve_correspondences,
    save_calibration,
    save_rig_verification_sheet,
)


def _extract_median_frame(video_path: Path, sample_count: int = 24) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    if total <= 0:
        ok, frm = cap.read()
        if ok:
            frames.append(frm)
    else:
        for idx in np.linspace(0, max(0, total - 1), min(sample_count, max(1, total)), dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frm = cap.read()
            if ok:
                frames.append(frm)
    cap.release()
    if not frames:
        raise RuntimeError(f"无法从视频读取有效帧: {video_path}")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def _cmd_make_board(args: argparse.Namespace) -> None:
    out = generate_checkerboard_image(
        args.output,
        board_cols=args.cols,
        board_rows=args.rows,
        square_mm=args.square_mm,
        paper=args.paper,
        dpi=args.dpi,
    )
    print(f"已生成棋盘格打印图 ({args.cols}x{args.rows} 内角点, 单格 {args.square_mm}mm, {args.paper}@{args.dpi}DPI): {out}")


def _cmd_checkerboard(args: argparse.Namespace) -> None:
    results = calibrate_intrinsics_from_manifest(
        args.manifest,
        board_cols=args.cols,
        board_rows=args.rows,
        square_size_m=args.square_mm / 1000.0,
    )
    payload = {
        "schema_version": 1,
        "board_cols": args.cols,
        "board_rows": args.rows,
        "square_mm": args.square_mm,
        "cameras": {cid: res.to_dict() for cid, res in results.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for cid, res in results.items():
        print(
            f"相机 {cid}: f=({res.K[0,0]:.1f}, {res.K[1,1]:.1f})px, "
            f"k1={res.dist_coeffs[0]:+.4f}, 有效图 {len(res.used_images)}/{res.total_images}, RMSE={res.reproj_rmse_px:.3f}px"
        )
    print(f"内参标定结果已保存: {args.output}")


def _cmd_court(args: argparse.Namespace) -> None:
    kp_payload = json.loads(args.keypoints.read_text(encoding="utf-8"))
    img_size = tuple(int(v) for v in kp_payload.get("image_size", [1440, 1080]))
    share_focal = bool(kp_payload.get("share_focal", not args.no_share_focal))
    estimate_k1 = bool(kp_payload.get("estimate_k1", not args.no_k1))

    intrinsics_map: Dict[str, dict] = {}
    if args.intrinsics is not None and args.intrinsics.is_file():
        intr_payload = json.loads(args.intrinsics.read_text(encoding="utf-8"))
        intrinsics_map = intr_payload.get("cameras", {})

    cams = {}
    corresp = {}
    obs_by_cam = kp_payload.get("cameras", {})
    for cid, obs in obs_by_cam.items():
        _names, p3, p2 = resolve_correspondences(obs, COURT_KEYPOINTS_3D)
        corresp[cid] = (p3, p2)
        if cid in intrinsics_map:
            intr = intrinsics_map[cid]
            cams[cid] = calibrate_camera_extrinsics(
                cid,
                p3,
                p2,
                np.asarray(intr["K"], dtype=np.float64),
                np.asarray(intr["dist_coeffs"], dtype=np.float64),
                (int(intr["image_width"]), int(intr["image_height"])),
            )
        else:
            cams[cid] = calibrate_camera_from_court(cid, p3, p2, img_size, estimate_k1=estimate_k1)

    rig = RigCalibration(cameras=cams)
    if share_focal and not intrinsics_map and len(cams) >= 2:
        rig = refine_rig_shared_intrinsics(rig, corresp, share_focal=True, estimate_k1=estimate_k1)

    save_calibration(rig, args.output)
    print(f"多机标定完成，已保存至: {args.output}")
    for cid, cam in rig.cameras.items():
        C = cam.camera_center
        print(
            f"  {cid}: f={cam.K[0,0]:.2f}px k1={cam.dist_coeffs[0]:+.5f} "
            f"C=({C[0]:+.3f}, {C[1]:+.3f}, {C[2]:+.3f})m RMSE={cam.reproj_rmse_px:.3f}px"
        )

    if args.session_dir is not None:
        vdir = args.verify_dir or (args.output.parent / "calib_verify")
        vdir.mkdir(parents=True, exist_ok=True)
        imgs = {}
        for cid in rig.cameras:
            vp = args.session_dir / f"{cid}.mp4"
            if vp.is_file():
                imgs[cid] = _extract_median_frame(vp)
                render_calibration_overlay(
                    imgs[cid],
                    rig.cameras[cid],
                    obs_keypoints=obs_by_cam.get(cid),
                    out_path=vdir / f"verify_{cid}.jpg",
                )
        if imgs:
            sheet_path = vdir / "rig_verify_sheet.jpg"
            save_rig_verification_sheet(rig, imgs, obs_by_cam, out_path=sheet_path)
            print(f"已输出 3D 球场线框重投影核验图: {sheet_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="羽毛球鹰眼多相机标定工具")
    sub = parser.add_subparsers(dest="mode", required=True)

    p_court = sub.add_parser("court", help="基于球场特征点 JSON 进行单机/多机联合标定")
    p_court.add_argument("--keypoints", required=True, type=Path, help="球场特征点 JSON 文件")
    p_court.add_argument("--intrinsics", type=Path, help="可选：棋盘格标定导出的内参 JSON")
    p_court.add_argument("--output", required=True, type=Path, help="输出 calibration.json 路径")
    p_court.add_argument("--session-dir", type=Path, help="可选：传入任一采集会话目录以生成球场线框叠加核验图")
    p_court.add_argument("--verify-dir", type=Path, help="核验叠加图输出目录")
    p_court.add_argument("--no-share-focal", action="store_true", help="关闭多机共享焦距联合优化")
    p_court.add_argument("--no-k1", action="store_true", help="关闭径向畸变 k1 估计")

    p_cb = sub.add_parser("checkerboard", help="消费 capture 的 calib_manifest.csv 标定高精度内参")
    p_cb.add_argument("--manifest", required=True, type=Path, help="calib_manifest.csv 路径")
    p_cb.add_argument("--cols", type=int, default=9, help="棋盘格内角点列数，默认 9")
    p_cb.add_argument("--rows", type=int, default=6, help="棋盘格内角点行数，默认 6")
    p_cb.add_argument("--square-mm", type=float, default=25.0, help="单格物理边长（mm），默认 25.0")
    p_cb.add_argument("--output", required=True, type=Path, help="输出 intrinsics.json 路径")

    p_board = sub.add_parser("make-board", help="生成可 100%% 原比例打印的棋盘格 PNG")
    p_board.add_argument("--output", required=True, type=Path, help="输出 PNG 路径")
    p_board.add_argument("--cols", type=int, default=9)
    p_board.add_argument("--rows", type=int, default=6)
    p_board.add_argument("--square-mm", type=float, default=25.0)
    p_board.add_argument("--paper", choices=("A4", "A3"), default="A4")
    p_board.add_argument("--dpi", type=int, default=300)

    args = parser.parse_args()
    if args.mode == "court":
        _cmd_court(args)
    elif args.mode == "checkerboard":
        _cmd_checkerboard(args)
    elif args.mode == "make-board":
        _cmd_make_board(args)


if __name__ == "__main__":
    main()

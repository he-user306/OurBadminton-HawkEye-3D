"""棋盘格相机内参标定（支持直接消费 capture 导出的 calib_manifest.csv）及标定板生成。"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np


@dataclass
class IntrinsicCalibrationResult:
    camera_id: str
    image_width: int
    image_height: int
    K: np.ndarray
    dist_coeffs: np.ndarray
    reproj_rmse_px: float
    used_images: List[str]
    total_images: int

    def to_dict(self) -> Dict[str, object]:
        return {
            "camera_id": self.camera_id,
            "image_width": self.image_width,
            "image_height": self.image_height,
            "K": self.K.tolist(),
            "dist_coeffs": self.dist_coeffs.tolist(),
            "reproj_rmse_px": float(self.reproj_rmse_px),
            "used_count": len(self.used_images),
            "total_count": self.total_images,
        }


def calibrate_intrinsics_from_images(
    image_paths: Sequence[Path],
    *,
    board_cols: int = 9,
    board_rows: int = 6,
    square_size_m: float = 0.025,
    camera_id: str = "cam0",
    min_valid_views: int = 5,
) -> IntrinsicCalibrationResult:
    """从一组棋盘格图像标定单台相机内参 K 与畸变系数 dist_coeffs。"""
    if board_cols < 3 or board_rows < 3:
        raise ValueError("棋盘格内角点行列数至少应为 3x3")
    if square_size_m <= 0.0:
        raise ValueError("棋盘格单格物理边长必须大于 0")

    pattern_size = (int(board_cols), int(board_rows))
    objp = np.zeros((board_rows * board_cols, 3), dtype=np.float32)
    grid = np.mgrid[0:board_cols, 0:board_rows].T.reshape(-1, 2)
    objp[:, :2] = grid * float(square_size_m)

    obj_points: List[np.ndarray] = []
    img_points: List[np.ndarray] = []
    used: List[str] = []
    img_size: Optional[Tuple[int, int]] = None

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK

    for raw_path in image_paths:
        p = Path(raw_path)
        data = np.fromfile(str(p), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
        if img is None:
            continue
        h, w = img.shape[:2]
        if img_size is None:
            img_size = (w, h)
        elif img_size != (w, h):
            raise ValueError(f"标定图尺寸不一致: {p.name} 为 {w}x{h}，期望 {img_size[0]}x{img_size[1]}")

        found, corners = cv2.findChessboardCorners(img, pattern_size, flags)
        if not found:
            found, corners = cv2.findChessboardCornersSB(img, pattern_size)
        if not found or corners is None:
            continue
        refined = cv2.cornerSubPix(img, corners.astype(np.float32), (11, 11), (-1, -1), criteria)
        obj_points.append(objp)
        img_points.append(refined)
        used.append(p.name)

    if img_size is None or len(obj_points) < min_valid_views:
        raise RuntimeError(
            f"相机 {camera_id} 有效棋盘格图像不足（检测到 {len(obj_points)} 张，至少需要 {min_valid_views} 张）"
        )

    rmse, K, dist, _rvecs, _tvecs = cv2.calibrateCamera(
        obj_points,
        img_points,
        img_size,
        None,
        None,
    )
    dist_flat = np.asarray(dist, dtype=np.float64).reshape(-1)
    if dist_flat.size < 5:
        padded = np.zeros(5, dtype=np.float64)
        padded[: dist_flat.size] = dist_flat
        dist_flat = padded

    return IntrinsicCalibrationResult(
        camera_id=camera_id,
        image_width=img_size[0],
        image_height=img_size[1],
        K=np.asarray(K, dtype=np.float64),
        dist_coeffs=dist_flat[:5],
        reproj_rmse_px=float(rmse),
        used_images=used,
        total_images=len(image_paths),
    )


def calibrate_intrinsics_from_manifest(
    manifest_csv: Path,
    *,
    board_cols: int = 9,
    board_rows: int = 6,
    square_size_m: float = 0.025,
    min_valid_views: int = 5,
) -> Dict[str, IntrinsicCalibrationResult]:
    """直接读取 hawkeye/capture 导出的 calib_manifest.csv，为各路相机标定内参。"""
    manifest = Path(manifest_csv)
    if not manifest.is_file():
        raise FileNotFoundError(f"标定清单不存在: {manifest}")
    base_dir = manifest.parent

    by_camera: Dict[str, List[Path]] = {}
    with manifest.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cam_id = (row.get("stream_id") or row.get("serial_number") or "").strip()
            file_name = (row.get("file_name") or "").strip()
            set_idx = (row.get("set_index") or "").strip()
            if not cam_id or not file_name:
                continue
            cand = base_dir / file_name
            if not cand.is_file() and set_idx:
                cand = base_dir / f"set_{int(set_idx):04d}" / file_name
            if cand.is_file():
                by_camera.setdefault(cam_id, []).append(cand)

    if not by_camera:
        raise RuntimeError(f"标定清单中未找到可用的标定图文件: {manifest}")

    results: Dict[str, IntrinsicCalibrationResult] = {}
    for cam_id, paths in sorted(by_camera.items()):
        results[cam_id] = calibrate_intrinsics_from_images(
            paths,
            board_cols=board_cols,
            board_rows=board_rows,
            square_size_m=square_size_m,
            camera_id=cam_id,
            min_valid_views=min_valid_views,
        )
    return results


def generate_checkerboard_image(
    out_path: Path,
    *,
    board_cols: int = 9,
    board_rows: int = 6,
    square_mm: float = 25.0,
    paper: str = "A4",
    dpi: int = 300,
) -> Path:
    """生成可直接 100% 原比例打印的黑白棋盘格标定板 PNG（含毫米尺标校验线）。"""
    paper_sizes_mm = {
        "A4": (297.0, 210.0),  # 横向宽×高
        "A3": (420.0, 297.0),
    }
    key = paper.upper()
    if key not in paper_sizes_mm:
        raise ValueError(f"不支持的纸张规格: {paper}（支持 A4 / A3）")
    page_w_mm, page_h_mm = paper_sizes_mm[key]
    px_per_mm = dpi / 25.4
    img_w = int(round(page_w_mm * px_per_mm))
    img_h = int(round(page_h_mm * px_per_mm))

    sq_cols = board_cols + 1
    sq_rows = board_rows + 1
    sq_px = int(round(square_mm * px_per_mm))
    board_w = sq_cols * sq_px
    board_h = sq_rows * sq_px
    if board_w > img_w - int(15 * px_per_mm) or board_h > img_h - int(25 * px_per_mm):
        raise ValueError(
            f"{board_cols}x{board_rows} ({square_mm}mm) 棋盘格超出 {key} 纸张可打印范围，请调小单格边长或改用 A3"
        )

    canvas = np.full((img_h, img_w), 255, dtype=np.uint8)
    x0 = (img_w - board_w) // 2
    y0 = (img_h - board_h) // 2 - int(4 * px_per_mm)
    for r in range(sq_rows):
        for c in range(sq_cols):
            if (r + c) % 2 == 0:
                canvas[y0 + r * sq_px : y0 + (r + 1) * sq_px, x0 + c * sq_px : x0 + (c + 1) * sq_px] = 0

    # 底部文字与 100mm 打印比例检验尺
    actual_sq_mm = sq_px / px_per_mm
    label = (
        f"Hawk-Eye Checkerboard | Inner corners: {board_cols}x{board_rows} | "
        f"Square: {actual_sq_mm:.2f} mm | {key} @ {dpi} DPI (Print 100% Actual Size)"
    )
    cv2.putText(
        canvas,
        label,
        (x0, y0 + board_h + int(8 * px_per_mm)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95 * (dpi / 300.0),
        0,
        2,
        cv2.LINE_AA,
    )
    bar_len_px = int(round(100.0 * px_per_mm))
    bar_y = y0 + board_h + int(14 * px_per_mm)
    if bar_y < img_h - int(4 * px_per_mm):
        cv2.line(canvas, (x0, bar_y), (x0 + bar_len_px, bar_y), 0, 3)
        cv2.line(canvas, (x0, bar_y - 12), (x0, bar_y + 12), 0, 3)
        cv2.line(canvas, (x0 + bar_len_px, bar_y - 12), (x0 + bar_len_px, bar_y + 12), 0, 3)
        cv2.putText(
            canvas,
            "100.0 mm scale check",
            (x0 + bar_len_px + 18, bar_y + 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8 * (dpi / 300.0),
            0,
            2,
            cv2.LINE_AA,
        )

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", canvas)
    if not ok:
        raise RuntimeError(f"无法编码棋盘格图像: {out}")
    buf.tofile(str(out))
    return out

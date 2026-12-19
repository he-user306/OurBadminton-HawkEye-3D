"""离线实拍遮挡留一基准评测与合成缺口三维误差评测（只读，不覆盖现有重建结果）。"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import sys
from typing import Dict, List, Sequence, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hawkeye.calibration import load_calibration
from hawkeye.calibration.models import RigCalibration
from hawkeye.reconstruction import (
    FrameObservationBundle,
    HawkEyeSessionAdapter,
    Observation2D,
    ReconstructionConfig,
    SOURCE_TRIANGULATED,
    reconstruct_trajectory,
    simulate_shuttle_flight,
)
from hawkeye.reconstruction.triangulation import triangulate_multiview


def _report(name: str, samples: Sequence[float]) -> None:
    arr = np.asarray(samples, dtype=np.float64)
    valid = arr[np.isfinite(arr)]
    if len(valid):
        med, p95 = np.percentile(valid, [50, 95])
        print(f"{name:36s}: {len(valid):4d}/{len(arr):4d}  median={med:6.2f}  P95={p95:6.2f}")
    else:
        print(f"{name:36s}:    0/{len(arr):4d}")


def _mask_bundles(
    bundles: List[FrameObservationBundle],
    masks: List[Tuple[List[int], List[str]]],
) -> List[FrameObservationBundle]:
    out = deepcopy(bundles)
    pos_by_frame = {b.global_frame_idx: i for i, b in enumerate(out)}
    for frames, hidden_cams in masks:
        for fidx in frames:
            pos = pos_by_frame.get(fidx)
            if pos is None:
                continue
            for cid in hidden_cams:
                if cid in out[pos].observations:
                    out[pos].observations[cid].valid = False
                    out[pos].observations[cid].source = "MISS"
    return out


def benchmark_real_session(
    session_dir: Path,
    obs_dir: Path,
    rig: RigCalibration,
    gap: int,
) -> Tuple[List[float], List[float]]:
    """在真实双机高置信度连续段中遮蔽单机/双机观测，按被遮挡相机的原始真实像素评测恢复误差。"""
    obs_map = {cid: obs_dir / cid / "observations.csv" for cid in rig.cameras}
    if not all(p.is_file() for p in obs_map.values()):
        return [], []
    src = HawkEyeSessionAdapter(session_dir, obs_map)
    bundles = src.load_bundles()
    cam_ids = list(rig.cameras.keys())
    if len(cam_ids) < 2:
        return [], []

    good_frames: List[int] = []
    for b in bundles:
        usable = b.usable_observations()
        if len(usable) >= 2:
            tri = triangulate_multiview(usable, rig, max_reproj_err_px=6.0)
            if tri is not None and (tri.reproj_err_px or 99.0) <= 6.0:
                good_frames.append(b.global_frame_idx)
    if len(good_frames) < gap + 16:
        return [], []

    good = np.asarray(good_frames, dtype=int)
    runs = np.split(good, np.flatnonzero(np.diff(good) > 1) + 1)
    masks: List[Tuple[List[int], List[str]]] = []
    block_idx = 0
    for run in runs:
        for k in range(8, len(run) - gap - 7, gap + 16):
            ids = [int(v) for v in run[k : k + gap]]
            hidden = [cam_ids[block_idx % 2]] if (block_idx % 3) < 2 else list(cam_ids[:2])
            masks.append((ids, hidden))
            block_idx += 1
    if not masks:
        return [], []

    masked_bundles = _mask_bundles(bundles, masks)
    traj = reconstruct_trajectory(src, rig, bundles_override=masked_bundles)
    pt_by_frame = {p.frame_idx: p for p in traj.points}
    b_by_frame = {b.global_frame_idx: b for b in bundles}

    mono_errs: List[float] = []
    both_errs: List[float] = []
    for ids, hidden in masks:
        target = mono_errs if len(hidden) == 1 else both_errs
        for fidx in ids:
            p = pt_by_frame.get(fidx)
            if p is None or not p.has_position:
                target.append(float("nan"))
                continue
            errs = []
            for cid in hidden:
                ob = b_by_frame[fidx].observations.get(cid)
                if ob is None or not ob.is_usable():
                    continue
                uv = rig.cameras[cid].project(p.xyz, with_distortion=True)
                errs.append(float(np.linalg.norm(uv - np.array([ob.x_px, ob.y_px]))))
            target.append(max(errs) if errs else float("nan"))
    return mono_errs, both_errs


def benchmark_synthetic(rig: RigCalibration, gap: int = 12) -> List[float]:
    """合成带 2px 高斯像素噪声与多阻力系数的连续遮挡三维距离基准（单位 cm）。"""
    rng = np.random.default_rng(17)
    cam_ids = list(rig.cameras.keys())[:2]
    fps = 60.0
    errs_cm: List[float] = []
    for cd in (0.50, 0.62, 0.74):
        for x0, v0 in (
            ((1.2, 10.5, 2.2), (1.0, -16.5, 9.5)),
            ((4.2, 2.2, 2.0), (-1.1, 14.5, 7.5)),
        ):
            ts, xs, _ = simulate_shuttle_flight(x0, v0, cd=cd, dt=1e-3, tmax=1.2, stop_z=0.3)
            sample_t = np.arange(0, 48) / fps
            sample_t = sample_t[sample_t <= ts[-1]]
            if len(sample_t) < gap + 20:
                continue
            truth = np.column_stack([np.interp(sample_t, ts, xs[:, j]) for j in range(3)])
            for hidden in ([cam_ids[0]], [cam_ids[1]], list(cam_ids)):
                bundles: List[FrameObservationBundle] = []
                for idx, (t, X) in enumerate(zip(sample_t, truth)):
                    obs: Dict[str, Observation2D] = {}
                    for cid in cam_ids:
                        if 14 <= idx < 14 + gap and cid in hidden:
                            continue
                        uv = rig.cameras[cid].project(X, with_distortion=True) + rng.normal(0.0, 2.0, size=2)
                        if rig.cameras[cid].is_in_image(uv[0], uv[1]):
                            obs[cid] = Observation2D(cid, idx, float(uv[0]), float(uv[1]), source="YOLO_STRONG", sigma_px=2.0)
                    bundles.append(FrameObservationBundle(idx, float(t), obs))

                class _BenchSrc:
                    camera_ids = cam_ids
                    nominal_fps = fps
                    metadata = {"adapter": "benchmark_synthetic"}

                    def load_bundles(self):
                        return bundles

                traj = reconstruct_trajectory(_BenchSrc(), rig, config=ReconstructionConfig(), bundles_override=bundles)
                for idx in range(14, 14 + gap):
                    p = traj.points[idx]
                    errs_cm.append(100.0 * float(np.linalg.norm(p.xyz - truth[idx])) if p.has_position else float("nan"))
    return errs_cm


def main() -> None:
    parser = argparse.ArgumentParser(description="三维重建遮挡留一基准评测")
    parser.add_argument("--calibration", type=Path, default=PROJECT_ROOT / "configs" / "calibration_court19_20261211.json")
    parser.add_argument("--session-dir", type=Path, help="可选：待评测单个实拍会话目录")
    parser.add_argument("--obs-dir", type=Path, help="可选：对应二维观测目录")
    parser.add_argument("--gap", type=int, default=8, help="人工遮挡连续帧数（默认 8）")
    args = parser.parse_args()

    rig = load_calibration(args.calibration)
    if args.session_dir and args.obs_dir:
        mono, both = benchmark_real_session(args.session_dir, args.obs_dir, rig, args.gap)
        _report(f"real 1-cam hidden ({args.gap}f, px)", mono)
        _report(f"real 2-cam hidden ({args.gap}f, px)", both)
    syn = benchmark_synthetic(rig, gap=max(8, args.gap))
    _report(f"synthetic 3D gap ({max(8, args.gap)}f, cm)", syn)


if __name__ == "__main__":
    main()

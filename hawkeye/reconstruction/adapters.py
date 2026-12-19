"""多源数据适配器：将自有海康同步视频会话、开源数据集和物理仿真统一接入三维重建。"""
from __future__ import annotations

from abc import ABC, abstractmethod
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from hawkeye.calibration.models import CameraCalibration, RigCalibration
from .models import FrameObservationBundle, Observation2D
from .physics import CD_DEFAULT, R_CORK, simulate_shuttle_flight


def source_to_sigma_px(source: str, raw_score: Optional[float] = None) -> float:
    """按二维检测来源与置信度映射合理的像素测量标准差 sigma_px。"""
    src = (source or "").upper()
    if src == "MANUAL":
        base = 1.0
    elif src == "YOLO_STRONG":
        base = 1.6
    elif src.startswith("YOLO") and "SAHI" in src:
        base = 2.2
    elif src.startswith("YOLO"):
        base = 2.5
    elif "TRACKNET" in src:
        base = 2.8
    elif "SYNTHETIC" in src:
        base = 1.5
    else:
        base = 2.5

    if raw_score is not None and math.isfinite(raw_score):
        score = max(0.05, min(1.0, float(raw_score)))
        # 低分检出温和放大测量不确定度
        if score < 0.60:
            base *= 1.0 + (0.60 - score) * 1.2
    return float(base)


def load_observations_csv(
    csv_path: Path,
    *,
    camera_id_override: Optional[str] = None,
) -> Dict[int, Observation2D]:
    """读取 hawkeye/detection2d 产出的 observations.csv，返回 {1-based frame_index: Observation2D}。"""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"二维观测文件不存在: {path}")
    records: Dict[int, Observation2D] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fidx = int(row["frame_index"])
            cid = (camera_id_override or row.get("camera_id") or "").strip()
            src = (row.get("source") or "MISS").strip()
            x_s = (row.get("x_px") or "").strip()
            y_s = (row.get("y_px") or "").strip()
            score_s = (row.get("raw_score") or "").strip()
            bw_s = (row.get("bbox_w") or "").strip()
            bh_s = (row.get("bbox_h") or "").strip()
            raw_score = float(score_s) if score_s and score_s.lower() != "none" else None
            bbox_w = float(bw_s) if bw_s else None
            bbox_h = float(bh_s) if bh_s else None

            if src == "MISS" or not x_s or not y_s:
                records[fidx] = Observation2D(
                    camera_id=cid,
                    frame_idx=fidx - 1,
                    x_px=float("nan"),
                    y_px=float("nan"),
                    source="MISS",
                    raw_score=raw_score,
                    bbox_w=bbox_w,
                    bbox_h=bbox_h,
                    sigma_px=source_to_sigma_px("MISS", raw_score),
                    raw_frame_index=fidx,
                    valid=False,
                )
            else:
                records[fidx] = Observation2D(
                    camera_id=cid,
                    frame_idx=fidx - 1,
                    x_px=float(x_s),
                    y_px=float(y_s),
                    source=src,
                    raw_score=raw_score,
                    bbox_w=bbox_w,
                    bbox_h=bbox_h,
                    sigma_px=source_to_sigma_px(src, raw_score),
                    raw_frame_index=fidx,
                    valid=True,
                )
    return records


class ObservationSource(ABC):
    """统一的多机二维观测源抽象接口。"""

    @property
    @abstractmethod
    def camera_ids(self) -> List[str]:
        raise NotImplementedError

    @property
    @abstractmethod
    def nominal_fps(self) -> float:
        raise NotImplementedError

    @property
    def metadata(self) -> Dict[str, Any]:
        return {}

    @abstractmethod
    def load_bundles(self) -> List[FrameObservationBundle]:
        raise NotImplementedError


class HawkEyeSessionAdapter(ObservationSource):
    """自有海康多机同步采集会话适配器（原生对接 capture + detection2d 全部产物）。

    支持的两种 2D 检测运行方式：
    1. 直接在原始录像 `{stream_id}.mp4` 上运行 `run_2d.py`（`aligned_videos=False`，默认）：
       按 `sync_manifest.csv` 中的 `<sid>_seq`（0-based）与 `<sid>_valid == 1` 映射到 `observations.csv`
       的 `frame_index = seq + 1`，无需重写对齐视频，且天然兼容存在偶发丢帧的 WARN 会话。
    2. 在 `aligned/{stream_id}.mp4` 上运行 `run_2d.py`（`aligned_videos=True`）：
       按 `frame_index = global_frame_idx + 1` 并结合 `<sid>_valid == 1` 屏蔽补黑帧。
    """

    def __init__(
        self,
        session_dir: Path,
        observations_by_cam: Dict[str, Path],
        *,
        aligned_videos: bool = False,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.observations_by_cam = {str(k): Path(v) for k, v in observations_by_cam.items()}
        self.aligned_videos = bool(aligned_videos)

        meta_path = self.session_dir / "session_meta.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"会话元数据缺失: {meta_path}")
        self._meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self._nominal_fps = float(self._meta.get("nominal_fps", 60.0))

        session_cams = [
            str(c.get("stream_id") or c.get("serial_number") or c.get("camera_key"))
            for c in self._meta.get("cameras", [])
        ]
        # 只保留既有会话流又有观测文件的相机，保持确定顺序
        self._camera_ids = [cid for cid in session_cams if cid in self.observations_by_cam]
        for cid in self.observations_by_cam:
            if cid not in self._camera_ids:
                self._camera_ids.append(cid)
        if not self._camera_ids:
            raise ValueError("observations_by_cam 为空或与 session_meta.json 中相机不匹配")

    @classmethod
    def from_obs_dir(
        cls,
        session_dir: Path,
        obs_root: Path,
        *,
        aligned_videos: bool = False,
    ) -> "HawkEyeSessionAdapter":
        """自动在 obs_root 下发现各相机对应的 observations.csv。"""
        sdir = Path(session_dir)
        oroot = Path(obs_root)
        meta = json.loads((sdir / "session_meta.json").read_text(encoding="utf-8"))
        obs_map: Dict[str, Path] = {}
        for cam in meta.get("cameras", []):
            cid = str(cam.get("stream_id") or cam.get("serial_number") or cam.get("camera_key"))
            candidates = [
                oroot / cid / "observations.csv",
                oroot / f"{cid}_observations.csv",
            ]
            # 也兼容 run_2d.py 默认目录 runs/detection2d/<cid>/<run_id>/observations.csv（取最新）
            if not any(p.is_file() for p in candidates) and (oroot / cid).is_dir():
                nested = sorted((oroot / cid).glob("*/observations.csv"))
                if nested:
                    candidates.insert(0, nested[-1])
            for cand in candidates:
                if cand.is_file():
                    obs_map[cid] = cand
                    break
        if not obs_map:
            raise FileNotFoundError(f"在 {oroot} 下未找到任何相机对应的 observations.csv")
        return cls(sdir, obs_map, aligned_videos=aligned_videos)

    @property
    def camera_ids(self) -> List[str]:
        return list(self._camera_ids)

    @property
    def nominal_fps(self) -> float:
        return self._nominal_fps

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "adapter": "HawkEyeSessionAdapter",
            "session_name": self.session_dir.name,
            "sync_mode": self._meta.get("sync_mode", "UNKNOWN"),
            "verification_status": (self._meta.get("verification") or {}).get("status", "UNKNOWN"),
            "aligned_videos": self.aligned_videos,
        }

    def load_bundles(self) -> List[FrameObservationBundle]:
        obs_tables = {
            cid: load_observations_csv(path, camera_id_override=cid)
            for cid, path in self.observations_by_cam.items()
        }
        manifest_path = self.session_dir / "sync_manifest.csv"
        if not manifest_path.is_file():
            # 无 sync_manifest.csv 时的纯帧号回退对齐
            max_f = max((max(tbl.keys()) for tbl in obs_tables.values() if tbl), default=0)
            bundles: List[FrameObservationBundle] = []
            for f1 in range(1, max_f + 1):
                gidx = f1 - 1
                ts = gidx / self._nominal_fps
                frame_obs: Dict[str, Observation2D] = {}
                for cid in self._camera_ids:
                    o = obs_tables[cid].get(f1)
                    if o is not None:
                        o_copy = Observation2D(**{**o.__dict__, "frame_idx": gidx, "timestamp_s": ts})
                        frame_obs[cid] = o_copy
                bundles.append(FrameObservationBundle(global_frame_idx=gidx, timestamp_s=ts, observations=frame_obs))
            return bundles

        bundles = []
        t0_ns: Optional[int] = None
        with manifest_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                gidx = int(row["global_frame_idx"])
                pulse_s = (row.get("pulse_id") or "").strip()
                pulse_id = int(pulse_s) if pulse_s else None
                spread_s = (row.get("max_spread_ms") or "").strip()
                spread_ms = float(spread_s) if spread_s else None

                ts_ns_vals: List[int] = []
                frame_obs: Dict[str, Observation2D] = {}

                for cid in self._camera_ids:
                    valid_flag = (row.get(f"{cid}_valid") or "0").strip() == "1"
                    seq_s = (row.get(f"{cid}_seq") or "").strip()
                    ts_s = (row.get(f"{cid}_dev_ts_ns") or "").strip()
                    if valid_flag and ts_s:
                        ts_ns_vals.append(int(ts_s))
                    if not valid_flag:
                        continue
                    if self.aligned_videos:
                        raw_fidx = gidx + 1
                    else:
                        if not seq_s:
                            continue
                        raw_fidx = int(seq_s) + 1
                    obs = obs_tables[cid].get(raw_fidx)
                    if obs is not None and obs.is_usable():
                        frame_obs[cid] = Observation2D(
                            camera_id=cid,
                            frame_idx=gidx,
                            x_px=obs.x_px,
                            y_px=obs.y_px,
                            source=obs.source,
                            raw_score=obs.raw_score,
                            bbox_w=obs.bbox_w,
                            bbox_h=obs.bbox_h,
                            sigma_px=obs.sigma_px,
                            raw_frame_index=raw_fidx,
                            valid=True,
                        )

                if ts_ns_vals:
                    mean_ns = int(round(sum(ts_ns_vals) / len(ts_ns_vals)))
                    if t0_ns is None:
                        t0_ns = mean_ns
                    timestamp_s = (mean_ns - t0_ns) * 1e-9
                else:
                    timestamp_s = gidx / self._nominal_fps

                for obs in frame_obs.values():
                    obs.timestamp_s = timestamp_s

                bundles.append(
                    FrameObservationBundle(
                        global_frame_idx=gidx,
                        timestamp_s=timestamp_s,
                        observations=frame_obs,
                        pulse_id=pulse_id,
                        max_spread_ms=spread_ms,
                    )
                )
        return bundles


class OpenDatasetAdapter(ObservationSource):
    """开源多视角球类数据集通用适配器（支持统一 JSON 或多机 observations.csv 列表）。"""

    def __init__(
        self,
        *,
        observations_by_cam: Optional[Dict[str, Path]] = None,
        json_path: Optional[Path] = None,
        nominal_fps: float = 60.0,
        dataset_name: str = "open_multiview",
    ) -> None:
        self._observations_by_cam = {k: Path(v) for k, v in (observations_by_cam or {}).items()}
        self._json_path = Path(json_path) if json_path is not None else None
        self._nominal_fps = float(nominal_fps)
        self._dataset_name = dataset_name
        if not self._observations_by_cam and self._json_path is None:
            raise ValueError("必须提供 observations_by_cam 或 json_path 之一")

    @property
    def camera_ids(self) -> List[str]:
        if self._observations_by_cam:
            return sorted(self._observations_by_cam.keys())
        data = json.loads(self._json_path.read_text(encoding="utf-8"))
        return list(data.get("camera_ids", []))

    @property
    def nominal_fps(self) -> float:
        return self._nominal_fps

    @property
    def metadata(self) -> Dict[str, Any]:
        return {"adapter": "OpenDatasetAdapter", "dataset_name": self._dataset_name}

    def load_bundles(self) -> List[FrameObservationBundle]:
        if self._json_path is not None:
            payload = json.loads(self._json_path.read_text(encoding="utf-8"))
            fps = float(payload.get("fps", self._nominal_fps))
            self._nominal_fps = fps
            bundles: List[FrameObservationBundle] = []
            for row in payload.get("frames", []):
                gidx = int(row["frame_idx"])
                ts = float(row.get("timestamp_s", gidx / fps))
                obs_dict: Dict[str, Observation2D] = {}
                for cid, uv in (row.get("observations") or {}).items():
                    if uv is None or len(uv) < 2:
                        continue
                    score = float(uv[2]) if len(uv) >= 3 else 0.9
                    obs_dict[cid] = Observation2D(
                        camera_id=cid,
                        frame_idx=gidx,
                        x_px=float(uv[0]),
                        y_px=float(uv[1]),
                        source="OPEN_DATASET",
                        raw_score=score,
                        sigma_px=source_to_sigma_px("YOLO_STRONG", score),
                        timestamp_s=ts,
                        raw_frame_index=gidx + 1,
                        valid=True,
                    )
                bundles.append(FrameObservationBundle(global_frame_idx=gidx, timestamp_s=ts, observations=obs_dict))
            return bundles

        tables = {cid: load_observations_csv(p, camera_id_override=cid) for cid, p in self._observations_by_cam.items()}
        max_f = max((max(t.keys()) for t in tables.values() if t), default=0)
        bundles = []
        for f1 in range(1, max_f + 1):
            gidx = f1 - 1
            ts = gidx / self._nominal_fps
            obs_dict = {}
            for cid, tbl in tables.items():
                o = tbl.get(f1)
                if o is not None and o.is_usable():
                    obs_dict[cid] = Observation2D(**{**o.__dict__, "frame_idx": gidx, "timestamp_s": ts})
            bundles.append(FrameObservationBundle(global_frame_idx=gidx, timestamp_s=ts, observations=obs_dict))
        return bundles


@dataclass
class SyntheticGroundTruth:
    """物理仿真基准真值（用于厘米级精度与落点回归验证）。"""

    timestamps_s: np.ndarray        # (N,)
    positions_3d: np.ndarray        # (N, 3)
    velocities_3d: np.ndarray       # (N, 3)
    landing_xy: np.ndarray          # (2,)
    landing_time_s: float
    cd_true: float
    shot_name: str


# 场角坐标系下的 4 类典型羽毛球击球真值场景（由近场/远场打向另一侧边线附近）
SYNTHETIC_SHOT_SCENES: Dict[str, Dict[str, Any]] = {
    "clear": {"x0": (0.85, 11.8, 2.05), "v0": (-0.65, -17.0, 11.5), "cd": 0.62},   # 高远球（落近左侧底角）
    "drop": {"x0": (5.20, 11.5, 2.15), "v0": (0.80, -6.5, 4.3), "cd": 0.62},       # 吊球（落近右侧前区）
    "drive": {"x0": (3.10, 12.2, 1.55), "v0": (2.70, -23.5, 2.7), "cd": 0.62},     # 平抽（落近右侧中后场）
    "smash": {"x0": (1.60, 8.9, 2.95), "v0": (-1.30, -13.0, -7.2), "cd": 0.62},    # 杀球（落近左侧边线）
}


class SyntheticSimAdapter(ObservationSource):
    """基于羽毛球气动阻力模型的多相机仿真数据源（覆盖 n>=2 / n=1 / n=0 / 外点 / 末帧模糊）。"""

    def __init__(
        self,
        rig: RigCalibration,
        *,
        shot_name: str = "clear",
        fps: float = 60.0,
        sigma_px: float = 1.5,
        tail_blur_frames: int = 0,
        tail_blur_sigma_px: float = 8.0,
        single_view_ranges: Optional[List[Tuple[int, int, str]]] = None,
        gap_ranges: Optional[List[Tuple[int, int]]] = None,
        drop_terminal_frames: int = 0,
        outlier_prob: float = 0.0,
        seed: int = 20261213,
        x0: Optional[Sequence[float]] = None,
        v0: Optional[Sequence[float]] = None,
        cd: Optional[float] = None,
    ) -> None:
        self.rig = rig
        self._fps = float(fps)
        self.shot_name = shot_name
        scene = SYNTHETIC_SHOT_SCENES.get(shot_name, SYNTHETIC_SHOT_SCENES["clear"])
        x0_arr = np.asarray(x0 if x0 is not None else scene["x0"], dtype=np.float64)
        v0_arr = np.asarray(v0 if v0 is not None else scene["v0"], dtype=np.float64)
        cd_val = float(cd if cd is not None else scene["cd"])

        ts_dense, xs_dense, vs_dense = simulate_shuttle_flight(x0_arr, v0_arr, cd=cd_val, dt=5e-4, stop_z=R_CORK)
        rng = np.random.default_rng(seed)
        phase = float(rng.uniform(0.0, 1.0 / self._fps))
        sample_t = np.arange(phase, float(ts_dense[-1]), 1.0 / self._fps)
        if sample_t.size == 0:
            sample_t = np.array([0.0], dtype=np.float64)
        sample_x = np.column_stack([np.interp(sample_t, ts_dense, xs_dense[:, i]) for i in range(3)])
        sample_v = np.column_stack([np.interp(sample_t, ts_dense, vs_dense[:, i]) for i in range(3)])

        self.ground_truth = SyntheticGroundTruth(
            timestamps_s=sample_t,
            positions_3d=sample_x,
            velocities_3d=sample_v,
            landing_xy=xs_dense[-1, :2].copy(),
            landing_time_s=float(ts_dense[-1]),
            cd_true=cd_val,
            shot_name=shot_name,
        )

        self._bundles: List[FrameObservationBundle] = []
        n_frames = len(sample_t)
        sv_ranges = single_view_ranges or []
        gp_ranges = gap_ranges or []

        for idx in range(n_frames):
            t_cur = float(sample_t[idx])
            X_true = sample_x[idx]
            obs_dict: Dict[str, Observation2D] = {}

            in_gap = any(lo <= idx <= hi for lo, hi in gp_ranges)
            in_terminal_drop = drop_terminal_frames > 0 and idx >= n_frames - drop_terminal_frames

            if not in_gap and not in_terminal_drop:
                forced_keep_cam = None
                for lo, hi, keep_cam in sv_ranges:
                    if lo <= idx <= hi:
                        forced_keep_cam = keep_cam
                        break
                cur_sig = tail_blur_sigma_px if (tail_blur_frames > 0 and idx >= n_frames - tail_blur_frames) else sigma_px

                for cid, cam in self.rig.cameras.items():
                    if forced_keep_cam is not None and cid != forced_keep_cam:
                        continue
                    Xc = cam.R @ X_true + cam.t
                    if Xc[2] <= 0.2:
                        continue
                    uv = cam.project(X_true, with_distortion=True)
                    if not cam.is_in_image(uv[0], uv[1]):
                        continue
                    noisy = uv + rng.normal(0.0, cur_sig, size=2)
                    if outlier_prob > 0.0 and rng.random() < outlier_prob:
                        # 注入随机误检外点（模拟背景球/球拍）
                        noisy = np.array(
                            [rng.uniform(40.0, cam.image_width - 40.0), rng.uniform(40.0, cam.image_height - 40.0)]
                        )
                    obs_dict[cid] = Observation2D(
                        camera_id=cid,
                        frame_idx=idx,
                        x_px=float(np.clip(noisy[0], 0.0, cam.image_width - 1)),
                        y_px=float(np.clip(noisy[1], 0.0, cam.image_height - 1)),
                        source="SYNTHETIC_YOLO",
                        raw_score=0.88,
                        sigma_px=float(sigma_px),
                        timestamp_s=t_cur,
                        raw_frame_index=idx + 1,
                        valid=True,
                    )

            self._bundles.append(
                FrameObservationBundle(global_frame_idx=idx, timestamp_s=t_cur, observations=obs_dict)
            )

    @property
    def camera_ids(self) -> List[str]:
        return list(self.rig.camera_ids)

    @property
    def nominal_fps(self) -> float:
        return self._fps

    @property
    def metadata(self) -> Dict[str, Any]:
        return {
            "adapter": "SyntheticSimAdapter",
            "shot_name": self.shot_name,
            "landing_gt_xy": self.ground_truth.landing_xy.tolist(),
            "landing_gt_time_s": self.ground_truth.landing_time_s,
            "cd_true": self.ground_truth.cd_true,
        }

    def load_bundles(self) -> List[FrameObservationBundle]:
        return list(self._bundles)

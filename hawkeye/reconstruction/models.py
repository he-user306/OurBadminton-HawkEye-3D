"""三维重建模块的统一输入输出数据结构与序列化契约。"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


# 每帧三维点的强制来源标记（绝不将估计点混充实测点）
SOURCE_TRIANGULATED = "TRIANGULATED"
SOURCE_PLANE_INTERSECT = "PLANE_INTERSECT"
SOURCE_INTERPOLATED = "INTERPOLATED"
SOURCE_EXTRAPOLATED = "EXTRAPOLATED"
SOURCE_MISSING = "MISSING"


@dataclass
class Observation2D:
    """单个相机在某一全局帧上的二维羽毛球观测。"""

    camera_id: str
    frame_idx: int               # 全局 0-based 帧号
    x_px: float                  # OpenCV 像素中心坐标 [0, W-1]
    y_px: float                  # OpenCV 像素中心坐标 [0, H-1]
    source: str = "YOLO_STRONG"
    raw_score: Optional[float] = None
    bbox_w: Optional[float] = None
    bbox_h: Optional[float] = None
    sigma_px: float = 2.0
    timestamp_s: Optional[float] = None
    raw_frame_index: Optional[int] = None  # 对应单路 observations.csv 中的 1-based 帧号
    valid: bool = True

    def is_usable(self) -> bool:
        return (
            self.valid
            and self.source != "MISS"
            and math.isfinite(self.x_px)
            and math.isfinite(self.y_px)
            and self.x_px >= 0.0
            and self.y_px >= 0.0
        )


@dataclass
class FrameObservationBundle:
    """按全局时间轴对齐的单帧多相机观测包。"""

    global_frame_idx: int
    timestamp_s: float
    observations: Dict[str, Observation2D] = field(default_factory=dict)
    pulse_id: Optional[int] = None
    max_spread_ms: Optional[float] = None

    def usable_observations(self) -> Dict[str, Observation2D]:
        return {cid: obs for cid, obs in self.observations.items() if obs.is_usable()}


@dataclass
class Point3DState:
    """单帧三维状态：位置、速度、来源标记、3x3 协方差及几何诊断量。"""

    frame_idx: int
    timestamp_s: float
    x: Optional[float] = None
    y: Optional[float] = None
    z: Optional[float] = None
    vx: Optional[float] = None
    vy: Optional[float] = None
    vz: Optional[float] = None
    num_views: int = 0
    used_cameras: List[str] = field(default_factory=list)
    rejected_cameras: List[str] = field(default_factory=list)
    source_type: str = SOURCE_MISSING
    covariance: Optional[np.ndarray] = None  # (3, 3) 空间位置协方差（m^2）
    reproj_err_px: Optional[float] = None
    ray_dist_m: Optional[float] = None
    intersection_angle_deg: Optional[float] = None
    confidence: float = 0.0
    segment_id: int = -1
    notes: str = ""
    # 保存按观测台数 n 直接求得的平滑前原始三维坐标（供独立落点判罚与前后对比核验）
    raw_x: Optional[float] = None
    raw_y: Optional[float] = None
    raw_z: Optional[float] = None

    @property
    def has_position(self) -> bool:
        return (
            self.source_type != SOURCE_MISSING
            and self.x is not None
            and self.y is not None
            and self.z is not None
            and math.isfinite(self.x)
            and math.isfinite(self.y)
            and math.isfinite(self.z)
        )

    @property
    def xyz(self) -> Optional[np.ndarray]:
        if not self.has_position:
            return None
        return np.array([float(self.x), float(self.y), float(self.z)], dtype=np.float64)

    @property
    def raw_xyz(self) -> Optional[np.ndarray]:
        if (
            self.raw_x is not None
            and self.raw_y is not None
            and self.raw_z is not None
            and math.isfinite(self.raw_x)
            and math.isfinite(self.raw_y)
            and math.isfinite(self.raw_z)
        ):
            return np.array([float(self.raw_x), float(self.raw_y), float(self.raw_z)], dtype=np.float64)
        return self.xyz

    @property
    def velocity(self) -> Optional[np.ndarray]:
        if self.vx is None or self.vy is None or self.vz is None:
            return None
        return np.array([float(self.vx), float(self.vy), float(self.vz)], dtype=np.float64)

    @property
    def sigma_xyz_m(self) -> Optional[Tuple[float, float, float]]:
        if self.covariance is None:
            return None
        diag = np.maximum(np.diag(self.covariance), 0.0)
        return (float(math.sqrt(diag[0])), float(math.sqrt(diag[1])), float(math.sqrt(diag[2])))

    def to_dict(self) -> Dict[str, Any]:
        cov_list = self.covariance.tolist() if self.covariance is not None else None
        return {
            "frame_idx": int(self.frame_idx),
            "timestamp_s": float(self.timestamp_s),
            "x": None if self.x is None else float(self.x),
            "y": None if self.y is None else float(self.y),
            "z": None if self.z is None else float(self.z),
            "vx": None if self.vx is None else float(self.vx),
            "vy": None if self.vy is None else float(self.vy),
            "vz": None if self.vz is None else float(self.vz),
            "num_views": int(self.num_views),
            "used_cameras": list(self.used_cameras),
            "rejected_cameras": list(self.rejected_cameras),
            "source_type": self.source_type,
            "covariance": cov_list,
            "reproj_err_px": None if self.reproj_err_px is None else float(self.reproj_err_px),
            "ray_dist_m": None if self.ray_dist_m is None else float(self.ray_dist_m),
            "intersection_angle_deg": (
                None if self.intersection_angle_deg is None else float(self.intersection_angle_deg)
            ),
            "confidence": float(self.confidence),
            "segment_id": int(self.segment_id),
            "notes": self.notes,
            "raw_x": None if self.raw_x is None else float(self.raw_x),
            "raw_y": None if self.raw_y is None else float(self.raw_y),
            "raw_z": None if self.raw_z is None else float(self.raw_z),
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "Point3DState":
        cov_raw = d.get("covariance")
        cov = np.asarray(cov_raw, dtype=np.float64).reshape(3, 3) if cov_raw is not None else None
        return cls(
            frame_idx=int(d["frame_idx"]),
            timestamp_s=float(d["timestamp_s"]),
            x=None if d.get("x") is None else float(d["x"]),
            y=None if d.get("y") is None else float(d["y"]),
            z=None if d.get("z") is None else float(d["z"]),
            vx=None if d.get("vx") is None else float(d["vx"]),
            vy=None if d.get("vy") is None else float(d["vy"]),
            vz=None if d.get("vz") is None else float(d["vz"]),
            num_views=int(d.get("num_views", 0)),
            used_cameras=list(d.get("used_cameras", [])),
            rejected_cameras=list(d.get("rejected_cameras", [])),
            source_type=str(d.get("source_type", SOURCE_MISSING)),
            covariance=cov,
            reproj_err_px=None if d.get("reproj_err_px") is None else float(d["reproj_err_px"]),
            ray_dist_m=None if d.get("ray_dist_m") is None else float(d["ray_dist_m"]),
            intersection_angle_deg=(
                None if d.get("intersection_angle_deg") is None else float(d["intersection_angle_deg"])
            ),
            confidence=float(d.get("confidence", 0.0)),
            segment_id=int(d.get("segment_id", -1)),
            notes=str(d.get("notes", "")),
            raw_x=None if d.get("raw_x") is None else float(d["raw_x"]),
            raw_y=None if d.get("raw_y") is None else float(d["raw_y"]),
            raw_z=None if d.get("raw_z") is None else float(d["raw_z"]),
        )


_CSV_COLUMNS = [
    "frame_idx",
    "timestamp_s",
    "x",
    "y",
    "z",
    "vx",
    "vy",
    "vz",
    "num_views",
    "used_cameras",
    "rejected_cameras",
    "source_type",
    "cov_xx",
    "cov_xy",
    "cov_xz",
    "cov_yy",
    "cov_yz",
    "cov_zz",
    "reproj_err_px",
    "ray_dist_m",
    "intersection_angle_deg",
    "confidence",
    "segment_id",
    "notes",
]


def _fmt_opt(val: Optional[float], digits: int = 6) -> str:
    if val is None or not math.isfinite(val):
        return ""
    return f"{val:.{digits}f}"


def _parse_opt_float(text: str) -> Optional[float]:
    s = (text or "").strip()
    if not s:
        return None
    v = float(s)
    return v if math.isfinite(v) else None


@dataclass
class TrajectoryEvent:
    """轨迹中的关键物理事件（真人击球 STRIKE 或 触地反弹 BOUNCE）。"""

    event_type: str                     # "STRIKE" | "BOUNCE"
    frame_idx: int
    timestamp_s: float
    x: float
    y: float
    z: float
    v_before: Tuple[float, float, float]
    v_after: Tuple[float, float, float]
    speed_before_mps: float
    speed_after_mps: float
    deflection_deg: float
    junction_gap_m: float = 0.0
    segment_before: int = -1
    segment_after: int = -1
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "event_type": self.event_type,
            "frame_idx": int(self.frame_idx),
            "timestamp_s": float(self.timestamp_s),
            "x": float(self.x),
            "y": float(self.y),
            "z": float(self.z),
            "v_before": [float(v) for v in self.v_before],
            "v_after": [float(v) for v in self.v_after],
            "speed_before_mps": float(self.speed_before_mps),
            "speed_after_mps": float(self.speed_after_mps),
            "speed_after_kmh": float(self.speed_after_mps * 3.6),
            "deflection_deg": float(self.deflection_deg),
            "junction_gap_m": float(self.junction_gap_m),
            "segment_before": int(self.segment_before),
            "segment_after": int(self.segment_after),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "TrajectoryEvent":
        vb = d.get("v_before") or [0.0, 0.0, 0.0]
        va = d.get("v_after") or [0.0, 0.0, 0.0]
        return cls(
            event_type=str(d["event_type"]),
            frame_idx=int(d["frame_idx"]),
            timestamp_s=float(d["timestamp_s"]),
            x=float(d["x"]),
            y=float(d["y"]),
            z=float(d["z"]),
            v_before=(float(vb[0]), float(vb[1]), float(vb[2])),
            v_after=(float(va[0]), float(va[1]), float(va[2])),
            speed_before_mps=float(d.get("speed_before_mps", 0.0)),
            speed_after_mps=float(d.get("speed_after_mps", 0.0)),
            deflection_deg=float(d.get("deflection_deg", 0.0)),
            junction_gap_m=float(d.get("junction_gap_m", 0.0)),
            segment_before=int(d.get("segment_before", -1)),
            segment_after=int(d.get("segment_after", -1)),
            notes=str(d.get("notes", "")),
        )


@dataclass
class Trajectory3D:
    """完整多帧三维重建轨迹及其质量诊断汇总。"""

    points: List[Point3DState]
    coordinate_frame: str = "bwf_corner_origin_rh_v1"
    nominal_fps: float = 60.0
    camera_ids: List[str] = field(default_factory=list)
    events: List[TrajectoryEvent] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def valid_points(self, *, source_types: Optional[Sequence[str]] = None) -> List[Point3DState]:
        allowed = set(source_types) if source_types is not None else None
        return [
            p
            for p in self.points
            if p.has_position and (allowed is None or p.source_type in allowed)
        ]

    def summary_counts(self) -> Dict[str, int]:
        counts = {
            "total": len(self.points),
            SOURCE_TRIANGULATED: 0,
            SOURCE_PLANE_INTERSECT: 0,
            SOURCE_INTERPOLATED: 0,
            SOURCE_EXTRAPOLATED: 0,
            SOURCE_MISSING: 0,
        }
        for p in self.points:
            counts[p.source_type] = counts.get(p.source_type, 0) + 1
        return counts

    def to_csv(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(_CSV_COLUMNS)
            for p in self.points:
                c = p.covariance
                cov_vals = (
                    [_fmt_opt(float(c[0, 0]), 8), _fmt_opt(float(c[0, 1]), 8), _fmt_opt(float(c[0, 2]), 8),
                     _fmt_opt(float(c[1, 1]), 8), _fmt_opt(float(c[1, 2]), 8), _fmt_opt(float(c[2, 2]), 8)]
                    if c is not None
                    else [""] * 6
                )
                writer.writerow(
                    [
                        p.frame_idx,
                        _fmt_opt(p.timestamp_s, 6),
                        _fmt_opt(p.x, 5),
                        _fmt_opt(p.y, 5),
                        _fmt_opt(p.z, 5),
                        _fmt_opt(p.vx, 4),
                        _fmt_opt(p.vy, 4),
                        _fmt_opt(p.vz, 4),
                        p.num_views,
                        "|".join(p.used_cameras),
                        "|".join(p.rejected_cameras),
                        p.source_type,
                        *cov_vals,
                        _fmt_opt(p.reproj_err_px, 3),
                        _fmt_opt(p.ray_dist_m, 5),
                        _fmt_opt(p.intersection_angle_deg, 2),
                        _fmt_opt(p.confidence, 4),
                        p.segment_id,
                        p.notes,
                    ]
                )
        return out

    @classmethod
    def from_csv(cls, path: Path) -> "Trajectory3D":
        src = Path(path)
        pts: List[Point3DState] = []
        with src.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                cxx = _parse_opt_float(row.get("cov_xx", ""))
                cov = None
                if cxx is not None:
                    cxy = _parse_opt_float(row.get("cov_xy", "")) or 0.0
                    cxz = _parse_opt_float(row.get("cov_xz", "")) or 0.0
                    cyy = _parse_opt_float(row.get("cov_yy", "")) or 0.0
                    cyz = _parse_opt_float(row.get("cov_yz", "")) or 0.0
                    czz = _parse_opt_float(row.get("cov_zz", "")) or 0.0
                    cov = np.array(
                        [[cxx, cxy, cxz], [cxy, cyy, cyz], [cxz, cyz, czz]],
                        dtype=np.float64,
                    )
                used = [x for x in (row.get("used_cameras") or "").split("|") if x]
                rej = [x for x in (row.get("rejected_cameras") or "").split("|") if x]
                pts.append(
                    Point3DState(
                        frame_idx=int(row["frame_idx"]),
                        timestamp_s=float(row["timestamp_s"]),
                        x=_parse_opt_float(row.get("x", "")),
                        y=_parse_opt_float(row.get("y", "")),
                        z=_parse_opt_float(row.get("z", "")),
                        vx=_parse_opt_float(row.get("vx", "")),
                        vy=_parse_opt_float(row.get("vy", "")),
                        vz=_parse_opt_float(row.get("vz", "")),
                        num_views=int(row.get("num_views") or 0),
                        used_cameras=used,
                        rejected_cameras=rej,
                        source_type=(row.get("source_type") or SOURCE_MISSING).strip(),
                        covariance=cov,
                        reproj_err_px=_parse_opt_float(row.get("reproj_err_px", "")),
                        ray_dist_m=_parse_opt_float(row.get("ray_dist_m", "")),
                        intersection_angle_deg=_parse_opt_float(row.get("intersection_angle_deg", "")),
                        confidence=_parse_opt_float(row.get("confidence", "")) or 0.0,
                        segment_id=int(row.get("segment_id") or -1),
                        notes=row.get("notes", ""),
                    )
                )
        return cls(points=pts)

    def to_json(self, path: Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 2,
            "coordinate_frame": self.coordinate_frame,
            "nominal_fps": float(self.nominal_fps),
            "camera_ids": list(self.camera_ids),
            "summary": self.summary_counts(),
            "events": [e.to_dict() for e in self.events],
            "diagnostics": self.diagnostics,
            "metadata": self.metadata,
            "points": [p.to_dict() for p in self.points],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return out

    @classmethod
    def from_json(cls, path: Path) -> "Trajectory3D":
        src = Path(path)
        payload = json.loads(src.read_text(encoding="utf-8"))
        return cls(
            points=[Point3DState.from_dict(item) for item in payload.get("points", [])],
            coordinate_frame=str(payload.get("coordinate_frame", "bwf_corner_origin_rh_v1")),
            nominal_fps=float(payload.get("nominal_fps", 60.0)),
            camera_ids=list(payload.get("camera_ids", [])),
            events=[TrajectoryEvent.from_dict(e) for e in payload.get("events", [])],
            diagnostics=dict(payload.get("diagnostics", {})),
            metadata=dict(payload.get("metadata", {})),
        )
